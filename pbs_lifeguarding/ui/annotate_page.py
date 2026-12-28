from __future__ import annotations

import json
from typing import Any

from nicegui import ui
from sqlmodel import Session, select

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import ExpertSession, Video
from pbs_lifeguarding.providers.transcription import get_transcription_provider
from pbs_lifeguarding.services.sessions import (
    SessionLockedError,
    create_expert_session,
    delete_click_marker,
    finalize_expert_session,
    list_click_markers,
    update_click_marker,
)
from pbs_lifeguarding.services.transcription import (
    MissingAudioError,
    TranscriptSegmentNotFoundError,
    append_transcript_segment,
    delete_transcript_segment,
    list_transcript_segments,
    run_transcription_job,
    update_transcript_segment,
)
from pbs_lifeguarding.ui.shell import render_shell, static_asset_url


def register_annotate_page(settings: AppSettings, engine: object) -> None:
    """Register the /annotate Live Expert Annotation NiceGUI page."""

    @ui.page("/annotate")
    def annotate_page(video_id: int | None = None, session_id: int | None = None) -> None:
        render_shell("/annotate", subtitle="LIVE EXPERT ANNOTATION & TELEMETRY")
        ui.add_head_html(f'<script src="{static_asset_url("live_annotator.js")}"></script>')

        with Session(engine) as db:  # type: ignore[arg-type]
            videos = list(db.exec(select(Video).order_by(Video.id.desc())).all())  # type: ignore[union-attr]
            active_session: ExpertSession | None = (
                db.get(ExpertSession, session_id) if session_id is not None else None
            )

        selected_video_id: int | None = (
            active_session.video_id
            if active_session is not None
            else (video_id if video_id is not None else (videos[0].id if videos else None))
        )

        state: dict[str, Any] = {
            "video_id": selected_video_id,
            "session_id": active_session.id if active_session else None,
            "expert_name": active_session.expert_name if active_session else "expert_01",
            "allow_pause": active_session.allow_pause if active_session else True,
            "allow_rewind": active_session.allow_rewind if active_session else True,
            "allow_scrub": active_session.allow_scrub if active_session else True,
            "is_locked": active_session.is_locked if active_session else False,
            "transcript_drafts": {},
        }

        def _flush_pending_transcripts() -> tuple[int, list[str]]:
            sid = state["session_id"]
            if sid is None or state["is_locked"]:
                return (0, [])
            saved_count = 0
            errors: list[str] = []
            drafts: dict[int, dict[str, Any]] = state["transcript_drafts"]
            for seg_id, draft in list(drafts.items()):
                if not draft.get("dirty"):
                    continue
                try:
                    start_val = float(draft["start"])
                    end_val = float(draft["end"])
                except (TypeError, ValueError):
                    errors.append(f"Segment #{seg_id}: Start and end times must be valid numbers.")
                    continue
                try:
                    with Session(engine) as db:  # type: ignore[arg-type]
                        update_transcript_segment(
                            db,
                            session_id=int(sid),
                            segment_id=seg_id,
                            text=str(draft["text"]),
                            start_video_s=start_val,
                            end_video_s=end_val,
                        )
                    draft["dirty"] = False
                    saved_count += 1
                except (
                    SessionLockedError,
                    TranscriptSegmentNotFoundError,
                    ValueError,
                ) as exc:
                    errors.append(f"Segment #{seg_id}: {exc}")
            return (saved_count, errors)

        def _configure_js() -> None:
            sid = state["session_id"]
            markers_payload: list[dict[str, Any]] = []
            transcript_payload: list[dict[str, Any]] = []
            if sid is not None:
                with Session(engine) as db:  # type: ignore[arg-type]
                    markers_payload = [
                        {
                            "id": m.id,
                            "x_norm": m.x_norm,
                            "y_norm": m.y_norm,
                            "video_time_s": m.video_time_s,
                            "note": m.note,
                        }
                        for m in list_click_markers(db, sid)
                    ]
                    transcript_payload = [
                        {
                            "id": s.id,
                            "start_video_s": s.start_video_s,
                            "end_video_s": s.end_video_s,
                            "text": s.text,
                        }
                        for s in list_transcript_segments(db, sid)
                    ]
            opts = json.dumps(
                {
                    "sessionId": sid,
                    "allowPause": state["allow_pause"],
                    "allowRewind": state["allow_rewind"],
                    "allowScrub": state["allow_scrub"],
                    "isLocked": state["is_locked"],
                    "markers": markers_payload,
                    "transcriptSegments": transcript_payload,
                }
            )
            ui.run_javascript(f"window.pbsAnnotator && window.pbsAnnotator.configure({opts});")

        with ui.column().classes("w-full max-w-7xl mx-auto px-6 py-6 gap-5"):
            if not videos:
                with ui.column().classes("pbs-card w-full p-8 items-center gap-3"):
                    ui.label("No videos available for annotation.").classes(
                        "text-base font-semibold text-zinc-900"
                    )
                    ui.label("Ingest an MP4 video in the Video Library first.").classes(
                        "text-sm text-zinc-600"
                    )
                    ui.link("Go to Video Library", "/videos").classes(
                        "pbs-mono text-xs px-3 py-2 bg-zinc-900 text-white rounded-sm no-underline"
                    )
                return

            video_options = {v.id: f"#{v.id} — {v.filename} ({v.duration_s:.1f}s)" for v in videos}

            # Session Setup & Protocol Toggles Bar
            with ui.column().classes("pbs-card w-full p-4 gap-3"):
                ui.label("SESSION PROTOCOL & CONTROLS").classes("pbs-mono text-xs text-zinc-500")
                with ui.row().classes("w-full items-center gap-4 flex-wrap"):

                    def handle_video_change(e: Any) -> None:
                        state["video_id"] = e.value
                        if state["session_id"] is not None and e.value is not None:
                            with Session(engine) as db:  # type: ignore[arg-type]
                                sess = db.get(ExpertSession, int(state["session_id"]))
                                if sess is None or sess.video_id != int(e.value):
                                    state["session_id"] = None
                                    state["is_locked"] = False
                                    state["transcript_drafts"].clear()
                        if e.value is not None:
                            ui.run_javascript(
                                f"window.pbsAnnotator && "
                                f"window.pbsAnnotator.setVideoSource({int(e.value)});"
                            )
                        session_selector.refresh()
                        session_controls.refresh()
                        markers_sidebar.refresh()
                        transcript_sidebar.refresh()
                        _configure_js()

                    ui.select(
                        options=video_options,
                        value=state["video_id"],
                        label="Video",
                        on_change=handle_video_change,
                    ).classes("min-w-[240px]")

                    @ui.refreshable
                    def session_selector() -> None:
                        vid = state["video_id"]
                        sess_options: dict[int, str] = {}
                        if vid is not None:
                            with Session(engine) as db:  # type: ignore[arg-type]
                                rows = list(
                                    db.exec(
                                        select(ExpertSession)
                                        .where(ExpertSession.video_id == int(vid))
                                        .order_by(ExpertSession.id.desc())  # type: ignore[union-attr]
                                    ).all()
                                )
                            for s in rows:
                                if s.id is not None:
                                    lock_tag = "LOCKED" if s.is_locked else "UNLOCKED"
                                    sess_options[s.id] = f"#{s.id} {s.expert_name} [{lock_tag}]"

                        def handle_session_pick(e: Any) -> None:
                            picked_id = e.value
                            if picked_id is None:
                                return
                            if picked_id == state["session_id"]:
                                return
                            with Session(engine) as db:  # type: ignore[arg-type]
                                picked = db.get(ExpertSession, int(picked_id))
                            if picked is None:
                                return
                            state["session_id"] = picked.id
                            state["expert_name"] = picked.expert_name
                            state["allow_pause"] = picked.allow_pause
                            state["allow_rewind"] = picked.allow_rewind
                            state["allow_scrub"] = picked.allow_scrub
                            state["is_locked"] = picked.is_locked
                            state["transcript_drafts"].clear()
                            _configure_js()
                            session_controls.refresh()
                            markers_sidebar.refresh()
                            transcript_sidebar.refresh()

                        current_val = (
                            state["session_id"] if state["session_id"] in sess_options else None
                        )
                        ui.select(
                            options=sess_options,
                            value=current_val,
                            label="Load Existing Session",
                            on_change=handle_session_pick,
                        ).classes("min-w-[220px]")

                    session_selector()

                    ui.input(
                        label="Expert ID / Name",
                        value=state["expert_name"],
                        on_change=lambda e: state.__setitem__("expert_name", e.value),
                    ).classes("min-w-[180px]")

                    ui.checkbox(
                        "Allow Pause",
                        value=state["allow_pause"],
                        on_change=lambda e: state.__setitem__("allow_pause", bool(e.value)),
                    )
                    ui.checkbox(
                        "Allow Rewind / Go Back",
                        value=state["allow_rewind"],
                        on_change=lambda e: state.__setitem__("allow_rewind", bool(e.value)),
                    )
                    ui.checkbox(
                        "Allow Scrubbing",
                        value=state["allow_scrub"],
                        on_change=lambda e: state.__setitem__("allow_scrub", bool(e.value)),
                    )

                    async def handle_create_session() -> None:
                        if state["video_id"] is None or not str(state["expert_name"]).strip():
                            ui.notify("Select a video and enter an expert name.", type="warning")
                            return
                        with Session(engine) as db:  # type: ignore[arg-type]
                            created = create_expert_session(
                                db,
                                video_id=int(state["video_id"]),
                                expert_name=str(state["expert_name"]),
                                allow_pause=bool(state["allow_pause"]),
                                allow_rewind=bool(state["allow_rewind"]),
                                allow_scrub=bool(state["allow_scrub"]),
                            )
                        state["session_id"] = created.id
                        state["is_locked"] = False
                        state["transcript_drafts"].clear()
                        _configure_js()
                        session_selector.refresh()
                        markers_sidebar.refresh()
                        transcript_sidebar.refresh()
                        session_controls.refresh()
                        ui.notify(f"Session #{created.id} ready.", type="positive")

                    ui.button("Create Session", on_click=handle_create_session).props(
                        "unelevated color=dark"
                    ).classes("pbs-mono text-xs")

                @ui.refreshable
                def session_controls() -> None:
                    sid = state["session_id"]
                    with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
                        if sid is None:
                            ui.label("Create a session to enable mic + click capture.").classes(
                                "pbs-mono text-xs text-zinc-500"
                            )
                        else:
                            lock_badge = "LOCKED" if state["is_locked"] else "UNLOCKED"
                            ui.label(f"ACTIVE SESSION #{sid} [{lock_badge}]").classes(
                                "pbs-mono text-xs font-semibold text-zinc-800"
                            )
                        with ui.row().classes("items-center gap-2"):
                            ui.button(
                                "Start Recording",
                                on_click=lambda: ui.run_javascript(
                                    "window.pbsAnnotator && window.pbsAnnotator.startRecording();"
                                ),
                            ).props("unelevated color=negative").set_enabled(
                                sid is not None and not state["is_locked"]
                            )

                            async def handle_stop_and_save() -> None:
                                saved_count, errors = _flush_pending_transcripts()
                                ui.run_javascript(
                                    "window.pbsAnnotator && window.pbsAnnotator.stopRecording();"
                                )
                                _configure_js()
                                if errors:
                                    ui.notify(errors[0], type="warning")
                                elif saved_count > 0:
                                    transcript_sidebar.refresh()
                                    ui.notify(
                                        f"Saved {saved_count} transcript edit(s).",
                                        type="positive",
                                    )
                                else:
                                    ui.notify("Session saved.", type="positive")

                            ui.button(
                                "Stop & Save",
                                on_click=handle_stop_and_save,
                            ).props("outline color=dark").set_enabled(
                                sid is not None and not state["is_locked"]
                            )

                            async def handle_finalize() -> None:
                                if state["session_id"] is None:
                                    return
                                _saved, errors = _flush_pending_transcripts()
                                if errors:
                                    ui.notify(
                                        f"Fix transcript edits before locking: {errors[0]}",
                                        type="warning",
                                    )
                                    return
                                with Session(engine) as db:  # type: ignore[arg-type]
                                    finalize_expert_session(db, int(state["session_id"]))
                                state["is_locked"] = True
                                state["transcript_drafts"].clear()
                                _configure_js()
                                session_selector.refresh()
                                session_controls.refresh()
                                markers_sidebar.refresh()
                                transcript_sidebar.refresh()
                                ui.notify("Session finalized & locked.", type="positive")

                            ui.button("Finalize & Lock", on_click=handle_finalize).props(
                                "unelevated color=dark"
                            ).set_enabled(sid is not None and not state["is_locked"])

                session_controls()

            # Main Workspace: Video + Click Overlay (left) & Click Markers Sidebar (right)
            with ui.row().classes("w-full items-start gap-5 flex-wrap lg:flex-nowrap"):
                with ui.column().classes("pbs-card flex-1 min-w-[320px] p-4 gap-3"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("VIDEO & SPATIAL CLICK OVERLAY").classes(
                            "pbs-mono text-xs text-zinc-500"
                        )
                        ui.html(
                            '<span id="pbs-live-status" class="pbs-mono text-xs text-zinc-600">'
                            "IDLE</span>",
                            sanitize=False,
                        )

                    vid_id = state["video_id"]
                    ui.html(
                        f"""
                        <div style="position:relative;width:100%;background:#09090b;
                                    border-radius:2px;overflow:hidden;">
                          <video id="pbs-video" src="/api/videos/{vid_id}/stream" controls
                                 style="width:100%;max-height:540px;display:block;
                                        object-fit:contain;">
                          </video>
                          <canvas id="pbs-overlay-canvas"
                                  style="position:absolute;inset:0;width:100%;
                                         height:calc(100% - 48px);cursor:crosshair;">
                          </canvas>
                        </div>
                        """,
                        sanitize=False,
                    ).classes("w-full")

                    with ui.column().classes(
                        "w-full p-3 border border-zinc-200 rounded-sm bg-zinc-50 gap-1.5"
                    ):
                        with ui.row().classes(
                            "w-full items-center justify-between flex-wrap gap-2"
                        ):
                            ui.label("LIVE TRANSCRIPT").classes(
                                "pbs-mono text-xs font-semibold text-zinc-700"
                            )
                            with ui.row().classes("items-center gap-2"):
                                ui.html(
                                    '<div style="display:flex;align-items:center;gap:8px;">'
                                    '<select id="pbs-mic-select" class="pbs-mono text-[11px]" '
                                    'style="border:1px solid #d4d4d8;border-radius:2px;'
                                    'padding:2px 6px;background:#fff;max-width:200px;">'
                                    '<option value="">Default Microphone</option></select>'
                                    '<span class="pbs-mono text-[11px] text-zinc-500">MIC</span>'
                                    '<div style="width:64px;height:8px;background:#e4e4e7;'
                                    'border:1px solid #d4d4d8;border-radius:1px;overflow:hidden;">'
                                    '<div id="pbs-mic-level-bar" '
                                    'style="width:0%;height:100%;background:#a1a1aa;'
                                    'transition:width 60ms linear;"></div></div></div>',
                                    sanitize=False,
                                )
                                ui.button(
                                    "Restart Speech",
                                    on_click=lambda: ui.run_javascript(
                                        "window.pbsAnnotator && "
                                        "window.pbsAnnotator.restartSpeech();"
                                    ),
                                ).props("flat dense size=sm").classes("pbs-mono text-xs")
                        ui.html(
                            '<div id="pbs-live-transcript" '
                            'style="max-height:140px;overflow-y:auto;display:flex;'
                            'flex-direction:column;gap:4px;">'
                            '<div class="text-xs text-zinc-500">'
                            "Spoken commentary will appear here live while recording..."
                            "</div></div>"
                            '<div id="pbs-live-interim" '
                            'class="text-xs italic text-zinc-500 min-h-[16px] pt-1"></div>',
                            sanitize=False,
                        ).classes("w-full")

                with ui.column().classes("pbs-card w-full lg:w-[380px] p-4 gap-3"):
                    ui.label("CLICK MARKERS & REFINEMENT").classes("pbs-mono text-xs text-zinc-500")

                    @ui.refreshable
                    def markers_sidebar() -> None:
                        sid = state["session_id"]
                        if sid is None:
                            ui.label("No active session.").classes("text-xs text-zinc-500")
                            return
                        with Session(engine) as db:  # type: ignore[arg-type]
                            markers = list_click_markers(db, int(sid))
                        if not markers:
                            ui.label(
                                "Click anywhere on the video to mark an event location."
                            ).classes("text-xs text-zinc-500")
                            return

                        for m in markers:
                            with ui.column().classes(
                                "w-full p-2.5 border border-zinc-200 rounded-sm gap-2"
                            ):
                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label(
                                        f"@{m.video_time_s:.2f}s ({m.x_norm:.2f}, {m.y_norm:.2f})"
                                    ).classes("pbs-mono text-xs font-semibold text-zinc-800")
                                    with ui.row().classes("gap-1"):
                                        ui.button(
                                            "Jump",
                                            on_click=lambda _e, t=m.video_time_s: ui.run_javascript(
                                                f"window.pbsAnnotator && "
                                                f"window.pbsAnnotator.jumpTo({t});"
                                            ),
                                        ).props("flat dense size=sm").classes("pbs-mono text-xs")

                                        async def _delete(_e: Any, cid: int = m.id or 0) -> None:
                                            try:
                                                with Session(engine) as db:  # type: ignore[arg-type]
                                                    delete_click_marker(
                                                        db,
                                                        session_id=int(sid),
                                                        click_id=cid,
                                                    )
                                                markers_sidebar.refresh()
                                                _configure_js()
                                            except SessionLockedError as exc:
                                                ui.notify(str(exc), type="negative")

                                        ui.button("Del", on_click=_delete).props(
                                            "flat dense size=sm color=negative"
                                        ).classes("pbs-mono text-xs").set_enabled(
                                            not state["is_locked"]
                                        )

                                async def _save_note(e: Any, cid: int = m.id or 0) -> None:
                                    try:
                                        with Session(engine) as db:  # type: ignore[arg-type]
                                            update_click_marker(
                                                db,
                                                session_id=int(sid),
                                                click_id=cid,
                                                note=str(e.value or ""),
                                            )
                                    except SessionLockedError as exc:
                                        ui.notify(str(exc), type="negative")

                                ui.input(
                                    placeholder="Event description (e.g. boy in blue shorts)",
                                    value=m.note,
                                    on_change=_save_note,
                                ).props("dense outlined").classes("w-full text-xs").set_enabled(
                                    not state["is_locked"]
                                )

                    markers_sidebar()

                    ui.separator()
                    ui.label("TRANSCRIPT & ASR").classes("pbs-mono text-xs text-zinc-500")

                    @ui.refreshable
                    def transcript_sidebar() -> None:
                        sid = state["session_id"]
                        if sid is None:
                            ui.label("No active session.").classes("text-xs text-zinc-500")
                            return

                        with Session(engine) as db:  # type: ignore[arg-type]
                            sess_obj = db.get(ExpertSession, int(sid))
                            segments = list_transcript_segments(db, int(sid))

                        has_audio = bool(sess_obj and sess_obj.audio_path)

                        async def _run_asr() -> None:
                            try:
                                provider = get_transcription_provider(settings)
                                with Session(engine) as db:  # type: ignore[arg-type]
                                    job = run_transcription_job(
                                        db, session_id=int(sid), provider=provider
                                    )
                                if job.status == "completed":
                                    ui.notify("Transcription completed.", type="positive")
                                else:
                                    ui.notify(
                                        f"Transcription failed: {job.error_message}",
                                        type="negative",
                                    )
                                transcript_sidebar.refresh()
                            except (MissingAudioError, SessionLockedError, RuntimeError) as exc:
                                ui.notify(str(exc), type="negative")

                        ui.button("Run Transcription", on_click=_run_asr).props(
                            "outline color=dark size=sm"
                        ).classes("pbs-mono text-xs w-fit").set_enabled(has_audio)

                        if not segments:
                            hint = (
                                "Click Run Transcription to align spoken commentary, or add "
                                "segments manually below."
                                if has_audio
                                else (
                                    "Record audio for ASR or add transcript segments "
                                    "manually below."
                                )
                            )
                            ui.label(hint).classes("text-xs text-zinc-500")

                        drafts: dict[int, dict[str, Any]] = state["transcript_drafts"]
                        for seg in segments:
                            seg_id = seg.id or 0
                            existing_draft = drafts.get(seg_id)
                            if existing_draft is not None and existing_draft.get("dirty"):
                                seg_draft = existing_draft
                            else:
                                seg_draft = {
                                    "start": float(seg.start_video_s),
                                    "end": float(seg.end_video_s),
                                    "text": str(seg.text),
                                    "dirty": False,
                                }
                                drafts[seg_id] = seg_draft

                            with ui.column().classes(
                                "w-full p-2.5 border border-zinc-200 rounded-sm gap-2"
                            ):
                                with ui.row().classes("w-full items-center justify-between gap-1"):
                                    ts_label = (
                                        ui.label(
                                            f"[{seg.start_video_s:.2f}s - {seg.end_video_s:.2f}s]"
                                        )
                                        .classes(
                                            "pbs-mono text-xs text-zinc-600 cursor-pointer "
                                            "hover:underline"
                                        )
                                        .on(
                                            "click",
                                            lambda _e, t=seg.start_video_s: ui.run_javascript(
                                                f"window.pbsAnnotator && "
                                                f"window.pbsAnnotator.jumpTo({t});"
                                            ),
                                        )
                                    )
                                    with ui.row().classes("items-center gap-1"):
                                        ui.button(
                                            "Jump",
                                            on_click=lambda _e, t=seg.start_video_s: (
                                                ui.run_javascript(
                                                    f"window.pbsAnnotator && "
                                                    f"window.pbsAnnotator.jumpTo({t});"
                                                )
                                            ),
                                        ).props("flat dense size=sm").classes("pbs-mono text-xs")

                                        async def _save_seg(
                                            _e: Any,
                                            target_seg_id: int = seg_id,
                                            draft: dict[str, Any] = seg_draft,
                                        ) -> None:
                                            try:
                                                start_val = float(draft["start"])
                                                end_val = float(draft["end"])
                                            except (TypeError, ValueError):
                                                ui.notify(
                                                    "Start and end times must be valid numbers.",
                                                    type="warning",
                                                )
                                                return
                                            try:
                                                with Session(engine) as db:  # type: ignore[arg-type]
                                                    update_transcript_segment(
                                                        db,
                                                        session_id=int(sid),
                                                        segment_id=target_seg_id,
                                                        text=str(draft["text"]),
                                                        start_video_s=start_val,
                                                        end_video_s=end_val,
                                                    )
                                                draft["dirty"] = False
                                                _configure_js()
                                                transcript_sidebar.refresh()
                                                ui.notify(
                                                    "Transcript segment updated.",
                                                    type="positive",
                                                )
                                            except (
                                                SessionLockedError,
                                                TranscriptSegmentNotFoundError,
                                                ValueError,
                                            ) as exc:
                                                ui.notify(str(exc), type="negative")

                                        ui.button("Save", on_click=_save_seg).props(
                                            "flat dense size=sm color=dark"
                                        ).classes("pbs-mono text-xs").set_enabled(
                                            not state["is_locked"]
                                        )

                                        async def _delete_seg(
                                            _e: Any,
                                            target_seg_id: int = seg_id,
                                        ) -> None:
                                            try:
                                                with Session(engine) as db:  # type: ignore[arg-type]
                                                    delete_transcript_segment(
                                                        db,
                                                        session_id=int(sid),
                                                        segment_id=target_seg_id,
                                                    )
                                                drafts.pop(target_seg_id, None)
                                                _configure_js()
                                                transcript_sidebar.refresh()
                                                ui.notify(
                                                    "Transcript segment deleted.",
                                                    type="positive",
                                                )
                                            except (
                                                SessionLockedError,
                                                TranscriptSegmentNotFoundError,
                                            ) as exc:
                                                ui.notify(str(exc), type="negative")

                                        ui.button("Del", on_click=_delete_seg).props(
                                            "flat dense size=sm color=negative"
                                        ).classes("pbs-mono text-xs").set_enabled(
                                            not state["is_locked"]
                                        )

                                def _handle_field_change(
                                    e: Any,
                                    field: str,
                                    target_seg_id: int = seg_id,
                                    draft: dict[str, Any] = seg_draft,
                                    label: Any = ts_label,
                                ) -> None:
                                    draft[field] = (
                                        str(e.value or "") if field == "text" else e.value
                                    )
                                    draft["dirty"] = True
                                    if state["is_locked"] or state["session_id"] is None:
                                        return
                                    cleaned = str(draft["text"]).strip()
                                    if not cleaned:
                                        return
                                    try:
                                        start_val = float(draft["start"])
                                        end_val = float(draft["end"])
                                    except (TypeError, ValueError):
                                        return
                                    if start_val < 0.0 or end_val < start_val:
                                        return
                                    try:
                                        with Session(engine) as db:  # type: ignore[arg-type]
                                            update_transcript_segment(
                                                db,
                                                session_id=int(state["session_id"]),
                                                segment_id=target_seg_id,
                                                text=cleaned,
                                                start_video_s=start_val,
                                                end_video_s=end_val,
                                            )
                                        draft["dirty"] = False
                                        label.set_text(f"[{start_val:.2f}s - {end_val:.2f}s]")
                                        _configure_js()
                                    except (
                                        SessionLockedError,
                                        TranscriptSegmentNotFoundError,
                                        ValueError,
                                    ):
                                        pass

                                with ui.row().classes("w-full items-center gap-2"):
                                    ui.number(
                                        label="Start (s)",
                                        value=seg_draft["start"],
                                        min=0.0,
                                        step=0.1,
                                        format="%.2f",
                                        on_change=lambda e, fn=_handle_field_change: fn(e, "start"),
                                    ).props("dense outlined").classes("flex-1 text-xs").set_enabled(
                                        not state["is_locked"]
                                    )
                                    ui.number(
                                        label="End (s)",
                                        value=seg_draft["end"],
                                        min=0.0,
                                        step=0.1,
                                        format="%.2f",
                                        on_change=lambda e, fn=_handle_field_change: fn(e, "end"),
                                    ).props("dense outlined").classes("flex-1 text-xs").set_enabled(
                                        not state["is_locked"]
                                    )

                                ui.textarea(
                                    label="Transcript Text",
                                    value=seg_draft["text"],
                                    on_change=lambda e, fn=_handle_field_change: fn(e, "text"),
                                ).props("dense outlined autogrow").classes(
                                    "w-full text-xs"
                                ).set_enabled(not state["is_locked"])

                        if not state["is_locked"]:
                            new_seg: dict[str, Any] = {"start": 0.0, "end": 1.0, "text": ""}
                            with ui.column().classes(
                                "w-full p-2.5 border border-dashed border-zinc-300 "
                                "rounded-sm bg-zinc-50 gap-2"
                            ):
                                ui.label("ADD TRANSCRIPT SEGMENT").classes(
                                    "pbs-mono text-[11px] font-semibold text-zinc-600"
                                )
                                with ui.row().classes("w-full items-center gap-2"):
                                    ui.number(
                                        label="Start (s)",
                                        value=new_seg["start"],
                                        min=0.0,
                                        step=0.1,
                                        format="%.2f",
                                        on_change=lambda e: new_seg.__setitem__("start", e.value),
                                    ).props("dense outlined").classes("flex-1 text-xs")
                                    ui.number(
                                        label="End (s)",
                                        value=new_seg["end"],
                                        min=0.0,
                                        step=0.1,
                                        format="%.2f",
                                        on_change=lambda e: new_seg.__setitem__("end", e.value),
                                    ).props("dense outlined").classes("flex-1 text-xs")
                                ui.input(
                                    placeholder="Event description...",
                                    value=new_seg["text"],
                                    on_change=lambda e: new_seg.__setitem__(
                                        "text", str(e.value or "")
                                    ),
                                ).props("dense outlined").classes("w-full text-xs")

                                async def _add_seg() -> None:
                                    try:
                                        start_val = float(new_seg["start"])
                                        end_val = float(new_seg["end"])
                                    except (TypeError, ValueError):
                                        ui.notify(
                                            "Start and end times must be valid numbers.",
                                            type="warning",
                                        )
                                        return
                                    if end_val < start_val or start_val < 0.0:
                                        ui.notify(
                                            "End time must be >= start time (>= 0.0).",
                                            type="warning",
                                        )
                                        return
                                    try:
                                        with Session(engine) as db:  # type: ignore[arg-type]
                                            append_transcript_segment(
                                                db,
                                                session_id=int(sid),
                                                start_video_s=start_val,
                                                end_video_s=end_val,
                                                start_rec_ms=int(start_val * 1000),
                                                end_rec_ms=int(end_val * 1000),
                                                text=str(new_seg["text"]),
                                            )
                                        _configure_js()
                                        transcript_sidebar.refresh()
                                        ui.notify("Transcript segment added.", type="positive")
                                    except (SessionLockedError, ValueError) as exc:
                                        ui.notify(str(exc), type="negative")

                                ui.button("+ Add Segment", on_click=_add_seg).props(
                                    "unelevated color=dark size=sm"
                                ).classes("pbs-mono text-xs w-fit")

                    transcript_sidebar()

        ui.on("pbs-click-saved", lambda _e: markers_sidebar.refresh())
        ui.on("pbs-transcript-saved", lambda _e: transcript_sidebar.refresh())
        ui.on("pbs-audio-saved", lambda _e: transcript_sidebar.refresh())
        ui.timer(0.15, _configure_js, once=True)
