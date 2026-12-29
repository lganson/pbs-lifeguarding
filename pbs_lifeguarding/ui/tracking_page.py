from __future__ import annotations

import json
from typing import Any

from nicegui import run, ui
from sqlmodel import Session, select

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import (
    CanonicalEvent,
    ClickMarker,
    ExpertSession,
    Track,
    TrackKeyframe,
    Video,
)
from pbs_lifeguarding.providers.grounding import get_grounding_provider
from pbs_lifeguarding.providers.tracking import (
    TrackSeedPoint,
    get_preset_sample_fps,
    get_tracking_provider,
)
from pbs_lifeguarding.services.export import (
    ExportVideoNotFoundError,
    export_pbsv_bundle,
    export_sidecar_json,
)
from pbs_lifeguarding.services.tracking import (
    TrackKeyframeNotFoundError,
    TrackLockedError,
    TrackQcSummary,
    analyze_track_qc,
    batch_auto_track_video,
    create_track_for_event,
    delete_track,
    delete_track_keyframe,
    repropagate_track_with_corrections,
    retrack_from_keyframes,
    upsert_track_keyframe,
)
from pbs_lifeguarding.ui.shell import render_shell, static_asset_url


def register_tracking_page(settings: AppSettings, engine: object) -> None:
    """Register the /tracking Tracking QC NiceGUI page."""

    @ui.page("/tracking")
    def tracking_page(video_id: int | None = None, event_id: int | None = None) -> None:
        render_shell("/tracking", subtitle="TRACKING QC & RE-PROPAGATION")
        ui.add_head_html(f'<script src="{static_asset_url("tracking_qc.js")}"></script>')

        with Session(engine) as db:  # type: ignore[arg-type]
            videos = list(db.exec(select(Video).order_by(Video.id.desc())).all())  # type: ignore[union-attr]
            initial_event: CanonicalEvent | None = (
                db.get(CanonicalEvent, event_id) if event_id is not None else None
            )

        selected_vid: int | None = (
            initial_event.video_id
            if initial_event is not None
            else (video_id if video_id is not None else (videos[0].id if videos else None))
        )
        state: dict[str, Any] = {
            "video_id": selected_vid,
            "event_id": initial_event.id if initial_event is not None else None,
            "active_track_id": initial_event.track_id if initial_event is not None else None,
            "pending_points": [],
            "tool_mode": "box",
            "tracker_choice": settings.tracking_provider,
            "event_window_only": initial_event is not None,
            "initial_seek_s": initial_event.start_time_s if initial_event is not None else None,
            "active_only": False,
            "show_boxes": True,
            "seed_box": None,
            "lead_in_s": 5.0,
            "lead_out_s": 5.0,
            "suspect_cursor": -1,
        }

        with ui.column().classes("w-full max-w-7xl mx-auto px-6 py-6 gap-5"):
            if not videos:
                with ui.column().classes("pbs-card w-full p-8 items-center gap-3"):
                    ui.label("No videos available for tracking QC.").classes(
                        "text-base font-semibold text-zinc-900"
                    )
                    ui.link("Go to Video Library", "/videos").classes(
                        "pbs-mono text-xs px-3 py-2 bg-zinc-900 text-white rounded-sm no-underline"
                    )
                return

            video_options = {v.id: f"#{v.id} — {v.filename} ({v.fps:.1f}fps)" for v in videos}

            def _sync_js() -> None:
                vid = state["video_id"]
                if vid is None:
                    return
                with Session(engine) as db:  # type: ignore[arg-type]
                    video_obj = db.get(Video, int(vid))
                    tracks = list(
                        db.exec(
                            select(Track)
                            .where(Track.video_id == int(vid))
                            .order_by(Track.id.desc())  # type: ignore[union-attr]
                        ).all()
                    )
                    tracks_payload: list[dict[str, Any]] = []
                    for t in tracks:
                        kfs = list(
                            db.exec(
                                select(TrackKeyframe)
                                .where(TrackKeyframe.track_id == t.id)
                                .order_by(TrackKeyframe.frame_idx)  # type: ignore[arg-type]
                            ).all()
                        )
                        tracks_payload.append(
                            {
                                "id": t.id,
                                "label": t.label,
                                "keyframes": [
                                    {
                                        "frame_idx": k.frame_idx,
                                        "video_time_s": k.video_time_s,
                                        "x_norm": k.x_norm,
                                        "y_norm": k.y_norm,
                                        "w_norm": k.w_norm,
                                        "h_norm": k.h_norm,
                                        "visible": k.visible,
                                    }
                                    for k in kfs
                                ],
                            }
                        )
                opts = json.dumps(
                    {
                        "fps": video_obj.fps if video_obj else 30.0,
                        "tracks": tracks_payload,
                        "activeTrackId": state["active_track_id"],
                        "pendingPoints": state["pending_points"],
                        "toolMode": state["tool_mode"],
                        "activeOnly": bool(state["active_only"]),
                        "showBoxes": bool(state["show_boxes"]),
                        "seedBox": state["seed_box"],
                    }
                )
                ui.run_javascript(
                    f"window.pbsTrackingQc && window.pbsTrackingQc.configure({opts});"
                )

            with (
                ui.column().classes("pbs-card w-full p-4 gap-3"),
                ui.row().classes("w-full items-center justify-between gap-4 flex-wrap"),
            ):
                with ui.row().classes("items-center gap-4 flex-wrap"):

                    def _on_video_change(e: Any) -> None:
                        state["video_id"] = e.value
                        state["event_id"] = None
                        state["event_window_only"] = False
                        state["active_track_id"] = None
                        state["pending_points"] = []
                        state["seed_box"] = None
                        if e.value is not None:
                            ui.run_javascript(
                                f"window.pbsTrackingQc && "
                                f"window.pbsTrackingQc.setVideoSource({int(e.value)});"
                            )
                        event_selector.refresh()
                        timeline_strip.refresh()
                        tracks_sidebar.refresh()
                        _sync_js()

                    ui.select(
                        options=video_options,
                        value=state["video_id"],
                        label="Video",
                        on_change=_on_video_change,
                    ).classes("min-w-[240px]")

                    @ui.refreshable
                    def event_selector() -> None:
                        vid = state["video_id"]
                        events_list: list[CanonicalEvent] = []
                        if vid is not None:
                            with Session(engine) as db:  # type: ignore[arg-type]
                                events_list = list(
                                    db.exec(
                                        select(CanonicalEvent)
                                        .where(CanonicalEvent.video_id == int(vid))
                                        .order_by(CanonicalEvent.start_time_s)  # type: ignore[arg-type]
                                    ).all()
                                )
                        ev_options = {0: "Manual / Full Video Subject"}
                        for ev in events_list:
                            if ev.id is not None:
                                ev_options[ev.id] = (
                                    f"#{ev.id} — {ev.canonical_label} ({ev.start_time_s:.1f}s)"
                                )

                        def _on_event_change(e: Any) -> None:
                            new_eid = None if e.value == 0 else int(e.value)
                            state["event_id"] = new_eid
                            state["event_window_only"] = new_eid is not None
                            if new_eid is not None:
                                with Session(engine) as db:  # type: ignore[arg-type]
                                    ev_obj = db.get(CanonicalEvent, new_eid)
                                if ev_obj is not None:
                                    if ev_obj.track_id is not None:
                                        state["active_track_id"] = ev_obj.track_id
                                    ui.run_javascript(
                                        f"window.pbsTrackingQc && "
                                        f"window.pbsTrackingQc.seekTo({float(ev_obj.start_time_s)});"
                                    )
                            timeline_strip.refresh()
                            tracks_sidebar.refresh()
                            _sync_js()

                        ui.select(
                            options=ev_options,
                            value=state["event_id"] or 0,
                            label="Target Event",
                            on_change=_on_event_change,
                        ).classes("min-w-[260px]")

                    event_selector()

                    async def _next_untracked() -> None:
                        vid = state["video_id"]
                        if vid is None:
                            return
                        with Session(engine) as db:  # type: ignore[arg-type]
                            untracked = list(
                                db.exec(
                                    select(CanonicalEvent)
                                    .where(
                                        CanonicalEvent.video_id == int(vid),
                                        CanonicalEvent.track_id == None,  # noqa: E711
                                    )
                                    .order_by(CanonicalEvent.start_time_s)  # type: ignore[arg-type]
                                ).all()
                            )
                        if not untracked:
                            ui.notify("All events on this video have tracks!", type="positive")
                            return
                        cur_eid = state["event_id"]
                        target_ev = untracked[0]
                        if cur_eid is not None:
                            for idx, ev in enumerate(untracked):
                                if ev.id == cur_eid and idx + 1 < len(untracked):
                                    target_ev = untracked[idx + 1]
                                    break
                        state["event_id"] = target_ev.id
                        state["event_window_only"] = True
                        state["active_track_id"] = target_ev.track_id
                        state["seed_box"] = None
                        ui.run_javascript(
                            f"window.pbsTrackingQc && "
                            f"window.pbsTrackingQc.seekTo({float(target_ev.start_time_s)});"
                        )
                        event_selector.refresh()
                        timeline_strip.refresh()
                        tracks_sidebar.refresh()
                        _sync_js()

                    ui.button("Next Untracked Event", on_click=_next_untracked).props(
                        "outline color=dark size=sm"
                    ).classes("pbs-mono text-xs")

                    ui.checkbox("Event Window Only").bind_value(state, "event_window_only").classes(
                        "text-xs"
                    )

                    ui.number(
                        label="Lead-in (s)",
                        value=state["lead_in_s"],
                        min=0.0,
                        max=30.0,
                        step=1.0,
                        format="%.1f",
                        on_change=lambda e: state.__setitem__(
                            "lead_in_s", float(e.value) if e.value is not None else 5.0
                        ),
                    ).props("dense outlined").classes("w-24 text-xs")
                    ui.number(
                        label="Lead-out (s)",
                        value=state["lead_out_s"],
                        min=0.0,
                        max=30.0,
                        step=1.0,
                        format="%.1f",
                        on_change=lambda e: state.__setitem__(
                            "lead_out_s", float(e.value) if e.value is not None else 5.0
                        ),
                    ).props("dense outlined").classes("w-24 text-xs")

                    def _toggle_show_boxes(e: Any) -> None:
                        flag = bool(e.value)
                        state["show_boxes"] = flag
                        ui.run_javascript(
                            f"window.pbsTrackingQc && "
                            f"window.pbsTrackingQc.setShowBoxes({json.dumps(flag)});"
                        )

                    ui.checkbox("Show Boxes", value=True, on_change=_toggle_show_boxes).classes(
                        "text-xs"
                    )

                    def _toggle_active_only(e: Any) -> None:
                        flag = bool(e.value)
                        state["active_only"] = flag
                        ui.run_javascript(
                            f"window.pbsTrackingQc && "
                            f"window.pbsTrackingQc.setActiveOnly({json.dumps(flag)});"
                        )

                    ui.checkbox(
                        "Show Active Track Only", value=False, on_change=_toggle_active_only
                    ).classes("text-xs")

                    ui.select(
                        options={
                            "interpolated": "Interpolated (Manual)",
                            "opencv-csrt": "OpenCV CSRT (Local CPU)",
                            "sam2": "SAM 2.1 (Local GPU)",
                        },
                        value=state["tracker_choice"],
                        label="Tracker",
                        on_change=lambda e: state.__setitem__("tracker_choice", str(e.value)),
                    ).classes("min-w-[200px]")

                async def _generate_track(*, use_seed: bool = False) -> None:
                    vid = state["video_id"]
                    if vid is None:
                        return
                    manual_seed = None
                    if use_seed:
                        if not isinstance(state["seed_box"], dict):
                            ui.notify(
                                "Draw a seed box on the video first (use 'Draw Seed Box' mode).",
                                type="warning",
                            )
                            return
                        sb = state["seed_box"]
                        manual_seed = (
                            float(sb["x_norm"]),
                            float(sb["y_norm"]),
                            float(sb["w_norm"]),
                            float(sb["h_norm"]),
                            int(sb["frame_idx"]),
                        )
                    try:
                        grounding = get_grounding_provider(settings)
                        tracking = get_tracking_provider(
                            settings, override=str(state["tracker_choice"])
                        )
                        use_full = not (
                            bool(state["event_window_only"]) and state["event_id"] is not None
                        )
                        with Session(engine) as db:  # type: ignore[arg-type]
                            track, _ = create_track_for_event(
                                db,
                                video_id=int(vid),
                                grounding_provider=grounding,
                                tracking_provider=tracking,
                                event_id=state["event_id"],
                                manual_seed=manual_seed,
                                full_video=use_full,
                                lead_in_s=float(state["lead_in_s"]),
                                lead_out_s=float(state["lead_out_s"]),
                                sample_fps=get_preset_sample_fps(settings),
                            )
                        state["active_track_id"] = track.id
                        state["pending_points"] = []
                        state["seed_box"] = None
                        state["tool_mode"] = "box"
                        ui.run_javascript(
                            "window.pbsTrackingQc && window.pbsTrackingQc.clearSeedBox();"
                        )
                        timeline_strip.refresh()
                        tracks_sidebar.refresh()
                        _sync_js()
                        ui.notify(
                            f"Generated track #{track.id} ({track.seed_source}).", type="positive"
                        )
                    except Exception as exc:
                        ui.notify(f"Track generation failed: {exc}", type="negative")

                async def _auto_track_all() -> None:
                    vid = state["video_id"]
                    if vid is None:
                        return
                    try:
                        ui.notify("Auto-tracking untracked events...", type="info")
                        grounding = get_grounding_provider(settings)
                        tracking = get_tracking_provider(
                            settings, override=str(state["tracker_choice"])
                        )
                        lead_in = float(state["lead_in_s"])
                        lead_out = float(state["lead_out_s"])
                        sample_fps = get_preset_sample_fps(settings)

                        def _run_batch() -> list[Track]:
                            with Session(engine) as db:  # type: ignore[arg-type]
                                return batch_auto_track_video(
                                    db,
                                    video_id=int(vid),
                                    grounding_provider=grounding,
                                    tracking_provider=tracking,
                                    lead_in_s=lead_in,
                                    lead_out_s=lead_out,
                                    sample_fps=sample_fps,
                                )

                        created = await run.io_bound(_run_batch)
                        if not created:
                            ui.notify("All events already have tracks.", type="positive")
                            return
                        state["active_track_id"] = created[0].id
                        event_selector.refresh()
                        timeline_strip.refresh()
                        tracks_sidebar.refresh()
                        _sync_js()
                        ui.notify(
                            f"Auto-tracked {len(created)} event(s).",
                            type="positive",
                        )
                    except Exception as exc:
                        ui.notify(f"Batch auto-track failed: {exc}", type="negative")

                with ui.row().classes("items-center gap-2 flex-wrap"):
                    ui.button(
                        "Track Drawn Box",
                        on_click=lambda: _generate_track(use_seed=True),
                    ).props("unelevated color=primary").classes("pbs-mono text-xs")
                    ui.button(
                        "Generate Track",
                        on_click=lambda: _generate_track(use_seed=False),
                    ).props("unelevated color=dark").classes("pbs-mono text-xs")
                    ui.button(
                        "Auto-Track All Untracked",
                        on_click=_auto_track_all,
                    ).props("outline color=primary").classes("pbs-mono text-xs")

                async def _export_json() -> None:
                    vid = state["video_id"]
                    if vid is None:
                        return
                    try:
                        with Session(engine) as db:  # type: ignore[arg-type]
                            out = export_sidecar_json(db, settings, int(vid))
                        ui.download(out)
                        ui.notify(f"Exported {out.name}", type="positive")
                    except ExportVideoNotFoundError as exc:
                        ui.notify(str(exc), type="negative")

                async def _export_bundle() -> None:
                    vid = state["video_id"]
                    if vid is None:
                        return
                    try:
                        with Session(engine) as db:  # type: ignore[arg-type]
                            out = export_pbsv_bundle(db, settings, int(vid))
                        ui.download(out)
                        ui.notify(f"Exported {out.name}", type="positive")
                    except ExportVideoNotFoundError as exc:
                        ui.notify(str(exc), type="negative")

                with ui.row().classes("items-center gap-2"):
                    ui.button("Export .pbs.json", on_click=_export_json).props(
                        "outline color=dark size=sm"
                    ).classes("pbs-mono text-xs")
                    ui.button("Export .pbsv Bundle", on_click=_export_bundle).props(
                        "outline color=dark size=sm"
                    ).classes("pbs-mono text-xs")

            with ui.row().classes("w-full items-start gap-5 flex-wrap lg:flex-nowrap"):
                # Left: Video + BBox Canvas + Frame-Step Toolbar
                with ui.column().classes("pbs-card flex-1 min-w-[320px] p-4 gap-3"):
                    with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                        ui.label("BOUNDING-BOX OVERLAY PLAYBACK").classes(
                            "pbs-mono text-xs text-zinc-500"
                        )
                        ui.html(
                            '<span id="pbs-qc-status" class="pbs-mono text-xs text-zinc-600">'
                            "READY</span>",
                            sanitize=False,
                        )

                    vid_id = state["video_id"]
                    ui.html(
                        f"""
                        <div style="position:relative;width:100%;background:#09090b;
                                    border-radius:2px;overflow:hidden;">
                          <video id="pbs-qc-video" src="/api/videos/{vid_id}/stream" controls
                                 style="width:100%;max-height:540px;display:block;
                                        object-fit:contain;">
                          </video>
                          <canvas id="pbs-qc-canvas"
                                  style="position:absolute;inset:0;width:100%;
                                         height:calc(100% - 48px);cursor:crosshair;">
                          </canvas>
                        </div>
                        """,
                        sanitize=False,
                    ).classes("w-full")

                    with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                        with ui.row().classes("items-center gap-1"):
                            for label, delta in (
                                ("-10f", -10),
                                ("-1f", -1),
                                ("+1f", 1),
                                ("+10f", 10),
                            ):
                                ui.button(
                                    label,
                                    on_click=lambda _e, d=delta: ui.run_javascript(
                                        f"window.pbsTrackingQc && "
                                        f"window.pbsTrackingQc.stepFrame({d});"
                                    ),
                                ).props("outline color=dark size=sm").classes("pbs-mono text-xs")

                        def _set_mode(e: Any) -> None:
                            mode = str(e.value or "box")
                            state["tool_mode"] = mode
                            ui.run_javascript(
                                f"window.pbsTrackingQc && "
                                f"window.pbsTrackingQc.setToolMode({json.dumps(mode)});"
                            )

                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.toggle(
                                {
                                    "box": "Draw / Edit Box",
                                    "seed": "Draw Seed Box",
                                    "include": "+ Include Point",
                                    "exclude": "- Exclude Point",
                                },
                                value="box",
                                on_change=_set_mode,
                            ).props("dense no-caps").classes("pbs-mono text-xs")

                            ui.button(
                                "Toggle Visible",
                                on_click=lambda: ui.run_javascript(
                                    "window.pbsTrackingQc && "
                                    "window.pbsTrackingQc.toggleVisibility();"
                                ),
                            ).props("outline color=dark size=sm").classes("pbs-mono text-xs")

                    ui.label(
                        "Drag inside box to move, corners to resize, or empty video to draw a "
                        "keyframe box. Shortcuts: Space (play/pause), ←/→ (±1f), Shift+←/→ (±10f), "
                        "Delete (remove keyframe)."
                    ).classes("text-[11px] text-zinc-500")

                    @ui.refreshable
                    def timeline_strip() -> None:
                        vid = state["video_id"]
                        if vid is None:
                            return
                        with Session(engine) as db:  # type: ignore[arg-type]
                            video_obj = db.get(Video, int(vid))
                            ev_obj = (
                                db.get(CanonicalEvent, int(state["event_id"]))
                                if state["event_id"] is not None
                                else None
                            )
                            active_kfs = (
                                list(
                                    db.exec(
                                        select(TrackKeyframe)
                                        .where(
                                            TrackKeyframe.track_id == int(state["active_track_id"])
                                        )
                                        .order_by(TrackKeyframe.frame_idx)  # type: ignore[arg-type]
                                    ).all()
                                )
                                if state["active_track_id"] is not None
                                else []
                            )
                            sessions = list(
                                db.exec(
                                    select(ExpertSession).where(ExpertSession.video_id == int(vid))
                                ).all()
                            )
                            sids = [s.id for s in sessions if s.id is not None]
                            clicks = (
                                list(
                                    db.exec(
                                        select(ClickMarker).where(
                                            ClickMarker.session_id.in_(sids)  # type: ignore[attr-defined]
                                        )
                                    ).all()
                                )
                                if sids
                                else []
                            )

                        duration_s = max(1.0, float(video_obj.duration_s) if video_obj else 1.0)
                        items_html = ""
                        if ev_obj is not None:
                            left = max(0.0, min(100.0, (ev_obj.start_time_s / duration_s) * 100.0))
                            width = max(
                                1.5,
                                min(
                                    100.0 - left,
                                    ((ev_obj.end_time_s - ev_obj.start_time_s) / duration_s)
                                    * 100.0,
                                ),
                            )
                            items_html += (
                                f'<div title="Target Event" style="position:absolute;inset-block:0;'
                                f"left:{left:.2f}%;width:{width:.2f}%;"
                                f"background:rgba(37,99,235,0.22);"
                                f'border-inline:1px solid #2563eb;">'
                                f"</div>"
                            )
                        for clk in clicks:
                            cx = max(0.0, min(99.5, (clk.video_time_s / duration_s) * 100.0))
                            items_html += (
                                f'<div title="Expert click @{clk.video_time_s:.2f}s" '
                                f'style="position:absolute;top:2px;bottom:2px;left:{cx:.2f}%;'
                                f'width:2px;background:#eab308;"></div>'
                            )
                        for kf in active_kfs:
                            kx = max(0.0, min(99.0, (kf.video_time_s / duration_s) * 100.0))
                            color = "#16a34a" if kf.visible else "#ef4444"
                            sz = "11px" if kf.is_manual else "7px"
                            items_html += (
                                f'<button type="button" '
                                f'title="Keyframe f{kf.frame_idx} ({kf.video_time_s:.2f}s)'
                                f'{" [PIN]" if kf.is_manual else ""}" '
                                f'onclick="window.pbsTrackingQc && '
                                f'window.pbsTrackingQc.seekTo({kf.video_time_s});" '
                                f'style="position:absolute;top:50%;left:{kx:.2f}%;'
                                f"transform:translate(-50%,-50%);width:{sz};height:{sz};"
                                f"border-radius:999px;border:1px solid #fff;"
                                f'background:{color};cursor:pointer;padding:0;"></button>'
                            )

                        with ui.column().classes("w-full gap-1 pt-1"):
                            ui.label(
                                "KEYFRAME & EVENT TIMELINE (BLUE=EVENT, YELLOW=EXPERT CLICKS, "
                                "GREEN/RED=KEYFRAMES)"
                            ).classes("pbs-mono text-[10px] text-zinc-500")
                            ui.html(
                                f'<div style="position:relative;width:100%;height:26px;'
                                f"background:#f4f4f5;border:1px solid #e4e4e7;"
                                f'border-radius:2px;overflow:hidden;">{items_html}</div>',
                                sanitize=False,
                            ).classes("w-full")

                    timeline_strip()

                # Right: Tracks & Correction Queue Sidebar
                with ui.column().classes("pbs-card w-full lg:w-[380px] p-4 gap-3"):
                    ui.label("TRACKS & CORRECTION QUEUE").classes("pbs-mono text-xs text-zinc-500")

                    @ui.refreshable
                    def tracks_sidebar() -> None:
                        vid = state["video_id"]
                        if vid is None:
                            return
                        with Session(engine) as db:  # type: ignore[arg-type]
                            tracks = list(
                                db.exec(
                                    select(Track)
                                    .where(Track.video_id == int(vid))
                                    .order_by(Track.id.desc())  # type: ignore[union-attr]
                                ).all()
                            )
                            kf_counts: dict[int, int] = {}
                            qc_by_track: dict[int, TrackQcSummary] = {}
                            for t in tracks:
                                if t.id is not None:
                                    t_kfs = list(
                                        db.exec(
                                            select(TrackKeyframe)
                                            .where(TrackKeyframe.track_id == t.id)
                                            .order_by(TrackKeyframe.frame_idx)  # type: ignore[arg-type]
                                        ).all()
                                    )
                                    kf_counts[t.id] = len(t_kfs)
                                    qc_by_track[t.id] = analyze_track_qc(t_kfs)

                        if not tracks:
                            ui.label("No tracks generated yet.").classes("text-xs text-zinc-500")
                        else:
                            for t in tracks:
                                tid = int(t.id or 0)
                                is_sel = tid == state["active_track_id"]
                                border = (
                                    "border-amber-400 bg-amber-50/40"
                                    if is_sel
                                    else "border-zinc-200"
                                )
                                with ui.column().classes(
                                    f"w-full p-2.5 border {border} rounded-sm gap-1"
                                ):
                                    with ui.row().classes("w-full items-center justify-between"):
                                        ui.label(f"#{tid} {t.label}").classes(
                                            "text-xs font-semibold text-zinc-900"
                                        )
                                        with ui.row().classes("gap-1"):

                                            def _select(_e: Any, target_id: int = tid) -> None:
                                                state["active_track_id"] = target_id
                                                state["pending_points"] = []
                                                timeline_strip.refresh()
                                                tracks_sidebar.refresh()
                                                _sync_js()

                                            async def _del(_e: Any, target_id: int = tid) -> None:
                                                try:
                                                    with Session(engine) as db:  # type: ignore[arg-type]
                                                        delete_track(db, target_id)
                                                    if state["active_track_id"] == target_id:
                                                        state["active_track_id"] = None
                                                    timeline_strip.refresh()
                                                    tracks_sidebar.refresh()
                                                    _sync_js()
                                                except TrackLockedError as exc:
                                                    ui.notify(str(exc), type="negative")

                                            ui.button("Select", on_click=_select).props(
                                                "flat dense size=sm"
                                            ).classes("pbs-mono text-xs")
                                            ui.button("Del", on_click=_del).props(
                                                "flat dense size=sm color=negative"
                                            ).classes("pbs-mono text-xs")

                                    ui.label(
                                        f"{t.seed_source} | {t.tracker_model} | "
                                        f"{kf_counts.get(tid, 0)} keyframes"
                                    ).classes("pbs-mono text-xs text-zinc-500")
                                    qc = qc_by_track.get(tid)
                                    if qc is not None:
                                        if qc.status == "lost_lock":
                                            badge_text = f"LOST LOCK ({len(qc.suspect_frames)})"
                                            badge_cls = "border-red-300 bg-red-50 text-red-800"
                                        elif qc.status == "needs_review":
                                            badge_text = f"REVIEW ({len(qc.suspect_frames)})"
                                            badge_cls = (
                                                "border-amber-300 bg-amber-50 text-amber-800"
                                            )
                                        else:
                                            badge_text = "OK"
                                            badge_cls = (
                                                "border-emerald-300 bg-emerald-50 text-emerald-800"
                                            )
                                        ui.label(badge_text).classes(
                                            f"pbs-mono text-[10px] px-1.5 py-0.5 w-fit "
                                            f"border rounded-sm {badge_cls}"
                                        )

                        ui.separator()
                        active_tid = state["active_track_id"]
                        active_kfs_list: list[TrackKeyframe] = []
                        if active_tid is not None:
                            with Session(engine) as db:  # type: ignore[arg-type]
                                active_kfs_list = list(
                                    db.exec(
                                        select(TrackKeyframe)
                                        .where(TrackKeyframe.track_id == int(active_tid))
                                        .order_by(TrackKeyframe.frame_idx)  # type: ignore[arg-type]
                                    ).all()
                                )
                        active_qc = analyze_track_qc(active_kfs_list) if active_kfs_list else None
                        suspect_frames = active_qc.suspect_frames if active_qc is not None else []
                        kf_by_frame = {k.frame_idx: k.video_time_s for k in active_kfs_list}

                        def _next_suspect() -> None:
                            if not suspect_frames:
                                return
                            nxt = (int(state["suspect_cursor"]) + 1) % len(suspect_frames)
                            state["suspect_cursor"] = nxt
                            target_f = suspect_frames[nxt]
                            target_t = kf_by_frame.get(target_f, 0.0)
                            ui.run_javascript(
                                f"window.pbsTrackingQc && window.pbsTrackingQc.seekTo({target_t});"
                            )
                            ui.notify(
                                f"Suspect frame f{target_f} ({target_t:.2f}s) "
                                f"[{nxt + 1}/{len(suspect_frames)}]",
                                type="info",
                            )

                        with ui.row().classes("w-full items-center justify-between gap-2"):
                            ui.label(f"ACTIVE KEYFRAMES ({len(active_kfs_list)})").classes(
                                "pbs-mono text-xs text-zinc-500"
                            )
                            ui.button("Next Suspect Frame", on_click=_next_suspect).props(
                                "outline color=dark size=sm"
                            ).classes("pbs-mono text-[10px]").set_enabled(bool(suspect_frames))
                        if active_kfs_list:
                            with ui.column().classes(
                                "w-full max-h-[160px] overflow-y-auto gap-1 pr-1"
                            ):
                                for kf in active_kfs_list[:40]:
                                    vis_tag = "VIS" if kf.visible else "HID"
                                    pin_tag = " [PIN]" if kf.is_manual else ""
                                    with ui.row().classes(
                                        "w-full items-center justify-between px-2 py-1 "
                                        "border border-zinc-200 rounded-sm"
                                    ):
                                        ui.label(
                                            f"f{kf.frame_idx} ({kf.video_time_s:.2f}s) "
                                            f"[{vis_tag}]{pin_tag}"
                                        ).classes("pbs-mono text-[11px] text-zinc-700")
                                        with ui.row().classes("gap-1"):
                                            ui.button(
                                                "Jump",
                                                on_click=lambda _e, t=kf.video_time_s: (
                                                    ui.run_javascript(
                                                        f"window.pbsTrackingQc && "
                                                        f"window.pbsTrackingQc.seekTo({t});"
                                                    )
                                                ),
                                            ).props("flat dense size=sm").classes(
                                                "pbs-mono text-[10px]"
                                            )

                                            async def _del_kf(
                                                _e: Any,
                                                target_f: int = kf.frame_idx,
                                                target_tid: int = int(active_tid),
                                            ) -> None:
                                                try:
                                                    with Session(engine) as db:  # type: ignore[arg-type]
                                                        delete_track_keyframe(
                                                            db,
                                                            track_id=target_tid,
                                                            frame_idx=target_f,
                                                        )
                                                    timeline_strip.refresh()
                                                    tracks_sidebar.refresh()
                                                    _sync_js()
                                                except TrackKeyframeNotFoundError as exc:
                                                    ui.notify(str(exc), type="warning")

                                            ui.button("Del", on_click=_del_kf).props(
                                                "flat dense size=sm color=negative"
                                            ).classes("pbs-mono text-[10px]")
                                if len(active_kfs_list) > 40:
                                    ui.label(
                                        f"Showing first 40 of {len(active_kfs_list)} keyframes."
                                    ).classes("text-[10px] text-zinc-400 pt-1")

                        ui.separator()
                        ui.label(f"PENDING CORRECTIONS ({len(state['pending_points'])})").classes(
                            "pbs-mono text-xs text-zinc-500"
                        )

                        async def _repropagate() -> None:
                            tid = state["active_track_id"]
                            pts = state["pending_points"]
                            if tid is None or not pts:
                                ui.notify(
                                    "Select a track and click on the video to queue corrections.",
                                    type="warning",
                                )
                                return
                            try:
                                provider = get_tracking_provider(
                                    settings, override=str(state["tracker_choice"])
                                )
                                seed_pts = [
                                    TrackSeedPoint(
                                        frame_idx=int(p["frame_idx"]),
                                        x_norm=float(p["x_norm"]),
                                        y_norm=float(p["y_norm"]),
                                        label=int(p["label"]),
                                    )
                                    for p in pts
                                ]
                                with Session(engine) as db:  # type: ignore[arg-type]
                                    repropagate_track_with_corrections(
                                        db,
                                        track_id=int(tid),
                                        tracking_provider=provider,
                                        correction_points=seed_pts,
                                        sample_fps=get_preset_sample_fps(settings),
                                    )
                                state["pending_points"] = []
                                tracks_sidebar.refresh()
                                _sync_js()
                                ui.notify("Track re-propagated.", type="positive")
                            except Exception as exc:
                                ui.notify(f"Re-propagation failed: {exc}", type="negative")

                        async def _retrack() -> None:
                            tid = state["active_track_id"]
                            if tid is None:
                                ui.notify("Select a track first.", type="warning")
                                return
                            try:
                                provider = get_tracking_provider(
                                    settings, override=str(state["tracker_choice"])
                                )
                                with Session(engine) as db:  # type: ignore[arg-type]
                                    retrack_from_keyframes(
                                        db,
                                        track_id=int(tid),
                                        tracking_provider=provider,
                                        sample_fps=get_preset_sample_fps(settings),
                                    )
                                tracks_sidebar.refresh()
                                _sync_js()
                                ui.notify(
                                    f"Re-tracked #{tid} with {provider.model_name}.",
                                    type="positive",
                                )
                            except Exception as exc:
                                ui.notify(f"Re-tracking failed: {exc}", type="negative")

                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.button("Re-track from Keyframes", on_click=_retrack).props(
                                "outline color=dark size=sm"
                            ).classes("pbs-mono text-xs w-fit").set_enabled(
                                bool(state["active_track_id"])
                            )
                            ui.button("Re-propagate Track", on_click=_repropagate).props(
                                "unelevated color=dark size=sm"
                            ).classes("pbs-mono text-xs w-fit").set_enabled(
                                bool(state["active_track_id"] and state["pending_points"])
                            )

                    tracks_sidebar()

        def _on_qc_box_updated(e: Any) -> None:
            tid = state["active_track_id"]
            if tid is None or not isinstance(e.args, dict):
                return
            args = e.args
            try:
                with Session(engine) as db:  # type: ignore[arg-type]
                    upsert_track_keyframe(
                        db,
                        track_id=int(tid),
                        frame_idx=int(args["frame_idx"]),
                        x_norm=float(args["x_norm"]),
                        y_norm=float(args["y_norm"]),
                        w_norm=float(args["w_norm"]),
                        h_norm=float(args["h_norm"]),
                        visible=bool(args.get("visible", True)),
                    )
                timeline_strip.refresh()
                tracks_sidebar.refresh()
                _sync_js()
                ui.notify(
                    f"Keyframe saved @ frame {int(args['frame_idx'])}.",
                    type="positive",
                )
            except Exception as exc:
                ui.notify(f"Failed to save keyframe: {exc}", type="negative")

        def _on_qc_delete_keyframe(e: Any) -> None:
            tid = state["active_track_id"]
            if tid is None or not isinstance(e.args, dict):
                return
            frame_idx = int(e.args.get("frame_idx", -1))
            if frame_idx < 0:
                return
            try:
                with Session(engine) as db:  # type: ignore[arg-type]
                    delete_track_keyframe(db, track_id=int(tid), frame_idx=frame_idx)
                timeline_strip.refresh()
                tracks_sidebar.refresh()
                _sync_js()
                ui.notify(f"Deleted keyframe @ frame {frame_idx}.", type="positive")
            except TrackKeyframeNotFoundError:
                ui.notify(f"No keyframe at frame {frame_idx}.", type="info")

        def _on_qc_point(e: Any) -> None:
            if isinstance(e.args, dict):
                state["pending_points"].append(e.args)
                tracks_sidebar.refresh()

        def _initial_sync() -> None:
            _sync_js()
            if state["initial_seek_s"] is not None:
                seek_t = float(state["initial_seek_s"])
                ui.run_javascript(f"window.pbsTrackingQc && window.pbsTrackingQc.seekTo({seek_t});")

        def _on_qc_seed_drawn(e: Any) -> None:
            if isinstance(e.args, dict):
                state["seed_box"] = dict(e.args)
                ui.notify(
                    f"Seed box drawn @ frame {int(e.args['frame_idx'])}. "
                    "Click 'Track Drawn Box' to track.",
                    type="info",
                )

        ui.on("pbs-qc-box-updated", _on_qc_box_updated)
        ui.on("pbs-qc-seed-drawn", _on_qc_seed_drawn)
        ui.on("pbs-qc-delete-keyframe", _on_qc_delete_keyframe)
        ui.on("pbs-qc-point", _on_qc_point)
        ui.timer(0.15, _initial_sync, once=True)
