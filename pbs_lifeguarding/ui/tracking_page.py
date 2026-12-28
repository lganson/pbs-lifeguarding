from __future__ import annotations

import json
from typing import Any

from nicegui import ui
from sqlmodel import Session, select

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import CanonicalEvent, Track, TrackKeyframe, Video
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
    TrackLockedError,
    create_track_for_event,
    delete_track,
    repropagate_track_with_corrections,
    retrack_from_keyframes,
    upsert_track_keyframe,
)
from pbs_lifeguarding.ui.shell import render_shell


def register_tracking_page(settings: AppSettings, engine: object) -> None:
    """Register the /tracking Tracking QC NiceGUI page."""

    @ui.page("/tracking")
    def tracking_page(video_id: int | None = None) -> None:
        render_shell("/tracking", subtitle="TRACKING QC & RE-PROPAGATION")
        ui.add_head_html('<script src="/static/tracking_qc.js"></script>')

        with Session(engine) as db:  # type: ignore[arg-type]
            videos = list(db.exec(select(Video).order_by(Video.id.desc())).all())  # type: ignore[union-attr]

        selected_vid: int | None = (
            video_id if video_id is not None else (videos[0].id if videos else None)
        )
        state: dict[str, Any] = {
            "video_id": selected_vid,
            "event_id": None,
            "active_track_id": None,
            "pending_points": [],
            "tool_mode": "box",
            "tracker_choice": settings.tracking_provider,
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
                        state["active_track_id"] = None
                        state["pending_points"] = []
                        if e.value is not None:
                            ui.run_javascript(
                                f"window.pbsTrackingQc && "
                                f"window.pbsTrackingQc.setVideoSource({int(e.value)});"
                            )
                        event_selector.refresh()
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
                        ui.select(
                            options=ev_options,
                            value=state["event_id"] or 0,
                            label="Target Event",
                            on_change=lambda e: state.__setitem__(
                                "event_id", None if e.value == 0 else e.value
                            ),
                        ).classes("min-w-[260px]")

                    event_selector()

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

                async def _generate_track() -> None:
                    vid = state["video_id"]
                    if vid is None:
                        return
                    try:
                        grounding = get_grounding_provider(settings)
                        tracking = get_tracking_provider(
                            settings, override=str(state["tracker_choice"])
                        )
                        with Session(engine) as db:  # type: ignore[arg-type]
                            track, _ = create_track_for_event(
                                db,
                                video_id=int(vid),
                                grounding_provider=grounding,
                                tracking_provider=tracking,
                                event_id=state["event_id"],
                                full_video=True,
                                sample_fps=get_preset_sample_fps(settings),
                            )
                        state["active_track_id"] = track.id
                        state["pending_points"] = []
                        tracks_sidebar.refresh()
                        _sync_js()
                        ui.notify(
                            f"Generated track #{track.id} ({track.seed_source}).", type="positive"
                        )
                    except Exception as exc:
                        ui.notify(f"Track generation failed: {exc}", type="negative")

                ui.button("Generate Track", on_click=_generate_track).props(
                    "unelevated color=dark"
                ).classes("pbs-mono text-xs")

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
                        "Drag inside the box to move, drag corners to resize, or drag on empty "
                        "video to draw a new keyframe box. Use Include/Exclude points only for "
                        "advanced SAM 2 prompting."
                    ).classes("text-[11px] text-zinc-500")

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
                            for t in tracks:
                                if t.id is not None:
                                    kf_counts[t.id] = len(
                                        db.exec(
                                            select(TrackKeyframe).where(
                                                TrackKeyframe.track_id == t.id
                                            )
                                        ).all()
                                    )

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
                                                tracks_sidebar.refresh()
                                                _sync_js()

                                            async def _del(_e: Any, target_id: int = tid) -> None:
                                                try:
                                                    with Session(engine) as db:  # type: ignore[arg-type]
                                                        delete_track(db, target_id)
                                                    if state["active_track_id"] == target_id:
                                                        state["active_track_id"] = None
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
                tracks_sidebar.refresh()
                _sync_js()
                ui.notify(
                    f"Keyframe saved @ frame {int(args['frame_idx'])}.",
                    type="positive",
                )
            except Exception as exc:
                ui.notify(f"Failed to save keyframe: {exc}", type="negative")

        def _on_qc_point(e: Any) -> None:
            if isinstance(e.args, dict):
                state["pending_points"].append(e.args)
                tracks_sidebar.refresh()

        ui.on("pbs-qc-box-updated", _on_qc_box_updated)
        ui.on("pbs-qc-point", _on_qc_point)
        ui.timer(0.15, _sync_js, once=True)
