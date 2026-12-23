from __future__ import annotations

import html
from typing import Any

from nicegui import ui
from sqlmodel import Session, select

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import Video
from pbs_lifeguarding.providers.consensus import get_consensus_provider
from pbs_lifeguarding.services.consensus import (
    EventLockedError,
    delete_canonical_event,
    generate_consensus_events,
    get_video_consensus_summary,
    lock_canonical_event,
    merge_canonical_events,
    split_canonical_event,
    update_canonical_event,
)
from pbs_lifeguarding.services.sessions import (
    SessionLockedError,
    SessionNotFoundError,
    delete_expert_session,
)
from pbs_lifeguarding.ui.shell import render_shell


def register_consensus_page(settings: AppSettings, engine: object) -> None:
    """Register the /consensus Researcher Event Review NiceGUI page."""

    @ui.page("/consensus")
    def consensus_page(video_id: int | None = None) -> None:
        render_shell("/consensus", subtitle="MULTI-EXPERT CONSENSUS & IRR")

        with Session(engine) as db:  # type: ignore[arg-type]
            videos = list(db.exec(select(Video).order_by(Video.id.desc())).all())  # type: ignore[union-attr]

        selected_id: int | None = (
            video_id if video_id is not None else (videos[0].id if videos else None)
        )
        state: dict[str, Any] = {
            "video_id": selected_id,
            "selected_event_ids": set(),
        }

        with ui.column().classes("w-full max-w-7xl mx-auto px-6 py-6 gap-5"):
            if not videos:
                with ui.column().classes("pbs-card w-full p-8 items-center gap-3"):
                    ui.label("No videos available for consensus review.").classes(
                        "text-base font-semibold text-zinc-900"
                    )
                    ui.link("Go to Video Library", "/videos").classes(
                        "pbs-mono text-xs px-3 py-2 bg-zinc-900 text-white rounded-sm no-underline"
                    )
                return

            video_options = {v.id: f"#{v.id} — {v.filename} ({v.duration_s:.1f}s)" for v in videos}

            with (
                ui.column().classes("pbs-card w-full p-4 gap-3"),
                ui.row().classes("w-full items-center justify-between gap-4 flex-wrap"),
            ):
                with ui.row().classes("items-center gap-4 flex-wrap"):

                    def _on_video_change(e: Any) -> None:
                        state["video_id"] = e.value
                        state["selected_event_ids"] = set()
                        consensus_body.refresh()

                    ui.select(
                        options=video_options,
                        value=state["video_id"],
                        label="Video",
                        on_change=_on_video_change,
                    ).classes("min-w-[260px]")

                async def _run_clustering() -> None:
                    vid = state["video_id"]
                    if vid is None:
                        return
                    try:
                        provider = get_consensus_provider(settings)
                        with Session(engine) as db:  # type: ignore[arg-type]
                            generate_consensus_events(db, video_id=int(vid), provider=provider)
                        state["selected_event_ids"] = set()
                        consensus_body.refresh()
                        ui.notify("Consensus clustering updated.", type="positive")
                    except Exception as exc:
                        ui.notify(f"Consensus clustering failed: {exc}", type="negative")

                ui.button("Run Consensus Clustering", on_click=_run_clustering).props(
                    "unelevated color=dark"
                ).classes("pbs-mono text-xs")

            @ui.refreshable
            def consensus_body() -> None:
                vid = state["video_id"]
                if vid is None:
                    return
                with Session(engine) as db:  # type: ignore[arg-type]
                    summary: dict[str, Any] = get_video_consensus_summary(db, int(vid))

                video_info: dict[str, Any] = summary["video"]
                metrics: dict[str, Any] = summary["study_metrics"]
                events: list[dict[str, Any]] = summary["events"]
                timelines: list[dict[str, Any]] = summary["expert_timelines"]
                duration_s = max(1.0, float(video_info.get("duration_s") or 1.0))

                # Study IRR Metrics Strip
                alpha_val = metrics.get("krippendorff_alpha")
                alpha_str = f"{alpha_val:.3f}" if isinstance(alpha_val, float) else "N/A"
                with ui.row().classes("w-full gap-4 flex-wrap"):
                    for title, val in (
                        ("EXPERTS", str(metrics.get("num_experts", 0))),
                        ("KRIPPENDORFF ALPHA", alpha_str),
                        ("CANONICAL EVENTS", str(len(events))),
                    ):
                        with ui.column().classes("pbs-card px-4 py-3 flex-1 min-w-[160px] gap-0.5"):
                            ui.label(title).classes("pbs-mono text-xs text-zinc-500")
                            ui.label(val).classes("pbs-mono text-lg font-semibold text-zinc-900")

                # Multi-Expert Aligned Timeline Swimlanes
                with ui.column().classes("pbs-card w-full p-4 gap-3"):
                    ui.label("ALIGNED EXPERT TIMELINES").classes("pbs-mono text-xs text-zinc-500")
                    if not timelines:
                        ui.label("No expert sessions recorded for this video yet.").classes(
                            "text-xs text-zinc-500"
                        )
                    else:
                        for lane in timelines:
                            lane_sid = int(lane["session_id"])
                            lane_locked = bool(lane.get("is_locked", False))
                            with ui.row().classes("w-full items-center gap-3"):
                                ui.label(f"#{lane_sid} {lane['expert_name']}").classes(
                                    "pbs-mono text-xs w-40 truncate text-zinc-800"
                                )
                                bars_html = ""
                                for seg in lane["segments"]:
                                    left_pct = max(
                                        0.0, min(100.0, (seg["start_video_s"] / duration_s) * 100.0)
                                    )
                                    width_pct = max(
                                        2.0,
                                        min(
                                            100.0 - left_pct,
                                            (
                                                (seg["end_video_s"] - seg["start_video_s"])
                                                / duration_s
                                            )
                                            * 100.0,
                                        ),
                                    )
                                    txt = html.escape(str(seg["text"]), quote=True)
                                    bars_html += (
                                        f'<div title="{txt}" style="position:absolute;top:4px;'
                                        f"bottom:4px;left:{left_pct:.2f}%;width:{width_pct:.2f}%;"
                                        f'background:#18181b;border-radius:1px;"></div>'
                                    )
                                for clk in lane["clicks"]:
                                    c_left = max(
                                        0.0, min(99.0, (clk["video_time_s"] / duration_s) * 100.0)
                                    )
                                    bars_html += (
                                        f'<div title="Click @{clk["video_time_s"]:.1f}s" '
                                        f'style="position:absolute;top:2px;bottom:2px;'
                                        f'left:{c_left:.2f}%;width:3px;background:#facc15;"></div>'
                                    )
                                ui.html(
                                    f'<div style="position:relative;width:100%;height:24px;'
                                    f"background:#f4f4f5;border:1px solid #e4e4e7;"
                                    f'border-radius:2px;overflow:hidden;">{bars_html}</div>',
                                    sanitize=False,
                                ).classes("flex-1")

                                if lane_locked:
                                    ui.label("LOCKED").classes(
                                        "pbs-mono text-[10px] px-1.5 py-0.5 "
                                        "bg-zinc-900 text-amber-300"
                                    )

                                async def _remove_session(
                                    _e: Any,
                                    target_sid: int = lane_sid,
                                    name: str = str(lane["expert_name"]),
                                ) -> None:
                                    try:
                                        with Session(engine) as db:  # type: ignore[arg-type]
                                            delete_expert_session(db, settings, target_sid)
                                        consensus_body.refresh()
                                        ui.notify(
                                            f"Removed expert session #{target_sid} ({name}).",
                                            type="positive",
                                        )
                                    except (SessionNotFoundError, SessionLockedError) as exc:
                                        ui.notify(str(exc), type="negative")

                                ui.link("Edit", f"/annotate?session_id={lane_sid}").classes(
                                    "pbs-mono text-xs text-zinc-700 underline"
                                )

                                ui.button("Remove", on_click=_remove_session).props(
                                    "flat dense size=sm color=negative"
                                ).classes("pbs-mono text-xs").set_enabled(not lane_locked)

                # Canonical Events Review List
                with ui.column().classes("pbs-card w-full p-4 gap-3"):
                    with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                        ui.label("CANONICAL EVENTS REVIEW").classes(
                            "pbs-mono text-xs text-zinc-500"
                        )

                        async def _merge_selected() -> None:
                            ids = sorted(state["selected_event_ids"])
                            if len(ids) < 2:
                                ui.notify(
                                    "Select at least 2 unlocked events to merge.", type="warning"
                                )
                                return
                            try:
                                with Session(engine) as db:  # type: ignore[arg-type]
                                    merge_canonical_events(db, event_ids=ids)
                                state["selected_event_ids"] = set()
                                consensus_body.refresh()
                                ui.notify("Events merged.", type="positive")
                            except (EventLockedError, ValueError) as exc:
                                ui.notify(str(exc), type="negative")

                        ui.button("Merge Selected", on_click=_merge_selected).props(
                            "outline color=dark size=sm"
                        ).classes("pbs-mono text-xs")

                    if not events:
                        ui.label(
                            "No canonical events yet. Click Run Consensus Clustering above."
                        ).classes("text-xs text-zinc-500")
                        return

                    for ev in events:
                        eid = int(ev["id"])
                        is_locked = bool(ev["is_locked"])
                        with ui.column().classes(
                            "w-full p-3 border border-zinc-200 rounded-sm gap-2"
                        ):
                            with ui.row().classes(
                                "w-full items-center justify-between gap-2 flex-wrap"
                            ):
                                with ui.row().classes("items-center gap-2"):

                                    def _toggle_select(e: Any, target_id: int = eid) -> None:
                                        if e.value:
                                            state["selected_event_ids"].add(target_id)
                                        else:
                                            state["selected_event_ids"].discard(target_id)

                                    ui.checkbox(
                                        value=eid in state["selected_event_ids"],
                                        on_change=_toggle_select,
                                    ).set_enabled(not is_locked)

                                    ui.label(
                                        f"[{ev['start_time_s']:.2f}s - {ev['end_time_s']:.2f}s]"
                                    ).classes("pbs-mono text-xs text-zinc-600")
                                    ui.label(
                                        f"AGREEMENT {ev['expert_count']}/{ev['total_experts']} "
                                        f"({ev['agreement_score']:.0%})"
                                    ).classes(
                                        "pbs-mono text-xs px-2 py-0.5 border border-zinc-300 "
                                        "bg-zinc-50 text-zinc-800"
                                    )
                                    if is_locked:
                                        ui.label("LOCKED").classes(
                                            "pbs-mono text-xs px-2 py-0.5 "
                                            "bg-zinc-900 text-amber-300"
                                        )

                                with ui.row().classes("items-center gap-1"):

                                    async def _split(_e: Any, target: dict[str, Any] = ev) -> None:
                                        mid = (
                                            float(target["start_time_s"])
                                            + float(target["end_time_s"])
                                        ) / 2.0
                                        try:
                                            with Session(engine) as db:  # type: ignore[arg-type]
                                                split_canonical_event(
                                                    db, event_id=int(target["id"]), split_time_s=mid
                                                )
                                            consensus_body.refresh()
                                        except (EventLockedError, ValueError) as exc:
                                            ui.notify(str(exc), type="negative")

                                    async def _lock(_e: Any, target_id: int = eid) -> None:
                                        with Session(engine) as db:  # type: ignore[arg-type]
                                            lock_canonical_event(db, target_id)
                                        consensus_body.refresh()

                                    async def _delete(_e: Any, target_id: int = eid) -> None:
                                        try:
                                            with Session(engine) as db:  # type: ignore[arg-type]
                                                delete_canonical_event(db, target_id)
                                            consensus_body.refresh()
                                        except EventLockedError as exc:
                                            ui.notify(str(exc), type="negative")

                                    ui.button("Split", on_click=_split).props(
                                        "flat dense size=sm"
                                    ).classes("pbs-mono text-xs").set_enabled(not is_locked)
                                    ui.button("Lock", on_click=_lock).props(
                                        "flat dense size=sm"
                                    ).classes("pbs-mono text-xs").set_enabled(not is_locked)
                                    ui.button("Del", on_click=_delete).props(
                                        "flat dense size=sm color=negative"
                                    ).classes("pbs-mono text-xs").set_enabled(not is_locked)

                            async def _save_label(e: Any, target_id: int = eid) -> None:
                                try:
                                    with Session(engine) as db:  # type: ignore[arg-type]
                                        update_canonical_event(
                                            db,
                                            event_id=target_id,
                                            canonical_label=str(e.value or ""),
                                        )
                                except EventLockedError as exc:
                                    ui.notify(str(exc), type="negative")

                            ui.input(
                                label="Canonical Event Label",
                                value=str(ev["canonical_label"]),
                                on_change=_save_label,
                            ).props("dense outlined").classes("w-full text-xs").set_enabled(
                                not is_locked
                            )

            consensus_body()
