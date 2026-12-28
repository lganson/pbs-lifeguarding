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
            "time_gap_s": 4.0,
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
                        gap = max(0.0, min(60.0, float(state["time_gap_s"])))
                        provider = get_consensus_provider(settings, time_gap_s=gap)
                        with Session(engine) as db:  # type: ignore[arg-type]
                            generate_consensus_events(db, video_id=int(vid), provider=provider)
                        state["selected_event_ids"] = set()
                        consensus_body.refresh()
                        ui.notify("Consensus clustering updated.", type="positive")
                    except Exception as exc:
                        ui.notify(f"Consensus clustering failed: {exc}", type="negative")

                with ui.row().classes("items-center gap-3 flex-wrap"):
                    ui.number(
                        label="Cluster Window (s)",
                        value=state["time_gap_s"],
                        min=0.5,
                        max=30.0,
                        step=1.0,
                        format="%.1f",
                        on_change=lambda e: state.__setitem__(
                            "time_gap_s", float(e.value) if e.value is not None else 4.0
                        ),
                    ).props("dense outlined").classes("w-36 text-xs")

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
                    ui.label("ALIGNED EXPERT TIMELINES & CANONICAL TRACK").classes(
                        "pbs-mono text-xs text-zinc-500"
                    )
                    if events:
                        with ui.row().classes("w-full items-center gap-3"):
                            ui.label("CANONICAL EVENTS").classes(
                                "pbs-mono text-xs font-semibold w-40 truncate text-blue-700"
                            )
                            ce_bars_html = ""
                            for ev in events:
                                left_pct = max(
                                    0.0,
                                    min(100.0, (float(ev["start_time_s"]) / duration_s) * 100.0),
                                )
                                width_pct = max(
                                    2.0,
                                    min(
                                        100.0 - left_pct,
                                        (
                                            (float(ev["end_time_s"]) - float(ev["start_time_s"]))
                                            / duration_s
                                        )
                                        * 100.0,
                                    ),
                                )
                                has_overlap = bool(ev.get("overlap_candidate_ids"))
                                bg_color = "#d97706" if has_overlap else "#2563eb"
                                ev_title = html.escape(
                                    f"#{ev['id']} {ev['canonical_label']} "
                                    f"[{ev['start_time_s']:.2f}s - {ev['end_time_s']:.2f}s]",
                                    quote=True,
                                )
                                ce_bars_html += (
                                    f'<div title="{ev_title}" style="position:absolute;top:3px;'
                                    f"bottom:3px;left:{left_pct:.2f}%;width:{width_pct:.2f}%;"
                                    f'background:{bg_color};opacity:0.85;border-radius:1px;"></div>'
                                )
                            ui.html(
                                f'<div style="position:relative;width:100%;height:24px;'
                                f"background:#eff6ff;border:1px solid #bfdbfe;"
                                f'border-radius:2px;overflow:hidden;">{ce_bars_html}</div>',
                                sanitize=False,
                            ).classes("flex-1")
                            ui.label("").classes("w-[88px]")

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

                        with ui.row().classes("w-full items-center gap-3 pt-1"):
                            ui.label("").classes("w-40")
                            ticks_html = "".join(
                                f"<span>{(duration_s * frac):.0f}s</span>"
                                for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
                            )
                            ui.html(
                                f'<div style="display:flex;justify-content:space-between;'
                                f'width:100%;font-size:10px;color:#71717a;" class="pbs-mono">'
                                f"{ticks_html}</div>",
                                sanitize=False,
                            ).classes("flex-1")
                            ui.label("").classes("w-[88px]")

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

                    event_lock_map = {int(e["id"]): bool(e["is_locked"]) for e in events}
                    for ev in events:
                        eid = int(ev["id"])
                        is_locked = bool(ev["is_locked"])
                        overlap_ids: list[int] = [
                            int(x) for x in ev.get("overlap_candidate_ids", [])
                        ]
                        contrib_mentions: list[dict[str, Any]] = list(
                            ev.get("contributing_mentions", [])
                        )
                        nearby_clicks: list[dict[str, Any]] = list(ev.get("nearby_clicks", []))
                        mean_pos: dict[str, Any] | None = ev.get("mean_click_pos")

                        card_border = (
                            "border-amber-400 bg-amber-50/40"
                            if overlap_ids
                            else "border-zinc-200 bg-white"
                        )
                        score = float(ev["agreement_score"])
                        if score >= 0.75:
                            agree_cls = "border-emerald-300 bg-emerald-50 text-emerald-800"
                        elif score >= 0.4:
                            agree_cls = "border-amber-300 bg-amber-50 text-amber-800"
                        else:
                            agree_cls = "border-zinc-300 bg-zinc-50 text-zinc-700"

                        with ui.column().classes(
                            f"w-full p-3 border rounded-sm gap-2 {card_border}"
                        ):
                            with ui.row().classes(
                                "w-full items-center justify-between gap-2 flex-wrap"
                            ):
                                with ui.row().classes("items-center gap-2 flex-wrap"):

                                    def _toggle_select(e: Any, target_id: int = eid) -> None:
                                        if e.value:
                                            state["selected_event_ids"].add(target_id)
                                        else:
                                            state["selected_event_ids"].discard(target_id)

                                    ui.checkbox(
                                        value=eid in state["selected_event_ids"],
                                        on_change=_toggle_select,
                                    ).set_enabled(not is_locked)

                                    ui.label(f"#{eid}").classes(
                                        "pbs-mono text-xs font-semibold text-zinc-700"
                                    )
                                    ui.label(
                                        f"[{ev['start_time_s']:.2f}s - {ev['end_time_s']:.2f}s]"
                                    ).classes("pbs-mono text-xs text-zinc-600")
                                    ui.label(
                                        f"AGREEMENT {ev['expert_count']}/{ev['total_experts']} "
                                        f"({score:.0%})"
                                    ).classes(f"pbs-mono text-xs px-2 py-0.5 border {agree_cls}")
                                    if overlap_ids:
                                        refs = ", ".join(f"#{oid}" for oid in overlap_ids)
                                        ui.label(f"OVERLAPS / SIMILAR: {refs}").classes(
                                            "pbs-mono text-[11px] px-2 py-0.5 border "
                                            "border-amber-400 bg-amber-100 text-amber-900"
                                        )
                                    if is_locked:
                                        ui.label("LOCKED").classes(
                                            "pbs-mono text-xs px-2 py-0.5 "
                                            "bg-zinc-900 text-amber-300"
                                        )

                                with ui.row().classes("items-center gap-1"):
                                    if overlap_ids:
                                        group_ids = sorted({eid, *overlap_ids})
                                        group_unlocked = all(
                                            not event_lock_map.get(gid, True) for gid in group_ids
                                        )

                                        async def _merge_group(
                                            _e: Any,
                                            g_ids: list[int] = group_ids,
                                        ) -> None:
                                            try:
                                                with Session(engine) as db:  # type: ignore[arg-type]
                                                    merge_canonical_events(db, event_ids=g_ids)
                                                state["selected_event_ids"] = set()
                                                consensus_body.refresh()
                                                ui.notify(
                                                    f"Merged {len(g_ids)} events.",
                                                    type="positive",
                                                )
                                            except (EventLockedError, ValueError) as exc:
                                                ui.notify(str(exc), type="negative")

                                        ui.button("Merge Group", on_click=_merge_group).props(
                                            "outline dense size=sm color=warning"
                                        ).classes("pbs-mono text-xs").set_enabled(group_unlocked)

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

                            with ui.row().classes(
                                "w-full items-start justify-between gap-4 pt-1 flex-wrap"
                            ):
                                with ui.column().classes("flex-1 min-w-[240px] gap-1"):
                                    ui.label("CONTRIBUTING EXPERT MENTIONS").classes(
                                        "pbs-mono text-[10px] text-zinc-500"
                                    )
                                    if not contrib_mentions:
                                        ui.label("No matching expert mentions in window.").classes(
                                            "text-xs text-zinc-400"
                                        )
                                    else:
                                        for cm in contrib_mentions:
                                            ui.label(
                                                f"#{cm['session_id']} {cm['expert_name']} "
                                                f"[{cm['start_time_s']:.2f}s-"
                                                f'{cm["end_time_s"]:.2f}s]: "{cm["text"]}"'
                                            ).classes("text-xs text-zinc-700")

                                with ui.row().classes("items-center gap-3"):
                                    if nearby_clicks and mean_pos is not None:
                                        dots_html = ""
                                        for clk in nearby_clicks:
                                            cx = max(0.0, min(100.0, float(clk["x_norm"]) * 100.0))
                                            cy = max(0.0, min(100.0, float(clk["y_norm"]) * 100.0))
                                            dots_html += (
                                                f'<div style="position:absolute;left:{cx:.1f}%;'
                                                f"top:{cy:.1f}%;width:6px;height:6px;"
                                                f"transform:translate(-50%,-50%);"
                                                f'background:#facc15;border-radius:999px;"></div>'
                                            )
                                        mx = max(0.0, min(100.0, float(mean_pos["x_norm"]) * 100.0))
                                        my = max(0.0, min(100.0, float(mean_pos["y_norm"]) * 100.0))
                                        cross_html = (
                                            f'<div style="position:absolute;left:{mx:.1f}%;'
                                            f"top:{my:.1f}%;width:10px;height:10px;"
                                            f"transform:translate(-50%,-50%);"
                                            f'border:1.5px solid #22d3ee;border-radius:999px;">'
                                            f"</div>"
                                        )
                                        ui.html(
                                            f'<div title="Spatial clicks" style="position:relative;'
                                            f"width:80px;height:45px;background:#18181b;"
                                            f'border:1px solid #3f3f46;border-radius:2px;">'
                                            f"{dots_html}{cross_html}</div>",
                                            sanitize=False,
                                        )
                                        with ui.column().classes("gap-0.5"):
                                            ui.label(
                                                f"Mean pos: ({mean_pos['x_norm']:.2f}, "
                                                f"{mean_pos['y_norm']:.2f}) • "
                                                f"{mean_pos['count']} click(s)"
                                            ).classes("pbs-mono text-[11px] text-zinc-700")
                                            ui.link(
                                                "Track ->",
                                                f"/tracking?video_id={vid}&event_id={eid}",
                                            ).classes(
                                                "pbs-mono text-[11px] text-zinc-700 underline"
                                            )
                                    else:
                                        with ui.column().classes("gap-0.5"):
                                            ui.label("No spatial clicks in window").classes(
                                                "pbs-mono text-[11px] text-zinc-400"
                                            )
                                            ui.link(
                                                "Track ->",
                                                f"/tracking?video_id={vid}&event_id={eid}",
                                            ).classes(
                                                "pbs-mono text-[11px] text-zinc-700 underline"
                                            )

            consensus_body()
