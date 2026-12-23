from __future__ import annotations

from collections.abc import Sequence

from sqlmodel import Session, delete, select

from pbs_lifeguarding.models import (
    CanonicalEvent,
    ClickMarker,
    ExpertSession,
    TranscriptSegment,
    Video,
)
from pbs_lifeguarding.providers.consensus import ConsensusProvider, ExpertMention, _texts_similar
from pbs_lifeguarding.services.irr import build_time_binned_matrix, compute_krippendorff_alpha


class EventNotFoundError(LookupError):
    """Raised when a CanonicalEvent cannot be found."""


class EventLockedError(RuntimeError):
    """Raised when attempting to mutate a locked CanonicalEvent."""


class VideoMissingError(LookupError):
    """Raised when the target Video cannot be found."""


def _collect_video_mentions(
    db: Session,
    video_id: int,
) -> tuple[list[ExpertSession], list[ExpertMention], list[list[tuple[float, float]]]]:
    sessions = list(
        db.exec(
            select(ExpertSession)
            .where(ExpertSession.video_id == video_id)
            .order_by(ExpertSession.id)  # type: ignore[arg-type]
        ).all()
    )
    mentions: list[ExpertMention] = []
    expert_intervals: list[list[tuple[float, float]]] = []

    for sess in sessions:
        assert sess.id is not None
        intervals: list[tuple[float, float]] = []
        segments = list(
            db.exec(select(TranscriptSegment).where(TranscriptSegment.session_id == sess.id)).all()
        )
        for seg in segments:
            mentions.append(
                ExpertMention(
                    session_id=sess.id,
                    expert_name=sess.expert_name,
                    start_time_s=seg.start_video_s,
                    end_time_s=seg.end_video_s,
                    text=seg.text,
                )
            )
            intervals.append((seg.start_video_s, seg.end_video_s))

        if not segments:
            clicks = list(
                db.exec(select(ClickMarker).where(ClickMarker.session_id == sess.id)).all()
            )
            for c in clicks:
                text = c.note.strip() or f"Click @ {c.video_time_s:.1f}s"
                mentions.append(
                    ExpertMention(
                        session_id=sess.id,
                        expert_name=sess.expert_name,
                        start_time_s=c.video_time_s,
                        end_time_s=c.video_time_s + 1.0,
                        text=text,
                    )
                )
                intervals.append((c.video_time_s, c.video_time_s + 1.0))

        expert_intervals.append(intervals)

    return sessions, mentions, expert_intervals


def generate_consensus_events(
    db: Session,
    *,
    video_id: int,
    provider: ConsensusProvider,
) -> list[CanonicalEvent]:
    """Cluster expert mentions into CanonicalEvents, preserving locked events."""
    video = db.get(Video, video_id)
    if video is None:
        raise VideoMissingError(f"Video {video_id} not found")

    sessions, mentions, _ = _collect_video_mentions(db, video_id)
    total_experts = max(1, len(sessions))

    # Preserve locked events; replace unlocked events
    db.exec(
        delete(CanonicalEvent).where(
            CanonicalEvent.video_id == video_id,  # type: ignore[arg-type]
            CanonicalEvent.is_locked == False,  # noqa: E712  # type: ignore[arg-type]
        )
    )

    proposals = provider.cluster_mentions(mentions, total_experts=total_experts)
    created: list[CanonicalEvent] = []
    for prop in proposals:
        ev = CanonicalEvent(
            video_id=video_id,
            canonical_label=prop.canonical_label,
            category=prop.category,
            start_time_s=prop.start_time_s,
            end_time_s=prop.end_time_s,
            expert_count=prop.expert_count,
            total_experts=prop.total_experts,
            agreement_score=prop.agreement_score,
            is_locked=False,
        )
        db.add(ev)
        created.append(ev)

    db.commit()
    for ev in created:
        db.refresh(ev)
    return list(
        db.exec(
            select(CanonicalEvent)
            .where(CanonicalEvent.video_id == video_id)
            .order_by(CanonicalEvent.start_time_s)  # type: ignore[arg-type]
        ).all()
    )


def get_video_consensus_summary(db: Session, video_id: int) -> dict[str, object]:
    """Return canonical events, study IRR metrics, and per-expert timeline items."""
    video = db.get(Video, video_id)
    if video is None:
        raise VideoMissingError(f"Video {video_id} not found")

    sessions, mentions, expert_intervals = _collect_video_mentions(db, video_id)
    matrix = build_time_binned_matrix(
        expert_intervals, duration_s=max(1.0, video.duration_s), bin_size_s=2.0
    )
    alpha = compute_krippendorff_alpha(matrix)

    events = list(
        db.exec(
            select(CanonicalEvent)
            .where(CanonicalEvent.video_id == video_id)
            .order_by(CanonicalEvent.start_time_s)  # type: ignore[arg-type]
        ).all()
    )

    timelines: list[dict[str, object]] = []
    all_clicks: list[tuple[ClickMarker, int, str]] = []
    for sess in sessions:
        assert sess.id is not None
        segs = list(
            db.exec(
                select(TranscriptSegment)
                .where(TranscriptSegment.session_id == sess.id)
                .order_by(TranscriptSegment.start_video_s)  # type: ignore[arg-type]
            ).all()
        )
        clicks = list(
            db.exec(
                select(ClickMarker)
                .where(ClickMarker.session_id == sess.id)
                .order_by(ClickMarker.video_time_s)  # type: ignore[arg-type]
            ).all()
        )
        for c in clicks:
            all_clicks.append((c, sess.id, sess.expert_name))
        timelines.append(
            {
                "session_id": sess.id,
                "expert_name": sess.expert_name,
                "is_locked": sess.is_locked,
                "segments": [s.model_dump() for s in segs],
                "clicks": [c.model_dump() for c in clicks],
            }
        )

    enriched_events: list[dict[str, object]] = []
    for ev in events:
        ev_dict: dict[str, object] = ev.model_dump()
        matching_mentions = sorted(
            (
                m
                for m in mentions
                if m.start_time_s <= ev.end_time_s + 2.0 and m.end_time_s >= ev.start_time_s - 2.0
            ),
            key=lambda m: (m.start_time_s, m.session_id),
        )
        contrib = [
            {
                "session_id": m.session_id,
                "expert_name": m.expert_name,
                "start_time_s": m.start_time_s,
                "end_time_s": m.end_time_s,
                "text": m.text,
            }
            for m in matching_mentions
        ]

        matching_clicks = sorted(
            (
                (c, sid, ename)
                for c, sid, ename in all_clicks
                if (ev.start_time_s - 3.0) <= c.video_time_s <= (ev.end_time_s + 3.0)
            ),
            key=lambda item: item[0].video_time_s,
        )
        nearby_clicks = [
            {
                "id": c.id,
                "session_id": sid,
                "expert_name": ename,
                "video_time_s": c.video_time_s,
                "x_norm": c.x_norm,
                "y_norm": c.y_norm,
                "note": c.note,
            }
            for c, sid, ename in matching_clicks
        ]

        mean_click_pos: dict[str, object] | None = None
        if matching_clicks:
            mean_x = sum(c.x_norm for c, _, _ in matching_clicks) / len(matching_clicks)
            mean_y = sum(c.y_norm for c, _, _ in matching_clicks) / len(matching_clicks)
            mean_click_pos = {
                "x_norm": round(mean_x, 4),
                "y_norm": round(mean_y, 4),
                "count": len(matching_clicks),
            }

        overlap_ids: list[int] = []
        for other in events:
            if other.id is None or other.id == ev.id:
                continue
            direct_overlap = (
                other.start_time_s <= ev.end_time_s + 2.0
                and other.end_time_s >= ev.start_time_s - 2.0
            )
            near_similar = (
                other.start_time_s <= ev.end_time_s + 10.0
                and other.end_time_s >= ev.start_time_s - 10.0
                and _texts_similar(ev.canonical_label, other.canonical_label)
            )
            if direct_overlap or near_similar:
                overlap_ids.append(other.id)

        ev_dict["contributing_mentions"] = contrib
        ev_dict["nearby_clicks"] = nearby_clicks
        ev_dict["mean_click_pos"] = mean_click_pos
        ev_dict["overlap_candidate_ids"] = sorted(overlap_ids)
        enriched_events.append(ev_dict)

    return {
        "video": video.model_dump(),
        "study_metrics": {
            "num_experts": len(sessions),
            "krippendorff_alpha": alpha,
            "bin_size_s": 2.0,
        },
        "events": enriched_events,
        "expert_timelines": timelines,
    }


def _require_unlocked_event(db: Session, event_id: int) -> CanonicalEvent:
    ev = db.get(CanonicalEvent, event_id)
    if ev is None:
        raise EventNotFoundError(f"CanonicalEvent {event_id} not found")
    if ev.is_locked:
        raise EventLockedError(f"CanonicalEvent {event_id} is locked")
    return ev


def update_canonical_event(
    db: Session,
    *,
    event_id: int,
    canonical_label: str | None = None,
    category: str | None = None,
    start_time_s: float | None = None,
    end_time_s: float | None = None,
) -> CanonicalEvent:
    """Update an unlocked CanonicalEvent."""
    ev = _require_unlocked_event(db, event_id)
    if canonical_label is not None:
        ev.canonical_label = canonical_label.strip() or ev.canonical_label
    if category is not None:
        ev.category = category.strip() or ev.category
    if start_time_s is not None:
        ev.start_time_s = max(0.0, start_time_s)
    if end_time_s is not None:
        ev.end_time_s = max(ev.start_time_s, end_time_s)
    else:
        ev.end_time_s = max(ev.start_time_s, ev.end_time_s)
    db.add(ev)
    db.commit()
    db.refresh(ev)
    return ev


def merge_canonical_events(
    db: Session,
    *,
    event_ids: Sequence[int],
    canonical_label: str | None = None,
) -> CanonicalEvent:
    """Merge 2+ unlocked CanonicalEvents on the same video into a single event."""
    unique_ids = list(dict.fromkeys(event_ids))
    if len(unique_ids) < 2:
        raise ValueError("At least 2 distinct event_ids are required to merge")
    events = [_require_unlocked_event(db, eid) for eid in unique_ids]
    video_ids = {e.video_id for e in events}
    if len(video_ids) != 1:
        raise ValueError("Cannot merge events from different videos")

    total_experts = max(e.total_experts for e in events)
    merged_start = min(e.start_time_s for e in events)
    merged_end = max(e.end_time_s for e in events)
    _, mentions, _ = _collect_video_mentions(db, events[0].video_id)
    overlapping_sessions = {
        m.session_id
        for m in mentions
        if m.start_time_s <= merged_end + 1.0 and m.end_time_s >= merged_start - 1.0
    }
    if overlapping_sessions:
        expert_count = min(total_experts, len(overlapping_sessions))
    else:
        expert_count = min(total_experts, sum(e.expert_count for e in events))
    merged = CanonicalEvent(
        video_id=events[0].video_id,
        canonical_label=(canonical_label or events[0].canonical_label).strip(),
        category=events[0].category,
        start_time_s=merged_start,
        end_time_s=merged_end,
        expert_count=expert_count,
        total_experts=total_experts,
        agreement_score=round(min(1.0, expert_count / max(1, total_experts)), 4),
        is_locked=False,
    )
    for ev in events:
        db.delete(ev)
    db.add(merged)
    db.commit()
    db.refresh(merged)
    return merged


def split_canonical_event(
    db: Session,
    *,
    event_id: int,
    split_time_s: float,
) -> list[CanonicalEvent]:
    """Split an unlocked CanonicalEvent into two events at split_time_s."""
    ev = _require_unlocked_event(db, event_id)
    if not (ev.start_time_s < split_time_s < ev.end_time_s):
        raise ValueError(
            f"split_time_s ({split_time_s}) must lie strictly between "
            f"{ev.start_time_s} and {ev.end_time_s}"
        )

    first = CanonicalEvent(
        video_id=ev.video_id,
        canonical_label=f"{ev.canonical_label} (part 1)",
        category=ev.category,
        start_time_s=ev.start_time_s,
        end_time_s=round(split_time_s, 3),
        expert_count=ev.expert_count,
        total_experts=ev.total_experts,
        agreement_score=ev.agreement_score,
        is_locked=False,
    )
    second = CanonicalEvent(
        video_id=ev.video_id,
        canonical_label=f"{ev.canonical_label} (part 2)",
        category=ev.category,
        start_time_s=round(split_time_s, 3),
        end_time_s=ev.end_time_s,
        expert_count=ev.expert_count,
        total_experts=ev.total_experts,
        agreement_score=ev.agreement_score,
        is_locked=False,
    )
    db.delete(ev)
    db.add_all([first, second])
    db.commit()
    db.refresh(first)
    db.refresh(second)
    return [first, second]


def lock_canonical_event(db: Session, event_id: int) -> CanonicalEvent:
    """Lock a CanonicalEvent so it becomes immutable."""
    ev = db.get(CanonicalEvent, event_id)
    if ev is None:
        raise EventNotFoundError(f"CanonicalEvent {event_id} not found")
    ev.is_locked = True
    db.add(ev)
    db.commit()
    db.refresh(ev)
    return ev


def delete_canonical_event(db: Session, event_id: int) -> None:
    """Delete an unlocked CanonicalEvent."""
    ev = _require_unlocked_event(db, event_id)
    db.delete(ev)
    db.commit()
