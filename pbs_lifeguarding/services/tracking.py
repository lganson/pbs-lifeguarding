from __future__ import annotations

from collections.abc import Sequence
from math import hypot
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from sqlmodel import Session, delete, select

from pbs_lifeguarding.models import (
    CanonicalEvent,
    ClickMarker,
    ExpertSession,
    Track,
    TrackKeyframe,
    Video,
)
from pbs_lifeguarding.providers.grounding import GroundingProvider
from pbs_lifeguarding.providers.tracking import (
    TrackedFrameBox,
    TrackingProvider,
    TrackSeedPoint,
)


class TrackNotFoundError(LookupError):
    """Raised when a Track cannot be found."""


class TrackKeyframeNotFoundError(LookupError):
    """Raised when a TrackKeyframe cannot be found for a track/frame."""


class VideoTrackMissingError(LookupError):
    """Raised when the target Video cannot be found."""


class TrackLockedError(RuntimeError):
    """Raised when a Track is linked to a locked CanonicalEvent."""


class EventTrackMismatchError(ValueError):
    """Raised when an event_id does not belong to the target video_id."""


def resolve_hybrid_seed(
    db: Session,
    *,
    video: Video,
    event: CanonicalEvent | None,
    grounding_provider: GroundingProvider,
    manual_seed: tuple[float, float, float, float, int] | None = None,
) -> tuple[str, tuple[float, float, float, float], int]:
    """Resolve seed box and anchor frame: manual > expert_clicks > vlm_proposal."""
    max_frame = max(0, video.frame_count - 1)
    fps = max(1.0, video.fps)

    if manual_seed is not None:
        mx, my, mw, mh, m_frame = manual_seed
        return "manual", (mx, my, mw, mh), max(0, min(max_frame, m_frame))

    assert video.id is not None
    # Check expert ClickMarkers near the event window (or anywhere on the video)
    sessions = list(db.exec(select(ExpertSession).where(ExpertSession.video_id == video.id)).all())
    session_ids = [s.id for s in sessions if s.id is not None]
    clicks: list[ClickMarker] = []
    if session_ids:
        all_clicks = list(
            db.exec(
                select(ClickMarker).where(ClickMarker.session_id.in_(session_ids))  # type: ignore[attr-defined]
            ).all()
        )
        if event is not None:
            clicks = [
                c
                for c in all_clicks
                if (event.start_time_s - 2.0) <= c.video_time_s <= (event.end_time_s + 2.0)
            ]
        else:
            clicks = all_clicks

    if clicks:
        avg_x = sum(c.x_norm for c in clicks) / len(clicks)
        avg_y = sum(c.y_norm for c in clicks) / len(clicks)
        avg_t = sum(c.video_time_s for c in clicks) / len(clicks)
        anchor_frame = max(0, min(max_frame, int(round(avg_t * fps))))
        w_norm, h_norm = 0.12, 0.18
        x_norm = max(0.0, min(1.0 - w_norm, avg_x - w_norm / 2.0))
        y_norm = max(0.0, min(1.0 - h_norm, avg_y - h_norm / 2.0))
        return "expert_clicks", (round(x_norm, 4), round(y_norm, 4), w_norm, h_norm), anchor_frame

    anchor_t = event.start_time_s if event is not None else (video.duration_s / 2.0)
    anchor_frame = max(0, min(max_frame, int(round(anchor_t * fps))))
    prompt = event.canonical_label if event is not None else "person in pool"
    media_path = Path(video.processed_path or video.raw_path)
    box = grounding_provider.propose_box(media_path, frame_idx=anchor_frame, text_prompt=prompt)
    return "vlm_proposal", (box.x_norm, box.y_norm, box.w_norm, box.h_norm), anchor_frame


def collect_event_click_points(
    db: Session,
    *,
    video: Video,
    event: CanonicalEvent | None,
) -> list[TrackSeedPoint]:
    """Return nearby expert ClickMarkers as positive TrackSeedPoint prompts."""
    if video.id is None:
        return []
    sessions = list(db.exec(select(ExpertSession).where(ExpertSession.video_id == video.id)).all())
    session_ids = [s.id for s in sessions if s.id is not None]
    if not session_ids:
        return []
    all_clicks = list(
        db.exec(
            select(ClickMarker).where(ClickMarker.session_id.in_(session_ids))  # type: ignore[attr-defined]
        ).all()
    )
    if event is not None:
        clicks = [
            c
            for c in all_clicks
            if (event.start_time_s - 2.0) <= c.video_time_s <= (event.end_time_s + 2.0)
        ]
    else:
        clicks = all_clicks
    max_frame = max(0, video.frame_count - 1)
    fps = max(1.0, video.fps)
    return [
        TrackSeedPoint(
            frame_idx=max(0, min(max_frame, int(round(c.video_time_s * fps)))),
            x_norm=c.x_norm,
            y_norm=c.y_norm,
            label=1,
        )
        for c in clicks
    ]


def create_track_for_event(
    db: Session,
    *,
    video_id: int,
    grounding_provider: GroundingProvider,
    tracking_provider: TrackingProvider,
    event_id: int | None = None,
    label: str | None = None,
    manual_seed: tuple[float, float, float, float, int] | None = None,
    full_video: bool = True,
    lead_in_s: float = 5.0,
    lead_out_s: float = 5.0,
    sample_fps: float = 10.0,
) -> tuple[Track, list[TrackKeyframe]]:
    """Seed and bi-directionally track an object across full video or event window."""
    video = db.get(Video, video_id)
    if video is None:
        raise VideoTrackMissingError(f"Video {video_id} not found")

    event: CanonicalEvent | None = None
    if event_id is not None:
        event = db.get(CanonicalEvent, event_id)
        if event is None:
            raise VideoTrackMissingError(f"CanonicalEvent {event_id} not found")
        if event.video_id != video_id:
            raise EventTrackMismatchError(
                f"CanonicalEvent {event_id} belongs to video {event.video_id}, not {video_id}"
            )
    seed_source, anchor_box, anchor_frame = resolve_hybrid_seed(
        db,
        video=video,
        event=event,
        grounding_provider=grounding_provider,
        manual_seed=manual_seed,
    )

    max_frame = max(0, video.frame_count - 1)
    fps = max(1.0, video.fps)
    if full_video or event is None:
        start_frame, end_frame = 0, max_frame
    else:
        start_frame = max(0, int(round(max(0.0, event.start_time_s - lead_in_s) * fps)))
        end_frame = min(max_frame, int(round((event.end_time_s + lead_out_s) * fps)))

    click_points = (
        collect_event_click_points(db, video=video, event=event) if manual_seed is None else []
    )
    media_path = Path(video.processed_path or video.raw_path)
    frames = tracking_provider.track_bidirectional(
        media_path,
        fps=fps,
        start_frame=start_frame,
        end_frame=end_frame,
        anchor_frame=anchor_frame,
        anchor_box=anchor_box,
        correction_points=click_points,
        sample_fps=sample_fps,
    )

    resolved_label = (
        (label or "").strip()
        or (event.canonical_label if event is not None else "")
        or "tracked_subject"
    )
    track = Track(
        video_id=video_id,
        label=resolved_label,
        seed_source=seed_source,
        tracker_model=tracking_provider.model_name,
    )
    db.add(track)
    db.commit()
    db.refresh(track)
    assert track.id is not None

    kf_rows = [
        TrackKeyframe(
            track_id=track.id,
            frame_idx=f.frame_idx,
            video_time_s=f.video_time_s,
            x_norm=f.x_norm,
            y_norm=f.y_norm,
            w_norm=f.w_norm,
            h_norm=f.h_norm,
            visible=f.visible,
            is_manual=(manual_seed is not None and f.frame_idx == anchor_frame),
        )
        for f in frames
    ]
    db.add_all(kf_rows)
    if event is not None and not event.is_locked:
        event.track_id = track.id
        db.add(event)
    db.commit()
    db.refresh(track)
    for kf in kf_rows:
        db.refresh(kf)
    return track, kf_rows


def repropagate_track_with_corrections(
    db: Session,
    *,
    track_id: int,
    tracking_provider: TrackingProvider,
    correction_points: Sequence[TrackSeedPoint],
    sample_fps: float = 10.0,
) -> tuple[Track, list[TrackKeyframe]]:
    """Re-propagate an existing Track using researcher positive/negative click corrections."""
    track = db.get(Track, track_id)
    if track is None:
        raise TrackNotFoundError(f"Track {track_id} not found")
    video = db.get(Video, track.video_id)
    if video is None:
        raise VideoTrackMissingError(f"Video {track.video_id} not found")

    existing_kfs = list(
        db.exec(
            select(TrackKeyframe)
            .where(TrackKeyframe.track_id == track_id)
            .order_by(TrackKeyframe.frame_idx)  # type: ignore[arg-type]
        ).all()
    )
    manual_kfs = [k for k in existing_kfs if k.is_manual]
    manual_frame_set = {k.frame_idx for k in manual_kfs}
    pos_corr_frames = {pt.frame_idx for pt in correction_points if pt.label == 1}
    if existing_kfs:
        start_frame = existing_kfs[0].frame_idx
        end_frame = existing_kfs[-1].frame_idx
        anchor_src = manual_kfs[0] if manual_kfs else existing_kfs[len(existing_kfs) // 2]
        anchor_frame = anchor_src.frame_idx
        anchor_box = (anchor_src.x_norm, anchor_src.y_norm, anchor_src.w_norm, anchor_src.h_norm)
    else:
        start_frame, end_frame = 0, max(0, video.frame_count - 1)
        anchor_frame = start_frame
        anchor_box = (0.42, 0.42, 0.14, 0.20)
    pinned = [
        TrackedFrameBox(
            frame_idx=k.frame_idx,
            video_time_s=k.video_time_s,
            x_norm=k.x_norm,
            y_norm=k.y_norm,
            w_norm=k.w_norm,
            h_norm=k.h_norm,
            visible=k.visible,
        )
        for k in manual_kfs
    ]

    media_path = Path(video.processed_path or video.raw_path)
    frames = tracking_provider.track_bidirectional(
        media_path,
        fps=max(1.0, video.fps),
        start_frame=start_frame,
        end_frame=end_frame,
        anchor_frame=anchor_frame,
        anchor_box=anchor_box,
        correction_points=correction_points,
        pinned_keyframes=pinned,
        sample_fps=sample_fps,
    )

    db.exec(delete(TrackKeyframe).where(TrackKeyframe.track_id == track_id))  # type: ignore[arg-type]
    track.tracker_model = tracking_provider.model_name
    db.add(track)
    new_rows = [
        TrackKeyframe(
            track_id=track_id,
            frame_idx=f.frame_idx,
            video_time_s=f.video_time_s,
            x_norm=f.x_norm,
            y_norm=f.y_norm,
            w_norm=f.w_norm,
            h_norm=f.h_norm,
            visible=f.visible,
            is_manual=(f.frame_idx in manual_frame_set or f.frame_idx in pos_corr_frames),
        )
        for f in frames
    ]
    db.add_all(new_rows)
    db.commit()
    db.refresh(track)
    for kf in new_rows:
        db.refresh(kf)
    return track, new_rows


def retrack_from_keyframes(
    db: Session,
    *,
    track_id: int,
    tracking_provider: TrackingProvider,
    sample_fps: float = 10.0,
) -> tuple[Track, list[TrackKeyframe]]:
    """Re-run tracking using manual (is_manual=True) TrackKeyframes as pinned anchors."""
    return repropagate_track_with_corrections(
        db,
        track_id=track_id,
        tracking_provider=tracking_provider,
        correction_points=(),
        sample_fps=sample_fps,
    )


def list_video_tracks(db: Session, video_id: int) -> list[Track]:
    """List all Tracks for a video."""
    return list(
        db.exec(
            select(Track).where(Track.video_id == video_id).order_by(Track.id.desc())  # type: ignore[union-attr]
        ).all()
    )


def get_track_with_keyframes(db: Session, track_id: int) -> tuple[Track, list[TrackKeyframe]]:
    """Return a Track and its ordered TrackKeyframes."""
    track = db.get(Track, track_id)
    if track is None:
        raise TrackNotFoundError(f"Track {track_id} not found")
    kfs = list(
        db.exec(
            select(TrackKeyframe)
            .where(TrackKeyframe.track_id == track_id)
            .order_by(TrackKeyframe.frame_idx)  # type: ignore[arg-type]
        ).all()
    )
    return track, kfs


def delete_track(db: Session, track_id: int) -> None:
    """Clear CanonicalEvent links and delete Track + TrackKeyframes."""
    track = db.get(Track, track_id)
    if track is None:
        raise TrackNotFoundError(f"Track {track_id} not found")

    linked_events = list(
        db.exec(select(CanonicalEvent).where(CanonicalEvent.track_id == track_id)).all()
    )
    if any(ev.is_locked for ev in linked_events):
        raise TrackLockedError(
            f"Track {track_id} is referenced by a locked CanonicalEvent and cannot be deleted"
        )
    for ev in linked_events:
        ev.track_id = None
        db.add(ev)

    db.exec(delete(TrackKeyframe).where(TrackKeyframe.track_id == track_id))  # type: ignore[arg-type]
    db.delete(track)
    db.commit()


def upsert_track_keyframe(
    db: Session,
    *,
    track_id: int,
    frame_idx: int,
    x_norm: float,
    y_norm: float,
    w_norm: float,
    h_norm: float,
    visible: bool = True,
) -> TrackKeyframe:
    """Insert or update a normalized TrackKeyframe at frame_idx."""
    track = db.get(Track, track_id)
    if track is None:
        raise TrackNotFoundError(f"Track {track_id} not found")
    video = db.get(Video, track.video_id)
    if video is None:
        raise VideoTrackMissingError(f"Video {track.video_id} not found")

    max_frame = max(0, video.frame_count - 1)
    safe_frame = max(0, min(max_frame, int(frame_idx)))
    safe_w = max(0.01, min(1.0, float(w_norm)))
    safe_h = max(0.01, min(1.0, float(h_norm)))
    safe_x = max(0.0, min(1.0 - safe_w, float(x_norm)))
    safe_y = max(0.0, min(1.0 - safe_h, float(y_norm)))
    video_time_s = round(safe_frame / max(1.0, video.fps), 4)

    existing = db.exec(
        select(TrackKeyframe).where(
            TrackKeyframe.track_id == track_id,
            TrackKeyframe.frame_idx == safe_frame,
        )
    ).first()
    if existing is not None:
        existing.x_norm = round(safe_x, 4)
        existing.y_norm = round(safe_y, 4)
        existing.w_norm = round(safe_w, 4)
        existing.h_norm = round(safe_h, 4)
        existing.video_time_s = video_time_s
        existing.visible = bool(visible)
        existing.is_manual = True
        db.add(existing)
        db.commit()
        db.refresh(existing)
        return existing

    kf = TrackKeyframe(
        track_id=track_id,
        frame_idx=safe_frame,
        video_time_s=video_time_s,
        x_norm=round(safe_x, 4),
        y_norm=round(safe_y, 4),
        w_norm=round(safe_w, 4),
        h_norm=round(safe_h, 4),
        visible=bool(visible),
        is_manual=True,
    )
    db.add(kf)
    db.commit()
    db.refresh(kf)
    return kf


def delete_track_keyframe(db: Session, *, track_id: int, frame_idx: int) -> None:
    """Delete a TrackKeyframe at frame_idx for a Track."""
    track = db.get(Track, track_id)
    if track is None:
        raise TrackNotFoundError(f"Track {track_id} not found")
    existing = db.exec(
        select(TrackKeyframe).where(
            TrackKeyframe.track_id == track_id,
            TrackKeyframe.frame_idx == int(frame_idx),
        )
    ).first()
    if existing is None:
        raise TrackKeyframeNotFoundError(
            f"TrackKeyframe at frame {frame_idx} not found for track {track_id}"
        )
    db.delete(existing)
    db.commit()


def batch_auto_track_video(
    db: Session,
    *,
    video_id: int,
    grounding_provider: GroundingProvider,
    tracking_provider: TrackingProvider,
    lead_in_s: float = 5.0,
    lead_out_s: float = 5.0,
    sample_fps: float = 10.0,
) -> list[Track]:
    """Auto-track every untracked CanonicalEvent on a video over its event window."""
    video = db.get(Video, video_id)
    if video is None:
        raise VideoTrackMissingError(f"Video {video_id} not found")

    untracked_events = list(
        db.exec(
            select(CanonicalEvent)
            .where(
                CanonicalEvent.video_id == video_id,
                CanonicalEvent.track_id == None,  # noqa: E711
                CanonicalEvent.is_locked == False,  # noqa: E712
            )
            .order_by(CanonicalEvent.start_time_s)  # type: ignore[arg-type]
        ).all()
    )
    created: list[Track] = []
    for ev in untracked_events:
        if ev.id is None:
            continue
        track, _ = create_track_for_event(
            db,
            video_id=video_id,
            grounding_provider=grounding_provider,
            tracking_provider=tracking_provider,
            event_id=ev.id,
            full_video=False,
            lead_in_s=lead_in_s,
            lead_out_s=lead_out_s,
            sample_fps=sample_fps,
        )
        created.append(track)
    return created


class TrackQcSummary(BaseModel):
    """Exception-only QC summary for a track's keyframe trajectory."""

    status: Literal["ok", "needs_review", "lost_lock"]
    suspect_frames: list[int]
    hidden_count: int
    jump_count: int


def analyze_track_qc(
    keyframes: Sequence[TrackKeyframe],
    *,
    max_center_jump: float = 0.25,
    max_area_ratio: float = 3.0,
) -> TrackQcSummary:
    """Flag hidden (lost-lock) frames and sudden position/size jumps for human QC."""
    ordered = sorted(keyframes, key=lambda k: k.frame_idx)
    hidden_frames: list[int] = []
    jump_frames: list[int] = []
    prev_vis: TrackKeyframe | None = None

    for kf in ordered:
        if not kf.visible:
            hidden_frames.append(kf.frame_idx)
            prev_vis = None
            continue
        if prev_vis is not None:
            cx0 = prev_vis.x_norm + prev_vis.w_norm / 2.0
            cy0 = prev_vis.y_norm + prev_vis.h_norm / 2.0
            cx1 = kf.x_norm + kf.w_norm / 2.0
            cy1 = kf.y_norm + kf.h_norm / 2.0
            dist = hypot(cx1 - cx0, cy1 - cy0)
            a0 = max(1e-6, prev_vis.w_norm * prev_vis.h_norm)
            a1 = max(1e-6, kf.w_norm * kf.h_norm)
            ratio = max(a0 / a1, a1 / a0)
            if dist > max_center_jump or ratio > max_area_ratio:
                jump_frames.append(kf.frame_idx)
        prev_vis = kf

    suspect = sorted({*hidden_frames, *jump_frames})
    status: Literal["ok", "needs_review", "lost_lock"]
    if hidden_frames:
        status = "lost_lock"
    elif jump_frames:
        status = "needs_review"
    else:
        status = "ok"
    return TrackQcSummary(
        status=status,
        suspect_frames=suspect,
        hidden_count=len(hidden_frames),
        jump_count=len(jump_frames),
    )
