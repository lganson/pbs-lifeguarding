from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

from sqlmodel import Session, delete, select

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import (
    ClickMarker,
    ExpertSession,
    PlaybackEvent,
    TranscriptSegment,
    Video,
    utcnow,
)


class SessionNotFoundError(LookupError):
    """Raised when an ExpertSession or ClickMarker cannot be found."""


class VideoNotFoundError(LookupError):
    """Raised when the target Video cannot be found."""


class SessionLockedError(RuntimeError):
    """Raised when attempting to mutate a finalized/locked ExpertSession."""


def map_recording_ms_to_video_time(
    events: Sequence[PlaybackEvent],
    recording_ms: int,
) -> float:
    """Map an audio recording timestamp (ms) to video_time_s using playback telemetry."""
    if not events:
        return 0.0

    ordered = sorted(events, key=lambda e: e.recording_ms)
    if recording_ms <= ordered[0].recording_ms:
        return float(ordered[0].video_time_s)
    if recording_ms >= ordered[-1].recording_ms:
        return float(ordered[-1].video_time_s)

    for idx in range(len(ordered) - 1):
        prev_ev = ordered[idx]
        next_ev = ordered[idx + 1]
        if prev_ev.recording_ms <= recording_ms <= next_ev.recording_ms:
            if prev_ev.state == "paused":
                return float(prev_ev.video_time_s)
            span_ms = next_ev.recording_ms - prev_ev.recording_ms
            if span_ms <= 0:
                return float(next_ev.video_time_s)
            frac = (recording_ms - prev_ev.recording_ms) / span_ms
            return round(
                prev_ev.video_time_s + frac * (next_ev.video_time_s - prev_ev.video_time_s),
                4,
            )

    return float(ordered[-1].video_time_s)


def _require_unlocked_session(db: Session, session_id: int) -> ExpertSession:
    expert_session = db.get(ExpertSession, session_id)
    if expert_session is None:
        raise SessionNotFoundError(f"ExpertSession {session_id} not found")
    if expert_session.is_locked:
        raise SessionLockedError(f"ExpertSession {session_id} is finalized and locked")
    return expert_session


def create_expert_session(
    db: Session,
    *,
    video_id: int,
    expert_name: str,
    allow_pause: bool = True,
    allow_rewind: bool = True,
    allow_scrub: bool = True,
) -> ExpertSession:
    """Create a new ExpertSession for an existing Video."""
    video = db.get(Video, video_id)
    if video is None:
        raise VideoNotFoundError(f"Video {video_id} not found")

    expert_session = ExpertSession(
        video_id=video_id,
        expert_name=expert_name.strip(),
        allow_pause=allow_pause,
        allow_rewind=allow_rewind,
        allow_scrub=allow_scrub,
    )
    db.add(expert_session)
    db.commit()
    db.refresh(expert_session)
    return expert_session


def add_click_marker(
    db: Session,
    *,
    session_id: int,
    x_norm: float,
    y_norm: float,
    video_time_s: float,
    recording_ms: int,
    note: str = "",
) -> ClickMarker:
    """Record a normalized [0, 1] spatial click marker on an unlocked session."""
    _require_unlocked_session(db, session_id)
    marker = ClickMarker(
        session_id=session_id,
        x_norm=x_norm,
        y_norm=y_norm,
        video_time_s=video_time_s,
        recording_ms=recording_ms,
        note=note,
    )
    db.add(marker)
    db.commit()
    db.refresh(marker)
    return marker


def update_click_marker(
    db: Session,
    *,
    session_id: int,
    click_id: int,
    note: str,
) -> ClickMarker:
    """Update a click marker's note while the session is unlocked."""
    _require_unlocked_session(db, session_id)
    marker = db.get(ClickMarker, click_id)
    if marker is None or marker.session_id != session_id:
        raise SessionNotFoundError(f"ClickMarker {click_id} not found in session {session_id}")
    marker.note = note
    db.add(marker)
    db.commit()
    db.refresh(marker)
    return marker


def delete_click_marker(db: Session, *, session_id: int, click_id: int) -> None:
    """Delete a click marker while the session is unlocked."""
    _require_unlocked_session(db, session_id)
    marker = db.get(ClickMarker, click_id)
    if marker is None or marker.session_id != session_id:
        raise SessionNotFoundError(f"ClickMarker {click_id} not found in session {session_id}")
    db.delete(marker)
    db.commit()


def list_click_markers(db: Session, session_id: int) -> list[ClickMarker]:
    """Return all click markers for a session ordered by video_time_s."""
    return list(
        db.exec(
            select(ClickMarker)
            .where(ClickMarker.session_id == session_id)
            .order_by(ClickMarker.video_time_s)  # type: ignore[arg-type]
        ).all()
    )


def add_playback_events(
    db: Session,
    *,
    session_id: int,
    events_payload: Sequence[tuple[int, float, str]],
) -> int:
    """Persist a batch of playback telemetry events for an unlocked session."""
    _require_unlocked_session(db, session_id)
    rows = [
        PlaybackEvent(
            session_id=session_id,
            recording_ms=rec_ms,
            video_time_s=vid_s,
            state=state,
        )
        for rec_ms, vid_s, state in events_payload
    ]
    db.add_all(rows)
    db.commit()
    return len(rows)


def save_session_audio(
    db: Session,
    settings: AppSettings,
    *,
    session_id: int,
    filename: str,
    file_stream: BinaryIO,
) -> ExpertSession:
    """Persist recorded mic audio immutably under data/sessions/<session_id>/."""
    expert_session = _require_unlocked_session(db, session_id)
    if expert_session.audio_path is not None:
        raise SessionLockedError(f"Audio already recorded for ExpertSession {session_id}")

    suffix = Path(filename).suffix.lower() or ".webm"
    session_dir = settings.sessions_dir / str(session_id)
    session_dir.mkdir(parents=True, exist_ok=True)
    dest_path = session_dir / f"audio{suffix}"
    with dest_path.open("wb") as out:
        shutil.copyfileobj(file_stream, out)

    expert_session.audio_path = str(dest_path)
    db.add(expert_session)
    db.commit()
    db.refresh(expert_session)
    return expert_session


def finalize_expert_session(db: Session, session_id: int) -> ExpertSession:
    """Lock an ExpertSession so audio, telemetry, and markers become immutable."""
    expert_session = db.get(ExpertSession, session_id)
    if expert_session is None:
        raise SessionNotFoundError(f"ExpertSession {session_id} not found")
    if not expert_session.is_locked:
        expert_session.is_locked = True
        expert_session.finalized_at = utcnow()
        db.add(expert_session)
        db.commit()
        db.refresh(expert_session)
    return expert_session


def delete_expert_session(db: Session, settings: AppSettings, session_id: int) -> None:
    """Delete an unlocked ExpertSession, its child records, and its audio folder."""
    expert_session = _require_unlocked_session(db, session_id)
    db.exec(delete(ClickMarker).where(ClickMarker.session_id == session_id))  # type: ignore[arg-type]
    db.exec(delete(PlaybackEvent).where(PlaybackEvent.session_id == session_id))  # type: ignore[arg-type]
    db.exec(delete(TranscriptSegment).where(TranscriptSegment.session_id == session_id))  # type: ignore[arg-type]
    db.delete(expert_session)
    db.commit()
    session_dir = settings.sessions_dir / str(session_id)
    if session_dir.exists():
        shutil.rmtree(session_dir, ignore_errors=True)
