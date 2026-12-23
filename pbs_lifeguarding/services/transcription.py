from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from sqlmodel import Session, delete, select

from pbs_lifeguarding.models import (
    ExpertSession,
    PlaybackEvent,
    ProcessingJob,
    TranscriptSegment,
    utcnow,
)
from pbs_lifeguarding.providers.transcription import (
    RawTranscriptSegment,
    TranscriptionProvider,
)
from pbs_lifeguarding.services.sessions import (
    SessionLockedError,
    SessionNotFoundError,
    map_recording_ms_to_video_time,
)


class MissingAudioError(ValueError):
    """Raised when attempting to transcribe a session without recorded audio."""


class TranscriptSegmentNotFoundError(LookupError):
    """Raised when a TranscriptSegment cannot be found in the target session."""


def align_segments_to_video_time(
    *,
    session_id: int,
    raw_segments: Sequence[RawTranscriptSegment],
    playback_events: Sequence[PlaybackEvent],
) -> list[TranscriptSegment]:
    """Map raw recording-ms segments and words to video_time_s using telemetry."""
    aligned: list[TranscriptSegment] = []
    for seg in raw_segments:
        start_v = map_recording_ms_to_video_time(playback_events, seg.start_rec_ms)
        end_v = map_recording_ms_to_video_time(playback_events, seg.end_rec_ms)
        words_payload = [
            {
                "word": w.word,
                "start_rec_ms": w.start_rec_ms,
                "end_rec_ms": w.end_rec_ms,
                "video_time_s": map_recording_ms_to_video_time(playback_events, w.start_rec_ms),
                "probability": w.probability,
            }
            for w in seg.words
        ]
        aligned.append(
            TranscriptSegment(
                session_id=session_id,
                start_video_s=start_v,
                end_video_s=max(start_v, end_v),
                start_rec_ms=seg.start_rec_ms,
                end_rec_ms=max(seg.start_rec_ms, seg.end_rec_ms),
                text=seg.text,
                words_json=json.dumps(words_payload),
            )
        )
    return aligned


def validate_session_for_transcription(db: Session, session_id: int) -> ExpertSession:
    """Ensure session exists, has audio, and is not locked with existing transcripts."""
    expert_session = db.get(ExpertSession, session_id)
    if expert_session is None:
        raise SessionNotFoundError(f"ExpertSession {session_id} not found")
    if not expert_session.audio_path or not Path(expert_session.audio_path).exists():
        raise MissingAudioError(f"ExpertSession {session_id} has no recorded audio file")

    existing = db.exec(
        select(TranscriptSegment).where(TranscriptSegment.session_id == session_id)
    ).first()
    if expert_session.is_locked and existing is not None:
        raise SessionLockedError(
            f"ExpertSession {session_id} is locked and already has transcripts"
        )
    return expert_session


def create_transcription_job(db: Session, session_id: int) -> ProcessingJob:
    """Validate session and create a queued ASR ProcessingJob."""
    validate_session_for_transcription(db, session_id)
    job = ProcessingJob(
        job_type="asr",
        target_id=str(session_id),
        status="queued",
        progress=0.0,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def execute_transcription_job(
    db: Session,
    *,
    job_id: int,
    session_id: int,
    provider: TranscriptionProvider,
) -> ProcessingJob:
    """Execute an existing ASR ProcessingJob and persist aligned TranscriptSegments."""
    job = db.get(ProcessingJob, job_id)
    if job is None:
        raise LookupError(f"ProcessingJob {job_id} not found")

    job.status = "running"
    job.progress = 0.2
    job.updated_at = utcnow()
    db.add(job)
    db.commit()

    try:
        expert_session = validate_session_for_transcription(db, session_id)
        assert expert_session.audio_path is not None
        raw_segments = provider.transcribe(Path(expert_session.audio_path))
        playback_events = list(
            db.exec(
                select(PlaybackEvent)
                .where(PlaybackEvent.session_id == session_id)
                .order_by(PlaybackEvent.recording_ms)  # type: ignore[arg-type]
            ).all()
        )
        aligned = align_segments_to_video_time(
            session_id=session_id,
            raw_segments=raw_segments,
            playback_events=playback_events,
        )

        db.exec(delete(TranscriptSegment).where(TranscriptSegment.session_id == session_id))  # type: ignore[arg-type]
        db.add_all(aligned)
        job.status = "completed"
        job.progress = 1.0
        job.error_message = None
        job.updated_at = utcnow()
        db.add(job)
        db.commit()
        db.refresh(job)
        return job
    except Exception as exc:
        db.rollback()
        job = db.get(ProcessingJob, job_id) or job
        job.status = "failed"
        job.error_message = str(exc)
        job.updated_at = utcnow()
        db.add(job)
        db.commit()
        db.refresh(job)
        return job


def run_transcription_job(
    db: Session,
    *,
    session_id: int,
    provider: TranscriptionProvider,
) -> ProcessingJob:
    """Create and immediately execute a transcription job synchronously."""
    job = create_transcription_job(db, session_id)
    assert job.id is not None
    return execute_transcription_job(db, job_id=job.id, session_id=session_id, provider=provider)


def list_transcript_segments(db: Session, session_id: int) -> list[TranscriptSegment]:
    """Return aligned TranscriptSegments for a session ordered by start_video_s."""
    return list(
        db.exec(
            select(TranscriptSegment)
            .where(TranscriptSegment.session_id == session_id)
            .order_by(TranscriptSegment.start_video_s)  # type: ignore[arg-type]
        ).all()
    )


def append_transcript_segment(
    db: Session,
    *,
    session_id: int,
    start_video_s: float,
    end_video_s: float,
    start_rec_ms: int,
    end_rec_ms: int,
    text: str,
) -> TranscriptSegment:
    """Append a single live-captured TranscriptSegment to an unlocked session."""
    expert_session = db.get(ExpertSession, session_id)
    if expert_session is None:
        raise SessionNotFoundError(f"ExpertSession {session_id} not found")
    if expert_session.is_locked:
        raise SessionLockedError(f"ExpertSession {session_id} is finalized and locked")

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Transcript segment text cannot be empty")

    segment = TranscriptSegment(
        session_id=session_id,
        start_video_s=max(0.0, start_video_s),
        end_video_s=max(max(0.0, start_video_s), end_video_s),
        start_rec_ms=max(0, start_rec_ms),
        end_rec_ms=max(max(0, start_rec_ms), end_rec_ms),
        text=cleaned,
    )
    db.add(segment)
    db.commit()
    db.refresh(segment)
    return segment


def transcribe_audio_chunk(
    db: Session,
    *,
    session_id: int,
    audio_path: Path,
    provider: TranscriptionProvider,
    start_video_s: float,
    end_video_s: float,
    start_rec_ms: int,
) -> list[TranscriptSegment]:
    """Transcribe a short live audio chunk and persist aligned segments."""
    expert_session = db.get(ExpertSession, session_id)
    if expert_session is None:
        raise SessionNotFoundError(f"ExpertSession {session_id} not found")
    if expert_session.is_locked:
        raise SessionLockedError(f"ExpertSession {session_id} is finalized and locked")

    raw_segments = provider.transcribe(audio_path)
    if not raw_segments:
        return []

    created: list[TranscriptSegment] = []
    safe_start_v = max(0.0, start_video_s)
    safe_end_v = max(safe_start_v, end_video_s)
    for seg in raw_segments:
        text = seg.text.strip()
        if not text:
            continue
        seg_start_v = round(safe_start_v + (seg.start_rec_ms / 1000.0), 3)
        seg_end_v = round(
            max(seg_start_v, min(safe_end_v + 5.0, safe_start_v + (seg.end_rec_ms / 1000.0))), 3
        )
        row = TranscriptSegment(
            session_id=session_id,
            start_video_s=seg_start_v,
            end_video_s=seg_end_v,
            start_rec_ms=max(0, start_rec_ms + seg.start_rec_ms),
            end_rec_ms=max(0, start_rec_ms + seg.end_rec_ms),
            text=text,
        )
        db.add(row)
        created.append(row)

    if created:
        db.commit()
        for row in created:
            db.refresh(row)
    return created


def update_transcript_segment(
    db: Session,
    *,
    session_id: int,
    segment_id: int,
    text: str | None = None,
    start_video_s: float | None = None,
    end_video_s: float | None = None,
) -> TranscriptSegment:
    """Update text or timestamps of a TranscriptSegment on an unlocked session."""
    expert_session = db.get(ExpertSession, session_id)
    if expert_session is None:
        raise SessionNotFoundError(f"ExpertSession {session_id} not found")
    if expert_session.is_locked:
        raise SessionLockedError(f"ExpertSession {session_id} is finalized and locked")

    segment = db.get(TranscriptSegment, segment_id)
    if segment is None or segment.session_id != session_id:
        raise TranscriptSegmentNotFoundError(
            f"TranscriptSegment {segment_id} not found in session {session_id}"
        )

    if text is not None:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Transcript segment text cannot be empty")
        if cleaned != segment.text:
            segment.text = cleaned
            segment.words_json = None

    new_start = segment.start_video_s if start_video_s is None else float(start_video_s)
    new_end = segment.end_video_s if end_video_s is None else float(end_video_s)
    if new_start < 0.0 or new_end < 0.0:
        raise ValueError("Timestamps must be >= 0.0")
    if new_end < new_start:
        raise ValueError("end_video_s must be greater than or equal to start_video_s")

    segment.start_video_s = new_start
    segment.end_video_s = new_end
    db.add(segment)
    db.commit()
    db.refresh(segment)
    return segment


def delete_transcript_segment(
    db: Session,
    *,
    session_id: int,
    segment_id: int,
) -> None:
    """Delete a TranscriptSegment from an unlocked session."""
    expert_session = db.get(ExpertSession, session_id)
    if expert_session is None:
        raise SessionNotFoundError(f"ExpertSession {session_id} not found")
    if expert_session.is_locked:
        raise SessionLockedError(f"ExpertSession {session_id} is finalized and locked")

    segment = db.get(TranscriptSegment, segment_id)
    if segment is None or segment.session_id != session_id:
        raise TranscriptSegmentNotFoundError(
            f"TranscriptSegment {segment_id} not found in session {session_id}"
        )

    db.delete(segment)
    db.commit()


def list_processing_jobs(db: Session, target_id: str | None = None) -> list[ProcessingJob]:
    """List ProcessingJobs newest first, optionally filtered by target_id."""
    stmt = select(ProcessingJob).order_by(ProcessingJob.id.desc())  # type: ignore[union-attr]
    if target_id is not None:
        stmt = stmt.where(ProcessingJob.target_id == target_id)
    return list(db.exec(stmt).all())
