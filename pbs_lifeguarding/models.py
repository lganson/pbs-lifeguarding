from __future__ import annotations

from datetime import UTC, datetime

from sqlmodel import Field, SQLModel


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Video(SQLModel, table=True):
    """Ingested video asset with immutable raw file reference."""

    __tablename__ = "videos"

    id: int | None = Field(default=None, primary_key=True)
    filename: str = Field(index=True)
    sha256: str = Field(unique=True, index=True, max_length=64)
    raw_path: str
    processed_path: str | None = None
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0.0)
    frame_count: int = Field(ge=0)
    duration_s: float = Field(ge=0.0)
    is_vfr: bool = False
    is_cfr_normalized: bool = False
    created_at: datetime = Field(default_factory=utcnow)


class ExpertSession(SQLModel, table=True):
    """Single expert's live annotation session for a video."""

    __tablename__ = "expert_sessions"

    id: int | None = Field(default=None, primary_key=True)
    video_id: int = Field(foreign_key="videos.id", index=True)
    expert_name: str = Field(min_length=1, index=True)
    allow_pause: bool = True
    allow_rewind: bool = True
    allow_scrub: bool = True
    audio_path: str | None = None
    is_locked: bool = False
    created_at: datetime = Field(default_factory=utcnow)
    finalized_at: datetime | None = None


class TranscriptSegment(SQLModel, table=True):
    """Aligned transcript segment mapped from recording time to video time."""

    __tablename__ = "transcript_segments"

    id: int | None = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="expert_sessions.id", index=True)
    start_video_s: float = Field(ge=0.0)
    end_video_s: float = Field(ge=0.0)
    start_rec_ms: int = Field(ge=0)
    end_rec_ms: int = Field(ge=0)
    text: str
    words_json: str | None = None


class ClickMarker(SQLModel, table=True):
    """Normalized [0, 1] top-left spatial click recorded on a video frame."""

    __tablename__ = "click_markers"

    id: int | None = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="expert_sessions.id", index=True)
    x_norm: float = Field(ge=0.0, le=1.0)
    y_norm: float = Field(ge=0.0, le=1.0)
    video_time_s: float = Field(ge=0.0)
    recording_ms: int = Field(ge=0)
    note: str = ""
    created_at: datetime = Field(default_factory=utcnow)


class PlaybackEvent(SQLModel, table=True):
    """Playback telemetry event for mapping audio recording_ms to video_time_s."""

    __tablename__ = "playback_events"

    id: int | None = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="expert_sessions.id", index=True)
    recording_ms: int = Field(ge=0, index=True)
    video_time_s: float = Field(ge=0.0)
    state: str = Field(max_length=32)


class Track(SQLModel, table=True):
    """Tracked object trajectory across video frames."""

    __tablename__ = "tracks"

    id: int | None = Field(default=None, primary_key=True)
    video_id: int = Field(foreign_key="videos.id", index=True)
    label: str
    seed_source: str = "manual"
    tracker_model: str = "sam2.1_hiera_small"
    created_at: datetime = Field(default_factory=utcnow)


class TrackKeyframe(SQLModel, table=True):
    """Normalized [0, 1] top-left bounding box at a specific frame/timestamp."""

    __tablename__ = "track_keyframes"

    id: int | None = Field(default=None, primary_key=True)
    track_id: int = Field(foreign_key="tracks.id", index=True)
    frame_idx: int = Field(ge=0, index=True)
    video_time_s: float = Field(ge=0.0)
    x_norm: float = Field(ge=0.0, le=1.0)
    y_norm: float = Field(ge=0.0, le=1.0)
    w_norm: float = Field(ge=0.0, le=1.0)
    h_norm: float = Field(ge=0.0, le=1.0)
    visible: bool = True
    is_manual: bool = False


class CanonicalEvent(SQLModel, table=True):
    """Consensus event combining multiple expert mentions."""

    __tablename__ = "canonical_events"

    id: int | None = Field(default=None, primary_key=True)
    video_id: int = Field(foreign_key="videos.id", index=True)
    track_id: int | None = Field(default=None, foreign_key="tracks.id", index=True)
    canonical_label: str
    category: str = "event"
    start_time_s: float = Field(ge=0.0)
    end_time_s: float = Field(ge=0.0)
    expert_count: int = Field(ge=0)
    total_experts: int = Field(ge=1)
    agreement_score: float = Field(ge=0.0, le=1.0)
    is_locked: bool = False


class ProcessingJob(SQLModel, table=True):
    """Background AI/media processing job record."""

    __tablename__ = "processing_jobs"

    id: int | None = Field(default=None, primary_key=True)
    job_type: str = Field(index=True)
    target_id: str = Field(index=True)
    status: str = Field(default="queued", index=True)
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
