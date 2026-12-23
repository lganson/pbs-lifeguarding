from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlmodel import Session

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import ProcessingJob, TranscriptSegment
from pbs_lifeguarding.providers.transcription import (
    TranscriptionProvider,
    get_transcription_provider,
)
from pbs_lifeguarding.services.sessions import SessionLockedError, SessionNotFoundError
from pbs_lifeguarding.services.transcription import (
    MissingAudioError,
    TranscriptSegmentNotFoundError,
    append_transcript_segment,
    create_transcription_job,
    delete_transcript_segment,
    execute_transcription_job,
    list_processing_jobs,
    list_transcript_segments,
    transcribe_audio_chunk,
    update_transcript_segment,
)

router = APIRouter(tags=["transcription"])


class LiveTranscriptCreateRequest(BaseModel):
    start_video_s: float = Field(ge=0.0)
    end_video_s: float = Field(ge=0.0)
    start_rec_ms: int = Field(ge=0)
    end_rec_ms: int = Field(ge=0)
    text: str

    @field_validator("text")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Transcript text cannot be empty")
        return cleaned


class TranscriptSegmentPatchRequest(BaseModel):
    text: str | None = None
    start_video_s: float | None = Field(default=None, ge=0.0)
    end_video_s: float | None = Field(default=None, ge=0.0)

    @field_validator("text")
    @classmethod
    def _validate_non_empty_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Transcript text cannot be empty")
        return cleaned

    @model_validator(mode="after")
    def _validate_time_range(self) -> TranscriptSegmentPatchRequest:
        if (
            self.start_video_s is not None
            and self.end_video_s is not None
            and self.end_video_s < self.start_video_s
        ):
            raise ValueError("end_video_s must be greater than or equal to start_video_s")
        return self


def _get_settings(request: Request) -> AppSettings:
    settings: AppSettings = request.app.state.settings
    return settings


def _get_engine(request: Request):  # type: ignore[no-untyped-def]
    return request.app.state.engine


def _resolve_provider(request: Request) -> TranscriptionProvider:
    injected: TranscriptionProvider | None = getattr(
        request.app.state, "transcription_provider", None
    )
    if injected is not None:
        return injected
    return get_transcription_provider(_get_settings(request))


def _run_bg_transcription(
    engine: object,
    job_id: int,
    session_id: int,
    provider: TranscriptionProvider,
) -> None:
    with Session(engine) as db:  # type: ignore[arg-type]
        execute_transcription_job(db, job_id=job_id, session_id=session_id, provider=provider)


@router.post(
    "/api/sessions/{session_id}/transcribe",
    response_model=ProcessingJob,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_transcription(
    session_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    sync: bool = False,
) -> ProcessingJob:
    """Queue (or synchronously run with ?sync=true) ASR transcription for a session."""
    engine = _get_engine(request)
    provider = _resolve_provider(request)

    with Session(engine) as db:
        try:
            job = create_transcription_job(db, session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except MissingAudioError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except SessionLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

        assert job.id is not None
        if sync:
            return execute_transcription_job(
                db, job_id=job.id, session_id=session_id, provider=provider
            )

        background_tasks.add_task(_run_bg_transcription, engine, job.id, session_id, provider)
        return job


@router.get(
    "/api/sessions/{session_id}/transcripts",
    response_model=list[TranscriptSegment],
)
def get_session_transcripts(session_id: int, request: Request) -> list[TranscriptSegment]:
    """Retrieve aligned transcript segments for a session."""
    with Session(_get_engine(request)) as db:
        return list_transcript_segments(db, session_id)


@router.post(
    "/api/sessions/{session_id}/transcripts",
    response_model=TranscriptSegment,
    status_code=status.HTTP_201_CREATED,
)
def post_live_transcript(
    session_id: int,
    payload: LiveTranscriptCreateRequest,
    request: Request,
) -> TranscriptSegment:
    """Append a finalized live-speech transcript segment to an unlocked session."""
    with Session(_get_engine(request)) as db:
        try:
            return append_transcript_segment(
                db,
                session_id=session_id,
                start_video_s=payload.start_video_s,
                end_video_s=payload.end_video_s,
                start_rec_ms=payload.start_rec_ms,
                end_rec_ms=payload.end_rec_ms,
                text=payload.text,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except SessionLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.patch(
    "/api/sessions/{session_id}/transcripts/{segment_id}",
    response_model=TranscriptSegment,
)
def patch_transcript_segment(
    session_id: int,
    segment_id: int,
    payload: TranscriptSegmentPatchRequest,
    request: Request,
) -> TranscriptSegment:
    """Edit text or timestamps of a TranscriptSegment on an unlocked session."""
    with Session(_get_engine(request)) as db:
        try:
            return update_transcript_segment(
                db,
                session_id=session_id,
                segment_id=segment_id,
                text=payload.text,
                start_video_s=payload.start_video_s,
                end_video_s=payload.end_video_s,
            )
        except (SessionNotFoundError, TranscriptSegmentNotFoundError) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except SessionLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.delete(
    "/api/sessions/{session_id}/transcripts/{segment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def remove_transcript_segment(
    session_id: int,
    segment_id: int,
    request: Request,
) -> Response:
    """Delete a TranscriptSegment from an unlocked session."""
    with Session(_get_engine(request)) as db:
        try:
            delete_transcript_segment(db, session_id=session_id, segment_id=segment_id)
        except (SessionNotFoundError, TranscriptSegmentNotFoundError) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except SessionLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/api/sessions/{session_id}/transcribe-chunk",
    response_model=list[TranscriptSegment],
    status_code=status.HTTP_201_CREATED,
)
def post_transcribe_chunk(
    session_id: int,
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    start_video_s: float = Form(0.0),  # noqa: B008
    end_video_s: float = Form(0.0),  # noqa: B008
    start_rec_ms: int = Form(0),  # noqa: B008
) -> list[TranscriptSegment]:
    """Transcribe a short live audio chunk via configured ASR provider."""
    provider = _resolve_provider(request)
    suffix = Path(file.filename or "chunk.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        shutil.copyfileobj(file.file, tmp)

    try:
        with Session(_get_engine(request)) as db:
            return transcribe_audio_chunk(
                db,
                session_id=session_id,
                audio_path=tmp_path,
                provider=provider,
                start_video_s=start_video_s,
                end_video_s=end_video_s,
                start_rec_ms=start_rec_ms,
            )
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SessionLockedError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@router.get("/api/jobs", response_model=list[ProcessingJob])
def get_jobs(request: Request, target_id: str | None = None) -> list[ProcessingJob]:
    """List background processing jobs."""
    with Session(_get_engine(request)) as db:
        return list_processing_jobs(db, target_id=target_id)


@router.get("/api/jobs/{job_id}", response_model=ProcessingJob)
def get_job(job_id: int, request: Request) -> ProcessingJob:
    """Get status of a single ProcessingJob."""
    with Session(_get_engine(request)) as db:
        job = db.get(ProcessingJob, job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return job
