from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, status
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
    create_transcription_job,
    execute_transcription_job,
    list_processing_jobs,
    list_transcript_segments,
)

router = APIRouter(tags=["transcription"])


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
