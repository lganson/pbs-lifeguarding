from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile, status
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import ClickMarker, ExpertSession
from pbs_lifeguarding.services.sessions import (
    SessionLockedError,
    SessionNotFoundError,
    VideoNotFoundError,
    add_click_marker,
    add_playback_events,
    create_expert_session,
    delete_click_marker,
    delete_expert_session,
    finalize_expert_session,
    list_click_markers,
    save_session_audio,
    update_click_marker,
)

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


class SessionCreateRequest(BaseModel):
    video_id: int
    expert_name: str = Field(min_length=1, max_length=120)
    allow_pause: bool = True
    allow_rewind: bool = True
    allow_scrub: bool = True


class ClickMarkerCreateRequest(BaseModel):
    x_norm: float = Field(ge=0.0, le=1.0)
    y_norm: float = Field(ge=0.0, le=1.0)
    video_time_s: float = Field(ge=0.0)
    recording_ms: int = Field(ge=0)
    note: str = ""


class ClickMarkerPatchRequest(BaseModel):
    note: str = Field(max_length=500)


class PlaybackEventItem(BaseModel):
    recording_ms: int = Field(ge=0)
    video_time_s: float = Field(ge=0.0)
    state: Literal["playing", "paused", "seeking", "ended"]


class TelemetryBatchRequest(BaseModel):
    events: list[PlaybackEventItem]


def _get_settings(request: Request) -> AppSettings:
    settings: AppSettings = request.app.state.settings
    return settings


def _get_engine(request: Request):  # type: ignore[no-untyped-def]
    return request.app.state.engine


@router.get("", response_model=list[ExpertSession])
def list_sessions(request: Request, video_id: int | None = None) -> list[ExpertSession]:
    """List expert annotation sessions, optionally filtered by video_id."""
    with Session(_get_engine(request)) as db:
        stmt = select(ExpertSession).order_by(ExpertSession.id.desc())  # type: ignore[union-attr]
        if video_id is not None:
            stmt = stmt.where(ExpertSession.video_id == video_id)
        return list(db.exec(stmt).all())


@router.post("", response_model=ExpertSession, status_code=status.HTTP_201_CREATED)
def create_session(payload: SessionCreateRequest, request: Request) -> ExpertSession:
    """Create a new ExpertSession for a Video."""
    with Session(_get_engine(request)) as db:
        try:
            return create_expert_session(
                db,
                video_id=payload.video_id,
                expert_name=payload.expert_name,
                allow_pause=payload.allow_pause,
                allow_rewind=payload.allow_rewind,
                allow_scrub=payload.allow_scrub,
            )
        except VideoNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{session_id}/clicks", response_model=list[ClickMarker])
def get_clicks(session_id: int, request: Request) -> list[ClickMarker]:
    """List click markers for a session."""
    with Session(_get_engine(request)) as db:
        return list_click_markers(db, session_id)


@router.post(
    "/{session_id}/clicks",
    response_model=ClickMarker,
    status_code=status.HTTP_201_CREATED,
)
def post_click(
    session_id: int,
    payload: ClickMarkerCreateRequest,
    request: Request,
) -> ClickMarker:
    """Create a normalized [0, 1] spatial click marker."""
    with Session(_get_engine(request)) as db:
        try:
            return add_click_marker(
                db,
                session_id=session_id,
                x_norm=payload.x_norm,
                y_norm=payload.y_norm,
                video_time_s=payload.video_time_s,
                recording_ms=payload.recording_ms,
                note=payload.note,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except SessionLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.patch("/{session_id}/clicks/{click_id}", response_model=ClickMarker)
def patch_click(
    session_id: int,
    click_id: int,
    payload: ClickMarkerPatchRequest,
    request: Request,
) -> ClickMarker:
    """Update a click marker note while session is unlocked."""
    with Session(_get_engine(request)) as db:
        try:
            return update_click_marker(
                db, session_id=session_id, click_id=click_id, note=payload.note
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except SessionLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.delete("/{session_id}/clicks/{click_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_click(session_id: int, click_id: int, request: Request) -> Response:
    """Delete a click marker while session is unlocked."""
    with Session(_get_engine(request)) as db:
        try:
            delete_click_marker(db, session_id=session_id, click_id=click_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except SessionLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{session_id}/telemetry", status_code=status.HTTP_201_CREATED)
def post_telemetry(
    session_id: int,
    payload: TelemetryBatchRequest,
    request: Request,
) -> dict[str, int]:
    """Batch-insert playback telemetry events."""
    with Session(_get_engine(request)) as db:
        try:
            inserted = add_playback_events(
                db,
                session_id=session_id,
                events_payload=[
                    (item.recording_ms, item.video_time_s, item.state) for item in payload.events
                ],
            )
            return {"inserted": inserted}
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except SessionLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/{session_id}/audio", response_model=ExpertSession)
def upload_audio(
    session_id: int,
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
) -> ExpertSession:
    """Upload recorded mic audio for a session."""
    settings = _get_settings(request)
    with Session(_get_engine(request)) as db:
        try:
            return save_session_audio(
                db,
                settings,
                session_id=session_id,
                filename=file.filename or "audio.webm",
                file_stream=file.file,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except SessionLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/{session_id}/finalize", response_model=ExpertSession)
def finalize_session(session_id: int, request: Request) -> ExpertSession:
    """Finalize and lock an ExpertSession."""
    with Session(_get_engine(request)) as db:
        try:
            return finalize_expert_session(db, session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_session(session_id: int, request: Request) -> Response:
    """Delete an unlocked ExpertSession and its associated markers, telemetry, and audio."""
    settings = _get_settings(request)
    with Session(_get_engine(request)) as db:
        try:
            delete_expert_session(db, settings, session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except SessionLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
