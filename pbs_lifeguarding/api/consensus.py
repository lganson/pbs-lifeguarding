from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field
from sqlmodel import Session

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import CanonicalEvent
from pbs_lifeguarding.providers.consensus import ConsensusProvider, get_consensus_provider
from pbs_lifeguarding.services.consensus import (
    EventLockedError,
    EventNotFoundError,
    VideoMissingError,
    delete_canonical_event,
    generate_consensus_events,
    get_video_consensus_summary,
    lock_canonical_event,
    merge_canonical_events,
    split_canonical_event,
    update_canonical_event,
)

router = APIRouter(tags=["consensus"])


class EventPatchRequest(BaseModel):
    canonical_label: str | None = None
    category: str | None = None
    start_time_s: float | None = Field(default=None, ge=0.0)
    end_time_s: float | None = Field(default=None, ge=0.0)


class EventMergeRequest(BaseModel):
    event_ids: list[int] = Field(min_length=2)
    canonical_label: str | None = None


class EventSplitRequest(BaseModel):
    split_time_s: float = Field(ge=0.0)


def _get_settings(request: Request) -> AppSettings:
    settings: AppSettings = request.app.state.settings
    return settings


def _get_engine(request: Request):  # type: ignore[no-untyped-def]
    return request.app.state.engine


def _resolve_provider(request: Request, *, time_gap_s: float = 4.0) -> ConsensusProvider:
    injected: ConsensusProvider | None = getattr(request.app.state, "consensus_provider", None)
    if injected is not None:
        return injected
    return get_consensus_provider(_get_settings(request), time_gap_s=time_gap_s)


@router.post("/api/videos/{video_id}/consensus/run")
def run_consensus(
    video_id: int,
    request: Request,
    time_gap_s: float = Query(default=4.0, ge=0.0, le=60.0),
) -> dict[str, object]:
    """Run consensus clustering across all expert sessions for a video."""
    provider = _resolve_provider(request, time_gap_s=time_gap_s)
    with Session(_get_engine(request)) as db:
        try:
            generate_consensus_events(db, video_id=video_id, provider=provider)
            return get_video_consensus_summary(db, video_id)
        except VideoMissingError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/api/videos/{video_id}/consensus")
def get_consensus(video_id: int, request: Request) -> dict[str, object]:
    """Retrieve canonical events, study IRR metrics, and expert timelines."""
    with Session(_get_engine(request)) as db:
        try:
            return get_video_consensus_summary(db, video_id)
        except VideoMissingError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.patch("/api/events/{event_id}", response_model=CanonicalEvent)
def patch_event(event_id: int, payload: EventPatchRequest, request: Request) -> CanonicalEvent:
    """Update an unlocked CanonicalEvent."""
    with Session(_get_engine(request)) as db:
        try:
            return update_canonical_event(
                db,
                event_id=event_id,
                canonical_label=payload.canonical_label,
                category=payload.category,
                start_time_s=payload.start_time_s,
                end_time_s=payload.end_time_s,
            )
        except EventNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except EventLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/api/events/merge", response_model=CanonicalEvent)
def merge_events(payload: EventMergeRequest, request: Request) -> CanonicalEvent:
    """Merge 2+ unlocked CanonicalEvents into one."""
    with Session(_get_engine(request)) as db:
        try:
            return merge_canonical_events(
                db,
                event_ids=payload.event_ids,
                canonical_label=payload.canonical_label,
            )
        except EventNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except EventLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/api/events/{event_id}/split", response_model=list[CanonicalEvent])
def split_event(
    event_id: int, payload: EventSplitRequest, request: Request
) -> list[CanonicalEvent]:
    """Split an unlocked CanonicalEvent at split_time_s."""
    with Session(_get_engine(request)) as db:
        try:
            return split_canonical_event(db, event_id=event_id, split_time_s=payload.split_time_s)
        except EventNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except EventLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/api/events/{event_id}/lock", response_model=CanonicalEvent)
def lock_event(event_id: int, request: Request) -> CanonicalEvent:
    """Lock a CanonicalEvent to make it immutable."""
    with Session(_get_engine(request)) as db:
        try:
            return lock_canonical_event(db, event_id)
        except EventNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/api/events/{event_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_event(event_id: int, request: Request) -> Response:
    """Delete an unlocked CanonicalEvent."""
    with Session(_get_engine(request)) as db:
        try:
            delete_canonical_event(db, event_id)
        except EventNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except EventLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
