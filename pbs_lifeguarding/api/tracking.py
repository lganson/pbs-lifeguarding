from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlmodel import Session

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import Track, TrackKeyframe
from pbs_lifeguarding.providers.grounding import GroundingProvider, get_grounding_provider
from pbs_lifeguarding.providers.tracking import (
    TrackingProvider,
    TrackSeedPoint,
    get_preset_sample_fps,
    get_tracking_provider,
)
from pbs_lifeguarding.services.tracking import (
    EventTrackMismatchError,
    TrackKeyframeNotFoundError,
    TrackLockedError,
    TrackNotFoundError,
    TrackQcSummary,
    VideoTrackMissingError,
    analyze_track_qc,
    batch_auto_track_video,
    create_track_for_event,
    delete_track,
    delete_track_keyframe,
    get_track_with_keyframes,
    list_video_tracks,
    repropagate_track_with_corrections,
    retrack_from_keyframes,
    upsert_track_keyframe,
)

router = APIRouter(tags=["tracking"])


class ManualSeedBox(BaseModel):
    x_norm: float = Field(ge=0.0, le=1.0)
    y_norm: float = Field(ge=0.0, le=1.0)
    w_norm: float = Field(gt=0.0, le=1.0)
    h_norm: float = Field(gt=0.0, le=1.0)
    frame_idx: int = Field(ge=0)


class GenerateTrackRequest(BaseModel):
    event_id: int | None = None
    label: str | None = None
    manual_seed: ManualSeedBox | None = None
    full_video: bool = True
    lead_in_s: float = Field(default=5.0, ge=0.0)
    lead_out_s: float = Field(default=5.0, ge=0.0)


class CorrectionPointItem(BaseModel):
    frame_idx: int = Field(ge=0)
    x_norm: float = Field(ge=0.0, le=1.0)
    y_norm: float = Field(ge=0.0, le=1.0)
    label: int = Field(default=1, ge=0, le=1)


class CorrectTrackRequest(BaseModel):
    points: list[CorrectionPointItem] = Field(min_length=1)


class TrackDetailResponse(BaseModel):
    track: Track
    keyframes: list[TrackKeyframe]


class TrackKeyframeUpsertRequest(BaseModel):
    x_norm: float = Field(ge=0.0, le=1.0)
    y_norm: float = Field(ge=0.0, le=1.0)
    w_norm: float = Field(gt=0.0, le=1.0)
    h_norm: float = Field(gt=0.0, le=1.0)
    visible: bool = True


class BatchAutoTrackRequest(BaseModel):
    lead_in_s: float = Field(default=5.0, ge=0.0)
    lead_out_s: float = Field(default=5.0, ge=0.0)
    provider: Literal["interpolated", "opencv-csrt", "sam2"] | None = None


class BatchAutoTrackResponse(BaseModel):
    created_count: int
    tracks: list[Track]


def _get_settings(request: Request) -> AppSettings:
    settings: AppSettings = request.app.state.settings
    return settings


def _get_engine(request: Request):  # type: ignore[no-untyped-def]
    return request.app.state.engine


def _resolve_grounding(request: Request) -> GroundingProvider:
    injected: GroundingProvider | None = getattr(request.app.state, "grounding_provider", None)
    return injected if injected is not None else get_grounding_provider(_get_settings(request))


def _resolve_tracking(request: Request, *, provider: str | None = None) -> TrackingProvider:
    injected: TrackingProvider | None = getattr(request.app.state, "tracking_provider", None)
    if injected is not None and provider is None:
        return injected
    return get_tracking_provider(_get_settings(request), override=provider)


@router.post(
    "/api/videos/{video_id}/tracks/generate",
    response_model=TrackDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
def generate_track(
    video_id: int, payload: GenerateTrackRequest, request: Request
) -> TrackDetailResponse:
    """Seed and bi-directionally track an object for a video/event."""
    settings = _get_settings(request)
    grounding = _resolve_grounding(request)
    tracking = _resolve_tracking(request)
    manual = (
        (
            payload.manual_seed.x_norm,
            payload.manual_seed.y_norm,
            payload.manual_seed.w_norm,
            payload.manual_seed.h_norm,
            payload.manual_seed.frame_idx,
        )
        if payload.manual_seed is not None
        else None
    )
    with Session(_get_engine(request)) as db:
        try:
            track, keyframes = create_track_for_event(
                db,
                video_id=video_id,
                grounding_provider=grounding,
                tracking_provider=tracking,
                event_id=payload.event_id,
                label=payload.label,
                manual_seed=manual,
                full_video=payload.full_video,
                lead_in_s=payload.lead_in_s,
                lead_out_s=payload.lead_out_s,
                sample_fps=get_preset_sample_fps(settings),
            )
            return TrackDetailResponse(track=track, keyframes=keyframes)
        except VideoTrackMissingError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except EventTrackMismatchError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/api/videos/{video_id}/tracks/auto-batch",
    response_model=BatchAutoTrackResponse,
    status_code=status.HTTP_201_CREATED,
)
def auto_batch_tracks(
    video_id: int,
    payload: BatchAutoTrackRequest,
    request: Request,
) -> BatchAutoTrackResponse:
    """Auto-track all untracked CanonicalEvents on a video."""
    settings = _get_settings(request)
    grounding = _resolve_grounding(request)
    tracking = _resolve_tracking(request, provider=payload.provider)
    with Session(_get_engine(request)) as db:
        try:
            tracks = batch_auto_track_video(
                db,
                video_id=video_id,
                grounding_provider=grounding,
                tracking_provider=tracking,
                lead_in_s=payload.lead_in_s,
                lead_out_s=payload.lead_out_s,
                sample_fps=get_preset_sample_fps(settings),
            )
            return BatchAutoTrackResponse(created_count=len(tracks), tracks=tracks)
        except VideoTrackMissingError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc


@router.get("/api/videos/{video_id}/tracks", response_model=list[Track])
def get_video_tracks(video_id: int, request: Request) -> list[Track]:
    """List all tracks for a video."""
    with Session(_get_engine(request)) as db:
        return list_video_tracks(db, video_id)


@router.get("/api/tracks/{track_id}", response_model=TrackDetailResponse)
def get_track(track_id: int, request: Request) -> TrackDetailResponse:
    """Retrieve a single Track with its ordered TrackKeyframes."""
    with Session(_get_engine(request)) as db:
        try:
            track, keyframes = get_track_with_keyframes(db, track_id)
            return TrackDetailResponse(track=track, keyframes=keyframes)
        except TrackNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/api/tracks/{track_id}/qc", response_model=TrackQcSummary)
def get_track_qc(track_id: int, request: Request) -> TrackQcSummary:
    """Return exception-only QC status and suspect frames for a track."""
    with Session(_get_engine(request)) as db:
        try:
            _, keyframes = get_track_with_keyframes(db, track_id)
            return analyze_track_qc(keyframes)
        except TrackNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/api/tracks/{track_id}/correct", response_model=TrackDetailResponse)
def correct_track(
    track_id: int, payload: CorrectTrackRequest, request: Request
) -> TrackDetailResponse:
    """Re-propagate a Track using positive/negative correction points."""
    settings = _get_settings(request)
    tracking = _resolve_tracking(request)
    points = [
        TrackSeedPoint(frame_idx=p.frame_idx, x_norm=p.x_norm, y_norm=p.y_norm, label=p.label)
        for p in payload.points
    ]
    with Session(_get_engine(request)) as db:
        try:
            track, keyframes = repropagate_track_with_corrections(
                db,
                track_id=track_id,
                tracking_provider=tracking,
                correction_points=points,
                sample_fps=get_preset_sample_fps(settings),
            )
            return TrackDetailResponse(track=track, keyframes=keyframes)
        except (TrackNotFoundError, VideoTrackMissingError) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/api/tracks/{track_id}/retrack", response_model=TrackDetailResponse)
def retrack_track(
    track_id: int,
    request: Request,
    provider: Literal["interpolated", "opencv-csrt", "sam2"] | None = None,
) -> TrackDetailResponse:
    """Re-run tracking from all existing pinned keyframes."""
    settings = _get_settings(request)
    tracking = _resolve_tracking(request, provider=provider)
    with Session(_get_engine(request)) as db:
        try:
            track, keyframes = retrack_from_keyframes(
                db,
                track_id=track_id,
                tracking_provider=tracking,
                sample_fps=get_preset_sample_fps(settings),
            )
            return TrackDetailResponse(track=track, keyframes=keyframes)
        except (TrackNotFoundError, VideoTrackMissingError) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc


@router.delete("/api/tracks/{track_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_track(track_id: int, request: Request) -> Response:
    """Delete a Track and clear any CanonicalEvent.track_id references."""
    with Session(_get_engine(request)) as db:
        try:
            delete_track(db, track_id)
        except TrackNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except TrackLockedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.put("/api/tracks/{track_id}/keyframes/{frame_idx}", response_model=TrackKeyframe)
def put_track_keyframe(
    track_id: int,
    frame_idx: int,
    payload: TrackKeyframeUpsertRequest,
    request: Request,
) -> TrackKeyframe:
    """Insert or update a bounding-box keyframe at frame_idx."""
    with Session(_get_engine(request)) as db:
        try:
            return upsert_track_keyframe(
                db,
                track_id=track_id,
                frame_idx=frame_idx,
                x_norm=payload.x_norm,
                y_norm=payload.y_norm,
                w_norm=payload.w_norm,
                h_norm=payload.h_norm,
                visible=payload.visible,
            )
        except (TrackNotFoundError, VideoTrackMissingError) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete(
    "/api/tracks/{track_id}/keyframes/{frame_idx}", status_code=status.HTTP_204_NO_CONTENT
)
def remove_track_keyframe(track_id: int, frame_idx: int, request: Request) -> Response:
    """Delete a TrackKeyframe at frame_idx."""
    with Session(_get_engine(request)) as db:
        try:
            delete_track_keyframe(db, track_id=track_id, frame_idx=frame_idx)
        except (TrackNotFoundError, TrackKeyframeNotFoundError) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
