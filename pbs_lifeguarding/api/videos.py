from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlmodel import Session, select

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import Video
from pbs_lifeguarding.services.video_ingest import ingest_video

router = APIRouter(prefix="/api/videos", tags=["videos"])


def _get_settings(request: Request) -> AppSettings:
    settings: AppSettings = request.app.state.settings
    return settings


def _get_engine(request: Request):  # type: ignore[no-untyped-def]
    return request.app.state.engine


@router.get("", response_model=list[Video])
def list_videos(request: Request) -> list[Video]:
    """List all ingested videos ordered newest first."""
    with Session(_get_engine(request)) as session:
        return list(session.exec(select(Video).order_by(Video.id.desc())).all())  # type: ignore[union-attr]


@router.get("/{video_id}", response_model=Video)
def get_video(video_id: int, request: Request) -> Video:
    """Retrieve metadata for a single video."""
    with Session(_get_engine(request)) as session:
        video = session.get(Video, video_id)
        if video is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")
        return video


@router.post("/upload", response_model=Video, status_code=status.HTTP_201_CREATED)
def upload_video(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    normalize_cfr: bool = Form(False),  # noqa: B008
) -> Video:
    """Upload an MP4/MOV video, probe metadata, and optionally normalize to CFR."""
    settings = _get_settings(request)
    filename = file.filename or "upload.mp4"
    suffix = Path(filename).suffix or ".mp4"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        shutil.copyfileobj(file.file, tmp)

    try:
        with Session(_get_engine(request)) as session:
            video, _ = ingest_video(
                session=session,
                settings=settings,
                source_path=tmp_path,
                original_filename=filename,
                normalize_cfr=normalize_cfr,
            )
            return video
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@router.get("/{video_id}/stream")
def stream_video(video_id: int, request: Request) -> FileResponse:
    """Stream the processed CFR video if available, otherwise the immutable raw file."""
    with Session(_get_engine(request)) as session:
        video = session.get(Video, video_id)
        if video is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")

    target_path = Path(video.processed_path or video.raw_path)
    if not target_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Video media file missing"
        )
    return FileResponse(path=target_path, media_type="video/mp4", filename=video.filename)
