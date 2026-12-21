from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse
from sqlmodel import Session

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.services.export import (
    ExportVideoNotFoundError,
    build_annotation_package,
    export_pbsv_bundle,
)

router = APIRouter(tags=["export"])


def _get_settings(request: Request) -> AppSettings:
    settings: AppSettings = request.app.state.settings
    return settings


def _get_engine(request: Request):  # type: ignore[no-untyped-def]
    return request.app.state.engine


@router.get("/api/videos/{video_id}/export/json")
def download_sidecar_json(video_id: int, request: Request) -> JSONResponse:
    """Return the validated .pbs.json v1.0.0 sidecar annotation payload."""
    with Session(_get_engine(request)) as db:
        try:
            pkg = build_annotation_package(db, video_id)
            return JSONResponse(
                content=pkg.model_dump(mode="json"),
                headers={
                    "Content-Disposition": f'attachment; filename="video_{video_id}.pbs.json"'
                },
            )
        except ExportVideoNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/api/videos/{video_id}/export/bundle")
def download_pbsv_bundle(video_id: int, request: Request) -> FileResponse:
    """Generate and download a .pbsv ZIP bundle (video.mp4 + annotations.pbs.json + manifest)."""
    settings = _get_settings(request)
    with Session(_get_engine(request)) as db:
        try:
            bundle_path = export_pbsv_bundle(db, settings, video_id)
            return FileResponse(
                path=bundle_path,
                media_type="application/zip",
                filename=bundle_path.name,
            )
        except ExportVideoNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
