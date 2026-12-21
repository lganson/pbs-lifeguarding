from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from sqlmodel import Session, select

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import (
    CanonicalEvent,
    ClickMarker,
    ExpertSession,
    Track,
    TrackKeyframe,
    TranscriptSegment,
    Video,
)
from pbs_lifeguarding.services.irr import build_time_binned_matrix, compute_krippendorff_alpha


class ExportVideoNotFoundError(LookupError):
    """Raised when the target Video or its media file cannot be found."""


class ExportVideoInfo(BaseModel):
    filename: str
    sha256: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    coordinate_origin: Literal["top_left"] = "top_left"


class ExportStudyMetrics(BaseModel):
    num_experts: int
    krippendorff_alpha: float | None
    bin_size_s: float = 2.0


class ExportTrackKeyframe(BaseModel):
    frame: int
    t: float
    bbox: tuple[float, float, float, float]
    visible: bool = True


class ExportTrack(BaseModel):
    track_id: str
    label: str
    seed_source: str
    tracker_model: str
    keyframes: list[ExportTrackKeyframe]


class ExportEventAgreement(BaseModel):
    expert_count: int
    total_experts: int
    score: float


class ExportEventMention(BaseModel):
    expert_id: str
    t: float
    text: str
    click: tuple[float, float] | None = None


class ExportEvent(BaseModel):
    event_id: str
    track_id: str | None = None
    canonical_label: str
    category: str
    start_time_s: float
    end_time_s: float
    is_locked: bool
    agreement: ExportEventAgreement
    mentions: list[ExportEventMention] = Field(default_factory=list)


class PbsAnnotationPackage(BaseModel):
    """Versioned sidecar annotation schema (v1.0.0) for Unity VR experiments."""

    schema_version: Literal["1.0.0"] = "1.0.0"
    video: ExportVideoInfo
    study_metrics: ExportStudyMetrics
    tracks: list[ExportTrack]
    events: list[ExportEvent]


def build_annotation_package(db: Session, video_id: int) -> PbsAnnotationPackage:
    """Assemble and validate the full PbsAnnotationPackage for a Video."""
    video = db.get(Video, video_id)
    if video is None:
        raise ExportVideoNotFoundError(f"Video {video_id} not found")

    sessions = list(
        db.exec(
            select(ExpertSession)
            .where(ExpertSession.video_id == video_id)
            .order_by(ExpertSession.id)  # type: ignore[arg-type]
        ).all()
    )
    expert_intervals: list[list[tuple[float, float]]] = []
    session_segments: dict[int, list[TranscriptSegment]] = {}
    session_clicks: dict[int, list[ClickMarker]] = {}

    for sess in sessions:
        assert sess.id is not None
        segs = list(
            db.exec(select(TranscriptSegment).where(TranscriptSegment.session_id == sess.id)).all()
        )
        clicks = list(db.exec(select(ClickMarker).where(ClickMarker.session_id == sess.id)).all())
        session_segments[sess.id] = segs
        session_clicks[sess.id] = clicks
        if segs:
            expert_intervals.append([(s.start_video_s, s.end_video_s) for s in segs])
        else:
            expert_intervals.append([(c.video_time_s, c.video_time_s + 1.0) for c in clicks])

    matrix = build_time_binned_matrix(
        expert_intervals, duration_s=max(1.0, video.duration_s), bin_size_s=2.0
    )
    alpha = compute_krippendorff_alpha(matrix)

    tracks_db = list(
        db.exec(
            select(Track).where(Track.video_id == video_id).order_by(Track.id)  # type: ignore[arg-type]
        ).all()
    )
    export_tracks: list[ExportTrack] = []
    track_id_map: dict[int, str] = {}
    for trk in tracks_db:
        assert trk.id is not None
        ext_id = f"trk_{trk.id:02d}"
        track_id_map[trk.id] = ext_id
        kfs = list(
            db.exec(
                select(TrackKeyframe)
                .where(TrackKeyframe.track_id == trk.id)
                .order_by(TrackKeyframe.frame_idx)  # type: ignore[arg-type]
            ).all()
        )
        export_tracks.append(
            ExportTrack(
                track_id=ext_id,
                label=trk.label,
                seed_source=trk.seed_source,
                tracker_model=trk.tracker_model,
                keyframes=[
                    ExportTrackKeyframe(
                        frame=k.frame_idx,
                        t=k.video_time_s,
                        bbox=(k.x_norm, k.y_norm, k.w_norm, k.h_norm),
                        visible=k.visible,
                    )
                    for k in kfs
                ],
            )
        )

    events_db = list(
        db.exec(
            select(CanonicalEvent)
            .where(CanonicalEvent.video_id == video_id)
            .order_by(CanonicalEvent.start_time_s)  # type: ignore[arg-type]
        ).all()
    )
    export_events: list[ExportEvent] = []
    for ev in events_db:
        assert ev.id is not None
        mentions: list[ExportEventMention] = []
        for sess in sessions:
            assert sess.id is not None
            clicks = session_clicks.get(sess.id, [])
            for seg in session_segments.get(sess.id, []):
                if (
                    seg.start_video_s <= ev.end_time_s + 2.0
                    and seg.end_video_s >= ev.start_time_s - 2.0
                ):
                    near_click = next(
                        (
                            (c.x_norm, c.y_norm)
                            for c in clicks
                            if ev.start_time_s - 2.0 <= c.video_time_s <= ev.end_time_s + 2.0
                        ),
                        None,
                    )
                    mentions.append(
                        ExportEventMention(
                            expert_id=sess.expert_name,
                            t=seg.start_video_s,
                            text=seg.text,
                            click=near_click,
                        )
                    )
        export_events.append(
            ExportEvent(
                event_id=f"evt_{ev.id:02d}",
                track_id=track_id_map.get(ev.track_id) if ev.track_id is not None else None,
                canonical_label=ev.canonical_label,
                category=ev.category,
                start_time_s=ev.start_time_s,
                end_time_s=ev.end_time_s,
                is_locked=ev.is_locked,
                agreement=ExportEventAgreement(
                    expert_count=ev.expert_count,
                    total_experts=ev.total_experts,
                    score=ev.agreement_score,
                ),
                mentions=mentions,
            )
        )

    return PbsAnnotationPackage(
        video=ExportVideoInfo(
            filename=video.filename,
            sha256=video.sha256,
            width=video.width,
            height=video.height,
            fps=video.fps,
            frame_count=video.frame_count,
            duration_s=video.duration_s,
        ),
        study_metrics=ExportStudyMetrics(
            num_experts=len(sessions),
            krippendorff_alpha=alpha,
        ),
        tracks=export_tracks,
        events=export_events,
    )


def export_sidecar_json(db: Session, settings: AppSettings, video_id: int) -> Path:
    """Write validated <stem>.pbs.json sidecar file into settings.exports_dir."""
    settings.ensure_dirs()
    pkg = build_annotation_package(db, video_id)
    stem = Path(pkg.video.filename).stem or f"video_{video_id}"
    out_path = settings.exports_dir / f"{stem}_{video_id}.pbs.json"
    out_path.write_text(pkg.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_pbsv_bundle(db: Session, settings: AppSettings, video_id: int) -> Path:
    """Write a .pbsv ZIP bundle containing video.mp4, annotations.pbs.json, and manifest.json."""
    settings.ensure_dirs()
    video = db.get(Video, video_id)
    if video is None:
        raise ExportVideoNotFoundError(f"Video {video_id} not found")
    media_path = Path(video.processed_path or video.raw_path)
    if not media_path.exists():
        raise ExportVideoNotFoundError(f"Video media file missing for video {video_id}")

    pkg = build_annotation_package(db, video_id)
    json_bytes = pkg.model_dump_json(indent=2).encode("utf-8")
    video_bytes = media_path.read_bytes()

    manifest = {
        "schema_version": pkg.schema_version,
        "created_at": datetime.now(UTC).isoformat(),
        "source_filename": video.filename,
        "checksums": {
            "video.mp4": _sha256_bytes(video_bytes),
            "annotations.pbs.json": _sha256_bytes(json_bytes),
        },
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")

    stem = Path(video.filename).stem or f"video_{video_id}"
    bundle_path = settings.exports_dir / f"{stem}_{video_id}.pbsv"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("video.mp4", video_bytes)
        zf.writestr("annotations.pbs.json", json_bytes)
        zf.writestr("manifest.json", manifest_bytes)
    return bundle_path
