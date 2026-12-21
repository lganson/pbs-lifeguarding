from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import av
import imageio_ffmpeg
from sqlmodel import Session, select

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import Video


@dataclass(frozen=True)
class VideoMetadata:
    """Probed video stream metadata."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    is_vfr: bool


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(file_path: Path) -> VideoMetadata:
    """Inspect video dimensions, fps, frame count, duration, and VFR status via PyAV."""
    try:
        container_ctx = av.open(str(file_path))
    except av.error.FFmpegError as exc:
        raise ValueError(f"Invalid or unreadable video file {file_path.name}: {exc}") from exc

    with container_ctx as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {file_path}")
        stream = container.streams.video[0]
        width = int(stream.codec_context.width or 0)
        height = int(stream.codec_context.height or 0)
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions ({width}x{height}) in {file_path}")

        avg_rate = float(stream.average_rate) if stream.average_rate else 0.0
        guessed_rate = float(stream.guessed_rate) if stream.guessed_rate else 0.0
        fps = avg_rate or guessed_rate or 30.0
        is_vfr = (
            avg_rate > 0.0
            and guessed_rate > 0.0
            and abs(avg_rate - guessed_rate) / max(avg_rate, guessed_rate) > 0.02
        )

        frame_count = int(stream.frames or 0)
        duration_s = 0.0
        if stream.duration is not None and stream.time_base is not None:
            duration_s = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration_s = float(container.duration / av.time_base)

        if frame_count <= 0:
            frame_count = sum(1 for _ in container.decode(video=0))
        if duration_s <= 0.0 and frame_count > 0 and fps > 0.0:
            duration_s = frame_count / fps

    return VideoMetadata(
        width=width,
        height=height,
        fps=round(fps, 4),
        frame_count=frame_count,
        duration_s=round(duration_s, 4),
        is_vfr=is_vfr,
    )


def normalize_to_cfr(source_path: Path, dest_path: Path, target_fps: float) -> Path:
    """Transcode a video to constant-frame-rate H.264 MP4 using bundled ffmpeg."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(source_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-fps_mode",
        "cfr",
        "-r",
        f"{target_fps:.4f}",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        str(dest_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg CFR normalization failed: {result.stderr[-500:]}")
    return dest_path


def ingest_video(
    session: Session,
    settings: AppSettings,
    source_path: Path,
    original_filename: str,
    *,
    normalize_cfr: bool = False,
) -> tuple[Video, bool]:
    """Ingest a video into immutable raw storage and create/return its Video record."""
    settings.ensure_dirs()
    sha256 = compute_sha256(source_path)

    existing = session.exec(select(Video).where(Video.sha256 == sha256)).first()
    if existing is not None:
        return existing, False

    meta = probe_video(source_path)

    suffix = Path(original_filename).suffix.lower() or ".mp4"
    raw_dest = settings.raw_dir / f"{sha256}{suffix}"
    created_raw = False
    if not raw_dest.exists():
        shutil.copy2(source_path, raw_dest)
        created_raw = True

    processed_path_str: str | None = None
    is_cfr_normalized = False

    try:
        if normalize_cfr or meta.is_vfr:
            cfr_dest = settings.processed_dir / f"{sha256}_cfr.mp4"
            normalize_to_cfr(raw_dest, cfr_dest, target_fps=meta.fps)
            meta = probe_video(cfr_dest)
            processed_path_str = str(cfr_dest)
            is_cfr_normalized = True
    except Exception:
        if created_raw:
            raw_dest.unlink(missing_ok=True)
        raise

    video = Video(
        filename=original_filename,
        sha256=sha256,
        raw_path=str(raw_dest),
        processed_path=processed_path_str,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        frame_count=meta.frame_count,
        duration_s=meta.duration_s,
        is_vfr=meta.is_vfr,
        is_cfr_normalized=is_cfr_normalized,
    )
    session.add(video)
    session.commit()
    session.refresh(video)
    return video, True
