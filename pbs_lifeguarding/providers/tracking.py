from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pbs_lifeguarding.config import AppSettings


@dataclass(frozen=True)
class TrackSeedPoint:
    """Interactive positive (label=1) or negative (label=0) point prompt on a frame."""

    frame_idx: int
    x_norm: float
    y_norm: float
    label: int = 1


@dataclass(frozen=True)
class TrackedFrameBox:
    """Normalized [0, 1] top-left bounding box produced for a frame."""

    frame_idx: int
    video_time_s: float
    x_norm: float
    y_norm: float
    w_norm: float
    h_norm: float
    visible: bool = True


class TrackingProvider(Protocol):
    """Protocol for swappable bi-directional video object trackers (e.g. SAM 2.1)."""

    model_name: str

    def track_bidirectional(
        self,
        video_path: Path,
        *,
        fps: float,
        start_frame: int,
        end_frame: int,
        anchor_frame: int,
        anchor_box: tuple[float, float, float, float],
        correction_points: Sequence[TrackSeedPoint] = (),
        sample_fps: float = 10.0,
    ) -> list[TrackedFrameBox]:
        """Track object backward and forward from anchor_frame in [start_frame, end_frame]."""
        ...


_SAM2_PRESETS: dict[str, tuple[str, float]] = {
    "light": ("sam2.1_hiera_tiny", 6.0),
    "balanced": ("sam2.1_hiera_small", 12.0),
    "high-accuracy": ("sam2.1_hiera_large", 30.0),
}


def get_preset_sample_fps(settings: AppSettings) -> float:
    """Return configured sample_fps or hardware-preset default."""
    if settings.tracking_sample_fps is not None and settings.tracking_sample_fps > 0.0:
        return settings.tracking_sample_fps
    return _SAM2_PRESETS.get(settings.hardware_preset, ("sam2.1_hiera_small", 12.0))[1]


def _clamp_box(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
    w_c = max(0.01, min(1.0, w))
    h_c = max(0.01, min(1.0, h))
    x_c = max(0.0, min(1.0 - w_c, x))
    y_c = max(0.0, min(1.0 - h_c, y))
    return round(x_c, 4), round(y_c, 4), round(w_c, 4), round(h_c, 4)


class InterpolatedTrackingProvider:
    """Lightweight deterministic bi-directional tracker for CPU/dev & tests."""

    def __init__(self, model_name: str = "interpolated_local_v1") -> None:
        self.model_name = model_name

    def track_bidirectional(
        self,
        video_path: Path,
        *,
        fps: float,
        start_frame: int,
        end_frame: int,
        anchor_frame: int,
        anchor_box: tuple[float, float, float, float],
        correction_points: Sequence[TrackSeedPoint] = (),
        sample_fps: float = 10.0,
    ) -> list[TrackedFrameBox]:
        _ = video_path
        safe_fps = max(1.0, fps)
        stride = max(1, int(round(safe_fps / max(1.0, sample_fps))))

        ax, ay, aw, ah = _clamp_box(*anchor_box)
        # Build control points: anchor + any positive correction points
        controls: dict[int, tuple[float, float, float, float]] = {anchor_frame: (ax, ay, aw, ah)}
        for pt in correction_points:
            if pt.label == 1 and start_frame <= pt.frame_idx <= end_frame:
                controls[pt.frame_idx] = _clamp_box(
                    pt.x_norm - aw / 2.0, pt.y_norm - ah / 2.0, aw, ah
                )

        sorted_ctrl = sorted(controls.items(), key=lambda kv: kv[0])
        sample_frames = sorted(
            {
                start_frame,
                end_frame,
                anchor_frame,
                *(
                    pt.frame_idx
                    for pt in correction_points
                    if start_frame <= pt.frame_idx <= end_frame
                ),
                *range(start_frame, end_frame + 1, stride),
            }
        )

        def _interp_box(f_idx: int) -> tuple[float, float, float, float]:
            if f_idx <= sorted_ctrl[0][0]:
                return sorted_ctrl[0][1]
            if f_idx >= sorted_ctrl[-1][0]:
                return sorted_ctrl[-1][1]
            for i in range(len(sorted_ctrl) - 1):
                f0, b0 = sorted_ctrl[i]
                f1, b1 = sorted_ctrl[i + 1]
                if f0 <= f_idx <= f1:
                    t = (f_idx - f0) / max(1, f1 - f0)
                    return _clamp_box(
                        b0[0] + t * (b1[0] - b0[0]),
                        b0[1] + t * (b1[1] - b0[1]),
                        b0[2] + t * (b1[2] - b0[2]),
                        b0[3] + t * (b1[3] - b0[3]),
                    )
            return sorted_ctrl[-1][1]

        results: list[TrackedFrameBox] = []
        for f_idx in sample_frames:
            bx, by, bw, bh = _interp_box(f_idx)
            results.append(
                TrackedFrameBox(
                    frame_idx=f_idx,
                    video_time_s=round(f_idx / safe_fps, 4),
                    x_norm=bx,
                    y_norm=by,
                    w_norm=bw,
                    h_norm=bh,
                    visible=True,
                )
            )
        return results


class Sam2TrackingProvider:
    """Bi-directional SAM 2.1 video predictor backend."""

    def __init__(self, preset: str = "balanced") -> None:
        self.model_name = _SAM2_PRESETS.get(preset, ("sam2.1_hiera_small", 12.0))[0]

    def track_bidirectional(
        self,
        video_path: Path,
        *,
        fps: float,
        start_frame: int,
        end_frame: int,
        anchor_frame: int,
        anchor_box: tuple[float, float, float, float],
        correction_points: Sequence[TrackSeedPoint] = (),
        sample_fps: float = 10.0,
    ) -> list[TrackedFrameBox]:
        try:
            import sam2  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                f"{self.model_name} requires `sam2` installed with local GPU checkpoints."
            ) from exc
        _ = (
            video_path,
            fps,
            start_frame,
            end_frame,
            anchor_frame,
            anchor_box,
            correction_points,
            sample_fps,
        )
        raise RuntimeError(f"Configure SAM 2.1 checkpoint weights for {self.model_name}.")


def get_tracking_provider(settings: AppSettings) -> TrackingProvider:
    """Resolve configured TrackingProvider."""
    if settings.tracking_provider == "sam2":
        return Sam2TrackingProvider(preset=settings.hardware_preset)
    return InterpolatedTrackingProvider()
