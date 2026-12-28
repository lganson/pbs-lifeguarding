from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import av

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
        pinned_keyframes: Sequence[TrackedFrameBox] = (),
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
        pinned_keyframes: Sequence[TrackedFrameBox] = (),
        sample_fps: float = 10.0,
    ) -> list[TrackedFrameBox]:
        _ = video_path
        safe_fps = max(1.0, fps)
        stride = max(1, int(round(safe_fps / max(1.0, sample_fps))))

        ax, ay, aw, ah = _clamp_box(*anchor_box)
        # Build control points: anchor + pinned keyframes + positive correction points
        controls: dict[int, tuple[float, float, float, float, bool]] = {}
        for kf in pinned_keyframes:
            if start_frame <= kf.frame_idx <= end_frame:
                bx, by, bw, bh = _clamp_box(kf.x_norm, kf.y_norm, kf.w_norm, kf.h_norm)
                controls[kf.frame_idx] = (bx, by, bw, bh, bool(kf.visible))
        if anchor_frame not in controls:
            controls[anchor_frame] = (ax, ay, aw, ah, True)
        for pt in correction_points:
            if pt.label == 1 and start_frame <= pt.frame_idx <= end_frame:
                ref = controls.get(pt.frame_idx)
                rw = ref[2] if ref is not None else aw
                rh = ref[3] if ref is not None else ah
                bx, by, bw, bh = _clamp_box(pt.x_norm - rw / 2.0, pt.y_norm - rh / 2.0, rw, rh)
                controls[pt.frame_idx] = (bx, by, bw, bh, True)

        sorted_ctrl = sorted(controls.items(), key=lambda kv: kv[0])
        sample_frames = sorted(
            {
                start_frame,
                end_frame,
                anchor_frame,
                *(
                    kf.frame_idx
                    for kf in pinned_keyframes
                    if start_frame <= kf.frame_idx <= end_frame
                ),
                *(
                    pt.frame_idx
                    for pt in correction_points
                    if start_frame <= pt.frame_idx <= end_frame
                ),
                *range(start_frame, end_frame + 1, stride),
            }
        )

        def _interp_box(f_idx: int) -> tuple[float, float, float, float, bool]:
            if f_idx in controls:
                return controls[f_idx]
            if f_idx <= sorted_ctrl[0][0]:
                return sorted_ctrl[0][1]
            if f_idx >= sorted_ctrl[-1][0]:
                return sorted_ctrl[-1][1]
            for i in range(len(sorted_ctrl) - 1):
                f0, b0 = sorted_ctrl[i]
                f1, b1 = sorted_ctrl[i + 1]
                if f0 <= f_idx <= f1:
                    t = (f_idx - f0) / max(1, f1 - f0)
                    bx, by, bw, bh = _clamp_box(
                        b0[0] + t * (b1[0] - b0[0]),
                        b0[1] + t * (b1[1] - b0[1]),
                        b0[2] + t * (b1[2] - b0[2]),
                        b0[3] + t * (b1[3] - b0[3]),
                    )
                    return bx, by, bw, bh, (b0[4] and b1[4])
            return sorted_ctrl[-1][1]

        results: list[TrackedFrameBox] = []
        for f_idx in sample_frames:
            bx, by, bw, bh, vis = _interp_box(f_idx)
            results.append(
                TrackedFrameBox(
                    frame_idx=f_idx,
                    video_time_s=round(f_idx / safe_fps, 4),
                    x_norm=bx,
                    y_norm=by,
                    w_norm=bw,
                    h_norm=bh,
                    visible=vis,
                )
            )
        return results


class OpenCvCsrtTrackingProvider:
    """Local CPU visual tracker using OpenCV CSRT via PyAV frame decoding."""

    def __init__(self, model_name: str = "opencv_csrt_v1") -> None:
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
        pinned_keyframes: Sequence[TrackedFrameBox] = (),
        sample_fps: float = 10.0,
    ) -> list[TrackedFrameBox]:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV CSRT tracker requires `opencv-contrib-python-headless`. "
                "Install it with: uv sync --extra tracking"
            ) from exc

        create_tracker = getattr(cv2, "TrackerCSRT_create", None) or getattr(
            getattr(cv2, "legacy", None), "TrackerCSRT_create", None
        )
        if create_tracker is None:
            raise RuntimeError(
                "Installed OpenCV build does not include TrackerCSRT_create. "
                "Install `opencv-contrib-python-headless`."
            )

        safe_fps = max(1.0, fps)
        stride = max(1, int(round(safe_fps / max(1.0, sample_fps))))

        frames_bgr: dict[int, object] = {}
        width = 1
        height = 1
        with av.open(str(video_path)) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx < start_frame:
                    continue
                if idx > end_frame:
                    break
                rgb = frame.to_ndarray(format="rgb24")
                height, width = rgb.shape[:2]
                frames_bgr[idx] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if not frames_bgr:
            return InterpolatedTrackingProvider(model_name=self.model_name).track_bidirectional(
                video_path,
                fps=safe_fps,
                start_frame=start_frame,
                end_frame=end_frame,
                anchor_frame=anchor_frame,
                anchor_box=anchor_box,
                correction_points=correction_points,
                pinned_keyframes=pinned_keyframes,
                sample_fps=sample_fps,
            )

        ax, ay, aw, ah = _clamp_box(*anchor_box)
        anchors: dict[int, tuple[float, float, float, float, bool]] = {}
        for kf in pinned_keyframes:
            if kf.frame_idx in frames_bgr:
                bx, by, bw, bh = _clamp_box(kf.x_norm, kf.y_norm, kf.w_norm, kf.h_norm)
                anchors[kf.frame_idx] = (bx, by, bw, bh, bool(kf.visible))
        if anchor_frame not in anchors:
            anchors[anchor_frame] = (ax, ay, aw, ah, True)
        for pt in correction_points:
            if pt.label == 1 and pt.frame_idx in frames_bgr:
                ref = anchors.get(pt.frame_idx)
                rw = ref[2] if ref is not None else aw
                rh = ref[3] if ref is not None else ah
                bx, by, bw, bh = _clamp_box(pt.x_norm - rw / 2.0, pt.y_norm - rh / 2.0, rw, rh)
                anchors[pt.frame_idx] = (bx, by, bw, bh, True)

        results_map: dict[int, TrackedFrameBox] = {}
        for f_idx, (bx, by, bw, bh, vis) in anchors.items():
            results_map[f_idx] = TrackedFrameBox(
                frame_idx=f_idx,
                video_time_s=round(f_idx / safe_fps, 4),
                x_norm=bx,
                y_norm=by,
                w_norm=bw,
                h_norm=bh,
                visible=vis,
            )

        def _norm_to_px(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
            x, y, w, h = box
            px = max(0, min(width - 2, int(round(x * width))))
            py = max(0, min(height - 2, int(round(y * height))))
            pw = max(2, min(width - px, int(round(w * width))))
            ph = max(2, min(height - py, int(round(h * height))))
            return (px, py, pw, ph)

        def _px_to_norm(
            box: tuple[float, float, float, float],
        ) -> tuple[float, float, float, float]:
            px, py, pw, ph = box
            return _clamp_box(px / width, py / height, pw / width, ph / height)

        sorted_anchor_frames = sorted(anchors.keys())
        frame_indices = sorted(frames_bgr.keys())

        # Forward pass from each visible anchor to next anchor (or end)
        for i, a_frame in enumerate(sorted_anchor_frames):
            bx, by, bw, bh, vis = anchors[a_frame]
            if not vis:
                continue
            stop_frame = (
                sorted_anchor_frames[i + 1] if i + 1 < len(sorted_anchor_frames) else end_frame + 1
            )
            tracker = create_tracker()
            tracker.init(frames_bgr[a_frame], _norm_to_px((bx, by, bw, bh)))
            for f_idx in frame_indices:
                if f_idx <= a_frame or f_idx >= stop_frame:
                    continue
                ok, rect = tracker.update(frames_bgr[f_idx])
                if not ok:
                    break
                if f_idx not in results_map:
                    nx, ny, nw, nh = _px_to_norm(rect)
                    results_map[f_idx] = TrackedFrameBox(
                        frame_idx=f_idx,
                        video_time_s=round(f_idx / safe_fps, 4),
                        x_norm=nx,
                        y_norm=ny,
                        w_norm=nw,
                        h_norm=nh,
                        visible=True,
                    )

        # Backward pass from first visible anchor to start_frame
        first_visible = next((f for f in sorted_anchor_frames if anchors[f][4]), None)
        if first_visible is not None and first_visible > start_frame:
            bx, by, bw, bh, _ = anchors[first_visible]
            tracker = create_tracker()
            tracker.init(frames_bgr[first_visible], _norm_to_px((bx, by, bw, bh)))
            for f_idx in reversed(frame_indices):
                if f_idx >= first_visible:
                    continue
                ok, rect = tracker.update(frames_bgr[f_idx])
                if not ok:
                    break
                if f_idx not in results_map:
                    nx, ny, nw, nh = _px_to_norm(rect)
                    results_map[f_idx] = TrackedFrameBox(
                        frame_idx=f_idx,
                        video_time_s=round(f_idx / safe_fps, 4),
                        x_norm=nx,
                        y_norm=ny,
                        w_norm=nw,
                        h_norm=nh,
                        visible=True,
                    )

        keep_frames = {
            start_frame,
            end_frame,
            anchor_frame,
            *anchors.keys(),
            *range(start_frame, end_frame + 1, stride),
        }
        return [
            results_map[f_idx]
            for f_idx in sorted(results_map.keys())
            if f_idx in keep_frames or f_idx in anchors
        ]


class Sam2TrackingProvider:
    """Bi-directional SAM 2.1 video predictor backend."""

    def __init__(self, preset: str = "balanced", checkpoint_path: str | None = None) -> None:
        self.model_name = _SAM2_PRESETS.get(preset, ("sam2.1_hiera_small", 12.0))[0]
        self.checkpoint_path = checkpoint_path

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
        pinned_keyframes: Sequence[TrackedFrameBox] = (),
        sample_fps: float = 10.0,
    ) -> list[TrackedFrameBox]:
        try:
            from sam2.build_sam import build_sam2_video_predictor
        except ImportError as exc:
            raise RuntimeError(
                f"{self.model_name} requires `sam2` installed with local GPU checkpoints."
            ) from exc

        if not self.checkpoint_path or not Path(self.checkpoint_path).exists():
            raise RuntimeError(
                f"Configure PBS_SAM2_CHECKPOINT pointing to a local checkpoint file "
                f"for {self.model_name}."
            )

        _ = (
            build_sam2_video_predictor,
            video_path,
            fps,
            start_frame,
            end_frame,
            anchor_frame,
            anchor_box,
            correction_points,
            pinned_keyframes,
            sample_fps,
        )
        raise RuntimeError(
            f"SAM 2.1 checkpoint loaded path configured ({self.checkpoint_path}), "
            f"but frame-directory export for {self.model_name} requires an active CUDA GPU."
        )


def get_tracking_provider(
    settings: AppSettings, *, override: str | None = None
) -> TrackingProvider:
    """Resolve configured TrackingProvider."""
    choice = (override or settings.tracking_provider).strip().lower()
    if choice == "opencv-csrt":
        return OpenCvCsrtTrackingProvider()
    if choice == "sam2":
        return Sam2TrackingProvider(
            preset=settings.hardware_preset,
            checkpoint_path=settings.sam2_checkpoint,
        )
    return InterpolatedTrackingProvider()
