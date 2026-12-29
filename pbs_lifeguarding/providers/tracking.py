from __future__ import annotations

import tempfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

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

SAM2_CHECKPOINTS: dict[str, dict[str, str]] = {
    "light": {
        "model_name": "sam2.1_hiera_tiny",
        "filename": "sam2.1_hiera_tiny.pt",
        "config": "configs/sam2.1/sam2.1_hiera_t.yaml",
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
    },
    "balanced": {
        "model_name": "sam2.1_hiera_small",
        "filename": "sam2.1_hiera_small.pt",
        "config": "configs/sam2.1/sam2.1_hiera_s.yaml",
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
    },
    "high-accuracy": {
        "model_name": "sam2.1_hiera_large",
        "filename": "sam2.1_hiera_large.pt",
        "config": "configs/sam2.1/sam2.1_hiera_l.yaml",
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
    },
}

_SAM2_PREDICTOR_CACHE: dict[tuple[str, str, str], Any] = {}
_SAM2_CACHE_LOCK = Lock()


def clear_sam2_cache() -> None:
    """Clear cached SAM 2.1 video predictors from memory."""
    with _SAM2_CACHE_LOCK:
        _SAM2_PREDICTOR_CACHE.clear()


def get_sam2_status(settings: AppSettings) -> dict[str, Any]:
    """Return local SAM 2.1 installation, CUDA, and checkpoint availability status."""
    preset = (
        settings.hardware_preset if settings.hardware_preset in SAM2_CHECKPOINTS else "balanced"
    )
    meta = SAM2_CHECKPOINTS[preset]
    sam2_installed = find_spec("sam2") is not None
    cuda_available = False
    if find_spec("torch") is not None:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False
    ckpt_str = settings.sam2_checkpoint or ""
    ckpt_exists = bool(ckpt_str) and Path(ckpt_str).is_file()
    return {
        "model_name": meta["model_name"],
        "sam2_installed": sam2_installed,
        "cuda_available": cuda_available,
        "checkpoint_exists": ckpt_exists,
        "checkpoint_path": ckpt_str or None,
        "checkpoint_url": meta["url"],
    }


def download_sam2_checkpoint(preset: str, dest_dir: Path) -> Path:
    """Download the official SAM 2.1 checkpoint for preset atomically into dest_dir."""
    key = preset if preset in SAM2_CHECKPOINTS else "balanced"
    meta = SAM2_CHECKPOINTS[key]
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / meta["filename"]
    part = dest_dir / f"{meta['filename']}.part"
    try:
        with urllib.request.urlopen(meta["url"], timeout=120) as resp, part.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        part.replace(target)
    except Exception:
        if part.exists():
            part.unlink()
        raise
    return target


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
            last_norm = (bx, by, bw, bh)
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
                    if f_idx not in results_map:
                        results_map[f_idx] = TrackedFrameBox(
                            frame_idx=f_idx,
                            video_time_s=round(f_idx / safe_fps, 4),
                            x_norm=last_norm[0],
                            y_norm=last_norm[1],
                            w_norm=last_norm[2],
                            h_norm=last_norm[3],
                            visible=False,
                        )
                    break
                nx, ny, nw, nh = _px_to_norm(rect)
                last_norm = (nx, ny, nw, nh)
                if f_idx not in results_map:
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
            last_norm = (bx, by, bw, bh)
            tracker = create_tracker()
            tracker.init(frames_bgr[first_visible], _norm_to_px((bx, by, bw, bh)))
            for f_idx in reversed(frame_indices):
                if f_idx >= first_visible:
                    continue
                ok, rect = tracker.update(frames_bgr[f_idx])
                if not ok:
                    if f_idx not in results_map:
                        results_map[f_idx] = TrackedFrameBox(
                            frame_idx=f_idx,
                            video_time_s=round(f_idx / safe_fps, 4),
                            x_norm=last_norm[0],
                            y_norm=last_norm[1],
                            w_norm=last_norm[2],
                            h_norm=last_norm[3],
                            visible=False,
                        )
                    break
                nx, ny, nw, nh = _px_to_norm(rect)
                last_norm = (nx, ny, nw, nh)
                if f_idx not in results_map:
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
            if f_idx in keep_frames or f_idx in anchors or not results_map[f_idx].visible
        ]


def _mask_to_norm_box(
    mask_obj: Any,
    width: int,
    height: int,
    last_box: tuple[float, float, float, float],
) -> tuple[float, float, float, float, bool]:
    """Convert a SAM 2.1 mask tensor/array/list into a normalized (x, y, w, h, visible) box."""
    arr = mask_obj.squeeze().cpu().numpy() if hasattr(mask_obj, "cpu") else mask_obj
    if hasattr(arr, "shape") and hasattr(arr, "any"):
        if not arr.any():
            return (*last_box, False)
        np: Any = import_module("numpy")

        ys, xs = np.where(arr)
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
    else:
        xs_list: list[int] = []
        ys_list: list[int] = []
        for y, row in enumerate(arr):
            for x, val in enumerate(row):
                if val:
                    xs_list.append(x)
                    ys_list.append(y)
        if not xs_list:
            return (*last_box, False)
        x1, x2 = min(xs_list), max(xs_list)
        y1, y2 = min(ys_list), max(ys_list)
    nx, ny, nw, nh = _clamp_box(
        x1 / max(1, width),
        y1 / max(1, height),
        (x2 - x1 + 1) / max(1, width),
        (y2 - y1 + 1) / max(1, height),
    )
    return nx, ny, nw, nh, True


class Sam2TrackingProvider:
    """Bi-directional SAM 2.1 video predictor backend."""

    def __init__(self, preset: str = "balanced", checkpoint_path: str | None = None) -> None:
        key = preset if preset in SAM2_CHECKPOINTS else "balanced"
        self.preset = key
        self.config_name = SAM2_CHECKPOINTS[key]["config"]
        self.model_name = _SAM2_PRESETS[key][0]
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
            import torch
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

        safe_fps = max(1.0, fps)
        stride = max(1, int(round(safe_fps / max(1.0, sample_fps))))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cache_key = (self.config_name, str(self.checkpoint_path), device)
        with _SAM2_CACHE_LOCK:
            predictor = _SAM2_PREDICTOR_CACHE.get(cache_key)
            if predictor is None:
                predictor = build_sam2_video_predictor(
                    self.config_name,
                    str(self.checkpoint_path),
                    device=device,
                )
                _SAM2_PREDICTOR_CACHE[cache_key] = predictor

        ax, ay, aw, ah = _clamp_box(*anchor_box)
        width, height = 1, 1
        with tempfile.TemporaryDirectory(prefix="pbs_sam2_") as tmp_dir:
            frame_dir = Path(tmp_dir)
            extracted = 0
            with av.open(str(video_path)) as container:
                for idx, frame in enumerate(container.decode(video=0)):
                    if idx < start_frame:
                        continue
                    if idx > end_frame:
                        break
                    img = frame.to_image()
                    width, height = img.size
                    local_idx = idx - start_frame
                    img.save(frame_dir / f"{local_idx:06d}.jpg", format="JPEG")
                    extracted += 1

            if extracted == 0:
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

            def _box_xyxy(box: tuple[float, float, float, float]) -> list[float]:
                bx, by, bw, bh = box
                return [
                    bx * width,
                    by * height,
                    (bx + bw) * width,
                    (by + bh) * height,
                ]

            pts_by_frame: dict[int, list[TrackSeedPoint]] = {}
            for pt in correction_points:
                if start_frame <= pt.frame_idx <= end_frame:
                    pts_by_frame.setdefault(pt.frame_idx, []).append(pt)

            last_box = (ax, ay, aw, ah)
            results_map: dict[int, TrackedFrameBox] = {}
            with torch.inference_mode():
                state = predictor.init_state(video_path=str(frame_dir))
                local_anchor = max(0, min(extracted - 1, anchor_frame - start_frame))
                anchor_pts = pts_by_frame.pop(anchor_frame, [])
                if anchor_pts:
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=local_anchor,
                        obj_id=1,
                        points=[[p.x_norm * width, p.y_norm * height] for p in anchor_pts],
                        labels=[p.label for p in anchor_pts],
                        box=_box_xyxy((ax, ay, aw, ah)),
                    )
                else:
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=local_anchor,
                        obj_id=1,
                        box=_box_xyxy((ax, ay, aw, ah)),
                    )

                for kf in pinned_keyframes:
                    if start_frame <= kf.frame_idx <= end_frame and kf.frame_idx != anchor_frame:
                        local_kf = kf.frame_idx - start_frame
                        if kf.visible:
                            predictor.add_new_points_or_box(
                                inference_state=state,
                                frame_idx=local_kf,
                                obj_id=1,
                                box=_box_xyxy((kf.x_norm, kf.y_norm, kf.w_norm, kf.h_norm)),
                            )
                for f_idx, pts in pts_by_frame.items():
                    local_pt = f_idx - start_frame
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=local_pt,
                        obj_id=1,
                        points=[[p.x_norm * width, p.y_norm * height] for p in pts],
                        labels=[p.label for p in pts],
                    )

                for out_idx, _obj_ids, mask_logits in predictor.propagate_in_video(
                    state, start_frame_idx=local_anchor, reverse=False
                ):
                    abs_idx = start_frame + int(out_idx)
                    if mask_logits:
                        nx, ny, nw, nh, vis = _mask_to_norm_box(
                            mask_logits[0] > 0.0, width, height, last_box
                        )
                        if vis:
                            last_box = (nx, ny, nw, nh)
                        results_map[abs_idx] = TrackedFrameBox(
                            frame_idx=abs_idx,
                            video_time_s=round(abs_idx / safe_fps, 4),
                            x_norm=nx,
                            y_norm=ny,
                            w_norm=nw,
                            h_norm=nh,
                            visible=vis,
                        )

                if local_anchor > 0:
                    last_box = (ax, ay, aw, ah)
                    for out_idx, _obj_ids, mask_logits in predictor.propagate_in_video(
                        state, start_frame_idx=local_anchor, reverse=True
                    ):
                        abs_idx = start_frame + int(out_idx)
                        if abs_idx in results_map:
                            continue
                        if mask_logits:
                            nx, ny, nw, nh, vis = _mask_to_norm_box(
                                mask_logits[0] > 0.0, width, height, last_box
                            )
                            if vis:
                                last_box = (nx, ny, nw, nh)
                            results_map[abs_idx] = TrackedFrameBox(
                                frame_idx=abs_idx,
                                video_time_s=round(abs_idx / safe_fps, 4),
                                x_norm=nx,
                                y_norm=ny,
                                w_norm=nw,
                                h_norm=nh,
                                visible=vis,
                            )

        for kf in pinned_keyframes:
            if start_frame <= kf.frame_idx <= end_frame:
                results_map[kf.frame_idx] = kf

        keep_frames = {
            start_frame,
            end_frame,
            anchor_frame,
            *(kf.frame_idx for kf in pinned_keyframes),
            *(pt.frame_idx for pt in correction_points),
            *range(start_frame, end_frame + 1, stride),
        }
        return [
            results_map[f_idx]
            for f_idx in sorted(results_map.keys())
            if f_idx in keep_frames or not results_map[f_idx].visible
        ]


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
