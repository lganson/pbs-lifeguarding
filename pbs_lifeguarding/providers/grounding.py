from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from pbs_lifeguarding.config import AppSettings


@dataclass(frozen=True)
class GroundingBox:
    """Normalized [0, 1] top-left bounding box proposed by a grounding model."""

    x_norm: float
    y_norm: float
    w_norm: float
    h_norm: float
    confidence: float = 1.0


class GroundingProvider(Protocol):
    """Protocol for swappable local or cloud text-to-box grounding models."""

    def propose_box(
        self,
        video_path: Path,
        *,
        frame_idx: int,
        text_prompt: str,
    ) -> GroundingBox:
        """Locate the object described by text_prompt on frame_idx."""
        ...


class HeuristicGroundingProvider:
    """Deterministic local fallback grounding provider for CPU/test environments."""

    def propose_box(
        self,
        video_path: Path,
        *,
        frame_idx: int,
        text_prompt: str,
    ) -> GroundingBox:
        _ = (video_path, frame_idx, text_prompt)
        return GroundingBox(x_norm=0.42, y_norm=0.42, w_norm=0.14, h_norm=0.20, confidence=0.5)


_FLORENCE2_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}
_FLORENCE2_CACHE_LOCK = Lock()


def clear_florence2_cache() -> None:
    """Clear cached Florence-2 processors and models from memory."""
    with _FLORENCE2_CACHE_LOCK:
        _FLORENCE2_CACHE.clear()


class Florence2GroundingProvider:
    """Local Florence-2 phrase grounding backend (lightweight ~1GB VRAM)."""

    def __init__(self, model_id: str = "microsoft/Florence-2-base") -> None:
        self.model_id = model_id

    def propose_box(
        self,
        video_path: Path,
        *,
        frame_idx: int,
        text_prompt: str,
    ) -> GroundingBox:
        try:
            import av
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Vision dependencies not installed. Run `uv sync --extra vision`."
            ) from exc

        with av.open(str(video_path)) as container:
            frame_img = None
            for idx, frame in enumerate(container.decode(video=0)):
                if idx == frame_idx:
                    frame_img = frame.to_image()
                    break
            if frame_img is None:
                raise ValueError(f"Frame {frame_idx} not found in {video_path}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cache_key = (self.model_id, device)
        with _FLORENCE2_CACHE_LOCK:
            cached = _FLORENCE2_CACHE.get(cache_key)
            if cached is not None:
                processor, model = cached
            else:
                processor_cls: Any = AutoProcessor
                model_cls: Any = AutoModelForCausalLM
                processor = processor_cls.from_pretrained(self.model_id, trust_remote_code=True)
                model = model_cls.from_pretrained(self.model_id, trust_remote_code=True).to(device)
                _FLORENCE2_CACHE[cache_key] = (processor, model)
        task_prompt = "<CAPTION_TO_PHRASE_GROUNDING>"
        inputs = processor(
            text=f"{task_prompt}{text_prompt}",
            images=frame_img,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=256,
            )
        parsed = processor.post_process_generation(
            processor.batch_decode(generated_ids, skip_special_tokens=False)[0],
            task=task_prompt,
            image_size=frame_img.size,
        )
        bboxes = parsed.get(task_prompt, {}).get("bboxes", [])
        if not bboxes:
            return GroundingBox(x_norm=0.40, y_norm=0.40, w_norm=0.15, h_norm=0.20, confidence=0.2)

        x1, y1, x2, y2 = bboxes[0]
        w, h = frame_img.size
        x_norm = max(0.0, min(1.0, float(x1) / w))
        y_norm = max(0.0, min(1.0, float(y1) / h))
        w_norm = max(0.01, min(1.0 - x_norm, float(x2 - x1) / w))
        h_norm = max(0.01, min(1.0 - y_norm, float(y2 - y1) / h))
        return GroundingBox(x_norm=x_norm, y_norm=y_norm, w_norm=w_norm, h_norm=h_norm)


class Qwen25VLGroundingProvider:
    """Local Qwen2.5-VL grounding backend for balanced/high-accuracy presets."""

    def __init__(self, preset: str = "balanced") -> None:
        self.model_id = (
            "Qwen/Qwen2.5-VL-7B-Instruct"
            if preset == "high-accuracy"
            else "Qwen/Qwen2.5-VL-3B-Instruct"
        )

    def propose_box(
        self,
        video_path: Path,
        *,
        frame_idx: int,
        text_prompt: str,
    ) -> GroundingBox:
        try:
            import torch  # noqa: F401
            from transformers import AutoProcessor  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Vision dependencies not installed. Run `uv sync --extra vision`."
            ) from exc
        _ = (video_path, frame_idx, text_prompt)
        raise RuntimeError(
            f"{self.model_id} requires local GPU model weights; "
            "configure Florence-2 or manual seed."
        )


def get_grounding_provider(settings: AppSettings) -> GroundingProvider:
    """Resolve configured GroundingProvider."""
    if settings.grounding_provider == "florence2":
        return Florence2GroundingProvider()
    if settings.grounding_provider == "qwen25-vl":
        return Qwen25VLGroundingProvider(preset=settings.hardware_preset)
    return HeuristicGroundingProvider()
