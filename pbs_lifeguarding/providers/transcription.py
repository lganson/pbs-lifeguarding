from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pbs_lifeguarding.config import AppSettings


@dataclass(frozen=True)
class WordTimestamp:
    """Single word with recording-relative millisecond timestamps."""

    word: str
    start_rec_ms: int
    end_rec_ms: int
    probability: float = 1.0


@dataclass(frozen=True)
class RawTranscriptSegment:
    """Raw ASR segment in recording-time coordinates before video alignment."""

    start_rec_ms: int
    end_rec_ms: int
    text: str
    words: list[WordTimestamp] = field(default_factory=list)


class TranscriptionProvider(Protocol):
    """Protocol for swappable local or cloud ASR backends."""

    def transcribe(self, audio_path: Path) -> list[RawTranscriptSegment]:
        """Transcribe an audio file into recording-relative segments and words."""
        ...


_PRESET_MODELS: dict[str, str] = {
    "light": "small",
    "balanced": "medium",
    "high-accuracy": "large-v3",
}


class FasterWhisperTranscriptionProvider:
    """Local ASR backend using faster-whisper with hardware-preset model sizing."""

    def __init__(self, preset: str = "balanced") -> None:
        self.model_size = _PRESET_MODELS.get(preset, "medium")

    def transcribe(self, audio_path: Path) -> list[RawTranscriptSegment]:
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run `uv sync --extra asr` to enable local ASR."
            ) from exc

        model = WhisperModel(self.model_size, device="auto", compute_type="auto")
        segments_iter, _info = model.transcribe(str(audio_path), word_timestamps=True)
        results: list[RawTranscriptSegment] = []
        for seg in segments_iter:
            words = [
                WordTimestamp(
                    word=str(w.word).strip(),
                    start_rec_ms=max(0, int(round(float(w.start) * 1000))),
                    end_rec_ms=max(0, int(round(float(w.end) * 1000))),
                    probability=float(getattr(w, "probability", 1.0)),
                )
                for w in (seg.words or [])
            ]
            results.append(
                RawTranscriptSegment(
                    start_rec_ms=max(0, int(round(float(seg.start) * 1000))),
                    end_rec_ms=max(0, int(round(float(seg.end) * 1000))),
                    text=str(seg.text).strip(),
                    words=words,
                )
            )
        return results


class MockTranscriptionProvider:
    """Deterministic local mock ASR provider for tests and offline UI verification."""

    def transcribe(self, audio_path: Path) -> list[RawTranscriptSegment]:
        _ = audio_path
        return [
            RawTranscriptSegment(
                start_rec_ms=500,
                end_rec_ms=2500,
                text="boy in blue shorts struggling near the deep end",
                words=[
                    WordTimestamp("boy", 500, 800, 0.98),
                    WordTimestamp("in", 820, 950, 0.99),
                    WordTimestamp("blue", 960, 1200, 0.97),
                    WordTimestamp("shorts", 1220, 1550, 0.96),
                    WordTimestamp("struggling", 1600, 2100, 0.94),
                ],
            )
        ]


def get_transcription_provider(settings: AppSettings) -> TranscriptionProvider:
    """Resolve configured TranscriptionProvider."""
    if settings.asr_provider == "mock":
        return MockTranscriptionProvider()
    return FasterWhisperTranscriptionProvider(preset=settings.hardware_preset)
