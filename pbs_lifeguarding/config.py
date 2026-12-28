from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Application configuration loaded from environment or defaults."""

    model_config = SettingsConfigDict(env_prefix="PBS_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    db_path: Path = Path("data/pbs_lifeguarding.db")
    hardware_preset: Literal["light", "balanced", "high-accuracy"] = "balanced"
    asr_provider: Literal["faster-whisper", "mock"] = "faster-whisper"
    consensus_provider: Literal["heuristic", "ollama", "openai-compatible"] = "heuristic"
    grounding_provider: Literal["heuristic", "florence2", "qwen25-vl"] = "heuristic"
    tracking_provider: Literal["interpolated", "opencv-csrt", "sam2"] = "interpolated"
    tracking_sample_fps: float | None = None
    sam2_checkpoint: str | None = None
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_api_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    host: str = "127.0.0.1"
    port: int = 8080

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    def ensure_dirs(self) -> None:
        """Create required local storage directories if missing."""
        for path in (
            self.data_dir,
            self.raw_dir,
            self.processed_dir,
            self.sessions_dir,
            self.exports_dir,
            self.db_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)
