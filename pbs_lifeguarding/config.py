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


def save_settings_to_env(settings: AppSettings, env_path: Path = Path(".env")) -> None:
    """Persist managed PBS_* provider settings to .env while preserving other lines."""
    managed: dict[str, str | None] = {
        "PBS_HARDWARE_PRESET": settings.hardware_preset,
        "PBS_ASR_PROVIDER": settings.asr_provider,
        "PBS_CONSENSUS_PROVIDER": settings.consensus_provider,
        "PBS_OLLAMA_BASE_URL": settings.ollama_base_url,
        "PBS_LLM_MODEL": settings.llm_model,
        "PBS_GROUNDING_PROVIDER": settings.grounding_provider,
        "PBS_TRACKING_PROVIDER": settings.tracking_provider,
        "PBS_TRACKING_SAMPLE_FPS": (
            str(settings.tracking_sample_fps) if settings.tracking_sample_fps is not None else None
        ),
        "PBS_SAM2_CHECKPOINT": settings.sam2_checkpoint,
    }

    existing_lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    seen: set[str] = set()
    updated_lines: list[str] = []

    for line in existing_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            updated_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in managed:
            seen.add(key)
            val = managed[key]
            if val is not None and val != "":
                updated_lines.append(f"{key}={val}")
        else:
            updated_lines.append(line)

    for key, val in managed.items():
        if key not in seen and val is not None and val != "":
            updated_lines.append(f"{key}={val}")

    env_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
