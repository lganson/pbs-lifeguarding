from __future__ import annotations

from pathlib import Path

from pbs_lifeguarding.config import AppSettings, save_settings_to_env


def test_save_settings_to_env_preserves_unrelated_keys_and_round_trips(tmp_path: Path) -> None:
    """save_settings_to_env updates managed PBS_* keys while preserving other entries."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Existing comment\n"
        "PBS_LLM_API_KEY=keep-me-secret\n"
        "PBS_CONSENSUS_PROVIDER=heuristic\n"
        "OTHER_FLAG=1\n",
        encoding="utf-8",
    )

    settings = AppSettings(
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "test.db",
        hardware_preset="light",
        asr_provider="faster-whisper",
        consensus_provider="ollama",
        ollama_base_url="http://127.0.0.1:11434",
        llm_model="qwen2.5:7b",
        grounding_provider="florence2",
        tracking_provider="opencv-csrt",
        tracking_sample_fps=8.0,
        sam2_checkpoint=None,
    )
    save_settings_to_env(settings, env_file)

    content = env_file.read_text(encoding="utf-8")
    assert "# Existing comment" in content
    assert "PBS_LLM_API_KEY=keep-me-secret" in content
    assert "OTHER_FLAG=1" in content
    assert "PBS_CONSENSUS_PROVIDER=ollama" in content
    assert "PBS_LLM_MODEL=qwen2.5:7b" in content
    assert "PBS_TRACKING_PROVIDER=opencv-csrt" in content
    assert "PBS_TRACKING_SAMPLE_FPS=8.0" in content
