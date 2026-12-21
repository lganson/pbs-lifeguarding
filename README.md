# PBS-Lifeguarding

Python + NiceGUI + FastAPI tool for live expert video annotation, multi-expert transcript consensus, and spatial object tracking for VR eye-tracking experiments.

## Stack
- **UI & API:** Python 3.12, NiceGUI, FastAPI, SQLModel (SQLite)
- **Media:** PyAV (`av`), bundled FFmpeg (`imageio-ffmpeg`)
- **Tooling:** `uv`, `pytest`, `ruff`, `mypy`

## Local Setup

```powershell
uv sync --python 3.12
uv run python -m pbs_lifeguarding
```

## Verification

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy pbs_lifeguarding
```
