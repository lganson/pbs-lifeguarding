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

Optional AI extras:
```powershell
uv sync --python 3.12 --extra asr --extra vision --extra tracking
```

For full installation, local AI model setup (Ollama, Florence-2, SAM 2.1), `.env` configuration, and moving data/models to a new computer, see [SETUP_AND_MIGRATION.md](SETUP_AND_MIGRATION.md).

## Export & Unity Integration
- Sidecar JSON (`.pbs.json` v1.0.0) and `.pbsv` ZIP bundles can be exported from `/tracking` or `/api/videos/{id}/export/json` and `/api/videos/{id}/export/bundle`.
- Reference C# scripts for Unity `VideoPlayer` UV interpolation and eye-tracking AOI queries live in `unity/PbsLifeguarding/`.

## Verification

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy pbs_lifeguarding
```
