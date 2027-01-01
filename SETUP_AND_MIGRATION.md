# Setup & Machine Migration Guide

Step-by-step instructions for setting up **PBS-Lifeguarding** on a new machine and migrating your local database, videos, sessions, and AI configuration safely.

---

## 1. Prerequisites

| Requirement | Notes |
| :--- | :--- |
| **Git** | To clone the repository and pull updates. |
| **uv** | Fast Python package/environment manager (installs Python 3.12 automatically). |
| **Python 3.12** | Handled by `uv sync --python 3.12` (no separate installer needed). |
| **Chrome or Edge** | Recommended for live microphone capture on `/annotate` (`MediaRecorder`). |
| **Ollama** *(optional, recommended)* | Runs local LLMs (e.g., `qwen2.5:7b`) for multi-expert event consensus without cloud APIs. |
| **NVIDIA GPU + Drivers** *(optional)* | Speeds up `faster-whisper`, `florence2`, and is needed for GPU `sam2` tracking. |

### Installing `uv`

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## 2. Fresh Machine Setup

1. **Clone the repository** and `cd` into the project root:
   ```powershell
   git clone https://github.com/lganson/pbs-lifeguarding.git
   cd pbs-lifeguarding
   ```
   > **Important:** Always run `uv` commands from inside the cloned `pbs-lifeguarding` folder (never run `uv init` in a parent folder like `Desktop`).

2. **Install Python 3.12 and dependencies:**
   - **Minimal (UI, API, SQLite, PyAV/FFmpeg, deterministic/heuristic fallbacks):**
     ```powershell
     uv sync --python 3.12
     ```
   - **Full local AI stack (Whisper ASR + Vision/Florence-2 + OpenCV CSRT tracking):**
     ```powershell
     uv sync --python 3.12 --extra asr --extra vision --extra tracking
     ```
   > **Important:** Always pass **all** desired `--extra` flags together whenever you run `uv sync`. Running `uv sync --extra tracking` alone will uninstall `asr` and `vision`.

---

## 3. Local AI Models Setup

### A. Ollama (Local Consensus LLM)
1. Install Ollama from [ollama.com](https://ollama.com).
2. Pull the consensus model (8 GB VRAM / 16+ GB RAM friendly):
   ```powershell
   ollama pull qwen2.5:7b
   ```
3. Verify Ollama is running at `http://127.0.0.1:11434`.

### B. Faster-Whisper & Florence-2
- **`faster-whisper`** (local ASR) and **`microsoft/Florence-2-base`** (text-to-box grounding) download automatically from Hugging Face the first time you run transcription or grounding.
- Ensure you have internet access on first run (or copy the Hugging Face cache as noted in Section 5).

### C. SAM 2.1 on NVIDIA GPU *(Optional — Best Tracking Accuracy)*
1. Install CUDA-enabled PyTorch (matching your CUDA driver, e.g., CUDA 12.4) and the `sam2` package inside `.venv`:
   ```powershell
   uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   uv pip install sam2
   ```
2. Start the app and open `/settings`.
3. Under **SAM 2.1 Status & Setup**, verify `sam2 pkg: OK` and `CUDA: OK`, then click **Download SAM 2.1 Checkpoint**. This downloads the checkpoint for your selected hardware preset into `data/models/sam2/` and saves `PBS_SAM2_CHECKPOINT` to `.env`.

---

## 4. Configuration (`.env` & `/settings`)

Configuration is loaded from `.env` (gitignored) using the `PBS_` prefix, and can be edited either directly in `.env` or in the web UI at `/settings` (**Apply & Save to .env**).

| Variable | Default | Options / Description |
| :--- | :--- | :--- |
| `PBS_DATA_DIR` | `data` | Root directory for SQLite DB, videos, sessions, exports, and checkpoints. |
| `PBS_DB_PATH` | `data/pbs_lifeguarding.db` | Path to the SQLite database file. |
| `PBS_HARDWARE_PRESET` | `balanced` | `light` (8 GB VRAM), `balanced` (12–16 GB), `high-accuracy` (24+ GB). |
| `PBS_ASR_PROVIDER` | `faster-whisper` | `faster-whisper` or `mock`. |
| `PBS_CONSENSUS_PROVIDER` | `heuristic` | `heuristic`, `ollama`, or `openai-compatible`. |
| `PBS_OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama server URL. |
| `PBS_LLM_MODEL` | *(unset)* | Model name (e.g., `qwen2.5:7b`). |
| `PBS_LLM_API_URL` | *(unset)* | Base URL when using `openai-compatible`. |
| `PBS_LLM_API_KEY` | *(unset)* | API key when using `openai-compatible` (never commit to Git). |
| `PBS_GROUNDING_PROVIDER` | `heuristic` | `heuristic`, `florence2`, or `qwen25-vl`. |
| `PBS_TRACKING_PROVIDER` | `interpolated` | `interpolated`, `opencv-csrt`, or `sam2`. |
| `PBS_TRACKING_SAMPLE_FPS` | *(preset)* | Optional override (default: `6.0` light, `12.0` balanced, `30.0` high-accuracy). |
| `PBS_SAM2_CHECKPOINT` | *(unset)* | Path to downloaded `.pt` SAM 2.1 checkpoint. |
| `PBS_HOST` | `127.0.0.1` | Server bind host. |
| `PBS_PORT` | `8080` | Server port. |

### Recommended `.env` for an 8 GB VRAM Workstation
```env
PBS_HARDWARE_PRESET=light
PBS_ASR_PROVIDER=faster-whisper
PBS_CONSENSUS_PROVIDER=ollama
PBS_OLLAMA_BASE_URL=http://127.0.0.1:11434
PBS_LLM_MODEL=qwen2.5:7b
PBS_GROUNDING_PROVIDER=florence2
PBS_TRACKING_PROVIDER=opencv-csrt
```

---

## 5. Migrating Data From an Existing Machine

All user media, annotations, and database records live inside `data/` (and settings in `.env`). Both are **gitignored** to protect IRB/participant data and local secrets.

1. **Stop the running server** on the old machine (`Ctrl+C`) so SQLite flushes all pending writes cleanly.
2. **Copy these two items** to the new machine (via external drive, encrypted transfer, or private network share):
   - `data/` (includes `pbs_lifeguarding.db`, `raw/`, `processed/`, `sessions/`, `exports/`, and `models/`)
   - `.env`
3. Place them in the root of your cloned `pbs-lifeguarding/` folder on the new machine.
4. **Check path portability:**
   - Video and session paths stored in `pbs_lifeguarding.db` are relative to the repo root (e.g., `data/raw/...`), so they work across machines automatically.
   - If `PBS_SAM2_CHECKPOINT` in `.env` contains an absolute path from the old machine (e.g., `C:\Users\OldName\...`), update it to a relative path like `data/models/sam2/sam2.1_hiera_tiny.pt` (or re-save in `/settings`).
5. **Optional offline model cache copy:** To avoid re-downloading Whisper/Florence-2/Ollama weights on a slow or air-gapped machine, copy:
   - Hugging Face cache: `%USERPROFILE%\.cache\huggingface` (Windows) or `~/.cache/huggingface` (macOS/Linux)
   - Ollama models: `%USERPROFILE%\.ollama\models` (Windows) or `~/.ollama/models` (macOS/Linux)

---

## 6. Starting, Verifying & Troubleshooting

### Start the Server
If you have already run `uv sync`, you can start the app quickly with:
```powershell
uv run --no-sync python -m pbs_lifeguarding
```
Open **`http://127.0.0.1:8080`** in Chrome or Edge.

### Verify Installation
- **Health endpoint:** `http://127.0.0.1:8080/api/health` should return `{"status":"ok",...}`.
- **Settings check:** Open `/settings` to confirm your providers and SAM 2.1 / CUDA status.
- **Automated test & lint suite:**
  ```powershell
  uv run --no-sync pytest
  uv run --no-sync ruff check .
  uv run --no-sync ruff format --check .
  uv run --no-sync mypy pbs_lifeguarding
  ```

### Common Troubleshooting
- **`No module named pbs_lifeguarding`:** You are running `uv run` from outside the cloned repo directory (`cd` into `pbs-lifeguarding` first).
- **Port `8080` already in use:** Override the port temporarily:
  ```powershell
  $env:PBS_PORT='8081'; uv run --no-sync python -m pbs_lifeguarding
  ```
- **Microphone not recording on `/annotate`:** Use `http://127.0.0.1:8080` or `http://localhost:8080` (browsers block `getUserMedia` on non-HTTPS remote origins) and allow microphone access in Chrome/Edge.
- **Missing `cv2` / `faster_whisper` / `transformers` after running `uv sync`:** Re-run with all extras together:
  ```powershell
  uv sync --python 3.12 --extra asr --extra vision --extra tracking
  ```

---

## 7. Unity Project Migration

When moving or setting up the companion Unity VR experiment project:
1. Copy the C# reference scripts from `unity/PbsLifeguarding/` (`PbsAnnotationModels.cs`, `PbsTrackInterpolator.cs`, `PbsEyeTrackingQuery.cs`) into your Unity project's `Assets/Scripts/` folder.
2. Export each finished video from `/tracking` using **Export `.pbsv` Bundle** (or **Export `.pbs.json`** + the CFR MP4 from `data/processed/`), and copy those assets into Unity (`StreamingAssets` or `Assets/`).
3. See [unity/PbsLifeguarding/README.md](unity/PbsLifeguarding/README.md) for wiring `PbsTrackInterpolator` and `PbsEyeTrackingQuery` with `VideoPlayer`.

---

## 8. Working Remotely from a Low-Spec Laptop (Linux Mint)

### Option A — Lightweight Local Mode on Linux Mint *(Offline Coding & CPU Video Processing)*
Video ingest (`PyAV` / `FFmpeg`), SQLite, NiceGUI, and **OpenCV CSRT tracking** run smoothly on a CPU-only laptop. Skip `--extra vision` so you don't pull multi-GB PyTorch/Florence-2 weights:

```bash
git clone https://github.com/lganson/pbs-lifeguarding.git
cd pbs-lifeguarding
uv sync --python 3.12 --extra tracking
# Optional: add --extra asr for local CPU Whisper (tiny/base)
```

Use a lightweight `.env` on the laptop:
```env
PBS_HARDWARE_PRESET=light
PBS_ASR_PROVIDER=mock             # or faster-whisper for short clips on CPU
PBS_CONSENSUS_PROVIDER=heuristic  # rule-based clustering, ~0 extra RAM
PBS_GROUNDING_PROVIDER=heuristic  # draw seed boxes manually on /tracking
PBS_TRACKING_PROVIDER=opencv-csrt # real CPU visual tracking
PBS_TRACKING_SAMPLE_FPS=6.0
```
*(If you want a tiny local LLM on CPU, `ollama pull qwen2.5:1.5b` or `qwen2.5:3b` works in ~1.5–3 GB RAM.)*

### Option B — Remote into Your Windows Desktop *(Tailscale + SSH Tunnel)*
If your Windows desktop (NVIDIA GPU) stays powered on at home, you can keep `PBS` and `Ollama` bound to `127.0.0.1` (no extra firewall ports exposed) and tunnel them securely from Linux Mint.

#### Windows Desktop Preparation Checklist *(Before You Leave)*
1. **Install Tailscale** on both your Windows desktop and Linux Mint laptop (sign into the same account; note your desktop's `100.x.y.z` Tailscale IP).
2. **Prevent Windows sleep:** In **Settings → System → Power & sleep**, set **When plugged in, put my device to sleep after → Never** (and disable hibernate if enabled).
3. **Enable Windows OpenSSH Server** in an **Administrator PowerShell**:
   ```powershell
   Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
   Start-Service sshd
   Set-Service -Name sshd -StartupType Automatic
   ```
   *(If using SSH keys with a Windows Administrator account, place your public key in `C:\ProgramData\ssh\administrators_authorized_keys` instead of `~/.ssh/authorized_keys`.)*
4. **Confirm services are running (or auto-start):** Ensure Ollama (`127.0.0.1:11434`) is running, and either leave `uv run --no-sync python -m pbs_lifeguarding` running or launch it over SSH when needed.
5. **Pre-trip test from a phone hotspot:** Connect your Linux Mint laptop to a mobile hotspot (to test outside your home LAN) and run:
   ```bash
   ssh -L 8080:127.0.0.1:8080 -L 11434:127.0.0.1:11434 <windows-user>@<desktop-tailscale-ip>
   ```
   - **Full remote mode:** Open `http://127.0.0.1:8080` in Chrome/Edge on Mint (browser microphone capture works on `127.0.0.1`, while Florence-2, Whisper, SAM 2.1, and Ollama run on your desktop GPU).
   - **Hybrid mode (local UI on Mint + remote Ollama):** Point `PBS_OLLAMA_BASE_URL=http://127.0.0.1:11434` in the laptop's `.env`.
   - Verify both endpoints respond (`http://127.0.0.1:8080/api/health` and `http://127.0.0.1:11434/api/tags`).

### Option C — OpenAI-Compatible API *(Non-IRB Test Videos Only)*
For synthetic or public test clips (never real IRB/participant transcripts), set `PBS_CONSENSUS_PROVIDER=openai-compatible` along with `PBS_LLM_API_URL`, `PBS_LLM_API_KEY`, and `PBS_LLM_MODEL` in your gitignored `.env`.

