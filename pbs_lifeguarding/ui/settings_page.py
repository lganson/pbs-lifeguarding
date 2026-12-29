from __future__ import annotations

from typing import Any

from nicegui import run, ui

from pbs_lifeguarding.config import AppSettings, save_settings_to_env
from pbs_lifeguarding.providers.tracking import download_sam2_checkpoint, get_sam2_status
from pbs_lifeguarding.ui.shell import render_shell


def register_settings_page(settings: AppSettings, engine: object) -> None:
    """Register the /settings AI provider & tracking defaults page."""
    _ = engine

    @ui.page("/settings")
    def settings_page() -> None:
        render_shell("/settings", subtitle="LOCAL AI PROVIDERS & DEFAULTS")

        draft: dict[str, Any] = {
            "hardware_preset": settings.hardware_preset,
            "asr_provider": settings.asr_provider,
            "consensus_provider": settings.consensus_provider,
            "ollama_base_url": settings.ollama_base_url,
            "llm_model": settings.llm_model or "",
            "grounding_provider": settings.grounding_provider,
            "tracking_provider": settings.tracking_provider,
            "tracking_sample_fps": settings.tracking_sample_fps,
            "sam2_checkpoint": settings.sam2_checkpoint or "",
        }

        with ui.column().classes("w-full max-w-4xl mx-auto px-6 py-6 gap-5"):
            with ui.column().classes("gap-1"):
                ui.label("Model & Tracking Settings").classes(
                    "text-xl font-semibold tracking-tight text-zinc-900"
                )
                ui.label(
                    "Switch local AI providers and default tracking parameters. "
                    "Changes apply immediately and persist to your gitignored .env file."
                ).classes("text-sm text-zinc-600")

            with ui.column().classes("pbs-card w-full p-5 gap-4"):
                ui.label("HARDWARE & SPEECH / CONSENSUS").classes("pbs-mono text-xs text-zinc-500")
                with ui.row().classes("w-full gap-4 flex-wrap"):
                    ui.select(
                        options={
                            "light": "Light (8 GB VRAM / CPU)",
                            "balanced": "Balanced (12–16 GB VRAM)",
                            "high-accuracy": "High Accuracy (24+ GB VRAM)",
                        },
                        value=draft["hardware_preset"],
                        label="Hardware Preset",
                        on_change=lambda e: draft.__setitem__("hardware_preset", e.value),
                    ).classes("min-w-[240px] flex-1")

                    ui.select(
                        options={
                            "faster-whisper": "Faster-Whisper (Local ASR)",
                            "mock": "Mock ASR (Dev/Test)",
                        },
                        value=draft["asr_provider"],
                        label="ASR Provider",
                        on_change=lambda e: draft.__setitem__("asr_provider", e.value),
                    ).classes("min-w-[220px] flex-1")

                with ui.row().classes("w-full gap-4 flex-wrap"):
                    ui.select(
                        options={
                            "heuristic": "Heuristic (Local Rules)",
                            "ollama": "Ollama (Local LLM)",
                            "openai-compatible": "OpenAI-Compatible API",
                        },
                        value=draft["consensus_provider"],
                        label="Consensus Provider",
                        on_change=lambda e: draft.__setitem__("consensus_provider", e.value),
                    ).classes("min-w-[220px] flex-1")

                    ui.input(
                        label="Ollama Base URL",
                        value=draft["ollama_base_url"],
                        on_change=lambda e: draft.__setitem__(
                            "ollama_base_url", str(e.value or "")
                        ),
                    ).classes("min-w-[240px] flex-1")

                    ui.input(
                        label="LLM Model (e.g. qwen2.5:7b)",
                        value=draft["llm_model"],
                        on_change=lambda e: draft.__setitem__("llm_model", str(e.value or "")),
                    ).classes("min-w-[220px] flex-1")

            with ui.column().classes("pbs-card w-full p-5 gap-4"):
                ui.label("VISUAL GROUNDING & TRACKING").classes("pbs-mono text-xs text-zinc-500")
                with ui.row().classes("w-full gap-4 flex-wrap"):
                    ui.select(
                        options={
                            "heuristic": "Heuristic (Default Seed Box)",
                            "florence2": "Florence-2 (Local VLM)",
                            "qwen25-vl": "Qwen2.5-VL (Local VLM)",
                        },
                        value=draft["grounding_provider"],
                        label="Grounding Provider",
                        on_change=lambda e: draft.__setitem__("grounding_provider", e.value),
                    ).classes("min-w-[220px] flex-1")

                    ui.select(
                        options={
                            "interpolated": "Interpolated (Manual)",
                            "opencv-csrt": "OpenCV CSRT (Local CPU)",
                            "sam2": "SAM 2.1 (Local GPU)",
                        },
                        value=draft["tracking_provider"],
                        label="Default Tracker",
                        on_change=lambda e: draft.__setitem__("tracking_provider", e.value),
                    ).classes("min-w-[220px] flex-1")

                with ui.row().classes("w-full gap-4 flex-wrap"):
                    ui.number(
                        label="Tracking Sample FPS (blank = preset)",
                        value=draft["tracking_sample_fps"],
                        min=1.0,
                        max=60.0,
                        step=1.0,
                        on_change=lambda e: draft.__setitem__("tracking_sample_fps", e.value),
                    ).classes("min-w-[240px] flex-1")

                    ckpt_input = ui.input(
                        label="SAM 2.1 Checkpoint Path",
                        value=draft["sam2_checkpoint"],
                        on_change=lambda e: draft.__setitem__(
                            "sam2_checkpoint", str(e.value or "")
                        ),
                    ).classes("min-w-[280px] flex-1")

                @ui.refreshable
                def sam2_status_panel() -> None:
                    info = get_sam2_status(settings)
                    with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label(f"SAM2 MODEL: {info['model_name']}").classes(
                                "pbs-mono text-[11px] px-2 py-0.5 border border-zinc-300"
                            )
                            pkg_cls = (
                                "border-emerald-300 bg-emerald-50 text-emerald-800"
                                if info["sam2_installed"]
                                else "border-amber-300 bg-amber-50 text-amber-800"
                            )
                            ui.label(
                                "sam2 pkg: OK" if info["sam2_installed"] else "sam2 pkg: missing"
                            ).classes(f"pbs-mono text-[11px] px-2 py-0.5 border {pkg_cls}")
                            cuda_cls = (
                                "border-emerald-300 bg-emerald-50 text-emerald-800"
                                if info["cuda_available"]
                                else "border-zinc-300 bg-zinc-50 text-zinc-700"
                            )
                            ui.label("CUDA: OK" if info["cuda_available"] else "CUDA: CPU").classes(
                                f"pbs-mono text-[11px] px-2 py-0.5 border {cuda_cls}"
                            )
                            ckpt_cls = (
                                "border-emerald-300 bg-emerald-50 text-emerald-800"
                                if info["checkpoint_exists"]
                                else "border-amber-300 bg-amber-50 text-amber-800"
                            )
                            ui.label(
                                "Checkpoint: OK"
                                if info["checkpoint_exists"]
                                else "Checkpoint: missing"
                            ).classes(f"pbs-mono text-[11px] px-2 py-0.5 border {ckpt_cls}")

                        async def _download_ckpt() -> None:
                            preset_val = draft["hardware_preset"]
                            preset = str(preset_val or "balanced")
                            dest = settings.data_dir / "models" / "sam2"
                            try:
                                ui.notify(
                                    f"Downloading SAM 2.1 checkpoint ({preset})...", type="info"
                                )
                                path = await run.io_bound(download_sam2_checkpoint, preset, dest)
                                draft["sam2_checkpoint"] = str(path)
                                settings.hardware_preset = preset_val
                                settings.sam2_checkpoint = str(path)
                                ckpt_input.value = str(path)
                                save_settings_to_env(settings)
                                sam2_status_panel.refresh()
                                ui.notify(
                                    f"Downloaded {path.name} and saved .env.", type="positive"
                                )
                            except Exception as exc:
                                ui.notify(f"Checkpoint download failed: {exc}", type="negative")

                        ui.button("Download SAM 2.1 Checkpoint", on_click=_download_ckpt).props(
                            "outline color=dark size=sm"
                        ).classes("pbs-mono text-xs")

                sam2_status_panel()

            def _apply_and_save() -> None:
                settings.hardware_preset = draft["hardware_preset"]
                settings.asr_provider = draft["asr_provider"]
                settings.consensus_provider = draft["consensus_provider"]
                settings.ollama_base_url = str(draft["ollama_base_url"]).strip() or (
                    "http://127.0.0.1:11434"
                )
                model_clean = str(draft["llm_model"]).strip()
                settings.llm_model = model_clean or None
                settings.grounding_provider = draft["grounding_provider"]
                settings.tracking_provider = draft["tracking_provider"]
                raw_fps = draft["tracking_sample_fps"]
                settings.tracking_sample_fps = float(raw_fps) if raw_fps not in (None, "") else None
                ckpt_clean = str(draft["sam2_checkpoint"]).strip()
                settings.sam2_checkpoint = ckpt_clean or None
                save_settings_to_env(settings)
                sam2_status_panel.refresh()
                ui.notify("Settings applied and saved to .env.", type="positive")

            with ui.row().classes("w-full justify-end gap-3"):
                ui.button("Apply & Save to .env", on_click=_apply_and_save).props(
                    "unelevated color=dark"
                ).classes("pbs-mono text-xs")
