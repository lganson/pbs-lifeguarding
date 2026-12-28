from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from nicegui import app as nicegui_app
from nicegui import ui

from pbs_lifeguarding import __version__
from pbs_lifeguarding.api.consensus import router as consensus_router
from pbs_lifeguarding.api.export import router as export_router
from pbs_lifeguarding.api.sessions import router as sessions_router
from pbs_lifeguarding.api.tracking import router as tracking_router
from pbs_lifeguarding.api.transcription import router as transcription_router
from pbs_lifeguarding.api.videos import router as videos_router
from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.db import create_db_engine, init_db
from pbs_lifeguarding.ui.annotate_page import register_annotate_page
from pbs_lifeguarding.ui.consensus_page import register_consensus_page
from pbs_lifeguarding.ui.settings_page import register_settings_page
from pbs_lifeguarding.ui.shell import render_shell
from pbs_lifeguarding.ui.tracking_page import register_tracking_page
from pbs_lifeguarding.ui.videos_page import register_videos_page


def register_api_routes(target_app: FastAPI, settings: AppSettings) -> None:
    """Register REST API endpoints on the given FastAPI application."""
    target_app.include_router(videos_router)
    target_app.include_router(sessions_router)
    target_app.include_router(transcription_router)
    target_app.include_router(consensus_router)
    target_app.include_router(tracking_router)
    target_app.include_router(export_router)

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        target_app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @target_app.get("/api/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": __version__,
            "preset": settings.hardware_preset,
        }


def register_ui_pages(settings: AppSettings, engine: object) -> None:
    """Register NiceGUI pages."""
    register_videos_page(settings, engine)
    register_annotate_page(settings, engine)
    register_consensus_page(settings, engine)
    register_tracking_page(settings, engine)
    register_settings_page(settings, engine)

    @ui.page("/")
    def dashboard_page() -> None:
        render_shell("/")
        with ui.column().classes("w-full max-w-7xl mx-auto px-6 py-8 gap-6"):
            with ui.column().classes("gap-1"):
                ui.label("Expert Video Annotation & VR Tracking Pipeline").classes(
                    "text-2xl font-semibold tracking-tight text-zinc-900"
                )
                ui.label(
                    "Ingest 2D pool footage, capture live expert think-aloud sessions, "
                    "and export normalized event tracks for Unity VR eye-tracking."
                ).classes("text-sm text-zinc-600")

            with ui.row().classes("w-full gap-4 items-stretch flex-wrap"):
                with ui.column().classes("pbs-card p-5 flex-1 min-w-[260px] gap-3"):
                    ui.label("01 // VIDEO INGEST").classes("pbs-mono text-xs text-zinc-500")
                    ui.label("Video Library & CFR Normalization").classes(
                        "text-base font-semibold text-zinc-900"
                    )
                    ui.label(
                        "Upload MP4 footage, verify frame rate stability, "
                        "and store immutable raw assets."
                    ).classes("text-sm text-zinc-600")
                    ui.link("Open Video Library", "/videos").classes(
                        "pbs-mono text-xs px-3 py-2 bg-zinc-900 text-white "
                        "rounded-sm w-fit no-underline"
                    )

                with ui.column().classes("pbs-card p-5 flex-1 min-w-[260px] gap-3"):
                    ui.label("02 // LIVE CAPTURE").classes("pbs-mono text-xs text-zinc-500")
                    ui.label("Live Expert Annotation").classes(
                        "text-base font-semibold text-zinc-900"
                    )
                    ui.label(
                        "Record expert voice commentary, playback telemetry, "
                        "and spatial click markers."
                    ).classes("text-sm text-zinc-600")
                    ui.link("Start Expert Session", "/annotate").classes(
                        "pbs-mono text-xs px-3 py-2 bg-zinc-900 text-white "
                        "rounded-sm w-fit no-underline"
                    )

                with ui.column().classes("pbs-card p-5 flex-1 min-w-[260px] gap-3"):
                    ui.label("03 // CONSENSUS & IRR").classes("pbs-mono text-xs text-zinc-500")
                    ui.label("Multi-Expert Event Review").classes(
                        "text-base font-semibold text-zinc-900"
                    )
                    ui.label(
                        "Cluster expert transcripts into canonical events, inspect "
                        "Krippendorff's alpha, and lock consensus."
                    ).classes("text-sm text-zinc-600")
                    ui.link("Open Consensus Review", "/consensus").classes(
                        "pbs-mono text-xs px-3 py-2 bg-zinc-900 text-white "
                        "rounded-sm w-fit no-underline"
                    )

                with ui.column().classes("pbs-card p-5 flex-1 min-w-[260px] gap-3"):
                    ui.label("04 // TRACKING QC").classes("pbs-mono text-xs text-zinc-500")
                    ui.label("Bounding-Box Tracking QC").classes(
                        "text-base font-semibold text-zinc-900"
                    )
                    ui.label(
                        "Inspect tracked bounding boxes, step frames, and queue "
                        "click-to-correct re-propagation."
                    ).classes("text-sm text-zinc-600")
                    ui.link("Open Tracking QC", "/tracking").classes(
                        "pbs-mono text-xs px-3 py-2 bg-zinc-900 text-white "
                        "rounded-sm w-fit no-underline"
                    )

                with ui.column().classes("pbs-card p-5 flex-1 min-w-[260px] gap-3"):
                    ui.label("SYSTEM // CONFIG").classes("pbs-mono text-xs text-zinc-500")
                    ui.label(f"Preset: {settings.hardware_preset}").classes(
                        "pbs-mono text-sm font-medium text-zinc-900"
                    )
                    ui.label(f"DB: {settings.db_path}").classes(
                        "pbs-mono text-xs text-zinc-600 break-all"
                    )


def create_app(settings: AppSettings | None = None, *, mount_ui: bool = True) -> FastAPI:
    """Initialize DB, configure FastAPI/NiceGUI app, and return FastAPI instance."""
    resolved = settings or AppSettings()
    resolved.ensure_dirs()
    engine = create_db_engine(resolved.db_path)
    init_db(engine)

    if mount_ui:
        nicegui_app.state.settings = resolved
        nicegui_app.state.engine = engine
        register_api_routes(nicegui_app, resolved)
        register_ui_pages(resolved, engine)
        return nicegui_app

    api_app = FastAPI(title="PBS Lifeguarding API", version=__version__)
    api_app.state.settings = resolved
    api_app.state.engine = engine
    register_api_routes(api_app, resolved)
    return api_app


def run_server() -> None:
    """Start the NiceGUI + FastAPI server."""
    settings = AppSettings()
    create_app(settings, mount_ui=True)
    ui.run(
        host=settings.host,
        port=settings.port,
        title="PBS Lifeguarding",
        reload=False,
        show=False,
    )
