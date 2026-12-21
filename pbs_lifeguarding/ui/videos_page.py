from __future__ import annotations

import tempfile
from pathlib import Path

from nicegui import events, ui
from sqlmodel import Session, select

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import ExpertSession, Video
from pbs_lifeguarding.services.video_ingest import ingest_video
from pbs_lifeguarding.ui.shell import render_shell


def register_videos_page(settings: AppSettings, engine: object) -> None:
    """Register the /videos Video Library NiceGUI page."""

    @ui.page("/videos")
    def videos_page() -> None:
        render_shell("/videos", subtitle="VIDEO INGEST & CFR NORMALIZATION")
        normalize_state = {"enabled": False}

        with ui.column().classes("w-full max-w-7xl mx-auto px-6 py-8 gap-6"):
            with (
                ui.row().classes("w-full items-end justify-between flex-wrap gap-4"),
                ui.column().classes("gap-1"),
            ):
                ui.label("Video Library").classes("text-2xl font-semibold text-zinc-900")
                ui.label(
                    "Upload pool footage to immutable raw storage and verify CFR timing."
                ).classes("text-sm text-zinc-600")

            with ui.column().classes("pbs-card w-full p-5 gap-4"):
                ui.label("INGEST NEW FOOTAGE").classes("pbs-mono text-xs text-zinc-500")
                ui.checkbox(
                    "Normalize to Constant Frame Rate (CFR) for Unity VideoPlayer",
                    value=False,
                    on_change=lambda e: normalize_state.__setitem__("enabled", bool(e.value)),
                ).classes("text-sm text-zinc-800")

                @ui.refreshable
                def video_table() -> None:
                    with Session(engine) as session:  # type: ignore[arg-type]
                        videos = list(session.exec(select(Video).order_by(Video.id.desc())).all())  # type: ignore[union-attr]
                        session_counts: dict[int, int] = {}
                        for v in videos:
                            if v.id is not None:
                                count = len(
                                    session.exec(
                                        select(ExpertSession).where(ExpertSession.video_id == v.id)
                                    ).all()
                                )
                                session_counts[v.id] = count

                    if not videos:
                        with ui.column().classes(
                            "w-full py-10 items-center justify-center border border-dashed "
                            "border-zinc-300 rounded-sm gap-2"
                        ):
                            ui.label("No videos ingested yet.").classes(
                                "text-sm font-medium text-zinc-700"
                            )
                            ui.label(
                                "Upload an MP4 file above to begin expert annotation."
                            ).classes("text-xs text-zinc-500")
                        return

                    with ui.column().classes("w-full divide-y divide-zinc-200"):
                        for v in videos:
                            with ui.row().classes(
                                "w-full py-3 items-center justify-between gap-4 flex-wrap"
                            ):
                                with ui.column().classes("gap-0.5"):
                                    ui.label(v.filename).classes(
                                        "text-sm font-semibold text-zinc-900"
                                    )
                                    ui.label(
                                        f"{v.width}x{v.height} | {v.fps:.2f} fps | "
                                        f"{v.duration_s:.1f}s ({v.frame_count} frames) | "
                                        f"sha256:{v.sha256[:10]}"
                                    ).classes("pbs-mono text-xs text-zinc-600")

                                with ui.row().classes("items-center gap-2"):
                                    cfr_text = "CFR NORMALIZED" if v.is_cfr_normalized else "RAW"
                                    ui.label(cfr_text).classes(
                                        "pbs-mono text-xs px-2 py-0.5 border border-zinc-300 "
                                        "bg-zinc-50 text-zinc-700"
                                    )
                                    vid = v.id or 0
                                    ui.label(f"{session_counts.get(vid, 0)} sessions").classes(
                                        "pbs-mono text-xs text-zinc-500"
                                    )
                                    ui.link(
                                        "Launch Expert Session",
                                        f"/annotate?video_id={vid}",
                                    ).classes(
                                        "pbs-mono text-xs px-3 py-1.5 bg-zinc-900 text-white "
                                        "rounded-sm no-underline"
                                    )

                async def handle_upload(e: events.UploadEventArguments) -> None:
                    suffix = Path(e.file.name).suffix or ".mp4"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp_path = Path(tmp.name)
                        tmp.write(await e.file.read())
                    try:
                        with Session(engine) as session:  # type: ignore[arg-type]
                            video, created = ingest_video(
                                session=session,
                                settings=settings,
                                source_path=tmp_path,
                                original_filename=e.file.name,
                                normalize_cfr=normalize_state["enabled"],
                            )
                        msg = (
                            f"Ingested {video.filename}"
                            if created
                            else f"Duplicate detected — linked existing {video.filename}"
                        )
                        ui.notify(msg, type="positive")
                        video_table.refresh()
                    except Exception as exc:
                        ui.notify(f"Ingest failed: {exc}", type="negative")
                    finally:
                        tmp_path.unlink(missing_ok=True)

                ui.upload(
                    label="Select or drop MP4 video",
                    auto_upload=True,
                    on_upload=handle_upload,
                ).props("accept=video/* flat bordered").classes("w-full")

            with ui.column().classes("pbs-card w-full p-5 gap-3"):
                ui.label("INGESTED ASSETS").classes("pbs-mono text-xs text-zinc-500")
                video_table()
