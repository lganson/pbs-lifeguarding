from __future__ import annotations

from pathlib import Path

from nicegui import ui

NAV_ITEMS = [
    ("Dashboard", "/"),
    ("Video Library", "/videos"),
    ("Live Annotate", "/annotate"),
    ("Consensus", "/consensus"),
    ("Tracking QC", "/tracking"),
    ("Settings", "/settings"),
]

_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def static_asset_url(filename: str) -> str:
    """Return a cache-busted /static/<filename> URL using the file mtime."""
    asset_path = _STATIC_DIR / filename
    if asset_path.is_file():
        return f"/static/{filename}?v={asset_path.stat().st_mtime_ns}"
    return f"/static/{filename}"


def render_shell(active_path: str, subtitle: str = "LOCAL-FIRST RESEARCH WORKBENCH") -> None:
    """Render the persistent industrial-precision navigation header."""
    ui.add_head_html(
        """
        <style>
          body { background: #f5f5f4; color: #18181b; font-family: Inter, system-ui, sans-serif; }
          .pbs-mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
          .pbs-card {
            background: #ffffff;
            border: 1px solid #d4d4d8;
            border-radius: 2px;
          }
          .pbs-nav-link {
            padding: 6px 12px;
            border: 1px solid transparent;
            border-radius: 2px;
            font-size: 0.875rem;
            font-weight: 500;
            text-decoration: none;
            color: #d4d4d8;
            transition: background-color 120ms ease, color 120ms ease;
          }
          .pbs-nav-link:hover { background: #27272a; color: #ffffff; }
          .pbs-nav-link-active {
            background: #27272a;
            border-color: #52525b;
            color: #facc15;
          }
        </style>
        """
    )

    with (
        ui.header().classes("bg-zinc-950 text-zinc-100 border-b border-zinc-800 px-6 py-3"),
        ui.row().classes("w-full max-w-7xl mx-auto items-center justify-between gap-4"),
    ):
        with ui.row().classes("items-center gap-3"):
            ui.label("PBS // LIFEGUARDING").classes(
                "pbs-mono text-sm font-bold tracking-wider text-zinc-100"
            )
            ui.label(subtitle).classes(
                "pbs-mono text-xs px-2 py-0.5 border border-zinc-700 text-zinc-400"
            )

        with ui.row().classes("items-center gap-2"):
            for label, path in NAV_ITEMS:
                cls = "pbs-nav-link pbs-nav-link-active" if path == active_path else "pbs-nav-link"
                ui.link(label, path).classes(cls)
