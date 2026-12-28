from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import av
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.db import create_db_engine, init_db
from pbs_lifeguarding.main import create_app


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> AppSettings:
    """Provide isolated temporary data directories and SQLite DB for tests."""
    settings = AppSettings(
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "pbs_test.db",
        asr_provider="mock",
        consensus_provider="heuristic",
        grounding_provider="heuristic",
        tracking_provider="interpolated",
    )
    settings.ensure_dirs()
    return settings


@pytest.fixture()
def db_session(tmp_settings: AppSettings) -> Generator[Session, None, None]:
    """Yield a fresh SQLite session with all tables initialized."""
    engine = create_db_engine(tmp_settings.db_path)
    init_db(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


@pytest.fixture()
def api_client(tmp_settings: AppSettings) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to an isolated test database."""
    fastapi_app = create_app(tmp_settings, mount_ui=False)
    with TestClient(fastapi_app) as client:
        yield client


@pytest.fixture()
def synthetic_mp4(tmp_path: Path) -> Path:
    """Create a tiny synthetic 320x240 30fps MP4 clip for testing."""
    out_path = tmp_path / "synthetic_pool.mp4"
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = 320
        stream.height = 240
        stream.pix_fmt = "yuv420p"
        for i in range(15):
            frame = av.VideoFrame(320, 240, "rgb24")
            for plane in frame.planes:
                plane.update(bytes([min(255, i * 16)] * plane.buffer_size))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return out_path
