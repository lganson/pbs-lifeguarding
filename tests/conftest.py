from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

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
