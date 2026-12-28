from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, event
from sqlmodel import Session, SQLModel, create_engine

import pbs_lifeguarding.models  # noqa: F401  # ensure all tables are registered


def create_db_engine(db_path: Path) -> Engine:
    """Create a SQLite engine with foreign key enforcement enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create all SQLModel tables if they do not exist and apply lightweight migrations."""
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        cols = {
            row[1] for row in conn.exec_driver_sql("PRAGMA table_info(track_keyframes)").fetchall()
        }
        if cols and "is_manual" not in cols:
            conn.exec_driver_sql(
                "ALTER TABLE track_keyframes ADD COLUMN is_manual BOOLEAN NOT NULL DEFAULT 0"
            )


def session_scope(engine: Engine) -> Generator[Session, None, None]:
    """Provide a transactional SQLModel session."""
    with Session(engine) as session:
        yield session
