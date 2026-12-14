"""Database engine, session factory and declarative base.

The endpoints use synchronous SQLAlchemy (`db.query(...)`), so this module
provides a `Session` per request rather than an `AsyncSession`.

Connection target:
- `DATABASE_URL` if set in the environment / .env
- otherwise `stroke_shield.db` next to the backend folder, so the app runs
  without any configuration.
"""

from __future__ import annotations

from collections.abc import Generator

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from app.core.config import get_settings

settings = get_settings()

# Default to a file beside the backend (backend/stroke_shield.db) so the
# database location does not depend on the process working directory.
_DEFAULT_SQLITE_PATH = Path(__file__).resolve().parents[2] / "stroke_shield.db"
DATABASE_URL = settings.database_url or f"sqlite:///{_DEFAULT_SQLITE_PATH.as_posix()}"

# SQLite only allows a connection to be used from the thread that created it
# unless this flag is off; FastAPI runs sync endpoints in a worker thread pool.
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=_connect_args, future=True)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    # Objects stay usable after commit, which matters when a response is built
    # from a record that was just written.
    expire_on_commit=False,
)

# Every ORM model in app/db/models.py inherits from this metadata registry.
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: yield a session for one request, always close it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create any missing tables. Safe to call on every startup."""
    # Import models so their tables are registered on Base.metadata first.
    import app.db.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
