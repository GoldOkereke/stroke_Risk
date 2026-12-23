"""SQLAlchemy session setup.

This file creates:
- an Engine (connection pool to the database)
- a SessionLocal factory (creates DB sessions)
- a `get_db()` dependency for FastAPI routes

We default to SQLite so the backend runs with zero external dependencies.
"""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Base class for all ORM models."""


def _build_database_url() -> str:
    """Resolve the DB URL from settings (defaults to a local SQLite file)."""
    settings = get_settings()
    if settings.database_url:
        return settings.database_url
    # Store DB under project root so paths are predictable on Windows/Linux.
    db_path = settings.project_root / "storage" / "app.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path.as_posix()}"


DATABASE_URL = _build_database_url()

# `check_same_thread=False` is required when using SQLite with FastAPI because
# requests can run in different threads.
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)

# `autocommit=False` and `autoflush=False` are the common, safe defaults.
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def get_db() -> Generator:
    """FastAPI dependency that yields a DB session and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

