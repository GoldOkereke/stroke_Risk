from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def _test_env(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Set safe defaults for tests.

    The app uses a SQLite DB under project root by default. For tests we direct it
    to a temporary SQLite file to avoid touching real dev data.
    """
    tmp_root = tmp_path_factory.mktemp("stroke_shield_test")
    db_path = Path(tmp_root) / "test.db"

    os.environ.setdefault("APP_ENV", "test")
    os.environ.setdefault("DEBUG", "0")
    os.environ.setdefault("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")


@pytest.fixture()
def fastapi_app():
    """Import the FastAPI app after env is configured."""
    # Import inside the fixture so env vars are in place first.
    from app.core.config import get_settings

    get_settings.cache_clear()

    from app.main import app

    return app


@pytest.fixture()
def client(fastapi_app):
    from fastapi.testclient import TestClient

    return TestClient(fastapi_app)

