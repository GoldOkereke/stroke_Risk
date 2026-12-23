from pathlib import Path

import pytest

from app.core.config import (
    DatasetNotAvailableError,
    Settings,
)


def test_settings_load_defaults_without_env_file():
    settings = Settings(_env_file=None)

    assert settings.app_name == "Stroke Shield"
    assert settings.api_v1_prefix == "/api/v1"
    assert settings.datasets_root == settings.project_root / "datasets"
    assert settings.upload_dir == settings.project_root / "storage/uploads"
    assert settings.model_dir == settings.project_root / "storage/models"


def test_env_overrides_and_cors_parsing(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_NAME=Custom Shield",
                "DEBUG=false",
                "BACKEND_CORS_ORIGINS=http://localhost:3000, https://stroke.local",
                f"DATASETS_ROOT={tmp_path.as_posix()}/datasets",
                "PARKINSONS_CSV=speech/custom.csv",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.app_name == "Custom Shield"
    assert settings.debug is False
    assert settings.backend_cors_origins == [
        "http://localhost:3000",
        "https://stroke.local",
    ]
    assert settings.datasets_root == (tmp_path / "datasets").resolve()
    assert settings.parkinsons_csv == (tmp_path / "datasets" / "speech/custom.csv").resolve()


def test_existing_datasets_resolve_correctly():
    settings = Settings(_env_file=None)

    assert settings.afdb_dir == (
        settings.project_root / "datasets/cardiac/mitbih_af/files/afdb"
    ).resolve()
    assert settings.afdb_records_file == (
        settings.project_root / "datasets/cardiac/mitbih_af/RECORDS"
    ).resolve()
    assert settings.parkinsons_csv == (
        settings.project_root / "datasets/speech/uci_parkinsons/parkinsons.csv"
    ).resolve()


def test_missing_dataset_does_not_fail_startup(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        DATASETS_ROOT=tmp_path,
        PARKINSONS_CSV="speech/missing.csv",
    )

    assert settings.parkinsons_csv == (tmp_path / "speech/missing.csv").resolve()
    assert settings.is_dataset_available("parkinsons_csv") is False


def test_require_dataset_raises_clear_error_for_missing_path(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        DATASETS_ROOT=tmp_path,
        AFDB_DIR="cardiac/missing_afdb",
    )

    with pytest.raises(DatasetNotAvailableError) as exc_info:
        settings.require_dataset("afdb_dir")

    assert "afdb_dir" in str(exc_info.value)
    assert "does not exist" in str(exc_info.value)
