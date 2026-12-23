"""One-click weights creator for the backend.

This project uses:
- TensorFlow/Keras for the CNN (`app.ml.cnn_model.AFibCNN`)
- scikit-learn IsolationForest + StandardScaler saved with joblib

So we save weights/models in the formats the code already expects:
- CNN weights: `<project_root>/weights/afib_cnn_ecg.weights.h5`
  (we accept `afib_cnn_ecg.keras` as a logical name; Keras requires `.weights.h5`)
- IsolationForest priors:
  `<project_root>/weights/isolation_forest/{stream}_prior.pkl`
  `<project_root>/weights/isolation_forest/{stream}_scaler.pkl`

By default this script creates *dummy* weights (randomly initialized CNN, random
Gaussian data for IF priors) so the app can run end-to-end without datasets.
If you want real training, run the training modules instead (train_cnn.py, etc.).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.ml.cnn_model import AFibCNN
from app.services.isolation_forest import IFStream, IsolationForestService


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_dummy_cnn(weights_dir: Path, input_shape: tuple[int, int] = (7500, 1)) -> Path:
    """Create a CNN with random initialization and save weights."""
    _ensure_dir(weights_dir)

    model = AFibCNN()
    model.build(input_shape)

    # Use logical filename; AFibCNN.save() will produce `.weights.h5`.
    logical = weights_dir / "afib_cnn_ecg.keras"
    model.save(logical)

    # Actual file produced by the model.save() helper.
    actual = weights_dir / "afib_cnn_ecg.weights.h5"
    return actual


def save_dummy_if_priors(weights_dir: Path) -> dict[str, Path]:
    """Train and save population prior IF models from random feature matrices."""
    _ensure_dir(weights_dir)

    service = IsolationForestService(user_id="prior", weights_dir=weights_dir)

    # Feature matrix shapes match what the pipeline currently produces:
    # - facial: our face analyzer uses 5-6 asymmetry metrics (we use 6 here)
    # - dysarthria: 10 features
    # - parkinsons: 7 features
    # - cardiac: segmentation produces 5 HRV-like features
    priors: dict[IFStream, np.ndarray] = {
        IFStream.FACIAL: np.random.normal(0, 1, size=(200, 6)),
        IFStream.DYSARTHRIA: np.random.normal(0, 1, size=(200, 10)),
        IFStream.PARKINSONS: np.random.normal(0, 1, size=(200, 7)),
        IFStream.CARDIAC: np.random.normal(0, 1, size=(200, 5)),
    }

    for stream, X in priors.items():
        service.load_population_prior_from_matrix(stream, X)

    out_dir = weights_dir / "isolation_forest"
    return {
        f"{s.value}_prior": out_dir / f"{s.value}_prior.pkl"
        for s in priors.keys()
    } | {
        f"{s.value}_scaler": out_dir / f"{s.value}_scaler.pkl"
        for s in priors.keys()
    }


def write_metadata(weights_dir: Path, paths: dict[str, str]) -> Path:
    _ensure_dir(weights_dir)
    meta_path = weights_dir / "metadata.json"
    meta = {
        "created_at_utc": _utc_now(),
        "type": "dummy_weights_for_testing",
        "paths": paths,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create model weight files for Stroke Shield backend.")
    parser.add_argument(
        "--mode",
        choices=["dummy", "train"],
        default="dummy",
        help="dummy: create random weights; train: train using your local datasets.",
    )
    parser.add_argument(
        "--cnn-window-seconds",
        type=int,
        default=30,
        help="CNN input window length in seconds (default: 30). Used to set the dummy input shape.",
    )
    parser.add_argument(
        "--cnn-fs",
        type=int,
        default=250,
        help="Sampling rate used to compute dummy CNN input shape (default: 250Hz).",
    )
    parser.add_argument(
        "--skip-cnn",
        action="store_true",
        help="Skip CNN weights creation/training.",
    )
    parser.add_argument(
        "--skip-if",
        action="store_true",
        help="Skip IsolationForest prior training/saving.",
    )
    args = parser.parse_args()

    settings = get_settings()
    weights_dir = settings.project_root / "weights"

    created: dict[str, str] = {}

    if args.mode == "dummy":
        if not args.skip_cnn:
            window_samples = int(args.cnn_window_seconds * args.cnn_fs)
            cnn_weights = save_dummy_cnn(weights_dir, input_shape=(window_samples, 1))
            created["cnn_weights"] = str(cnn_weights)
        if not args.skip_if:
            if_paths = save_dummy_if_priors(weights_dir)
            created |= {k: str(v) for k, v in if_paths.items()}

    if args.mode == "train":
        # Train using datasets (can take a long time depending on your machine).
        if not args.skip_cnn:
            from app.ml.train_cnn import train_ecg_model, train_ppg_transfer

            train_ecg_model()
            train_ppg_transfer()
            created["cnn_ecg_weights"] = str(weights_dir / "afib_cnn_ecg.weights.h5")
            created["cnn_ppg_weights"] = str(weights_dir / "afib_cnn_ppg.weights.h5")

        if not args.skip_if:
            from app.ml.train_isolation_forest import train_isolation_forests

            train_isolation_forests()
            created["if_dir"] = str(weights_dir / "isolation_forest")

    meta = write_metadata(
        weights_dir,
        created,
    )

    if created:
        print("Created:")
        for k, v in created.items():
            print(f"- {k}: {v}")
    print(f"Wrote metadata: {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
