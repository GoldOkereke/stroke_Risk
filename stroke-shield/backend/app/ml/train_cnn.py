from __future__ import annotations

from pathlib import Path
from typing import Tuple
import sys

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils import resample

from app.core.config import get_settings
from app.ml.cnn_model import AFibCNN
from app.services.ingestion import IngestionService
from app.services.segmentation import SegmentationService


def _normalize_splits(
    X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit normalisation on train only, then apply to val and test.

    This prevents data leakage from test/val statistics influencing training.
    """
    X_train = X_train.astype(np.float32)
    mean = float(np.mean(X_train))
    std = float(np.std(X_train)) + 1e-6
    if not np.isfinite(mean) or not np.isfinite(std):
        return X_train, X_val.astype(np.float32), X_test.astype(np.float32)
    return (
        (X_train - mean) / std,
        (X_val.astype(np.float32) - mean) / std,
        (X_test.astype(np.float32) - mean) / std,
    )


def train_ecg_model() -> None:
    settings = get_settings()
    weights_dir = settings.project_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    ingestion = IngestionService()
    segmenter = SegmentationService()

    # Recording-level split — all segments from a record stay together.
    # This prevents patient-level data leakage where the model memorises
    # individual recording characteristics rather than generalised AFib patterns.
    # All 23 available MIT-BIH AF records are used (70/15/15 split).
    train_records = ["04015","04043","04048","04126","04746","04908","04936",
                     "05091","05121","05261","06426","06453","06995","07162","07859","07879"]
    val_records   = ["07910","08215","08219"]
    test_records  = ["08378","08405","08434","08455"]

    def _load_records(record_ids: list[str]) -> Tuple[np.ndarray, np.ndarray]:
        segs, labs = [], []
        for record_id in record_ids:
            raw = ingestion.load_mitbih(record_id)
            result = segmenter.segment(raw)
            if result.cnn_labels.size == 0:
                continue
            print(f"  {record_id}: {len(result.cnn_labels)} segments, "
                  f"labels={set(result.cnn_labels)}")
            segs.append(result.cnn_input)
            labs.append(np.array(
                [1 if "AF" in lbl.upper() else 0 for lbl in result.cnn_labels]
            ))
        if not segs:
            return np.empty((0,)), np.empty((0,))
        X = np.nan_to_num(np.concatenate(segs, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(np.concatenate(labs, axis=0), nan=0.0).astype(int)
        return X, y

    print("Loading train records:", train_records)
    X_train, y_train = _load_records(train_records)
    print("Loading val records:", val_records)
    X_val, y_val = _load_records(val_records)
    print("Loading test records:", test_records)
    X_test, y_test = _load_records(test_records)

    if X_train.size == 0:
        raise RuntimeError("No ECG segments available for training.")

    # Fit normalisation on train only to prevent leakage
    X_train, X_val, X_test = _normalize_splits(X_train, X_val, X_test)
    print("ECG train mean/std after norm:", float(np.mean(X_train)), float(np.std(X_train)))

    # Oversample minority class in TRAIN only (never touch val/test)
    if len(np.unique(y_train)) > 1:
        X_afib = X_train[y_train == 1]
        y_afib = y_train[y_train == 1]
        X_normal = X_train[y_train == 0]
        y_normal = y_train[y_train == 0]
        if len(X_afib) > 0 and len(X_normal) > 0:
            n_majority = max(len(X_afib), len(X_normal))
            if len(X_afib) < len(X_normal):
                X_afib, y_afib = resample(X_afib, y_afib, replace=True, n_samples=n_majority, random_state=42)
            else:
                X_normal, y_normal = resample(X_normal, y_normal, replace=True, n_samples=n_majority, random_state=42)
            X_train = np.concatenate([X_normal, X_afib])
            y_train = np.concatenate([y_normal, y_afib])

    print("=" * 60)
    print("ECG LABEL DISTRIBUTION (recording-level split)")
    print("=" * 60)
    print("TRAIN:", np.unique(y_train, return_counts=True))
    print("VAL:", np.unique(y_val, return_counts=True))
    print("TEST:", np.unique(y_test, return_counts=True))
    print("=" * 60)

    if len(np.unique(y_train)) > 1:
        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(y_train),
            y=y_train,
        )
        class_weight = dict(enumerate(class_weights))
        print("ECG class weights:", class_weight)
    else:
        class_weight = None
        print("Warning: training labels contain only one class. Model may not learn discriminative features.")

    model = AFibCNN()
    model.build((X_train.shape[1], X_train.shape[2]))
    model.train(
        X_train,
        y_train,
        X_val,
        y_val,
        class_weight=class_weight,
        checkpoint_path=weights_dir / "afib_cnn_ecg_best.weights.h5",
    )
    model.save(weights_dir / "afib_cnn_ecg.weights.h5")

    metrics = model.evaluate(X_test, y_test)
    print("ECG test metrics:", metrics)
    print("Validation-calibrated threshold:", model.threshold)

    # Debug predictions
    probs = model.predict(X_test)
    preds = (probs >= model.threshold).astype(int)
    print("ECG predictions unique:", np.unique(preds))
    print("ECG prediction counts:", np.unique(preds, return_counts=True))
    from sklearn.metrics import confusion_matrix
    print("ECG confusion matrix:\n", confusion_matrix(y_test, preds))

    # Inspect probabilities
    print("Min prob:", probs.min())
    print("Max prob:", probs.max())
    print("Sample probs:", probs[:20])

    # Test-set threshold for diagnostics only
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_test, probs)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    print("Test-derived optimal threshold (diagnostic):", optimal_threshold)

    preds_opt = (probs > optimal_threshold).astype(int)
    print("Optimal confusion matrix (diagnostic):\n", confusion_matrix(y_test, preds_opt))


def train_ppg_transfer() -> None:
    settings = get_settings()
    weights_dir = settings.project_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    ingestion = IngestionService()
    segmenter = SegmentationService()

    # Recording-level split using all available MIMIC-Perform records.
    # 19 AF records, 16 non-AF records — split 70/15/15 by recording.
    train_af     = [f"mimic_perform_af_{i:03d}" for i in range(1, 14)]   # 001-013
    val_af       = [f"mimic_perform_af_{i:03d}" for i in range(14, 17)]  # 014-016
    test_af      = [f"mimic_perform_af_{i:03d}" for i in range(17, 20)]  # 017-019
    train_non_af = [f"mimic_perform_non_af_{i:03d}" for i in range(1, 12)]  # 001-011
    val_non_af   = [f"mimic_perform_non_af_{i:03d}" for i in range(12, 15)] # 012-014
    test_non_af  = [f"mimic_perform_non_af_{i:03d}" for i in range(15, 17)] # 015-016

    def _load_mimic_records(record_ids: list[str], dataset: str, label: str) -> Tuple[np.ndarray, np.ndarray]:
        segs, labs = [], []
        for record_id in record_ids:
            raw = ingestion.load_mimic(record_id, dataset=dataset, label=label)
            # Use 10s windows with 75% overlap — MIMIC-Perform recordings are much
            # shorter than MIT-BIH AF, so 30s windows yield only ~79 segments/record.
            # 10s/75% gives ~6x more segments per recording.
            result = segmenter.segment(raw, window_seconds=10, overlap=0.75)
            if result.cnn_labels.size == 0:
                continue
            print(f"  {record_id}: {len(result.cnn_labels)} segments")
            segs.append(result.cnn_input)
            labs.append(np.array(
                [1 if "AF" in lbl.upper() else 0 for lbl in result.cnn_labels]
            ))
        if not segs:
            return np.empty((0,)), np.empty((0,))
        X = np.nan_to_num(np.concatenate(segs, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(np.concatenate(labs, axis=0), nan=0.0).astype(int)
        return X, y

    print("Loading PPG train records...")
    Xta, yta = _load_mimic_records(train_af, "mimic_perform_af_wfdb", "AFIB")
    Xtn, ytn = _load_mimic_records(train_non_af, "mimic_perform_non_af_wfdb", "NORMAL")
    print("Loading PPG val records...")
    Xva, yva = _load_mimic_records(val_af, "mimic_perform_af_wfdb", "AFIB")
    Xvn, yvn = _load_mimic_records(val_non_af, "mimic_perform_non_af_wfdb", "NORMAL")
    print("Loading PPG test records...")
    Xsa, ysa = _load_mimic_records(test_af, "mimic_perform_af_wfdb", "AFIB")
    Xsn, ysn = _load_mimic_records(test_non_af, "mimic_perform_non_af_wfdb", "NORMAL")

    def _cat(*pairs):
        xs = [p[0] for p in pairs if p[0].size > 0]
        ys = [p[1] for p in pairs if p[1].size > 0]
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    X_train, y_train = _cat((Xta, yta), (Xtn, ytn))
    X_val,   y_val   = _cat((Xva, yva), (Xvn, yvn))
    X_test,  y_test  = _cat((Xsa, ysa), (Xsn, ysn))

    if X_train.size == 0:
        raise RuntimeError("No PPG segments available for training.")

    # Fit normalisation on train only
    X_train, X_val, X_test = _normalize_splits(X_train, X_val, X_test)

    print("=" * 60)
    print("PPG LABEL DISTRIBUTION (recording-level split)")
    print("=" * 60)
    print("TRAIN:", np.unique(y_train, return_counts=True))
    print("VAL:", np.unique(y_val, return_counts=True))
    print("TEST:", np.unique(y_test, return_counts=True))
    print("=" * 60)

    print("PPG train label distribution:", dict(zip(*np.unique(y_train, return_counts=True))))
    if len(np.unique(y_train)) > 1:
        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(y_train),
            y=y_train,
        )
        class_weight = dict(enumerate(class_weights))
        print("PPG class weights:", class_weight)
    else:
        class_weight = None
        print("Warning: PPG training labels contain only one class. Transfer learning may not work properly.")

    # Train PPG from scratch. ECG/PPG are fundamentally different waveform types
    # (ECG: QRS at 250Hz; PPG: photoplethysmographic at 125Hz), so frozen ECG
    # conv filters produce inverted/useless features for PPG. The 6x more data
    # from 10s windows is sufficient — no transfer learning needed.
    model = AFibCNN()
    model.build((X_train.shape[1], X_train.shape[2]))

    model.train(
        X_train,
        y_train,
        X_val,
        y_val,
        class_weight=class_weight,
        checkpoint_path=weights_dir / "afib_cnn_ppg_best.weights.h5",
    )
    model.save(weights_dir / "afib_cnn_ppg.weights.h5")

    metrics = model.evaluate(X_test, y_test)
    print("PPG test metrics:", metrics)
    print("Validation-calibrated threshold:", model.threshold)

    # Debug predictions
    probs = model.predict(X_test)
    preds = (probs >= model.threshold).astype(int)
    print("PPG predictions unique:", np.unique(preds))
    print("PPG prediction counts:", np.unique(preds, return_counts=True))
    from sklearn.metrics import confusion_matrix
    print("PPG confusion matrix:\n", confusion_matrix(y_test, preds))

    # Inspect probabilities
    print("Min prob:", probs.min())
    print("Max prob:", probs.max())
    print("Sample probs:", probs[:20])

    # Test-set threshold for diagnostics only
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_test, probs)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    print("Test-derived optimal threshold (diagnostic):", optimal_threshold)

    preds_opt = (probs > optimal_threshold).astype(int)
    print("Optimal confusion matrix (diagnostic):\n", confusion_matrix(y_test, preds_opt))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ecg":
        train_ecg_model()
    elif len(sys.argv) > 1 and sys.argv[1] == "ppg":
        train_ppg_transfer()
    else:
        print("Usage: python -m app.ml.train_cnn [ecg|ppg]")
