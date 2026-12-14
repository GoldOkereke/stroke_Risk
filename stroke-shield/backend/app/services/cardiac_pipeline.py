"""Cardiac pipeline: raw signal -> filtered -> segments -> AFib score.

`run_cardiac_pipeline(raw)` is called by the /api/cardiac endpoints after
ingestion. It returns a small result object with the fields the API exposes:

- `afib_probability`   model (or heuristic) probability of AFib
- `confidence`         how far the probability is from the 0.5 threshold
- `signal_quality`     0..1 quality score from the segmentation service
- `filtered_samples`   the band-pass filtered waveform (for the UI chart)
- `cardiac_if_score`   anomaly score from the personal Isolation Forest, 0..1

If no trained CNN weights are available, a rhythm-irregularity heuristic is
used instead so the endpoint still returns a useful result. The heuristic is
NOT a trained model and is flagged in the code so it is not mistaken for one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import get_settings
from app.core.logging import logger
from app.services.bandpass_filter import BandpassFilter
from app.services.ingestion import RawSignalData
from app.services.segmentation import SegmentationService


@dataclass(frozen=True)
class CardiacPipelineResult:
    afib_probability: float
    confidence: float
    signal_quality: float
    filtered_samples: list[float]
    cardiac_if_score: float


def _filtered_signal(raw: RawSignalData) -> np.ndarray:
    values = np.asarray(raw.values, dtype=float)
    if values.size == 0:
        return values
    fs = float(raw.sampling_rate)
    if fs <= 0:
        return values

    flt = BandpassFilter()
    signal_type = (raw.signal_type or "").upper()
    if signal_type == "PPG":
        low, high = 0.5, 8.0
    else:  # ECG is the default
        low, high = 0.5, 40.0
    # Notch frequency defaults to 60 Hz, which is skipped automatically when
    # it is above the Nyquist frequency of the recording.
    return flt.apply(values, fs=fs, lowcut=low, highcut=high)


def _quality_score(filtered: np.ndarray) -> float:
    if filtered.size == 0:
        return 0.0
    return float(SegmentationService._quality_score(filtered))


def _heuristic_afib_probability(filtered: np.ndarray, fs: float) -> float:
    """Rhythm-irregularity proxy used only when no trained CNN is available.

    AFib shows irregular RR intervals; `_hrv_features` returns an
    `rr_irregularity` measure (mean absolute beat-to-beat difference) for the
    signal. That value is mapped to 0..1 with a conservative scale.
    """
    if filtered.size < 5 or fs <= 0:
        return 0.0
    _, _, rr_irregularity, _, _ = SegmentationService._hrv_features(filtered, fs)
    # A beat-to-beat RR difference above ~0.15 s is visibly irregular for a
    # resting recording; scale that to the top of the probability range.
    return float(np.clip(rr_irregularity / 0.15, 0.0, 1.0))


def _cnn_probability(filtered: np.ndarray, fs: float) -> float | None:
    """Use the trained AFib CNN if TensorFlow and weights are available.

    Returns None when the model cannot be loaded so the caller can fall back.
    """
    try:
        from app.ml.cnn_model import AFibCNN
    except Exception:  # TensorFlow missing or unusable
        return None

    settings = get_settings()
    weights_dir: Path = settings.project_root / "weights"
    signal_fs = float(fs)
    if signal_fs <= 0 or filtered.size == 0:
        return None

    # Match the training lengths: ECG 30 s at 250 Hz, PPG 30 s at 125 Hz.
    target_fs = 125.0 if abs(signal_fs - 125.0) < 1 else 250.0
    if abs(signal_fs - target_fs) > 1e-6:
        return None
    window = int(30 * target_fs)
    if filtered.size < window:
        return None
    segment = filtered[:window]
    # Training normalized each window to zero mean / unit std.
    mean = float(np.mean(segment))
    std = float(np.std(segment))
    if std < 1e-6:
        return None
    normalized = (segment - mean) / std

    candidate = None
    for name in ("afib_cnn_ecg.weights.h5", "afib_cnn_ppg.weights.h5"):
        weights = weights_dir / name
        if weights.exists() and ("ppg" in name) == (abs(signal_fs - 125.0) < 1):
            candidate = weights
            break
    if candidate is None:
        return None

    try:
        model = AFibCNN()
        model.load(candidate, input_shape=(window, 1))
        result = model.predict_single(normalized)
        return float(result.afib_probability)
    except Exception as exc:  # bad weights, architecture mismatch, etc.
        logger.warning("CNN inference failed, falling back to heuristic: %s", exc)
        return None


def run_cardiac_pipeline(raw: RawSignalData) -> CardiacPipelineResult:
    filtered = _filtered_signal(raw)
    fs = float(raw.sampling_rate)
    quality = _quality_score(filtered)

    prob = _cnn_probability(filtered, fs)
    if prob is None:
        prob = _heuristic_afib_probability(filtered, fs)
    prob = float(np.clip(prob, 0.0, 1.0))

    # Confidence mirrors the CNN's own definition: distance from the 0.5
    # decision threshold.
    confidence = float(abs(prob - 0.5))

    # Personal cardiac anomaly score is not wired into this endpoint yet; 0.0
    # keeps the response shape stable for the frontend.
    cardiac_if_score = 0.0

    return CardiacPipelineResult(
        afib_probability=prob,
        confidence=confidence,
        signal_quality=quality,
        filtered_samples=[float(x) for x in filtered.tolist()],
        cardiac_if_score=cardiac_if_score,
    )
