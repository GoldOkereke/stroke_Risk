"""Cardiac pipeline helper.

This is the server-side implementation used by the cardiac endpoints:
- optional bandpass filter
- window segmentation
- CNN AFib probability (if weights exist)
- optional IsolationForest cardiac score (if prior model exists)

This module keeps the endpoint handlers thin and testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from app.core.config import get_settings
from app.ml.cnn_model import AFibCNN
from app.services.bandpass_filter import BandpassFilter
from app.services.ingestion import RawSignalData
from app.services.isolation_forest import IFStream, IsolationForestService
from app.services.segmentation import SegmentationService


@dataclass(frozen=True)
class CardiacPipelineResult:
    """Outputs needed by the API/UI."""

    afib_probability: float
    cardiac_if_score: float
    confidence: float
    signal_quality: float
    filtered_samples: list[float]


def _load_cnn_if_available(input_shape: tuple[int, int], signal_type: str = "ECG") -> Optional[AFibCNN]:
    """Load CNN weights if they exist; otherwise return None.

    For PPG signals, prefer the PPG-specific weights. Falls back to ECG weights
    if PPG weights are not yet available.
    """
    settings = get_settings()
    weights_dir = settings.project_root / "weights"

    if signal_type.upper() == "PPG":
        ppg_path = weights_dir / "afib_cnn_ppg.weights.h5"
        if ppg_path.exists():
            model = AFibCNN()
            model.load(ppg_path, input_shape=input_shape)
            return model

    # ECG (or PPG fallback)
    ecg_path = weights_dir / "afib_cnn_ecg.weights.h5"
    if not ecg_path.exists():
        return None
    model = AFibCNN()
    model.load(ecg_path, input_shape=input_shape)
    return model


MAX_ANALYSIS_SECONDS = 60  # Truncate long recordings to keep response time < 5s

# PPG uses shorter windows (10s) because MIMIC-Perform recordings are shorter
# than MIT-BIH AF and 10s windows give more segments for analysis.
PPG_WINDOW_SECONDS = 10
PPG_OVERLAP = 0.75
ECG_WINDOW_SECONDS = 30
ECG_OVERLAP = 0.5


def run_cardiac_pipeline(raw: RawSignalData) -> CardiacPipelineResult:
    """Run the end-to-end cardiac pipeline and return user-facing outputs."""
    # 1) Filter (ECG: 0.5-40Hz @ 250Hz; PPG: 0.5-8Hz @ 125Hz).
    filterer = BandpassFilter()
    signal = np.asarray(raw.values, dtype=float)
    fs = float(raw.sampling_rate)

    # Truncate to MAX_ANALYSIS_SECONDS to avoid multi-minute processing on long recordings.
    max_samples = int(MAX_ANALYSIS_SECONDS * fs)
    if signal.size > max_samples:
        signal = signal[:max_samples]

    signal_type = (raw.signal_type or "").upper()
    if signal_type == "PPG":
        filtered = filterer.apply(signal, fs=fs, lowcut=0.5, highcut=8.0, notch_freq=60.0)
        window_seconds = PPG_WINDOW_SECONDS
        overlap = PPG_OVERLAP
    else:
        filtered = filterer.apply(signal, fs=fs, lowcut=0.5, highcut=40.0, notch_freq=60.0)
        window_seconds = ECG_WINDOW_SECONDS
        overlap = ECG_OVERLAP

    # 2) Segment into windows + compute per-window quality/features.
    segmenter = SegmentationService()
    seg_result = segmenter.segment(
        RawSignalData(
            signal_type=raw.signal_type,
            source=raw.source,
            values=filtered,
            sampling_rate=raw.sampling_rate,
            timestamps=raw.timestamps,
            patient_id=raw.patient_id,
            session_id=raw.session_id,
            annotation_samples=raw.annotation_samples,
            annotation_aux=raw.annotation_aux,
        ),
        window_seconds=window_seconds,
        overlap=overlap,
    )

    # Aggregate quality as mean.
    signal_quality = float(np.mean(seg_result.quality_scores)) if seg_result.quality_scores.size else 0.0

    # 3) CNN AFib probability (mean of per-window probabilities).
    afib_probability = 0.0
    cnn_confidence = 0.0
    if seg_result.cnn_input.size:
        cnn = _load_cnn_if_available((seg_result.cnn_input.shape[1], seg_result.cnn_input.shape[2]), signal_type=signal_type)
        if cnn is not None:
            probs = cnn.predict(seg_result.cnn_input)
            afib_probability = float(np.mean(probs))
            # Confidence: mean distance from 0.5.
            cnn_confidence = float(np.mean(np.abs(probs - 0.5)) * 2.0)

    # 4) Cardiac IsolationForest score (mean over windows) if a prior/user model exists.
    cardiac_if_score = 0.0
    if seg_result.if_features.size:
        if_service = IsolationForestService(user_id="default")
        scores = []
        for row in seg_result.if_features:
            try:
                res = if_service.score(IFStream.CARDIAC, row)
                if res is not None:
                    scores.append(res.score)
            except ValueError:
                # Trained model expects different feature count — skip IF scoring
                break
        if scores:
            cardiac_if_score = float(np.mean(scores))

    # 5) Merge confidence (simple blend).
    confidence = float(np.clip(0.6 * cnn_confidence + 0.4 * signal_quality, 0.0, 1.0))

    return CardiacPipelineResult(
        afib_probability=float(afib_probability),
        cardiac_if_score=float(cardiac_if_score),
        confidence=confidence,
        signal_quality=float(signal_quality),
        filtered_samples=[float(x) for x in filtered.tolist()],
    )
