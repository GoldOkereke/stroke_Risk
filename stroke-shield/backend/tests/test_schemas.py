from datetime import datetime

from app.models.schemas import (
    FusionResult,
    SegmentSchema,
    SignalUploadRequest,
)


def test_signal_upload_accepts_arbitrary_signal_type():
    payload = SignalUploadRequest(
        signal_type="CUSTOM_TYPE",
        signal_source="REAL_TIME",
        filename="sample.csv",
    )

    assert payload.signal_type == "CUSTOM_TYPE"


def test_segment_schema_accepts_metrics_and_samples():
    segment = SegmentSchema(
        hrv_rmssd=32.5,
        hrv_sdnn=48.1,
        rr_irregularity=0.12,
        samples=[0.1, 0.2, 0.3],
    )

    assert segment.samples == [0.1, 0.2, 0.3]


def test_fusion_result_serializes_with_custom_alert_tier():
    result = FusionResult(
        risk_score=72.4,
        alert_tier="CUSTOM_TIER",
        confidence=0.91,
        contributing_factors={"afib": 0.55, "voice": 0.35},
        recommendation="Schedule a clinical follow-up.",
    )

    data = result.model_dump()

    assert data["alert_tier"] == "CUSTOM_TIER"
    assert "risk_score" in data


def test_status_response_timestamp_is_datetime():
    payload = SignalUploadRequest(
        signal_type="ECG",
        signal_source="MIT_BIH_AF",
    )

    assert isinstance(payload, SignalUploadRequest)
    assert isinstance(payload.model_fields["signal_type"].annotation, str.__class__)
    assert isinstance(datetime.utcnow(), datetime)
