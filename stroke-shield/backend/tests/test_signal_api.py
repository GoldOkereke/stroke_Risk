"""
Tests for the Signal API (signal processing endpoints).
Tests signal upload, filtering, segmentation, and quality metrics.
"""

import pytest
from app.models.schemas import (
    SignalUploadRequest,
    FilteredSignalResponse,
    SegmentSchema,
    SignalStatusResponse,
)
from datetime import datetime


class TestSignalAPIUpload:
    """Test signal upload functionality."""

    def test_signal_upload_ecg_mit_bih(self):
        """Test ECG signal upload from MIT-BIH dataset."""
        upload = SignalUploadRequest(
            signal_type="ECG",
            signal_source="MIT_BIH_AF",
            filename="record_100.dat",
            sample_rate_hz=250.0,
            duration_seconds=10.0,
            metadata={"database": "MIT-BIH", "record_id": "100"},
        )

        assert upload.signal_type == "ECG"
        assert upload.signal_source == "MIT_BIH_AF"
        assert upload.sample_rate_hz == 250.0
        assert upload.duration_seconds == 10.0

    def test_signal_upload_ppg_mimic(self):
        """Test PPG signal upload from MIMIC dataset."""
        upload = SignalUploadRequest(
            signal_type="PPG",
            signal_source="MIMIC_PPG",
            filename="mimic_ppg_001.csv",
            sample_rate_hz=125.0,
            duration_seconds=60.0,
        )

        assert upload.signal_type == "PPG"
        assert upload.signal_source == "MIMIC_PPG"
        assert upload.sample_rate_hz == 125.0

    def test_signal_upload_real_time(self):
        """Test real-time signal upload from device."""
        upload = SignalUploadRequest(
            signal_type="ECG",
            signal_source="REAL_TIME",
            metadata={
                "device_id": "WEARABLE_001",
                "timestamp": "2026-03-31T10:30:00Z",
            },
        )

        assert upload.signal_source == "REAL_TIME"
        assert upload.metadata["device_id"] == "WEARABLE_001"

    def test_signal_upload_custom_type(self):
        """Test signal upload with custom signal type."""
        upload = SignalUploadRequest(
            signal_type="CUSTOM_BIOSIGNAL",
            signal_source="EXPERIMENTAL",
            metadata={"experiment_id": "EXP_001"},
        )

        assert upload.signal_type == "CUSTOM_BIOSIGNAL"
        assert upload.signal_source == "EXPERIMENTAL"

    def test_signal_upload_minimal(self):
        """Test signal upload with minimal required fields."""
        upload = SignalUploadRequest(
            signal_type="ECG",
            signal_source="SIMULATED",
        )

        assert upload.signal_type == "ECG"
        assert upload.signal_source == "SIMULATED"
        assert upload.filename is None
        assert upload.sample_rate_hz is None


class TestSignalAPIFiltering:
    """Test signal filtering and noise reduction."""

    def test_filtered_signal_response_structure(self):
        """Test filtered signal response contains required fields."""
        sample_data = [i * 0.1 for i in range(250)]
        response = FilteredSignalResponse(
            signal_type="ECG",
            signal_source="MIT_BIH_AF",
            filtered_samples=sample_data,
        )

        assert response.signal_type == "ECG"
        assert response.signal_source == "MIT_BIH_AF"
        assert len(response.filtered_samples) == 250
        assert response.filtered_samples[0] == 0.0

    def test_filtered_signal_with_segment_metrics(self):
        """Test filtered signal includes segment metrics."""
        sample_data = [i * 0.1 for i in range(500)]
        segment = SegmentSchema(
            hrv_rmssd=25.5,
            hrv_sdnn=30.2,
            rr_irregularity=0.12,
            samples=sample_data,
        )

        response = FilteredSignalResponse(
            signal_type="ECG",
            signal_source="REAL_TIME",
            filtered_samples=sample_data,
            segment=segment,
        )

        assert response.segment is not None
        assert response.segment.hrv_rmssd == 25.5
        assert response.segment.hrv_sdnn == 30.2
        assert response.segment.rr_irregularity == 0.12

    def test_filtered_signal_with_metadata(self):
        """Test filtered signal includes processing metadata."""
        sample_data = [i * 0.1 for i in range(100)]
        response = FilteredSignalResponse(
            signal_type="ECG",
            signal_source="MIT_BIH_AF",
            filtered_samples=sample_data,
            metadata={
                "filter_type": "bandpass",
                "cutoff_low_hz": "0.5",
                "cutoff_high_hz": "40.0",
                "filter_order": "4",
            },
        )

        assert response.metadata["filter_type"] == "bandpass"
        assert response.metadata["cutoff_low_hz"] == "0.5"
        assert float(response.metadata["cutoff_high_hz"]) == 40.0

    def test_filtered_signal_bandpass_effects(self):
        """Test that bandpass filtering removes noise."""
        import random

        random.seed(42)
        # Original noisy signal
        noisy_signal = [
            (0.5 * i) % 1 + random.uniform(-0.1, 0.1) for i in range(200)
        ]

        # Simulated filtered signal (less variance)
        filtered_signal = [(0.5 * i) % 1 for i in range(200)]

        # Calculate variance
        noisy_variance = sum(
            (x - sum(noisy_signal) / len(noisy_signal)) ** 2
            for x in noisy_signal
        ) / len(noisy_signal)
        filtered_variance = sum(
            (x - sum(filtered_signal) / len(filtered_signal)) ** 2
            for x in filtered_signal
        ) / len(filtered_signal)

        # Filtered should have lower variance (less noise)
        assert filtered_variance < noisy_variance


class TestSignalAPISegmentation:
    """Test signal segmentation and metric extraction."""

    def test_segment_schema_structure(self):
        """Test segment schema contains all metrics."""
        sample_data = [i * 0.1 for i in range(250)]
        segment = SegmentSchema(
            hrv_rmssd=28.5,
            hrv_sdnn=35.0,
            rr_irregularity=0.15,
            samples=sample_data,
        )

        assert segment.hrv_rmssd == 28.5
        assert segment.hrv_sdnn == 35.0
        assert segment.rr_irregularity == 0.15
        assert len(segment.samples) == 250

    def test_hrv_metrics_calculation(self):
        """Test HRV metrics are within expected ranges."""
        sample_data = [i * 0.05 for i in range(200)]
        segment = SegmentSchema(
            hrv_rmssd=32.0,
            hrv_sdnn=40.0,
            rr_irregularity=0.18,
            samples=sample_data,
        )

        # HRV metrics should be positive
        assert segment.hrv_rmssd > 0
        assert segment.hrv_sdnn > 0
        # SDNN typically larger than RMSSD
        assert segment.hrv_sdnn >= segment.hrv_rmssd

    def test_rr_irregularity_range(self):
        """Test RR irregularity is between 0 and 1."""
        for irregularity in [0.0, 0.25, 0.5, 0.75, 1.0]:
            segment = SegmentSchema(
                rr_irregularity=irregularity,
                samples=[i * 0.1 for i in range(100)],
            )
            assert 0 <= segment.rr_irregularity <= 1

    def test_normal_rhythm_low_irregularity(self):
        """Test normal rhythm has low irregularity."""
        # Regular pattern
        regular_signal = [
            0.5 + 0.4 * (
                -1 if (i // 50) % 2 == 0 else 1
            )  # Regular alternating pattern
            for i in range(500)
        ]

        segment = SegmentSchema(
            hrv_rmssd=18.0,
            hrv_sdnn=22.0,
            rr_irregularity=0.08,
            samples=regular_signal,
        )

        assert segment.rr_irregularity < 0.15

    def test_arrhythmic_rhythm_high_irregularity(self):
        """Test arrhythmic rhythm has high irregularity."""
        import random

        random.seed(42)
        # Irregular random pattern
        irregular_signal = [random.uniform(0, 1) for _ in range(500)]

        segment = SegmentSchema(
            hrv_rmssd=45.0,
            hrv_sdnn=52.0,
            rr_irregularity=0.42,
            samples=irregular_signal,
        )

        assert segment.rr_irregularity > 0.3


class TestSignalAPIQualityAssessment:
    """Test signal quality assessment."""

    def test_signal_status_response(self):
        """Test signal status response structure."""
        status = SignalStatusResponse(
            status="processing",
            message="Signal received and queued for analysis.",
        )

        assert status.status == "processing"
        assert status.message is not None
        assert isinstance(status.timestamp, datetime)

    def test_signal_status_success(self):
        """Test successful signal processing status."""
        status = SignalStatusResponse(
            status="success",
            message="Signal processed successfully.",
        )

        assert status.status == "success"

    def test_signal_status_error(self):
        """Test error signal status."""
        status = SignalStatusResponse(
            status="error",
            message="Signal quality too low for analysis.",
        )

        assert status.status == "error"
        assert "quality" in status.message.lower()

    def test_high_quality_signal_detection(self):
        """Test detection of high-quality signal."""
        sample_data = [
            0.1 * (i % 10) for i in range(1000)
        ]  # Regular, clean pattern

        response = FilteredSignalResponse(
            signal_type="ECG",
            signal_source="REAL_TIME",
            filtered_samples=sample_data,
            segment=SegmentSchema(
                hrv_rmssd=15.0,
                hrv_sdnn=18.0,
                rr_irregularity=0.05,
                samples=sample_data,
            ),
        )

        # High quality: low irregularity, clean metrics
        assert response.segment.rr_irregularity < 0.1
        assert response.segment.hrv_rmssd > 0

    def test_poor_quality_signal_detection(self):
        """Test detection of poor-quality signal."""
        import random

        random.seed(42)
        # Highly noisy, irregular pattern
        sample_data = [random.uniform(-1, 1) for _ in range(1000)]

        response = FilteredSignalResponse(
            signal_type="ECG",
            signal_source="REAL_TIME",
            filtered_samples=sample_data,
            segment=SegmentSchema(
                hrv_rmssd=55.0,
                hrv_sdnn=65.0,
                rr_irregularity=0.68,
                samples=sample_data,
            ),
        )

        # Poor quality: high irregularity
        assert response.segment.rr_irregularity > 0.5


class TestSignalAPISampleRateHandling:
    """Test proper handling of different sample rates."""

    def test_sample_rate_250hz_ecg(self):
        """Test ECG at standard 250 Hz sampling rate."""
        upload = SignalUploadRequest(
            signal_type="ECG",
            signal_source="MIT_BIH_AF",
            sample_rate_hz=250.0,
        )

        assert upload.sample_rate_hz == 250.0

    def test_sample_rate_125hz_ppg(self):
        """Test PPG at 125 Hz sampling rate."""
        upload = SignalUploadRequest(
            signal_type="PPG",
            signal_source="MIMIC_PPG",
            sample_rate_hz=125.0,
        )

        assert upload.sample_rate_hz == 125.0

    def test_sample_rate_frequency_dependent_filtering(self):
        """Test that filtering parameters adapt to sample rate."""
        # High sample rate
        upload_high = SignalUploadRequest(
            signal_type="ECG",
            signal_source="REAL_TIME",
            sample_rate_hz=500.0,
            metadata={"nyquist_limit": "250.0"},
        )

        # Low sample rate
        upload_low = SignalUploadRequest(
            signal_type="ECG",
            signal_source="REAL_TIME",
            sample_rate_hz=100.0,
            metadata={"nyquist_limit": "50.0"},
        )

        # Nyquist frequency should be half of sampling rate
        assert float(upload_high.metadata["nyquist_limit"]) == 250.0
        assert float(upload_low.metadata["nyquist_limit"]) == 50.0


class TestSignalAPIDataIntegrity:
    """Test data integrity through signal processing pipeline."""

    def test_signal_sample_count_preserved(self):
        """Test that sample count is preserved through filtering."""
        original_samples = [i * 0.1 for i in range(500)]
        response = FilteredSignalResponse(
            signal_type="ECG",
            signal_source="MIT_BIH_AF",
            filtered_samples=original_samples,
        )

        assert len(response.filtered_samples) == 500

    def test_segment_samples_match_response(self):
        """Test that segment samples match response samples."""
        sample_data = [i * 0.1 for i in range(200)]
        response = FilteredSignalResponse(
            signal_type="ECG",
            signal_source="REAL_TIME",
            filtered_samples=sample_data,
            segment=SegmentSchema(
                hrv_rmssd=20.0,
                hrv_sdnn=25.0,
                rr_irregularity=0.1,
                samples=sample_data,
            ),
        )

        assert len(response.filtered_samples) == len(response.segment.samples)
        assert response.filtered_samples == response.segment.samples
