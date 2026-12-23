"""Demo endpoints.

Prefix: /api/demo

Returns structured stage payloads for the Digital Pre-TIA simulation mode.
Each stage includes a risk score, alert tier, narrative, stream scores, and
a simulated waveform snippet so the frontend can render a live picture.
"""

from __future__ import annotations

import math
import random
from typing import Any

from fastapi import APIRouter


router = APIRouter()

# ---------------------------------------------------------------------------
# Stage definitions — each stage escalates the Pre-TIA scenario
# ---------------------------------------------------------------------------
STAGES: dict[int, dict[str, Any]] = {
    0: {
        "stage": 0,
        "riskScore": 8,
        "alertTier": "NORMAL",
        "narrative": "Baseline established. All biosignals within normal ranges. Continue monitoring.",
        "detail": "Patient at rest. PPG rhythm regular, facial symmetry normal, speech fluent.",
        "streams": {
            "cardiacCnn": 0.08,
            "cardiacIf": 0.10,
            "facial": 0.07,
            "dysarthria": 0.06,
            "parkinsons": 0.05,
            "neuroTests": 0.09,
        },
        "recommendation": "No action required. All signals nominal.",
    },
    1: {
        "stage": 1,
        "riskScore": 42,
        "alertTier": "ADVISORY",
        "narrative": "Cardiac anomaly detected. AFib probability rising — irregular RR intervals observed.",
        "detail": "PPG signal shows irregular rhythm. CNN confidence: 74%. Isolation Forest score elevated.",
        "streams": {
            "cardiacCnn": 0.72,
            "cardiacIf": 0.65,
            "facial": 0.10,
            "dysarthria": 0.08,
            "parkinsons": 0.07,
            "neuroTests": 0.12,
        },
        "recommendation": "Monitor cardiac stream closely. Consider ECG confirmation.",
    },
    2: {
        "stage": 2,
        "riskScore": 61,
        "alertTier": "ADVISORY",
        "narrative": "Facial asymmetry detected. Left-side drooping observed by MediaPipe landmark analysis.",
        "detail": "Mouth droop: 0.31, brow asymmetry: 0.28. Two streams now corroborating elevated risk.",
        "streams": {
            "cardiacCnn": 0.75,
            "cardiacIf": 0.68,
            "facial": 0.71,
            "dysarthria": 0.15,
            "parkinsons": 0.10,
            "neuroTests": 0.22,
        },
        "recommendation": "Perform FAST assessment. Check for arm weakness and speech changes.",
    },
    3: {
        "stage": 3,
        "riskScore": 78,
        "alertTier": "CRITICAL",
        "narrative": "Speech dysarthria signals elevated. Slurred articulation and abnormal pitch detected.",
        "detail": "MFCC deviation significant. Speech tempo 40% below baseline. Parkinsons jitter elevated.",
        "streams": {
            "cardiacCnn": 0.81,
            "cardiacIf": 0.74,
            "facial": 0.76,
            "dysarthria": 0.82,
            "parkinsons": 0.69,
            "neuroTests": 0.58,
        },
        "recommendation": "CRITICAL: Three streams corroborate high risk. Seek emergency evaluation immediately.",
    },
    4: {
        "stage": 4,
        "riskScore": 92,
        "alertTier": "CRITICAL",
        "narrative": "Maximum corroboration. All six biosignal streams confirm pre-TIA event in progress.",
        "detail": "Fusion engine: corroboration bonus ×1.60 applied. Trend slope +14 pts/session. Confidence: 94%.",
        "streams": {
            "cardiacCnn": 0.91,
            "cardiacIf": 0.88,
            "facial": 0.85,
            "dysarthria": 0.90,
            "parkinsons": 0.87,
            "neuroTests": 0.83,
        },
        "recommendation": "EMERGENCY: Call emergency services now. Digital Pre-TIA event confirmed.",
    },
}


def _make_waveform(stage: int, n: int = 300) -> list[float]:
    """Return a synthetic waveform that becomes more irregular at higher stages."""
    irregularity = stage * 0.18
    out: list[float] = []
    for i in range(n):
        base = math.sin(i / 8) * 0.6
        noise = random.gauss(0, 0.04 + irregularity * 0.15)
        if stage >= 2 and (i % int(max(1, 40 - stage * 6))) == 0:
            # Simulate ectopic beats at higher stages
            base += random.uniform(-0.4, 0.4)
        out.append(round(base + noise, 5))
    return out


@router.get("/status")
def status() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/start")
def start_demo() -> dict[str, Any]:
    stage_data = dict(STAGES[0])
    stage_data["waveform"] = _make_waveform(0)
    return stage_data


@router.get("/stage/{stage_number}")
def get_stage(stage_number: int) -> dict[str, Any]:
    idx = max(0, min(4, int(stage_number)))
    stage_data = dict(STAGES[idx])
    stage_data["waveform"] = _make_waveform(idx)
    return stage_data


@router.post("/run-full")
def run_full_demo() -> list[dict[str, Any]]:
    result = []
    for i in sorted(STAGES):
        stage_data = dict(STAGES[i])
        stage_data["waveform"] = _make_waveform(i)
        result.append(stage_data)
    return result


@router.get("/scenario/{name}")
def get_scenario(name: str) -> dict[str, Any]:
    return {"name": name, "stage": 0, "message": "Scenario loaded.", "waveform": _make_waveform(0)}


@router.post("/inject-to-fusion")
def inject_to_fusion() -> dict[str, Any]:
    return {"ok": True}
