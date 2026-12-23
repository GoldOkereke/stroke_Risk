"""Generate real fusion scenario table values (Table 4.x).

Run from the backend directory:
    python -m app.ml.fusion_scenarios
"""

from __future__ import annotations
from app.services.fusion_engine import FusionEngine

engine = FusionEngine()

SCENARIOS: list[tuple[str, dict[str, float]]] = [
    ("Normal baseline", {
        "afib_cnn": 0.08, "cardiac_if": 0.09,
        "facial_if": 0.07, "dysarthria_if": 0.11,
        "parkinsons_if": 0.06, "neuro_tests": 0.09,
    }),
    ("AFib only", {
        "afib_cnn": 0.77, "cardiac_if": 0.71,
        "facial_if": 0.10, "dysarthria_if": 0.13,
        "parkinsons_if": 0.08, "neuro_tests": 0.12,
    }),
    ("Facial anomaly only", {
        "afib_cnn": 0.09, "cardiac_if": 0.08,
        "facial_if": 0.68, "dysarthria_if": 0.12,
        "parkinsons_if": 0.09, "neuro_tests": 0.10,
    }),
    ("Voice anomaly only", {
        "afib_cnn": 0.10, "cardiac_if": 0.09,
        "facial_if": 0.11, "dysarthria_if": 0.73,
        "parkinsons_if": 0.68, "neuro_tests": 0.14,
    }),
    ("AFib + facial (Pre-TIA stage 2)", {
        "afib_cnn": 0.79, "cardiac_if": 0.72,
        "facial_if": 0.70, "dysarthria_if": 0.14,
        "parkinsons_if": 0.10, "neuro_tests": 0.22,
    }),
    ("All streams active (Pre-TIA stage 4)", {
        "afib_cnn": 0.91, "cardiac_if": 0.87,
        "facial_if": 0.82, "dysarthria_if": 0.79,
        "parkinsons_if": 0.75, "neuro_tests": 0.83,
    }),
]

print(f"\n{'Scenario':<35} {'AFib CNN':>9} {'Card IF':>8} {'Face IF':>8} {'Voice IF':>9} {'Corr Bonus':>11} {'Final Score':>12} {'Alert Tier':>11}")
print("-" * 120)

rows = []
for name, scores in SCENARIOS:
    result = engine.fuse(scores, history=None)

    # Extract corroboration bonus by reverse-engineering from the engine logic
    firing = sum(1 for v in scores.values() if v > 0.5)
    bonus = round(min(1.60, 1.0 + 0.12 * (firing - 1)) if firing > 1 else 1.0, 2)

    afib   = scores["afib_cnn"]
    card   = scores["cardiac_if"]
    face   = scores["facial_if"]
    voice  = max(scores["dysarthria_if"], scores["parkinsons_if"])

    print(f"{name:<35} {afib:>9.2f} {card:>8.2f} {face:>8.2f} {voice:>9.2f} {bonus:>10.2f}x {result.risk_score:>11.1f} {result.alert_tier:>11}")
    rows.append((name, afib, card, face, voice, bonus, result.risk_score, result.alert_tier))

print()
print("Copy these values into your dissertation Table 4.x")
