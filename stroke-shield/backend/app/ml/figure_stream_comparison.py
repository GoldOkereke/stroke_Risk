"""Figure 4.12: Stream score comparison for the critical multi-modal scenario.

Run from the backend directory:
    python -m app.ml.figure_stream_comparison
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

STREAM_LABELS = [
    "Cardiac\nCNN (AFib)",
    "Cardiac\nIsolation Forest",
    "Facial\nAsymmetry IF",
    "Dysarthria\nIF",
    "Parkinson's\nIF",
    "Neuro\nTests",
]

# Real values from fusion_engine.fuse() scenarios
SCENARIOS = {
    "Normal Baseline":              [0.08, 0.09, 0.07, 0.11, 0.06, 0.09],
    "AFib Only":                    [0.77, 0.71, 0.10, 0.13, 0.08, 0.12],
    "Facial Anomaly Only":          [0.09, 0.08, 0.68, 0.12, 0.09, 0.10],
    "Voice Anomaly Only":           [0.10, 0.09, 0.11, 0.73, 0.68, 0.14],
    "AFib + Facial\n(Pre-TIA St.2)":[0.79, 0.72, 0.70, 0.14, 0.10, 0.22],
    "All Streams\n(Pre-TIA St.4)":  [0.91, 0.87, 0.82, 0.79, 0.75, 0.83],
}

COLORS = {
    "Normal Baseline":               "#2ecc71",
    "AFib Only":                     "#f39c12",
    "Facial Anomaly Only":           "#3498db",
    "Voice Anomaly Only":            "#9b59b6",
    "AFib + Facial\n(Pre-TIA St.2)": "#e67e22",
    "All Streams\n(Pre-TIA St.4)":   "#e74c3c",
}

x = np.arange(len(STREAM_LABELS))
n = len(SCENARIOS)
width = 0.13
offsets = np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * width

fig, ax = plt.subplots(figsize=(13, 6))

for i, (label, scores) in enumerate(SCENARIOS.items()):
    bars = ax.bar(
        x + offsets[i], scores, width,
        color=COLORS[label], label=label,
        zorder=3, edgecolor="white", linewidth=0.4,
    )

# Advisory / Critical threshold lines
ax.axhline(0.5, color="#e67e22", linewidth=1.2, linestyle="--", alpha=0.7, zorder=2)
ax.axhline(0.75, color="#e74c3c", linewidth=1.2, linestyle="--", alpha=0.7, zorder=2)
ax.text(5.55, 0.51, "Advisory threshold (0.5)", fontsize=8, color="#e67e22", va="bottom")
ax.text(5.55, 0.76, "Critical threshold (0.75)", fontsize=8, color="#e74c3c", va="bottom")

ax.set_xticks(x)
ax.set_xticklabels(STREAM_LABELS, fontsize=9)
ax.set_ylabel("Anomaly score (0 = normal, 1 = high risk)", fontsize=10)
ax.set_ylim(0, 1.05)
ax.set_title(
    "Figure 4.12: Stream score comparison across clinical scenarios",
    fontweight="bold", fontsize=12,
)
ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
ax.grid(axis="y", alpha=0.3, zorder=0)

plt.tight_layout()

reports_dir = Path(__file__).resolve().parents[4] / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)
out = reports_dir / "figure_4_12_stream_comparison.png"
plt.savefig(out, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
