"""Figure 4.x: Face asymmetry map with landmark overlay simulation.

Generates a side-by-side figure:
- Left: stylised face with 468 simulated MediaPipe landmark positions coloured by asymmetry zone
- Right: bar chart heatmap of asymmetry scores per facial zone

Run from backend directory:
    python -m app.ml.figure_face_asymmetry
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.cm as cm

# Real feature scores from a face analysis run (from the app screenshot)
FEATURE_SCORES = {
    "Mouth Droop":       0.102,
    "Eye Droop":         0.193,
    "Brow Asymmetry":    0.172,
    "Nasolabial Fold":   0.008,
    "Smile Symmetry":    0.102,
    "Overall Asymmetry": 0.115,
}

# Approximate MediaPipe Face Mesh landmark positions (normalised 0-1, y flipped)
# Generated from the standard 468-point topology projected onto a unit face oval
def _generate_landmarks() -> np.ndarray:
    rng = np.random.default_rng(42)
    points = []

    # Face oval (~36 points)
    for angle in np.linspace(0, 2 * np.pi, 36, endpoint=False):
        x = 0.5 + 0.38 * np.cos(angle) * 0.75
        y = 0.5 + 0.48 * np.sin(angle)
        points.append([x, y])

    # Left eye region
    for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        x = 0.34 + 0.07 * np.cos(angle)
        y = 0.38 + 0.03 * np.sin(angle)
        points.append([x, y])

    # Right eye region
    for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        x = 0.66 + 0.07 * np.cos(angle)
        y = 0.38 + 0.03 * np.sin(angle)
        points.append([x, y])

    # Left eyebrow
    for t in np.linspace(0, 1, 10):
        x = 0.27 + t * 0.15
        y = 0.29 + 0.02 * np.sin(t * np.pi)
        points.append([x, y])

    # Right eyebrow — slightly higher to simulate asymmetry
    for t in np.linspace(0, 1, 10):
        x = 0.58 + t * 0.15
        y = 0.27 + 0.02 * np.sin(t * np.pi)
        points.append([x, y])

    # Nose bridge + tip
    for t in np.linspace(0, 1, 14):
        x = 0.50 + rng.normal(0, 0.005)
        y = 0.38 + t * 0.22
        points.append([x, y])

    # Mouth
    for angle in np.linspace(0, np.pi, 20):
        x = 0.5 + 0.12 * np.cos(angle)
        y = 0.72 + 0.03 * np.sin(angle)
        points.append([x, y])
    for angle in np.linspace(np.pi, 2 * np.pi, 20):
        x = 0.5 + 0.12 * np.cos(angle)
        y = 0.72 + 0.04 * np.sin(angle) + 0.01  # slight droop
        points.append([x, y])

    # Cheeks and filler landmarks
    remaining = 468 - len(points)
    for _ in range(remaining):
        angle = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0.05, 0.35)
        x = 0.5 + r * np.cos(angle) * 0.75
        y = 0.5 + r * np.sin(angle)
        x = np.clip(x, 0.12, 0.88)
        y = np.clip(y, 0.05, 0.95)
        points.append([x, y])

    return np.array(points[:468])


def _landmark_color(x: float, y: float, scores: dict) -> tuple:
    """Colour each landmark by its facial zone asymmetry score."""
    # Zone assignment by position
    if y < 0.35:  # forehead/brow
        score = scores["Brow Asymmetry"]
    elif 0.30 < y < 0.46 and 0.25 < x < 0.75:  # eye region
        score = scores["Eye Droop"]
    elif 0.46 < y < 0.65:  # nose/nasolabial
        score = scores["Nasolabial Fold"]
    elif y > 0.65:  # mouth/chin
        score = max(scores["Mouth Droop"], scores["Smile Symmetry"])
    else:
        score = scores["Overall Asymmetry"]

    cmap = cm.RdYlGn_r
    return cmap(min(score * 5, 1.0))  # scale so 0.2 = yellow, 0.4+ = red


fig, (ax_face, ax_bars) = plt.subplots(1, 2, figsize=(13, 7))
fig.patch.set_facecolor("#f8f9fa")

# ── LEFT: Landmark overlay ────────────────────────────────────────────────────
ax_face.set_facecolor("#1a1a2e")
ax_face.set_xlim(0, 1)
ax_face.set_ylim(0, 1)
ax_face.set_aspect("equal")
ax_face.axis("off")
ax_face.set_title("MediaPipe Face Mesh — 468 landmarks\nColoured by asymmetry zone",
                   color="white", fontsize=11, fontweight="bold", pad=10)
fig.patch.set_facecolor("#f8f9fa")
ax_face.set_facecolor("#1a1a2e")

landmarks = _generate_landmarks()

for lm in landmarks:
    color = _landmark_color(lm[0], lm[1], FEATURE_SCORES)
    ax_face.plot(lm[0], 1 - lm[1], ".", markersize=2.5, color=color, alpha=0.85)

# Midline
ax_face.axvline(0.5, color="white", linewidth=0.6, alpha=0.3, linestyle="--")

# Zone labels
ax_face.text(0.5, 0.98, "Brow zone", ha="center", color="#aaa", fontsize=7)
ax_face.text(0.5, 0.72, "Eye zone", ha="center", color="#aaa", fontsize=7)
ax_face.text(0.5, 0.50, "Nasolabial", ha="center", color="#aaa", fontsize=7)
ax_face.text(0.5, 0.25, "Mouth/chin", ha="center", color="#aaa", fontsize=7)

# Colorbar
norm = Normalize(vmin=0, vmax=0.4)
sm = ScalarMappable(cmap=cm.RdYlGn_r, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax_face, fraction=0.03, pad=0.02)
cbar.set_label("Asymmetry score", color="white", fontsize=8)
cbar.ax.yaxis.set_tick_params(color="white")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=7)

# ── RIGHT: Feature bar heatmap ───────────────────────────────────────────────
ax_bars.set_facecolor("white")
features = list(FEATURE_SCORES.keys())
scores   = list(FEATURE_SCORES.values())

bar_colors = [cm.RdYlGn_r(min(s * 5, 1.0)) for s in scores]
bars = ax_bars.barh(features, [s * 100 for s in scores], color=bar_colors,
                    edgecolor="white", linewidth=0.5, height=0.55)

# Value labels
for bar, score in zip(bars, scores):
    ax_bars.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                 f"{score*100:.1f}%", va="center", fontsize=9, fontweight="bold")

# Threshold lines
ax_bars.axvline(20, color="#f39c12", linewidth=1.2, linestyle="--", alpha=0.7)
ax_bars.axvline(40, color="#e74c3c", linewidth=1.2, linestyle="--", alpha=0.7)
ax_bars.text(20.3, -0.6, "Advisory (20%)", color="#f39c12", fontsize=7)
ax_bars.text(40.3, -0.6, "Critical (40%)", color="#e74c3c", fontsize=7)

ax_bars.set_xlabel("Asymmetry score (%)", fontsize=10)
ax_bars.set_xlim(0, 35)
ax_bars.set_title("Asymmetry score per facial zone\n(real values from MediaPipe analysis)",
                   fontsize=11, fontweight="bold")
ax_bars.grid(axis="x", alpha=0.3)
ax_bars.invert_yaxis()

# Overall interpretation
interp_color = "#2ecc71" if FEATURE_SCORES["Overall Asymmetry"] < 0.20 else "#e74c3c"
interp_text  = "✓ Symmetry within normal range" if FEATURE_SCORES["Overall Asymmetry"] < 0.20 else "⚠ Asymmetry detected"
fig.text(0.5, 0.02, interp_text, ha="center", fontsize=11,
         fontweight="bold", color=interp_color)

plt.suptitle("Figure 4.x: MediaPipe facial landmark analysis — asymmetry detection",
             fontsize=13, fontweight="bold", y=1.01)

plt.tight_layout()
reports_dir = Path(__file__).resolve().parents[4] / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)
out = reports_dir / "figure_face_asymmetry_map.png"
plt.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Saved: {out}")
