
"""Figure 4.x: Voice analysis — waveform/spectrogram + feature extraction table.

Generates a two-panel figure using a synthetic voice-like signal run through
the real VoiceAnalyzer pipeline.

Run from backend directory:
    python -m app.ml.figure_voice_analysis

To use a real recording instead, set AUDIO_PATH below to a .wav file path.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plts
import matplotlib.gridspec as gridspec

AUDIO_PATH: str | None = None  # Set to e.g. "recording.wav" to use a real file
SR = 16000
DURATION = 5  # seconds

reports_dir = Path(__file__).resolve().parents[4] / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

# ── Load or synthesise audio ──────────────────────────────────────────────────
if AUDIO_PATH and Path(AUDIO_PATH).exists():
    import soundfile as sf
    audio, SR = sf.read(AUDIO_PATH, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    print(f"Loaded: {AUDIO_PATH}  ({len(audio)/SR:.1f}s @ {SR}Hz)")
else:
    print("No audio file set — synthesising voice-like signal…")
    rng = np.random.default_rng(7)
    t = np.linspace(0, DURATION, SR * DURATION)
    # Fundamental ~150 Hz with harmonics + breath noise
    audio = (
        0.5 * np.sin(2 * np.pi * 150 * t) +
        0.25 * np.sin(2 * np.pi * 300 * t) +
        0.12 * np.sin(2 * np.pi * 450 * t) +
        0.06 * rng.normal(size=t.size)
    ).astype(np.float32)
    # Simulate pauses
    audio[SR:SR+SR//4] *= 0.02
    audio[3*SR:3*SR+SR//3] *= 0.02

# ── Run real VoiceAnalyzer ────────────────────────────────────────────────────
from app.services.voice_analyzer import VoiceAnalyzer
va = VoiceAnalyzer()
result = va.analyze(audio, sr=SR)

dys = result.features.dysarthria.scores if result.features.dysarthria else {}
pk  = result.features.parkinsons.scores if result.features.parkinsons else {}

print("\nDysarthria features:", dys)
print("Parkinson's features:", pk)
print("Scores:", result.scores)

# ── Build figure ──────────────────────────────────────────────────────────────
import librosa
import librosa.display

fig = plt.figure(figsize=(15, 8))
fig.patch.set_facecolor("#f8f9fa")

gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35,
                       left=0.06, right=0.97, top=0.92, bottom=0.06)

# ── Panel 1: Waveform ─────────────────────────────────────────────────────────
ax_wave = fig.add_subplot(gs[0, 0])
times = np.linspace(0, len(audio) / SR, len(audio))
ax_wave.plot(times, audio, color="#185FA5", linewidth=0.6, alpha=0.85)
ax_wave.set_xlabel("Time (s)", fontsize=9)
ax_wave.set_ylabel("Amplitude", fontsize=9)
ax_wave.set_title("Waveform", fontweight="bold", fontsize=10)
ax_wave.set_xlim(0, len(audio) / SR)
ax_wave.grid(alpha=0.3)

# ── Panel 2: Spectrogram ──────────────────────────────────────────────────────
ax_spec = fig.add_subplot(gs[1:, 0])
D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
img = librosa.display.specshow(D, sr=SR, x_axis="time", y_axis="hz",
                                ax=ax_spec, cmap="magma")
fig.colorbar(img, ax=ax_spec, format="%+2.0f dB", pad=0.01)
ax_spec.set_title("Mel Spectrogram", fontweight="bold", fontsize=10)
ax_spec.set_ylim(0, 4000)

# ── Panel 3: Feature table ────────────────────────────────────────────────────
ax_table = fig.add_subplot(gs[:, 1])
ax_table.axis("off")

FEATURE_META = {
    # (display name, unit, clinical note)
    "mfcc1_mean":        ("MFCC 1 Mean",         "",     "Vocal tract shape"),
    "mfcc1_std":         ("MFCC 1 Std",           "",     "Variability in timbre"),
    "mfcc2_mean":        ("MFCC 2 Mean",          "",     "Spectral tilt"),
    "mfcc2_std":         ("MFCC 2 Std",           "",     ""),
    "mfcc3_mean":        ("MFCC 3 Mean",          "",     ""),
    "mfcc3_std":         ("MFCC 3 Std",           "",     ""),
    "speech_tempo":      ("Speech Tempo",         "syl/s","Syllable rate"),
    "articulation_rate": ("Articulation Rate",    "syl/s","Rate excl. pauses"),
    "pause_ratio":       ("Pause Ratio",          "%",    "Silence fraction"),
    "spectral_centroid": ("Spectral Centroid",    "Hz",   "Voice brightness"),
    "jitter_pct":        ("Jitter",               "%",    "Pitch perturbation"),
    "shimmer_db":        ("Shimmer",              "dB",   "Amplitude perturbation"),
    "hnr":               ("HNR",                  "dB",   "Harmonics-to-noise"),
    "rpde":              ("RPDE",                 "",     "Recurrence entropy"),
    "dfa":               ("DFA Alpha",            "",     "Long-range correlation"),
    "pitch_mean":        ("Pitch Mean",           "Hz",   "Fundamental frequency"),
    "pitch_std":         ("Pitch Std",            "Hz",   "Pitch stability"),
}

all_features = {**dys, **pk}
rows = []
for key, (name, unit, note) in FEATURE_META.items():
    val = all_features.get(key)
    if val is None:
        continue
    val_str = f"{val:.3f}" if abs(val) < 1000 else f"{val:.1f}"
    if unit == "%":
        val_str = f"{val*100:.1f}%"
    elif unit:
        val_str = f"{val:.3f} {unit}"
    rows.append([name, val_str, note])

col_labels = ["Feature", "Value", "Clinical significance"]
table = ax_table.table(
    cellText=rows,
    colLabels=col_labels,
    loc="center",
    cellLoc="left",
)
table.auto_set_font_size(False)
table.set_fontsize(8.5)
table.scale(1, 1.45)

# Style header
for j in range(3):
    table[(0, j)].set_facecolor("#185FA5")
    table[(0, j)].set_text_props(color="white", fontweight="bold")

# Alternate row shading
for i in range(1, len(rows) + 1):
    for j in range(3):
        table[(i, j)].set_facecolor("#f0f4f8" if i % 2 == 0 else "white")

ax_table.set_title("Feature Extraction Output\n(Dysarthria + Parkinson's streams)",
                   fontweight="bold", fontsize=10, pad=12)

# ── Score summary strip ───────────────────────────────────────────────────────
score_text = (
    f"Dysarthria score: {result.scores.get('dysarthria_score', 0):.3f}   |   "
    f"Parkinson's score: {result.scores.get('parkinsons_score', 0):.3f}   |   "
    f"Overall: {result.scores.get('overall_score', 0):.3f}"
)
fig.text(0.5, 0.005, score_text, ha="center", fontsize=9,
         fontweight="bold", color="#185FA5")

plt.suptitle(
    "Figure 4.x: Voice analysis pipeline — waveform, spectrogram & feature extraction",
    fontsize=12, fontweight="bold",
)

out = reports_dir / "figure_voice_analysis.png"
plt.savefig(out, dpi=200, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out}")
