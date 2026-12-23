import { useCallback, useEffect, useRef, useState } from "react";
import { useDispatch } from "react-redux";
import { useNavigate } from "react-router-dom";

import { API_BASE_URL } from "../utils/constants";

import FaceAsymmetryMap from "../components/neurological/FaceAsymmetryMap";
import FaceTest from "../components/neurological/FaceTest";
import CombinedTest from "../components/neurological/CombinedTest";
import type { CombinedCapture } from "../components/neurological/CombinedTest";
import BaselineSetup from "../components/neurological/BaselineSetup";
import {
  analyzeFace, analyzeVoice,
  getFaceSamples, analyzeFaceSample,
  getVoiceSamples, analyzeVoiceSample,
} from "../api/neurologicalApi";
import { getFusionScore } from "../api/fusionApi";
import { setNeuroResults } from "../store/slices/neuroSlice";
import { setFusionResult, addToHistory } from "../store/slices/fusionSlice";
import type { FaceAnalysisResult, FusionResult, VoiceAnalysisResult } from "../types";
import "./NeurologicalPage.css";

const featureLabel = (key: string) =>
  key.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

const scoreColor = (v: number) => {
  if (v >= 0.65) return "var(--alert-critical)";
  if (v >= 0.35) return "var(--alert-advisory)";
  return "var(--alert-normal)";
};

const asymColor = (v: number) => {
  if (v >= 0.65) return "var(--alert-critical)";
  if (v >= 0.45) return "var(--alert-advisory)";
  return "var(--alert-normal)";
};

const asymBarWidth = (v: number) => `${Math.min(100, v * 100).toFixed(1)}%`;

const tierColor: Record<string, string> = {
  NORMAL:   "var(--alert-normal)",
  ADVISORY: "var(--alert-advisory)",
  CRITICAL: "var(--alert-critical)",
};

function faceScoreInterpretation(score: number): { label: string; detail: string } {
  if (score >= 0.65) return {
    label: "Significant asymmetry detected",
    detail: "Pronounced left/right deviation in facial landmarks. Sudden facial asymmetry — especially mouth droop or eye droop — is a key FAST sign of stroke or TIA. Seek clinical evaluation if this is new.",
  };
  if (score >= 0.45) return {
    label: "Mild asymmetry detected",
    detail: "Some deviation from symmetry, but within a range that may reflect natural variation or muscle fatigue. Monitor for changes and compare to your baseline if set.",
  };
  return {
    label: "Symmetry within normal range",
    detail: "No significant facial asymmetry detected. Landmark positions are balanced across left and right sides.",
  };
}

function voiceScoreInterpretation(dysarthria: number, parkinsons: number): { label: string; detail: string } {
  const max = Math.max(dysarthria, parkinsons);
  if (max >= 0.65) return {
    label: "Abnormal speech features detected",
    detail: "Significant deviation in articulation, pitch, or speech tempo. Sudden dysarthria (slurred or difficult speech) is a classic stroke warning sign. Parkinson's features (jitter, shimmer) may indicate progressive neurological change.",
  };
  if (max >= 0.35) return {
    label: "Mild speech feature deviation",
    detail: "Some deviation in speech characteristics. This may reflect fatigue, a cold, or background noise. Consider repeating the test in a quiet environment.",
  };
  return {
    label: "Speech features within normal range",
    detail: "Articulation, tempo, and vocal quality appear normal. No significant dysarthria or Parkinson's markers detected.",
  };
}

export default function NeurologicalPage() {
  const dispatch = useDispatch();
  const navigate = useNavigate();
  const [showBaseline, setShowBaseline] = useState(false);
  const [baselineComplete, setBaselineComplete] = useState(false);

  // Face state
  const [faceResult, setFaceResult] = useState<FaceAnalysisResult | null>(null);
  const [faceImageUrl, setFaceImageUrl] = useState<string | null>(null);
  const [faceLoading, setFaceLoading] = useState(false);
  const [faceError, setFaceError] = useState<string | null>(null);

  // Voice state
  const [voiceResult, setVoiceResult] = useState<VoiceAnalysisResult | null>(null);
  const [voiceLoading, setVoiceLoading] = useState(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);

  // Baseline modal face capture (independent)
  const [baselineFaceFile, setBaselineFaceFile] = useState<File | null>(null);

  // Clinical sample browsers
  const [faceSamples, setFaceSamples] = useState<{ id: string; label: string }[]>([]);
  const [voiceSamples, setVoiceSamples] = useState<{ id: string; label: string }[]>([]);
  const [selectedFaceSample, setSelectedFaceSample] = useState("");
  const [selectedVoiceSample, setSelectedVoiceSample] = useState("");

  useEffect(() => {
    getFaceSamples().then(setFaceSamples).catch(() => {});
    getVoiceSamples().then(setVoiceSamples).catch(() => {});
  }, []);

  const scoresRef = useRef<Record<string, number>>({});
  const [fusionResult, setFusionLocal] = useState<FusionResult | null>(null);

  const runFusion = useCallback(
    async (extraScores: Record<string, number>) => {
      scoresRef.current = { ...scoresRef.current, ...extraScores };
      try {
        const fusion = await getFusionScore({ scores: scoresRef.current });
        setFusionLocal(fusion);
        dispatch(setFusionResult(fusion));
        dispatch(addToHistory(fusion.riskScore));
      } catch {
        // non-blocking
      }
    },
    [dispatch],
  );

  // Combined recording handler — face + voice analysed simultaneously
  const handleCombinedCapture = useCallback(
    async ({ faceFile, audioFile }: CombinedCapture) => {
      setFaceError(null);
      setVoiceError(null);
      setFaceLoading(true);
      setVoiceLoading(true);
      setFaceImageUrl(URL.createObjectURL(faceFile));

      const [faceRes, voiceRes] = await Promise.allSettled([
        analyzeFace(faceFile),
        analyzeVoice(audioFile),
      ]);

      if (faceRes.status === "fulfilled") {
        const result: FaceAnalysisResult = faceRes.value;
        setFaceResult(result);
        const score = result.anomaly_score ?? result.overall_asymmetry ?? 0;
        dispatch(setNeuroResults({ faceScore: score }));
        await runFusion({ facial_if: score });
      } else {
        setFaceError("Face analysis failed. Ensure camera access is allowed.");
      }
      setFaceLoading(false);

      if (voiceRes.status === "fulfilled") {
        const result: VoiceAnalysisResult = voiceRes.value;
        setVoiceResult(result);
        const dysarthria = (result.scores as any)?.dysarthria_score ?? result.scores?.dysarthria ?? 0;
        const parkinsons = (result.scores as any)?.parkinsons_score ?? result.scores?.parkinsons ?? 0;
        const overall    = (result.scores as any)?.overall_score ?? result.scores?.overall ?? 0;
        dispatch(setNeuroResults({ voiceScore: overall, dysarthriaScore: dysarthria, parkinsonsScore: parkinsons }));
        await runFusion({ dysarthria_if: dysarthria, parkinsons_if: parkinsons });
      } else {
        setVoiceError("Voice analysis failed. Ensure microphone access is allowed.");
      }
      setVoiceLoading(false);
    },
    [dispatch, runFusion],
  );

  const handleBaselineCapture = useCallback((imageFile: File) => {
    setBaselineFaceFile(imageFile);
  }, []);

  const handleLoadFaceSample = useCallback(async () => {
    if (!selectedFaceSample) return;
    setFaceError(null);
    setFaceLoading(true);
    try {
      const result: FaceAnalysisResult = await analyzeFaceSample(selectedFaceSample);
      setFaceResult(result);
      setFaceImageUrl(`${API_BASE_URL}/api/neurological/samples/face/${selectedFaceSample}`);
      const score = result.anomaly_score ?? result.overall_asymmetry ?? 0;
      dispatch(setNeuroResults({ faceScore: score }));
      await runFusion({ facial_if: score });
    } catch (e: any) {
      setFaceError(e?.response?.data?.detail ?? "Failed to analyse face sample.");
    } finally {
      setFaceLoading(false);
    }
  }, [selectedFaceSample, dispatch, runFusion]);

  const handleLoadVoiceSample = useCallback(async () => {
    if (!selectedVoiceSample) return;
    setVoiceError(null);
    setVoiceLoading(true);
    try {
      const result: VoiceAnalysisResult = await analyzeVoiceSample(selectedVoiceSample);
      setVoiceResult(result);
      const dysarthria = (result.scores as any)?.dysarthria_score ?? 0;
      const parkinsons = (result.scores as any)?.parkinsons_score ?? 0;
      const overall    = (result.scores as any)?.overall_score ?? 0;
      dispatch(setNeuroResults({ voiceScore: overall, dysarthriaScore: dysarthria, parkinsonsScore: parkinsons }));
      await runFusion({ dysarthria_if: dysarthria, parkinsons_if: parkinsons });
    } catch (e: any) {
      setVoiceError(e?.response?.data?.detail ?? "Failed to analyse voice sample.");
    } finally {
      setVoiceLoading(false);
    }
  }, [selectedVoiceSample, dispatch, runFusion]);

  const faceScore       = faceResult?.anomaly_score ?? faceResult?.overall_asymmetry ?? 0;
  const faceFeatures    = faceResult?.features?.scores ?? {};
  const dysarthriaScore = (voiceResult?.scores as any)?.dysarthria_score ?? voiceResult?.scores?.dysarthria ?? 0;
  const parkinsonsScore = (voiceResult?.scores as any)?.parkinsons_score ?? voiceResult?.scores?.parkinsons ?? 0;
  const combinedLoading = faceLoading || voiceLoading;

  return (
    <div className="page neuro-page">
      {/* Header */}
      <div className="page-header">
        <div>
          <h2 className="page-title">Neurological Analysis</h2>
          <p className="page-subtitle">
            MediaPipe facial asymmetry · Librosa voice dysarthria · Parkinson's anomaly detection
          </p>
        </div>
        <div className="header-actions">
          <button type="button" className="outline-btn" onClick={() => setShowBaseline(true)}>
            {baselineComplete ? "✓ Baseline Set" : "⊕ Set Baseline"}
          </button>
        </div>
      </div>

      {/* Baseline modal */}
      {showBaseline && (
        <div
          className="baseline-modal-overlay"
          role="dialog"
          aria-modal="true"
          onClick={(e) => { if (e.target === e.currentTarget) setShowBaseline(false); }}
        >
          <div className="baseline-modal-inner">
            <div className="baseline-modal-header">
              <h3>Set Your Personal Baseline</h3>
              <button
                type="button"
                className="baseline-modal-close"
                onClick={() => setShowBaseline(false)}
                aria-label="Close"
              >
                ✕
              </button>
            </div>
            <p className="baseline-modal-hint">
              Capture your face below. This trains the Isolation Forest on <em>your</em> normal
              asymmetry so future scans detect deviations specific to you, not the population average.
            </p>
            <FaceTest
              onCapture={handleBaselineCapture}
              showBaselineProgress
              baselineTarget={3}
            />
            {baselineFaceFile && (
              <p className="baseline-captured-hint">
                ✓ Photo captured — click "Create Baseline" below to save it.
              </p>
            )}
            <BaselineSetup
              faceSample={baselineFaceFile}
              voiceSample={null}
              onComplete={() => {
                setBaselineComplete(true);
                setShowBaseline(false);
                setBaselineFaceFile(null);
              }}
            />
          </div>
        </div>
      )}

      {/* Baseline notice */}
      {!baselineComplete && (
        <div className="baseline-notice">
          <span>🔬</span>
          <div>
            <strong>Baseline not set</strong>
            <p>
              Without a baseline, the Isolation Forest uses population-level priors.
              Set your baseline for personalised anomaly detection.
            </p>
          </div>
          <button type="button" className="inline-btn" onClick={() => setShowBaseline(true)}>
            Set Now
          </button>
        </div>
      )}

      {/* Fusion result strip */}
      {fusionResult && (
        <div className="neuro-fusion-row">
          <span className="neuro-fusion-label">Fusion score updated after latest test</span>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <span className="neuro-fusion-score" style={{ color: tierColor[fusionResult.alertTier] }}>
              Risk {fusionResult.riskScore} — {fusionResult.alertTier}
            </span>
            <button
              type="button"
              className="outline-btn"
              style={{ padding: "5px 12px", fontSize: 12 }}
              onClick={() => navigate("/")}
            >
              View Dashboard →
            </button>
          </div>
        </div>
      )}

      {/* Main layout — no tabs */}
      <div className="neuro-layout">
        {/* ── LEFT: capture column ── */}
        <div className="neuro-capture-col">
          <div className="section-card">
            <div className="section-card-header">
              <h3>Face &amp; Voice Recording</h3>
              <p>
                Record a short clip — the camera captures facial symmetry while the microphone
                analyses your speech simultaneously.
              </p>
            </div>
            <CombinedTest
              onCapture={handleCombinedCapture}
              loading={combinedLoading}
            />
            {faceError  && <div className="error-banner">{faceError}</div>}
            {voiceError && <div className="error-banner">{voiceError}</div>}
          </div>

          {/* Face clinical samples */}
          {faceSamples.length > 0 && (
            <div className="sample-browser">
              <h4>Load Face Clinical Sample</h4>
              <p className="sample-hint">Test with labelled face images (e.g. Bell's palsy, facial droop)</p>
              <div className="sample-controls">
                <select
                  className="styled-select"
                  value={selectedFaceSample}
                  onChange={(e) => setSelectedFaceSample(e.target.value)}
                  disabled={faceLoading}
                >
                  <option value="">— select a sample —</option>
                  {faceSamples.map((s) => (
                    <option key={s.id} value={s.id}>{s.label}</option>
                  ))}
                </select>
                <button
                  type="button"
                  className="primary-btn"
                  onClick={handleLoadFaceSample}
                  disabled={faceLoading || !selectedFaceSample}
                >
                  {faceLoading ? "Analysing…" : "Analyse Sample"}
                </button>
              </div>
            </div>
          )}

          {/* Voice clinical samples */}
          {voiceSamples.length > 0 && (
            <div className="sample-browser">
              <h4>Load Voice Clinical Sample</h4>
              <p className="sample-hint">Test with labelled voice recordings (e.g. dysarthric speech, Parkinson's)</p>
              <div className="sample-controls">
                <select
                  className="styled-select"
                  value={selectedVoiceSample}
                  onChange={(e) => setSelectedVoiceSample(e.target.value)}
                  disabled={voiceLoading}
                >
                  <option value="">— select a sample —</option>
                  {voiceSamples.map((s) => (
                    <option key={s.id} value={s.id}>{s.label}</option>
                  ))}
                </select>
                <button
                  type="button"
                  className="primary-btn"
                  onClick={handleLoadVoiceSample}
                  disabled={voiceLoading || !selectedVoiceSample}
                >
                  {voiceLoading ? "Analysing…" : "Analyse Sample"}
                </button>
              </div>
              {selectedVoiceSample && (
                <audio
                  key={selectedVoiceSample}
                  controls
                  src={`${API_BASE_URL}/api/neurological/samples/voice/${selectedVoiceSample}`}
                  style={{ width: "100%", marginTop: "8px" }}
                />
              )}
            </div>
          )}

          {/* Clinical context */}
          <div className="clinical-context-card">
            <div className="cc-icon">ℹ</div>
            <div>
              <strong>Why face &amp; voice together?</strong>
              <p>
                The "F" and "S" in FAST — facial drooping and slurred speech — are the two
                most visible early signs of stroke. Recording both simultaneously gives a
                combined neurological snapshot. MediaPipe extracts 468 facial landmarks;
                Librosa extracts MFCC, jitter, shimmer, and HNR from your speech.
              </p>
            </div>
          </div>
        </div>

        {/* ── RIGHT: results column ── */}
        <div className="neuro-result-col">

          {/* ── FACE RESULTS ── */}
          {faceResult ? (
            <>
              {(() => {
                const interp = faceScoreInterpretation(faceScore);
                return (
                  <div className="interpretation-banner" style={{ borderColor: asymColor(faceScore) }}>
                    <span className="interp-dot" style={{ background: asymColor(faceScore) }} />
                    <div>
                      <strong style={{ color: asymColor(faceScore) }}>{interp.label}</strong>
                      <p>{interp.detail}</p>
                    </div>
                  </div>
                );
              })()}

              <div className="section-card">
                <div className="section-card-header">
                  <h3>Asymmetry Map</h3>
                  <p>Left / right landmark deviation via MediaPipe Face Mesh</p>
                </div>
                <FaceAsymmetryMap
                  scores={faceFeatures}
                  landmarks={faceResult.landmarks}
                  imageUrl={faceImageUrl ?? undefined}
                />
              </div>

              <div className="section-card">
                <div className="section-card-header">
                  <h3>Facial Feature Breakdown</h3>
                  <p>Raw asymmetry scores per landmark group</p>
                </div>
                <div className="feature-grid">
                  {Object.entries(faceFeatures).map(([key, val]) => (
                    <div key={key} className="feature-row">
                      <span className="feature-name">{featureLabel(key)}</span>
                      <div className="feature-bar-track">
                        <div
                          className="feature-bar-fill"
                          style={{ width: asymBarWidth(val), background: asymColor(val) }}
                        />
                      </div>
                      <span className="feature-pct" style={{ color: asymColor(val) }}>
                        {(val * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                  {Object.keys(faceFeatures).length === 0 && (
                    <p className="no-data">No features extracted — ensure face is detected.</p>
                  )}
                </div>
                <div className="score-summary">
                  <div className="score-chip" style={{ borderColor: asymColor(faceScore) }}>
                    <span className="score-chip-label">Asymmetry Score</span>
                    <span className="score-chip-value" style={{ color: asymColor(faceScore) }}>
                      {(faceScore * 100).toFixed(1)}%
                    </span>
                  </div>
                  {faceResult.face_detected === false && (
                    <div className="warning-tag">⚠ No face detected in capture</div>
                  )}
                </div>
              </div>
            </>
          ) : (
            !faceLoading && (
              <div className="empty-card">
                <div className="empty-card-icon">◉</div>
                <h4>No face analysis yet</h4>
                <p>Record a clip or load a clinical sample to see facial symmetry results.</p>
              </div>
            )
          )}

          {faceLoading && (
            <div className="inline-loading" style={{ margin: "16px 0" }}>
              <div className="loading-spinner" />
              Analysing facial landmarks…
            </div>
          )}

          {/* ── VOICE RESULTS ── */}
          {voiceResult ? (
            <>
              {(() => {
                const interp = voiceScoreInterpretation(dysarthriaScore, parkinsonsScore);
                const maxScore = Math.max(dysarthriaScore, parkinsonsScore);
                return (
                  <div className="interpretation-banner" style={{ borderColor: scoreColor(maxScore), marginTop: 16 }}>
                    <span className="interp-dot" style={{ background: scoreColor(maxScore) }} />
                    <div>
                      <strong style={{ color: scoreColor(maxScore) }}>{interp.label}</strong>
                      <p>{interp.detail}</p>
                    </div>
                  </div>
                );
              })()}

              <div className="section-card">
                <div className="section-card-header">
                  <h3>Voice Risk Scores</h3>
                  <p>Isolation Forest anomaly detection per speech stream</p>
                </div>
                <div className="voice-scores">
                  {[
                    { label: "Dysarthria",  value: dysarthriaScore, desc: "Articulation & tempo — high = slurred or slow speech" },
                    { label: "Parkinson's", value: parkinsonsScore,  desc: "Jitter, shimmer & HNR — high = unstable vocal quality" },
                    { label: "Overall",     value: (voiceResult.scores as any)?.overall_score ?? voiceResult.scores?.overall ?? 0, desc: "Weighted combination of both streams" },
                  ].map((s) => (
                    <div key={s.label} className="voice-score-card">
                      <div className="voice-score-top">
                        <strong>{s.label}</strong>
                        <span className="voice-score-num" style={{ color: scoreColor(s.value) }}>
                          {(s.value * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="feature-bar-track">
                        <div
                          className="feature-bar-fill"
                          style={{ width: `${Math.min(100, s.value * 100)}%`, background: scoreColor(s.value) }}
                        />
                      </div>
                      <span className="voice-score-desc">{s.desc}</span>
                    </div>
                  ))}
                </div>
              </div>

              {voiceResult.features?.dysarthria?.scores && (
                <div className="section-card">
                  <div className="section-card-header">
                    <h3>Dysarthria Features</h3>
                    <p>MFCC, speech tempo, articulation rate, spectral centroid</p>
                  </div>
                  <div className="feature-grid">
                    {Object.entries(voiceResult.features.dysarthria.scores).map(([k, v]) => {
                      const maxByKey: Record<string, number> = {
                        mfcc1_mean: 80, mfcc1_std: 120, mfcc2_mean: 40, mfcc2_std: 30,
                        mfcc3_mean: 30, mfcc3_std: 20, speech_tempo: 5, articulation_rate: 5,
                        pause_ratio: 1, spectral_centroid: 5000,
                      };
                      const max = maxByKey[k] ?? Math.max(1, Math.abs(v));
                      const pct = Math.min(100, (Math.abs(v) / max) * 100);
                      return (
                        <div key={k} className="feature-row">
                          <span className="feature-name">{featureLabel(k)}</span>
                          <div className="feature-bar-track">
                            <div className="feature-bar-fill" style={{ width: `${pct}%`, background: "var(--chart-1)" }} />
                          </div>
                          <span className="feature-pct">{typeof v === "number" ? v.toFixed(3) : v}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {voiceResult.features?.parkinsons?.scores && (
                <div className="section-card">
                  <div className="section-card-header">
                    <h3>Parkinson's Features</h3>
                    <p>Pitch, jitter, shimmer, HNR, RPDE, DFA</p>
                  </div>
                  <div className="feature-grid">
                    {Object.entries(voiceResult.features.parkinsons.scores).map(([k, v]) => {
                      const maxByKey: Record<string, number> = {
                        jitter_pct: 2, shimmer_db: 5, hnr: 30,
                        rpde: 1, dfa: 1, pitch_mean: 400, pitch_std: 80,
                      };
                      const max = maxByKey[k] ?? Math.max(1, Math.abs(v));
                      const pct = Math.min(100, (Math.abs(v) / max) * 100);
                      return (
                        <div key={k} className="feature-row">
                          <span className="feature-name">{featureLabel(k)}</span>
                          <div className="feature-bar-track">
                            <div className="feature-bar-fill" style={{ width: `${pct}%`, background: "var(--chart-3)" }} />
                          </div>
                          <span className="feature-pct">{typeof v === "number" ? v.toFixed(3) : v}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="next-step-nudge">
                <span>Next: run cognitive tests</span>
                <button
                  type="button"
                  className="primary-btn"
                  onClick={() => navigate("/neuro-tests")}
                >
                  Neuro Tests →
                </button>
              </div>
            </>
          ) : (
            !voiceLoading && !faceResult && (
              <div className="empty-card" style={{ marginTop: faceResult ? 16 : 0 }}>
                <div className="empty-card-icon">♪</div>
                <h4>No voice analysis yet</h4>
                <p>Record a clip or load a voice sample to see speech scores here.</p>
              </div>
            )
          )}

          {voiceLoading && (
            <div className="inline-loading" style={{ margin: "16px 0" }}>
              <div className="loading-spinner" />
              Extracting speech features…
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
