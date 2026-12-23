import { useCallback, useEffect, useRef, useState } from "react";
import { useDispatch } from "react-redux";

import AFibDetector from "../components/cardiac/AFibDetector";
import SignalVisualizer from "../components/cardiac/SignalVisualizer";
import CombinedTest from "../components/neurological/CombinedTest";
import type { CombinedCapture } from "../components/neurological/CombinedTest";
import FaceAsymmetryMap from "../components/neurological/FaceAsymmetryMap";
import ReactionTimeTest from "../components/neuro/ReactionTimeTest";
import CognitiveTest from "../components/neuro/CognitiveTest";
import TapSpeedTest from "../components/neuro/TapSpeedTest";

import { getRecords, loadMITBIH, simulatePPG } from "../api/signalApi";
import { getFusionScore } from "../api/fusionApi";
import {
  analyzeFace, analyzeVoice,
  getFaceSamples, analyzeFaceSample,
  getVoiceSamples, analyzeVoiceSample,
  getVideoSamples, analyzeVideoSample,
} from "../api/neurologicalApi";
import { getCombinedScore, sendCognitiveTest, sendReactionTime, sendTapSpeed } from "../api/neuroTestsApi";

import { setCardiacResult, setWaveform, setProcessing } from "../store/slices/cardiacSlice";
import { setNeuroResults } from "../store/slices/neuroSlice";
import { setFusionResult, addToHistory } from "../store/slices/fusionSlice";

import type { CardiacResult, FaceAnalysisResult, FusionResult, VoiceAnalysisResult } from "../types";
import { API_BASE_URL } from "../utils/constants";
import "./AssessmentPage.css";

// ── helpers ──────────────────────────────────────────────────────────────────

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
const tierColor: Record<string, string> = {
  NORMAL: "var(--alert-normal)",
  ADVISORY: "var(--alert-advisory)",
  CRITICAL: "var(--alert-critical)",
};
const gradeColor = (s: number) =>
  s >= 0.75 ? "var(--alert-normal)" : s >= 0.45 ? "var(--alert-advisory)" : "var(--alert-critical)";
const gradeLabel = (s: number) =>
  s >= 0.75 ? "Good" : s >= 0.45 ? "Moderate" : "Impaired";

const SCENARIOS = [
  { id: "normal",    label: "Normal Sinus", icon: "♡", color: "var(--alert-normal)" },
  { id: "afib_only", label: "AFib Pattern", icon: "⚡", color: "var(--alert-advisory)" },
  { id: "pre_tia",   label: "Pre-TIA",      icon: "⚠", color: "var(--alert-critical)" },
];

type TestStatus = "idle" | "done" | "error";

// ── component ─────────────────────────────────────────────────────────────────

export default function AssessmentPage() {
  const dispatch = useDispatch();

  // shared fusion
  const fusionScoresRef = useRef<Record<string, number>>({});
  const [fusionResult, setFusionLocal] = useState<FusionResult | null>(null);

  const pushFusion = useCallback(
    async (extra: Record<string, number>) => {
      fusionScoresRef.current = { ...fusionScoresRef.current, ...extra };
      try {
        const f = await getFusionScore({ scores: fusionScoresRef.current });
        setFusionLocal(f);
        dispatch(setFusionResult(f));
        dispatch(addToHistory(f.riskScore));
      } catch { /* non-blocking */ }
    },
    [dispatch],
  );

  // ── CARDIAC ────────────────────────────────────────────────────────────────

  const emptyCardiac: CardiacResult = { afibProbability: 0, prediction: "NORMAL", confidence: 0, signalQuality: 0 };
  const [cardiacResult, setCardiacResultLocal] = useState<CardiacResult>(emptyCardiac);
  const [cardiacWave, setCardiacWave] = useState<number[]>([]);
  const [cardiacHistory, setCardiacHistory] = useState<number[]>([]);
  const [cardiacLoading, setCardiacLoading] = useState(false);
  const [cardiacMsg, setCardiacMsg] = useState("");
  const [cardiacError, setCardiacError] = useState<string | null>(null);
  const [hasCardiac, setHasCardiac] = useState(false);
  const [records, setRecords] = useState<string[]>([]);
  const [selectedRecord, setSelectedRecord] = useState("");

  useEffect(() => {
    getRecords()
      .then((r) => { setRecords(r); if (r.length) setSelectedRecord(r[0]); })
      .catch(() => {});
  }, []);

  const applyCardiac = useCallback(async (data: CardiacResult) => {
    setCardiacResultLocal(data);
    const wave = data.waveform ?? [];
    setCardiacWave(wave);
    dispatch(setCardiacResult(data));
    dispatch(setWaveform(wave));
    setCardiacHistory((p) => [...p, data.afibProbability]);
    setHasCardiac(true);
    try {
      await pushFusion({ afib_cnn: data.afibProbability, cardiac_if: data.cardiacIfScore ?? 0 });
    } catch { /* ignore */ }
  }, [dispatch, pushFusion]);

  const runCardiac = useCallback(async (msg: string, fn: () => Promise<CardiacResult>) => {
    setCardiacError(null);
    setCardiacLoading(true);
    setCardiacMsg(msg);
    dispatch(setProcessing(true));
    try { await applyCardiac(await fn()); }
    catch (e: any) { setCardiacError(e?.response?.data?.detail ?? e?.message ?? "Request failed."); }
    finally { setCardiacLoading(false); setCardiacMsg(""); dispatch(setProcessing(false)); }
  }, [dispatch, applyCardiac]);

  // ── NEUROLOGICAL ───────────────────────────────────────────────────────────

  const [faceResult, setFaceResult] = useState<FaceAnalysisResult | null>(null);
  const [faceImageUrl, setFaceImageUrl] = useState<string | null>(null);
  const [voiceResult, setVoiceResult] = useState<VoiceAnalysisResult | null>(null);
  const [neuroLoading, setNeuroLoading] = useState(false);
  const [faceLoading, setFaceLoading] = useState(false);
  const [voiceLoading, setVoiceLoading] = useState(false);
  const [neuroError, setNeuroError] = useState<string | null>(null);
  const [faceSamples, setFaceSamples] = useState<{ id: string; label: string }[]>([]);
  const [voiceSamples, setVoiceSamples] = useState<{ id: string; label: string }[]>([]);
  const [videoSamples, setVideoSamples] = useState<{ id: string; label: string }[]>([]);
  const [selectedFaceSample, setSelectedFaceSample] = useState("");
  const [selectedVoiceSample, setSelectedVoiceSample] = useState("");
  const [selectedVideoSample, setSelectedVideoSample] = useState("");
  const [videoLoading, setVideoLoading] = useState(false);

  useEffect(() => {
    getFaceSamples().then(setFaceSamples).catch(() => {});
    getVoiceSamples().then(setVoiceSamples).catch(() => {});
    getVideoSamples().then(setVideoSamples).catch(() => {});
  }, []);

  const handleCombinedCapture = useCallback(async ({ faceFile, audioFile }: CombinedCapture) => {
    setNeuroError(null);
    setNeuroLoading(true);
    setFaceImageUrl(URL.createObjectURL(faceFile));
    const [faceRes, voiceRes] = await Promise.allSettled([
      analyzeFace(faceFile),
      analyzeVoice(audioFile),
    ]);
    if (faceRes.status === "fulfilled") {
      const r: FaceAnalysisResult = faceRes.value;
      setFaceResult(r);
      const score = r.anomaly_score ?? r.overall_asymmetry ?? 0;
      dispatch(setNeuroResults({ faceScore: score }));
      await pushFusion({ facial_if: score });
    }
    if (voiceRes.status === "fulfilled") {
      const r: VoiceAnalysisResult = voiceRes.value;
      setVoiceResult(r);
      const dys = (r.scores as any)?.dysarthria_score ?? 0;
      const pk  = (r.scores as any)?.parkinsons_score ?? 0;
      const ov  = (r.scores as any)?.overall_score ?? 0;
      dispatch(setNeuroResults({ voiceScore: ov, dysarthriaScore: dys, parkinsonsScore: pk }));
      await pushFusion({ dysarthria_if: dys, parkinsons_if: pk });
    }
    if (faceRes.status === "rejected" && voiceRes.status === "rejected") {
      setNeuroError("Face and voice analysis failed. Check camera and microphone access.");
    }
    setNeuroLoading(false);
  }, [dispatch, pushFusion]);

  const handleLoadFaceSample = useCallback(async () => {
    if (!selectedFaceSample) return;
    setFaceLoading(true);
    try {
      const r: FaceAnalysisResult = await analyzeFaceSample(selectedFaceSample);
      setFaceResult(r);
      setFaceImageUrl(`${API_BASE_URL}/api/neurological/samples/face/${selectedFaceSample}`);
      const score = r.anomaly_score ?? r.overall_asymmetry ?? 0;
      dispatch(setNeuroResults({ faceScore: score }));
      await pushFusion({ facial_if: score });
    } catch { /* ignore */ }
    finally { setFaceLoading(false); }
  }, [selectedFaceSample, dispatch, pushFusion]);

  const handleLoadVoiceSample = useCallback(async () => {
    if (!selectedVoiceSample) return;
    setVoiceLoading(true);
    try {
      const r: VoiceAnalysisResult = await analyzeVoiceSample(selectedVoiceSample);
      setVoiceResult(r);
      const dys = (r.scores as any)?.dysarthria_score ?? 0;
      const pk  = (r.scores as any)?.parkinsons_score ?? 0;
      const ov  = (r.scores as any)?.overall_score ?? 0;
      dispatch(setNeuroResults({ voiceScore: ov, dysarthriaScore: dys, parkinsonsScore: pk }));
      await pushFusion({ dysarthria_if: dys, parkinsons_if: pk });
    } catch { /* ignore */ }
    finally { setVoiceLoading(false); }
  }, [selectedVoiceSample, dispatch, pushFusion]);

  const handleLoadVideoSample = useCallback(async () => {
    if (!selectedVideoSample) return;
    setVideoLoading(true);
    setNeuroError(null);
    try {
      const r = await analyzeVideoSample(selectedVideoSample);
      if (r.face) {
        setFaceResult(r.face);
        setFaceImageUrl(`${API_BASE_URL}/api/neurological/samples/video/${selectedVideoSample}`);
        const score = r.face.anomaly_score ?? r.face.aggregated_score ?? 0;
        dispatch(setNeuroResults({ faceScore: score }));
        await pushFusion({ facial_if: score });
      }
      if (r.voice) {
        setVoiceResult(r.voice);
        const dys = r.voice.scores?.dysarthria_score ?? 0;
        const pk  = r.voice.scores?.parkinsons_score ?? 0;
        const ov  = r.voice.scores?.overall_score ?? 0;
        dispatch(setNeuroResults({ voiceScore: ov, dysarthriaScore: dys, parkinsonsScore: pk }));
        await pushFusion({ dysarthria_if: dys, parkinsons_if: pk });
      }
    } catch { setNeuroError("Failed to analyse video sample."); }
    finally { setVideoLoading(false); }
  }, [selectedVideoSample, dispatch, pushFusion]);

  const faceScore = faceResult?.anomaly_score ?? faceResult?.overall_asymmetry ?? 0;
  const faceFeatures = faceResult?.features?.scores ?? {};
  const dysarthriaScore = (voiceResult?.scores as any)?.dysarthria_score ?? 0;
  const parkinsonsScore = (voiceResult?.scores as any)?.parkinsons_score ?? 0;
  const voiceOverall    = (voiceResult?.scores as any)?.overall_score ?? 0;

  // ── COGNITIVE TESTS ────────────────────────────────────────────────────────

  const [reactionTimes, setReactionTimes] = useState<number[]>([]);
  const [maxSpan, setMaxSpan] = useState(0);
  const [tapRate, setTapRate] = useState(0);
  const [combinedTestScore, setCombinedTestScore] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const [reactionStatus, setReactionStatus] = useState<TestStatus>("idle");
  const [cognitiveStatus, setCognitiveStatus] = useState<TestStatus>("idle");
  const [tapStatus, setTapStatus] = useState<TestStatus>("idle");

  const testsCompleted = [reactionStatus, cognitiveStatus, tapStatus].filter((s) => s === "done").length;

  const refreshCombined = async () => {
    try {
      const r = await getCombinedScore();
      const s = typeof r?.score === "number" ? r.score : 0;
      setCombinedTestScore(s);
      await pushFusion({ neuro_tests: s });
    } catch { /* ignore */ }
  };

  useEffect(() => { void refreshCombined(); }, []);

  const submitReactionTime = async (results: number[]) => {
    setReactionTimes(results); setSubmitting(true);
    try { await sendReactionTime(results); setReactionStatus("done"); await refreshCombined(); }
    catch { setReactionStatus("error"); }
    finally { setSubmitting(false); }
  };

  const submitCognitive = async (span: number) => {
    setMaxSpan(span); setSubmitting(true);
    try { await sendCognitiveTest({ max_span: span }); setCognitiveStatus("done"); await refreshCombined(); }
    catch { setCognitiveStatus("error"); }
    finally { setSubmitting(false); }
  };

  const submitTapSpeed = async (taps: number[], rate: number) => {
    setTapRate(rate); setSubmitting(true);
    try { await sendTapSpeed(taps); setTapStatus("done"); await refreshCombined(); }
    catch { setTapStatus("error"); }
    finally { setSubmitting(false); }
  };

  // ── render ─────────────────────────────────────────────────────────────────

  return (
    <div className="page assessment-page">

      {/* Header */}
      <div className="page-header">
        <div>
          <h2 className="page-title">Full Assessment</h2>
          <p className="page-subtitle">
            Cardiac · Neurological · Cognitive — all three streams in one view
          </p>
        </div>
        {fusionResult && (
          <div className="assessment-fusion-badge" style={{ color: tierColor[fusionResult.alertTier] }}>
            ⊞ Risk {fusionResult.riskScore} — {fusionResult.alertTier}
          </div>
        )}
      </div>

      {/* 3-column grid */}
      <div className="assessment-columns">

        {/* ══ COLUMN 1: CARDIAC ══════════════════════════════════════════════ */}
        <div className="a-col">
          <div className="a-col-hd">
            <span className="a-col-icon">♡</span>
            <div>
              <strong>Cardiac</strong>
              <span>AFib detection · HRV</span>
            </div>
            {hasCardiac && (
              <span
                className="a-result-badge"
                style={{ background: cardiacResult.prediction === "AFIB" ? "var(--alert-advisory)" : "var(--alert-normal)" }}
              >
                {cardiacResult.prediction === "AFIB" ? "⚡ AFib" : "♡ Normal"}
              </span>
            )}
          </div>

          {/* Scenarios */}
          <div className="a-scenarios">
            {SCENARIOS.map((s) => (
              <button
                key={s.id}
                type="button"
                className="a-scenario-btn"
                style={{ "--sc": s.color } as React.CSSProperties}
                onClick={() => runCardiac(`Running ${s.label}…`, () => simulatePPG(s.id))}
                disabled={cardiacLoading}
              >
                <span>{s.icon}</span>
                {s.label}
              </button>
            ))}
          </div>

          {/* MIT-BIH */}
          {records.length > 0 && (
            <div className="a-mitbih">
              <select
                className="styled-select"
                value={selectedRecord}
                onChange={(e) => setSelectedRecord(e.target.value)}
                disabled={cardiacLoading}
              >
                {records.map((r) => <option key={r} value={r}>{r}</option>)}
              </select>
              <button
                type="button"
                className="primary-btn"
                onClick={() => runCardiac(`Loading ${selectedRecord}…`, () => loadMITBIH(selectedRecord))}
                disabled={cardiacLoading || !selectedRecord}
              >
                Load &amp; Analyse
              </button>
            </div>
          )}

          {cardiacLoading && (
            <div className="inline-loading">
              <div className="loading-spinner" /> {cardiacMsg}
            </div>
          )}
          {cardiacError && <div className="error-banner">{cardiacError}</div>}

          <SignalVisualizer raw={cardiacWave} />

          {hasCardiac ? (
            <AFibDetector
              afibProbability={cardiacResult.afibProbability}
              prediction={cardiacResult.prediction}
              confidence={cardiacResult.confidence}
              signalQuality={cardiacResult.signalQuality}
              history={cardiacHistory}
            />
          ) : !cardiacLoading ? (
            <div className="a-empty">
              <span>♡</span>
              <p>Run a simulation or load a record to see AFib results.</p>
            </div>
          ) : null}
        </div>

        {/* ══ COLUMN 2: NEUROLOGICAL ══════════════════════════════════════════ */}
        <div className="a-col">
          <div className="a-col-hd">
            <span className="a-col-icon">◉</span>
            <div>
              <strong>Face &amp; Voice</strong>
              <span>Asymmetry · Dysarthria</span>
            </div>
          </div>

          <CombinedTest onCapture={handleCombinedCapture} loading={neuroLoading} />

          {neuroError && <div className="error-banner">{neuroError}</div>}

          {/* Face clinical sample */}
          {faceSamples.length > 0 && (
            <div className="a-sample-row">
              <select
                className="styled-select"
                value={selectedFaceSample}
                onChange={(e) => setSelectedFaceSample(e.target.value)}
                disabled={faceLoading}
              >
                <option value="">— face sample —</option>
                {faceSamples.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
              </select>
              <button
                type="button"
                className="primary-btn"
                onClick={handleLoadFaceSample}
                disabled={faceLoading || !selectedFaceSample}
              >
                {faceLoading ? "…" : "Analyse"}
              </button>
            </div>
          )}

          {/* Voice clinical sample */}
          {voiceSamples.length > 0 && (
            <div className="a-sample-row">
              <select
                className="styled-select"
                value={selectedVoiceSample}
                onChange={(e) => setSelectedVoiceSample(e.target.value)}
                disabled={voiceLoading}
              >
                <option value="">— voice sample —</option>
                {voiceSamples.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
              </select>
              <button
                type="button"
                className="primary-btn"
                onClick={handleLoadVoiceSample}
                disabled={voiceLoading || !selectedVoiceSample}
              >
                {voiceLoading ? "…" : "Analyse"}
              </button>
            </div>
          )}

          {/* Combined video clinical sample */}
          {videoSamples.length > 0 && (
            <div className="a-sample-row">
              <select
                className="styled-select"
                value={selectedVideoSample}
                onChange={(e) => setSelectedVideoSample(e.target.value)}
                disabled={videoLoading}
              >
                <option value="">— video sample —</option>
                {videoSamples.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
              </select>
              <button
                type="button"
                className="primary-btn"
                onClick={handleLoadVideoSample}
                disabled={videoLoading || !selectedVideoSample}
              >
                {videoLoading ? "…" : "Analyse"}
              </button>
            </div>
          )}

          {/* Face results */}
          {faceResult ? (
            <div className="a-results-block">
              <div className="a-results-title" style={{ color: asymColor(faceScore) }}>
                ◉ Face — {(faceScore * 100).toFixed(1)}% asymmetry
              </div>
              <FaceAsymmetryMap
                scores={faceFeatures}
                landmarks={faceResult.landmarks}
                imageUrl={faceImageUrl ?? undefined}
              />
              <div className="a-score-bars">
                {Object.entries(faceFeatures).slice(0, 5).map(([k, v]) => (
                  <div key={k} className="a-bar-row">
                    <span>{k.replace(/_/g, " ")}</span>
                    <div className="feature-bar-track">
                      <div className="feature-bar-fill" style={{ width: `${Math.min(100, v * 100)}%`, background: asymColor(v) }} />
                    </div>
                    <span style={{ color: asymColor(v) }}>{(v * 100).toFixed(0)}%</span>
                  </div>
                ))}
              </div>
            </div>
          ) : !neuroLoading && (
            <div className="a-empty"><span>◉</span><p>Record or load a sample to see face results.</p></div>
          )}

          {/* Voice results */}
          {voiceResult && (
            <div className="a-results-block">
              <div className="a-results-title" style={{ color: scoreColor(Math.max(dysarthriaScore, parkinsonsScore)) }}>
                ♪ Voice — {(voiceOverall * 100).toFixed(1)}% overall
              </div>
              {[
                { label: "Dysarthria",  value: dysarthriaScore },
                { label: "Parkinson's", value: parkinsonsScore },
                { label: "Overall",     value: voiceOverall },
              ].map((s) => (
                <div key={s.label} className="a-bar-row">
                  <span>{s.label}</span>
                  <div className="feature-bar-track">
                    <div className="feature-bar-fill" style={{ width: `${Math.min(100, s.value * 100)}%`, background: scoreColor(s.value) }} />
                  </div>
                  <span style={{ color: scoreColor(s.value) }}>{(s.value * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* ══ COLUMN 3: COGNITIVE TESTS ══════════════════════════════════════ */}
        <div className="a-col">
          <div className="a-col-hd">
            <span className="a-col-icon">⚡</span>
            <div>
              <strong>Cognitive Tests</strong>
              <span>Reaction · Memory · Motor</span>
            </div>
            {testsCompleted > 0 && (
              <span className="a-tests-chip">{testsCompleted}/3</span>
            )}
          </div>

          <ReactionTimeTest onComplete={submitReactionTime} />
          <CognitiveTest    onComplete={submitCognitive} />
          <TapSpeedTest     onComplete={submitTapSpeed} />

          {submitting && (
            <div className="inline-loading">
              <div className="loading-spinner" /> Syncing…
            </div>
          )}

          {/* Score summary */}
          <div className="a-test-summary">
            <div className="a-combined-score" style={{ color: gradeColor(combinedTestScore) }}>
              {(combinedTestScore * 100).toFixed(0)}
              <span>/100</span>
            </div>
            <div style={{ color: gradeColor(combinedTestScore), fontWeight: 600, fontSize: 14 }}>
              {gradeLabel(combinedTestScore)}
            </div>
            <div className="a-summary-items">
              {[
                { label: "Reaction", status: reactionStatus, detail: reactionTimes.length > 0 ? `avg ${Math.round(reactionTimes.reduce((a, b) => a + b, 0) / reactionTimes.length)} ms` : "—" },
                { label: "Digit Span", status: cognitiveStatus, detail: maxSpan > 0 ? `max ${maxSpan}` : "—" },
                { label: "Tap Speed", status: tapStatus, detail: tapRate > 0 ? `${tapRate.toFixed(1)} /s` : "—" },
              ].map((t) => (
                <div key={t.label} className={`a-summary-item ${t.status}`}>
                  <span>{t.status === "done" ? "✓" : t.status === "error" ? "✕" : "○"}</span>
                  <strong>{t.label}</strong>
                  <span>{t.detail}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}
