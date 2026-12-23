import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useDispatch } from "react-redux";

import StreamBar from "../components/fusion/StreamBar";
import SignalVisualizer from "../components/cardiac/SignalVisualizer";
import { getStage, startDemo } from "../api/demoApi";
import { setStage as setReduxStage, setPlaying } from "../store/slices/demoSlice";
import type { DemoStagePayload, AlertTier } from "../types";
import "./DemoPage.css";

const TOTAL_STAGES = 5;
const AUTO_INTERVAL_MS = 4000;

const STAGE_LABELS = [
  "Baseline",
  "Cardiac Onset",
  "Facial Asymmetry",
  "Speech Dysarthria",
  "Full Corroboration",
];

const tierBg: Record<AlertTier, string> = {
  NORMAL: "rgba(0,200,150,0.1)",
  ADVISORY: "rgba(245,166,35,0.1)",
  CRITICAL: "rgba(255,59,92,0.1)",
};

const tierBorder: Record<AlertTier, string> = {
  NORMAL: "rgba(0,200,150,0.4)",
  ADVISORY: "rgba(245,166,35,0.4)",
  CRITICAL: "rgba(255,59,92,0.4)",
};

const tierIcon: Record<AlertTier, string> = {
  NORMAL: "✓",
  ADVISORY: "!",
  CRITICAL: "⚠",
};

const tierColor: Record<AlertTier, string> = {
  NORMAL: "var(--alert-normal)",
  ADVISORY: "var(--alert-advisory)",
  CRITICAL: "var(--alert-critical)",
};

const emptyStage: DemoStagePayload = {
  stage: 0,
  riskScore: 0,
  alertTier: "NORMAL",
  narrative: "Press Start to begin the Digital Pre-TIA simulation.",
  detail: "",
  streams: {
    cardiacCnn: 0,
    cardiacIf: 0,
    facial: 0,
    dysarthria: 0,
    parkinsons: 0,
    neuroTests: 0,
  },
  recommendation: "",
  waveform: [],
};

export default function DemoPage() {
  const dispatch = useDispatch();
  const [stage, setStage] = useState(0);
  const [stageData, setStageData] = useState<DemoStagePayload>(emptyStage);
  const [isPlaying, setIsPlayingLocal] = useState(false);
  const [loading, setLoading] = useState(false);
  const [started, setStarted] = useState(false);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const loadStage = useCallback(
    async (n: number) => {
      setLoading(true);
      try {
        const data = await getStage(n);
        setStageData(data);
        dispatch(setReduxStage(n as any));
      } catch {
        // keep previous data
      } finally {
        setLoading(false);
      }
    },
    [dispatch],
  );

  // Initial load on start
  const handleStart = async () => {
    setLoading(true);
    try {
      const data = await startDemo();
      setStageData(data);
      setStage(0);
      dispatch(setReduxStage(0 as any));
      setStarted(true);
    } catch {
      // fallback: use empty stage
      setStarted(true);
    } finally {
      setLoading(false);
    }
  };

  // Auto-play interval
  useEffect(() => {
    if (!isPlaying || !started) return;
    intervalRef.current = setInterval(() => {
      setStage((prev) => {
        const next = (prev + 1) % TOTAL_STAGES;
        void loadStage(next);
        return next;
      });
    }, AUTO_INTERVAL_MS);
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [isPlaying, started, loadStage]);

  const handleTogglePlay = () => {
    const next = !isPlaying;
    setIsPlayingLocal(next);
    dispatch(setPlaying(next));
    if (!started) void handleStart();
  };

  const handlePrev = () => {
    const prev = Math.max(0, stage - 1);
    setStage(prev);
    void loadStage(prev);
  };

  const handleNext = () => {
    const next = Math.min(TOTAL_STAGES - 1, stage + 1);
    setStage(next);
    void loadStage(next);
    if (!started) setStarted(true);
  };

  const handleReset = () => {
    setStage(0);
    setStageData(emptyStage);
    setIsPlayingLocal(false);
    dispatch(setPlaying(false));
    setStarted(false);
    if (intervalRef.current) clearInterval(intervalRef.current);
  };

  const tier = stageData.alertTier;
  const waveform = stageData.waveform.length > 0 ? stageData.waveform : emptyStage.waveform;

  const progressPct = started ? ((stage / (TOTAL_STAGES - 1)) * 100).toFixed(0) : "0";

  const streams = useMemo(
    () => [
      { name: "Cardiac CNN", key: "cardiacCnn", score: stageData.streams.cardiacCnn },
      { name: "Cardiac IF", key: "cardiacIf", score: stageData.streams.cardiacIf },
      { name: "Facial", key: "facial", score: stageData.streams.facial },
      { name: "Dysarthria", key: "dysarthria", score: stageData.streams.dysarthria },
      { name: "Parkinson's", key: "parkinsons", score: stageData.streams.parkinsons },
      { name: "Neuro Tests", key: "neuroTests", score: stageData.streams.neuroTests },
    ],
    [stageData.streams],
  );

  return (
    <div className="page demo-page">
      {/* Header */}
      <div className="page-header">
        <div>
          <h2 className="page-title">Digital Pre-TIA Simulation</h2>
          <p className="page-subtitle">
            Watch all six biosignal streams escalate from baseline to a simulated pre-TIA event
          </p>
        </div>
        <div className="demo-header-controls">
          <button type="button" className="outline-btn" onClick={handleReset} disabled={loading}>
            ↺ Reset
          </button>
          <button
            type="button"
            className={`primary-btn ${isPlaying ? "playing" : ""}`}
            onClick={handleTogglePlay}
            disabled={loading}
          >
            {isPlaying ? "⏸ Pause" : "▶ Auto-Play"}
          </button>
        </div>
      </div>

      {/* Stage progress bar */}
      <div className="stage-progress-wrap">
        {STAGE_LABELS.map((label, i) => (
          <button
            key={i}
            type="button"
            className={`stage-step ${i === stage && started ? "active" : ""} ${i < stage && started ? "done" : ""}`}
            onClick={() => { setStage(i); void loadStage(i); if (!started) setStarted(true); }}
          >
            <div className="step-dot">
              {i < stage && started ? "✓" : i + 1}
            </div>
            <span className="step-label">{label}</span>
          </button>
        ))}
        <div className="step-line">
          <div className="step-line-fill" style={{ width: `${progressPct}%` }} />
        </div>
      </div>

      {/* Main content grid */}
      <div className="demo-grid">
        {/* Left: waveform + narrative */}
        <div className="demo-main-col">
          <div className="section-card">
            <SignalVisualizer raw={waveform} />
          </div>

          <AnimatePresence mode="wait">
            <motion.div
              key={stage}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.25 }}
              className="narrative-card"
              style={{
                background: started ? tierBg[tier] : undefined,
                borderColor: started ? tierBorder[tier] : undefined,
              }}
            >
              {started && (
                <div className="narrative-tier" style={{ color: tierColor[tier] }}>
                  <span className="tier-icon">{tierIcon[tier]}</span>
                  {tier} — Stage {stage + 1} of {TOTAL_STAGES}
                </div>
              )}
              <p className="narrative-text">
                {loading ? "Loading stage data…" : stageData.narrative}
              </p>
              {stageData.detail && !loading && (
                <p className="narrative-detail">{stageData.detail}</p>
              )}
              {stageData.recommendation && !loading && (
                <div
                  className="narrative-recommendation"
                  style={{ borderColor: tierColor[tier], color: tierColor[tier] }}
                >
                  {stageData.recommendation}
                </div>
              )}
            </motion.div>
          </AnimatePresence>

          {/* Manual controls */}
          <div className="demo-controls">
            <button
              type="button"
              className="outline-btn"
              onClick={handlePrev}
              disabled={stage === 0 || loading || !started}
            >
              ← Previous
            </button>
            <span className="demo-stage-label">
              {started ? `Stage ${stage + 1}: ${STAGE_LABELS[stage]}` : "Not started"}
            </span>
            <button
              type="button"
              className="primary-btn"
              onClick={handleNext}
              disabled={stage === TOTAL_STAGES - 1 || loading}
            >
              Next →
            </button>
          </div>
        </div>

        {/* Right: risk gauge + streams */}
        <div className="demo-side-col">
          {/* Risk score display */}
          <AnimatePresence mode="wait">
            <motion.div
              key={`score-${stageData.riskScore}`}
              className="risk-display-card"
              style={{
                background: started ? tierBg[tier] : undefined,
                borderColor: started ? tierBorder[tier] : undefined,
              }}
              initial={{ scale: 0.96, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              transition={{ duration: 0.3 }}
            >
              <span className="risk-display-label">Risk Score</span>
              <motion.span
                className="risk-display-number"
                style={{ color: started ? tierColor[tier] : "var(--muted)" }}
                key={stageData.riskScore}
                initial={{ opacity: 0, y: -10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.4 }}
              >
                {started ? stageData.riskScore : "—"}
              </motion.span>
              <span className="risk-display-tier" style={{ color: started ? tierColor[tier] : "var(--muted)" }}>
                {started ? tier : "Awaiting start"}
              </span>
            </motion.div>
          </AnimatePresence>

          {/* Stream bars */}
          <div className="section-card">
            <div className="section-card-header">
              <h3>Biosignal Streams</h3>
              <p>Real-time anomaly scores per modality</p>
            </div>
            <div className="demo-streams">
              {streams.map((s) => (
                <StreamBar key={s.key} name={s.name} score={started ? s.score : 0} layout="inline" />
              ))}
            </div>
          </div>

          {/* Legend */}
          <div className="section-card demo-legend">
            <div className="legend-row">
              <span className="legend-dot" style={{ background: "var(--alert-normal)" }} />
              <span>Normal (&lt;35)</span>
            </div>
            <div className="legend-row">
              <span className="legend-dot" style={{ background: "var(--alert-advisory)" }} />
              <span>Advisory (35–74)</span>
            </div>
            <div className="legend-row">
              <span className="legend-dot" style={{ background: "var(--alert-critical)" }} />
              <span>Critical (≥75)</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
