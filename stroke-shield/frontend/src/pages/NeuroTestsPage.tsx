import { useEffect, useState } from "react";
import { useDispatch } from "react-redux";

import CognitiveTest from "../components/neuro/CognitiveTest";
import ReactionTimeTest from "../components/neuro/ReactionTimeTest";
import TapSpeedTest from "../components/neuro/TapSpeedTest";
import { getCombinedScore, sendCognitiveTest, sendReactionTime, sendTapSpeed } from "../api/neuroTestsApi";
import { getFusionScore } from "../api/fusionApi";
import { setFusionResult, addToHistory } from "../store/slices/fusionSlice";
import type { FusionResult } from "../types";

import "./NeuroTestsPage.css";

type TestStatus = "idle" | "done" | "error";

const gradeColor = (score: number) => {
  if (score >= 0.75) return "var(--alert-normal)";
  if (score >= 0.45) return "var(--alert-advisory)";
  return "var(--alert-critical)";
};

const gradeLabel = (score: number) => {
  if (score >= 0.75) return "Good";
  if (score >= 0.45) return "Moderate";
  return "Impaired";
};

export default function NeuroTestsPage() {
  const dispatch = useDispatch();
  const [reactionTimes, setReactionTimes] = useState<number[]>([]);
  const [maxSpan, setMaxSpan] = useState(0);
  const [tapRate, setTapRate] = useState(0);
  const [combinedScore, setCombinedScore] = useState(0);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [fusionResult, setFusionResultLocal] = useState<FusionResult | null>(null);
  const [fusionLoading, setFusionLoading] = useState(false);
  const [fusionError, setFusionError] = useState<string | null>(null);

  const [reactionStatus, setReactionStatus] = useState<TestStatus>("idle");
  const [cognitiveStatus, setCognitiveStatus] = useState<TestStatus>("idle");
  const [tapStatus, setTapStatus] = useState<TestStatus>("idle");

  const testsCompleted = [reactionStatus, cognitiveStatus, tapStatus].filter(
    (s) => s === "done",
  ).length;

  const refreshCombinedScore = async () => {
    try {
      const result = await getCombinedScore();
      setCombinedScore(typeof result?.score === "number" ? result.score : 0);
    } catch {
      /* backend unavailable */
    }
  };

  useEffect(() => {
    void refreshCombinedScore();
  }, []);

  const submitReactionTime = async (results: number[]) => {
    setReactionTimes(results);
    setIsSubmitting(true);
    try {
      await sendReactionTime(results);
      setReactionStatus("done");
      await refreshCombinedScore();
    } catch {
      setReactionStatus("error");
    } finally {
      setIsSubmitting(false);
    }
  };

  const submitCognitiveTest = async (span: number) => {
    setMaxSpan(span);
    setIsSubmitting(true);
    try {
      await sendCognitiveTest({ max_span: span });
      setCognitiveStatus("done");
      await refreshCombinedScore();
    } catch {
      setCognitiveStatus("error");
    } finally {
      setIsSubmitting(false);
    }
  };

  const submitTapSpeed = async (taps: number[], rate: number) => {
    setTapRate(rate);
    setIsSubmitting(true);
    try {
      await sendTapSpeed(taps);
      setTapStatus("done");
      await refreshCombinedScore();
    } catch {
      setTapStatus("error");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleFusionSubmit = async () => {
    setFusionError(null);
    setFusionLoading(true);
    try {
      const fusion = await getFusionScore({
        neuroTestScore: combinedScore,
        scores: { neuro_tests: combinedScore },
      });
      setFusionResultLocal(fusion);
      dispatch(setFusionResult(fusion));
      dispatch(addToHistory(fusion.riskScore));
    } catch {
      setFusionError("Failed to submit to fusion engine. Ensure the backend is running.");
    } finally {
      setFusionLoading(false);
    }
  };

  const handleReset = async () => {
    setReactionTimes([]);
    setMaxSpan(0);
    setTapRate(0);
    setCombinedScore(0);
    setReactionStatus("idle");
    setCognitiveStatus("idle");
    setTapStatus("idle");
    setFusionResultLocal(null);
    setFusionError(null);
    await refreshCombinedScore();
  };

  return (
    <div className="page neuro-tests-page">
      {/* Header */}
      <div className="page-header">
        <div>
          <h2 className="page-title">Neurological Tests</h2>
          <p className="page-subtitle">
            Reaction time, digit span &amp; tap speed — early cognitive and motor markers of TIA
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="outline-btn"
            onClick={() => void handleReset()}
            disabled={isSubmitting}
          >
            ↺ Reset All Tests
          </button>
        </div>
      </div>

      {/* Clinical context */}
      <div className="neuro-tests-context">
        <div className="ntc-item">
          <span className="ntc-icon">⚡</span>
          <div>
            <strong>Reaction Time</strong>
            <p>Slowed reaction (&gt;450 ms) can indicate acute cognitive disruption. TIA and stroke commonly impair processing speed in the hours before other symptoms become obvious.</p>
          </div>
        </div>
        <div className="ntc-item">
          <span className="ntc-icon">⊞</span>
          <div>
            <strong>Digit Span</strong>
            <p>Working memory is highly sensitive to cerebrovascular events. A sudden drop in digit span — especially below 5 — warrants attention alongside other stream scores.</p>
          </div>
        </div>
        <div className="ntc-item">
          <span className="ntc-icon">◉</span>
          <div>
            <strong>Tap Speed</strong>
            <p>Motor coordination loss is a classic TIA sign. Reduced tapping rate or asymmetry between hands can indicate upper motor neuron involvement.</p>
          </div>
        </div>
      </div>

      {/* Test cards */}
      <div className="tests-grid">
        <ReactionTimeTest onComplete={submitReactionTime} />
        <CognitiveTest onComplete={submitCognitiveTest} />
        <TapSpeedTest onComplete={submitTapSpeed} />
      </div>

      {/* Combined score card */}
      <div className="combined-card">
        <div className="combined-left">
          <div className="combined-score-wrap">
            <span
              className="combined-score-num"
              style={{ color: gradeColor(combinedScore) }}
            >
              {(combinedScore * 100).toFixed(0)}
            </span>
            <span className="combined-score-unit">/ 100</span>
          </div>
          <div className="combined-grade" style={{ color: gradeColor(combinedScore) }}>
            {gradeLabel(combinedScore)}
          </div>
          <span className="combined-label">Combined Neuro Score</span>
        </div>

        <div className="combined-right">
          <div className="combined-summary">
            <div className={`summary-item ${reactionStatus}`}>
              <span className="summary-icon">{reactionStatus === "done" ? "✓" : reactionStatus === "error" ? "✕" : "○"}</span>
              <div>
                <strong>Reaction Time</strong>
                <span>{reactionTimes.length > 0 ? `${reactionTimes.length} trials · avg ${Math.round(reactionTimes.reduce((a, b) => a + b, 0) / reactionTimes.length)} ms` : "Not run"}</span>
              </div>
            </div>
            <div className={`summary-item ${cognitiveStatus}`}>
              <span className="summary-icon">{cognitiveStatus === "done" ? "✓" : cognitiveStatus === "error" ? "✕" : "○"}</span>
              <div>
                <strong>Digit Span</strong>
                <span>{maxSpan > 0 ? `Max span: ${maxSpan} digits` : "Not run"}</span>
              </div>
            </div>
            <div className={`summary-item ${tapStatus}`}>
              <span className="summary-icon">{tapStatus === "done" ? "✓" : tapStatus === "error" ? "✕" : "○"}</span>
              <div>
                <strong>Tap Speed</strong>
                <span>{tapRate > 0 ? `${tapRate.toFixed(2)} taps/s` : "Not run"}</span>
              </div>
            </div>
          </div>

          <div className="combined-progress-wrap">
            <span className="combined-progress-label">{testsCompleted} / 3 tests complete</span>
            <div className="combined-progress-track">
              <div
                className="combined-progress-fill"
                style={{ width: `${(testsCompleted / 3) * 100}%` }}
              />
            </div>
          </div>

          {isSubmitting && (
            <div className="sync-indicator">
              <div className="mini-spinner" />
              Syncing with backend…
            </div>
          )}
        </div>
      </div>

      {/* Fusion submit row */}
      <div className="fusion-submit-row">
        <div className="fusion-submit-info">
          <strong>Submit to Fusion Engine</strong>
          Combine cognitive scores with cardiac &amp; neurological streams for a unified risk score.
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 8, alignItems: "flex-end" }}>
          <button
            type="button"
            className="primary-btn"
            onClick={() => void handleFusionSubmit()}
            disabled={fusionLoading || combinedScore === 0}
          >
            {fusionLoading ? (
              <>
                <div className="mini-spinner" style={{ display: "inline-block", marginRight: 6 }} />
                Calculating…
              </>
            ) : (
              "⊞ Calculate Full Risk Score"
            )}
          </button>
          {fusionError && <span style={{ fontSize: 12, color: "var(--alert-critical)" }}>{fusionError}</span>}
          {fusionResult && !fusionLoading && (
            <span style={{ fontSize: 13, fontWeight: 600, color: fusionResult.alertTier === "NORMAL" ? "var(--alert-normal)" : fusionResult.alertTier === "ADVISORY" ? "var(--alert-advisory)" : "var(--alert-critical)" }}>
              Risk {fusionResult.riskScore} — {fusionResult.alertTier}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
