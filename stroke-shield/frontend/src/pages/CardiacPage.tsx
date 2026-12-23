import { useEffect, useState } from "react";
import { useDispatch } from "react-redux";

import AFibDetector from "../components/cardiac/AFibDetector";
import SignalVisualizer from "../components/cardiac/SignalVisualizer";
import { getRecords, loadMITBIH, simulatePPG } from "../api/signalApi";
import { getCardiacOnly } from "../api/fusionApi";
import { setCardiacResult, setWaveform, setProcessing } from "../store/slices/cardiacSlice";
import { setFusionResult, addToHistory } from "../store/slices/fusionSlice";
import type { CardiacResult, FusionResult } from "../types";
import "./CardiacPage.css";

const emptyResult: CardiacResult = {
  afibProbability: 0,
  prediction: "NORMAL",
  confidence: 0,
  signalQuality: 0,
};

type Tab = "simulate" | "mitbih";

const SCENARIOS = [
  { id: "normal",   label: "Normal Sinus",  icon: "♡", description: "Regular cardiac rhythm",              color: "var(--alert-normal)" },
  { id: "afib_only",label: "AFib Pattern",  icon: "⚡", description: "Irregular rhythm — atrial fibrillation", color: "var(--alert-advisory)" },
  { id: "pre_tia",  label: "Pre-TIA",       icon: "⚠", description: "Multi-stream risk escalation",        color: "var(--alert-critical)" },
];

const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: "simulate", label: "Simulate",         icon: "⚙" },
  { id: "mitbih",   label: "MIT-BIH Dataset",  icon: "📂" },
];

const tierColor: Record<string, string> = {
  NORMAL:   "var(--alert-normal)",
  ADVISORY: "var(--alert-advisory)",
  CRITICAL: "var(--alert-critical)",
};

export default function CardiacPage() {
  const dispatch = useDispatch();
  const [tab, setTab] = useState<Tab>("simulate");
  const [records, setRecords] = useState<string[]>([]);
  const [selectedRecord, setSelectedRecord] = useState("");
  const [result, setResult] = useState<CardiacResult>(emptyResult);
  const [waveform, setLocalWaveform] = useState<number[]>([]);
  const [history, setHistory] = useState<number[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [loadingMsg, setLoadingMsg] = useState("");
  const [hasResult, setHasResult] = useState(false);
  const [fusionResult, setFusionResultLocal] = useState<FusionResult | null>(null);

  useEffect(() => {
    if (tab !== "mitbih") return;
    getRecords()
      .then((data) => { setRecords(data); if (data.length) setSelectedRecord(data[0]); })
      .catch(() => setError("Unable to fetch record list. Ensure backend is running."));
  }, [tab]);

  const applyResult = async (data: CardiacResult) => {
    setResult(data);
    const wave = data.waveform ?? [];
    setLocalWaveform(wave);
    dispatch(setCardiacResult(data));
    dispatch(setWaveform(wave));
    setHistory((prev) => [...prev, data.afibProbability]);
    setHasResult(true);

    // Auto-submit to fusion engine
    try {
      const fusion = await getCardiacOnly(data.afibProbability, data.cardiacIfScore);
      setFusionResultLocal(fusion);
      dispatch(setFusionResult(fusion));
      dispatch(addToHistory(fusion.riskScore));
    } catch {
      // Non-blocking — fusion just won't update
    }
  };

  const withLoading = async (msg: string, fn: () => Promise<CardiacResult>) => {
    setError(null);
    setIsLoading(true);
    setLoadingMsg(msg);
    dispatch(setProcessing(true));
    try {
      const data = await fn();
      await applyResult(data);
    } catch (e: any) {
      setError(e?.response?.data?.detail ?? e?.message ?? "Request failed.");
    } finally {
      setIsLoading(false);
      setLoadingMsg("");
      dispatch(setProcessing(false));
    }
  };

  const handleSimulate  = (scenario: string) =>
    withLoading(`Running ${scenario} simulation…`, () => simulatePPG(scenario));

  const handleLoadRecord = () => {
    if (!selectedRecord) return;
    withLoading(`Loading MIT-BIH record ${selectedRecord}…`, () => loadMITBIH(selectedRecord));
  };

  return (
    <div className="page cardiac-page">
      {/* Header */}
      <div className="page-header">
        <div>
          <h2 className="page-title">Cardiac Analysis</h2>
          <p className="page-subtitle">
            PPG / ECG signal processing — 1D CNN AFib detection + Isolation Forest anomaly scoring
          </p>
        </div>
        {hasResult && (
          <div className={`result-badge ${result.prediction.toLowerCase()}`}>
            {result.prediction === "AFIB" ? "⚡ AFib Detected" : "♡ Normal Sinus"}
          </div>
        )}
      </div>

      {/* Tab bar */}
      <div className="tab-bar">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`tab-btn ${tab === t.id ? "active" : ""}`}
            onClick={() => { setTab(t.id); setError(null); }}
          >
            <span className="tab-icon">{t.icon}</span>
            {t.label}
          </button>
        ))}
      </div>

      {isLoading && (
        <div className="loading-banner">
          <div className="loading-spinner" />
          {loadingMsg}
        </div>
      )}
      {error && <div className="error-banner">{error}</div>}

      {/* Fusion inline result */}
      {fusionResult && !isLoading && (
        <div className="cardiac-fusion-result">
          <span style={{ color: tierColor[fusionResult.alertTier] }}>⊞</span>
          <span>
            Fusion updated — Risk Score{" "}
            <strong style={{ color: tierColor[fusionResult.alertTier] }}>
              {fusionResult.riskScore}
            </strong>
            {" "}({fusionResult.alertTier})
          </span>
          <span style={{ color: "var(--muted)", fontSize: 12, marginLeft: "auto" }}>
            Confidence {(fusionResult.confidence * 100).toFixed(0)}%
          </span>
        </div>
      )}

      {/* Tab content */}
      {tab === "simulate" && (
        <div className="scenario-grid">
          {SCENARIOS.map((s) => (
            <button
              key={s.id}
              type="button"
              className="scenario-card"
              style={{ "--accent": s.color } as React.CSSProperties}
              onClick={() => handleSimulate(s.id)}
              disabled={isLoading}
            >
              <span className="scenario-icon">{s.icon}</span>
              <strong className="scenario-label">{s.label}</strong>
              <span className="scenario-desc">{s.description}</span>
            </button>
          ))}
        </div>
      )}

      {tab === "mitbih" && (
        <div className="mitbih-panel">
          <p className="panel-info">
            Load a record from the MIT-BIH Atrial Fibrillation Database (PhysioNet). The backend
            applies a 0.5–40 Hz bandpass filter, HRV feature extraction, CNN inference, and
            Isolation Forest scoring. The result is automatically submitted to the fusion engine.
          </p>
          <div className="mitbih-controls">
            <select
              className="styled-select"
              value={selectedRecord}
              onChange={(e) => setSelectedRecord(e.target.value)}
              disabled={isLoading || records.length === 0}
            >
              {records.length === 0 ? (
                <option value="">No records — check AFDB_DIR setting</option>
              ) : (
                records.map((r) => <option key={r} value={r}>{r}</option>)
              )}
            </select>
            <button
              type="button"
              className="primary-btn"
              onClick={handleLoadRecord}
              disabled={isLoading || !selectedRecord}
            >
              Load &amp; Analyse
            </button>
          </div>
        </div>
      )}

      {/* Visuals */}
      <div className="cardiac-visuals">
        <SignalVisualizer raw={waveform} />
        {hasResult ? (
          <AFibDetector
            afibProbability={result.afibProbability}
            prediction={result.prediction}
            confidence={result.confidence}
            signalQuality={result.signalQuality}
            history={history}
          />
        ) : !isLoading ? (
          <div className="empty-card">
            <div className="empty-card-icon">♡</div>
            <h4>No analysis yet</h4>
            <p>Run a simulation or load a record to see AFib detection results here.</p>
          </div>
        ) : null}
      </div>
    </div>
  );
}
