import { useEffect, useMemo, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import { useNavigate } from "react-router-dom";

import AlertPanel from "../components/fusion/AlertPanel";
import RiskGauge from "../components/fusion/RiskGauge";
import StreamBar from "../components/fusion/StreamBar";
import TrendChart from "../components/fusion/TrendChart";
import { getHistory, getFusionScore } from "../api/fusionApi";
import { setFusionResult, addToHistory } from "../store/slices/fusionSlice";
import type { RootState } from "../store";
import type { FusionResult } from "../types";
import "./DashboardPage.css";

const emptyResult: FusionResult = {
  riskScore: 0,
  alertTier: "NORMAL",
  confidence: 0,
  contributingFactors: {},
  recommendation: "Run a cardiac or neurological test to generate your first risk score.",
};

const now = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

const ONBOARDING_STEPS = [
  { icon: "♡", label: "Cardiac",      href: "/cardiac",      desc: "Run an ECG/PPG signal test" },
  { icon: "◉", label: "Neurological", href: "/neurological", desc: "Face symmetry + voice test" },
  { icon: "⚡", label: "Neuro Tests",  href: "/neuro-tests",  desc: "Reaction, memory & tap speed" },
];

export default function DashboardPage() {
  const dispatch = useDispatch();
  const navigate = useNavigate();
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  const storedTier = useSelector((state: RootState) => state.fusion.alertTier);
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  const storedScore = useSelector((state: RootState) => state.fusion.riskScore);

  const [fusion, setFusion] = useState<FusionResult>(emptyResult);
  const [history, setHistory] = useState<number[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [hasData, setHasData] = useState(false);
  const [lastUpdated, setLastUpdated] = useState<string>("");

  const trendData = useMemo(
    () =>
      history.slice(-10).map((value, index) => ({
        time: `T${index + 1}`,
        riskScore: value,
      })),
    [history],
  );

  const fusionFactors = fusion.contributingFactors ?? {};

  const loadData = async () => {
    try {
      const historyData = await getHistory();
      if (historyData.length) {
        const latest = historyData[historyData.length - 1];
        setFusion(latest);
        setHistory(historyData.map((item) => item.riskScore));
        dispatch(setFusionResult(latest));
        historyData.forEach((item) => dispatch(addToHistory(item.riskScore)));
        setHasData(true);
      } else {
        // No history — try a lightweight fusion call to get a baseline score
        const score = await getFusionScore({});
        if (score.riskScore > 0) {
          setFusion(score);
          setHistory((prev) => [...prev, score.riskScore]);
          dispatch(setFusionResult(score));
          dispatch(addToHistory(score.riskScore));
          setHasData(true);
        }
      }
      setLastUpdated(now());
    } catch {
      // Backend unavailable — keep empty state
    }
  };

  useEffect(() => {
    let isMounted = true;

    const run = async () => {
      setIsLoading(true);
      await loadData();
      if (isMounted) setIsLoading(false);
    };

    void run();
    const interval = window.setInterval(() => void loadData(), 30_000);
    return () => {
      isMounted = false;
      window.clearInterval(interval);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const STREAM_DEFS = [
    { key: "cardiacCnn", name: "Cardiac CNN", icon: "♡", desc: "AFib probability" },
    { key: "cardiacIf",  name: "Cardiac IF",  icon: "⚡", desc: "Cardiac anomaly" },
    { key: "facial",     name: "Facial",      icon: "◉", desc: "Asymmetry score" },
    { key: "dysarthria", name: "Dysarthria",  icon: "♪", desc: "Speech tempo" },
    { key: "parkinsons", name: "Parkinson's", icon: "⊕", desc: "Jitter/shimmer" },
    { key: "neuroTests", name: "Neuro Tests", icon: "⊞", desc: "Cognitive score" },
  ] as const;

  return (
    <div className="page dashboard-page">
      {/* Page header */}
      <div className="dash-header">
        <div>
          <h2 className="page-title">Risk Dashboard</h2>
          <p className="page-subtitle">
            Real-time fusion of cardiac, neurological, and cognitive signals
          </p>
        </div>
        <div className="dash-meta">
          {isLoading ? (
            <div className="dash-loading">
              <div className="mini-spinner" />
              Refreshing…
            </div>
          ) : (
            lastUpdated && (
              <span className="dash-updated">Updated {lastUpdated}</span>
            )
          )}
          <button
            type="button"
            className="refresh-btn"
            onClick={() => void loadData()}
            disabled={isLoading}
            title="Refresh now"
          >
            ↻
          </button>
        </div>
      </div>

      {/* Alert panel — always visible */}
      <AlertPanel
        alertTier={fusion.alertTier ?? "NORMAL"}
        recommendation={fusion.recommendation}
        contributingFactors={fusion.contributingFactors ?? {}}
        fusionResult={fusion}
      />

      {/* Main grid: gauge + trend */}
      {isLoading ? (
        <div className="skeleton-grid">
          <div className="skeleton-block tall" />
          <div className="skeleton-block tall" />
        </div>
      ) : (
        <div className="dashboard-grid">
          <RiskGauge value={fusion.riskScore} alertTier={fusion.alertTier} />
          <TrendChart data={trendData} />
        </div>
      )}

      {/* Streams section */}
      <div className="streams-section">
        <div className="streams-header">
          <h3>Biosignal Streams</h3>
          <p>Individual anomaly scores per detection modality (0 = normal, 100 = high risk)</p>
        </div>

        {!hasData && !isLoading ? (
          <div className="onboarding-cta">
            <div className="onboarding-header">
              <h3>Start your assessment</h3>
              <p>
                Run at least one test below to generate your first fusion risk score.
                The dashboard updates automatically after each test.
              </p>
            </div>
            <div className="onboarding-steps">
              {ONBOARDING_STEPS.map((s) => (
                <button
                  key={s.href}
                  type="button"
                  className="onboarding-step-btn"
                  onClick={() => navigate(s.href)}
                >
                  <span className="onboarding-step-icon">{s.icon}</span>
                  <strong>{s.label}</strong>
                  <span>{s.desc}</span>
                </button>
              ))}
            </div>
            <p className="onboarding-or">
              Or{" "}
              <button type="button" className="link-btn" onClick={() => navigate("/demo")}>
                watch the Pre-TIA simulation →
              </button>
            </p>
          </div>
        ) : (
          <div className="dashboard-streams">
            {STREAM_DEFS.map(({ key, name, icon, desc }) => (
              <div key={key} className="stream-item">
                <div className="stream-item-label">
                  <span className="stream-icon">{icon}</span>
                  <div>
                    <strong>{name}</strong>
                    <span className="stream-desc">{desc}</span>
                  </div>
                </div>
                <StreamBar
                  score={fusionFactors[key] ?? 0}
                />
                <span className="stream-pct">
                  {((fusionFactors[key] ?? 0) * 100).toFixed(0)}%
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
