import { useState } from "react";

import type { AlertTier, FusionResult } from "../../types";
import { ALERT_TIER_COLORS } from "../../utils/constants";
import "./AlertPanel.css";

type AlertPanelProps = {
  alertTier?: AlertTier;
  recommendation: string;
  contributingFactors?: Record<string, number>;
  fusionResult?: FusionResult;
};

const tierIcon = (tier: AlertTier) => {
  if (tier === "CRITICAL") return "⚠";
  if (tier === "ADVISORY") return "!";
  return "✓";
};

const tierLabel = (tier: AlertTier) => {
  if (tier === "CRITICAL") return "Critical Alert";
  if (tier === "ADVISORY") return "Advisory Alert";
  return "All Clear";
};

const factorLabel = (key: string) =>
  key.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

const EMERGENCY_LINES = [
  "Call emergency services (999 / 112 / 911) immediately.",
  "Do not drive yourself to hospital.",
  "Tell the operator: possible transient ischaemic attack (TIA).",
  "Stay seated, calm, and do not eat or drink.",
  "If someone is with you, ask them to stay until help arrives.",
];

export default function AlertPanel({
  alertTier,
  recommendation,
  contributingFactors,
  fusionResult,
}: AlertPanelProps) {
  const [showEmergency, setShowEmergency] = useState(false);
  const safeTier: AlertTier = alertTier ?? "NORMAL";
  const safeFactors = contributingFactors ?? {};
  const accentColor = ALERT_TIER_COLORS[safeTier];

  const handleExport = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      alertTier: safeTier,
      recommendation,
      contributingFactors: safeFactors,
      riskScore: fusionResult?.riskScore ?? 0,
      confidence: fusionResult?.confidence ?? 0,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `stroke-shield-report-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <>
      <section className={`alert-panel ${safeTier.toLowerCase()}`}>
        <header className="alert-header" style={{ borderColor: accentColor }}>
          <span className="alert-icon" aria-hidden="true" style={{ color: accentColor }}>
            {tierIcon(safeTier)}
          </span>
          <div className="alert-header-text">
            <p className="alert-title">{tierLabel(safeTier)}</p>
            <p className="alert-subtitle">
              {fusionResult
                ? `Risk score ${fusionResult.riskScore} · Confidence ${(fusionResult.confidence * 100).toFixed(0)}%`
                : "Overall risk status"}
            </p>
          </div>
        </header>

        <div className="alert-body" style={{ borderColor: accentColor }}>
          <p className="alert-recommendation">{recommendation}</p>
          {Object.keys(safeFactors).length > 0 && (
            <ul className="alert-factors">
              {Object.entries(safeFactors).map(([key, value]) => (
                <li key={key} className="alert-factor-item">
                  <span>{factorLabel(key)}</span>
                  <div className="factor-bar-track">
                    <div
                      className="factor-bar-fill"
                      style={{
                        width: `${Math.min(100, value * 100)}%`,
                        background: accentColor,
                      }}
                    />
                  </div>
                  <span className="factor-pct">{(value * 100).toFixed(1)}%</span>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="alert-actions">
          <button
            type="button"
            className="alert-button emergency"
            onClick={() => setShowEmergency(true)}
          >
            🚨 Emergency
          </button>
          <button
            type="button"
            className="alert-button secondary"
            onClick={() => window.open("https://www.nhs.uk/conditions/stroke/", "_blank", "noopener")}
          >
            Find Help
          </button>
          <button type="button" className="alert-button ghost" onClick={handleExport}>
            ↓ Export
          </button>
        </div>
      </section>

      {/* Emergency modal */}
      {showEmergency && (
        <div
          className="emergency-overlay"
          role="dialog"
          aria-modal="true"
          aria-label="Emergency guidance"
          onClick={(e) => { if (e.target === e.currentTarget) setShowEmergency(false); }}
        >
          <div className="emergency-modal">
            <div className="emergency-header">
              <span className="emergency-badge">⚠ Emergency Guidance</span>
              <button
                type="button"
                className="modal-close"
                onClick={() => setShowEmergency(false)}
                aria-label="Close"
              >
                ✕
              </button>
            </div>
            <h3>Possible TIA / Stroke — Act FAST</h3>
            <p className="emergency-disclaimer">
              This tool is a <strong>research prototype</strong>. Always trust clinical
              judgement over these readings. If in doubt, call emergency services.
            </p>
            <ul className="emergency-list">
              {EMERGENCY_LINES.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
            <div className="fast-grid">
              {[
                { letter: "F", label: "Face", desc: "Drooping on one side?" },
                { letter: "A", label: "Arms", desc: "Weakness or numbness?" },
                { letter: "S", label: "Speech", desc: "Slurred or confused?" },
                { letter: "T", label: "Time", desc: "Call 999 now!" },
              ].map(({ letter, label, desc }) => (
                <div key={letter} className="fast-card">
                  <span className="fast-letter">{letter}</span>
                  <strong>{label}</strong>
                  <span>{desc}</span>
                </div>
              ))}
            </div>
            <button type="button" className="modal-close-btn" onClick={() => setShowEmergency(false)}>
              Close
            </button>
          </div>
        </div>
      )}
    </>
  );
}
