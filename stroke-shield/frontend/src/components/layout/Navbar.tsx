import { useMemo } from "react";
import { useSelector } from "react-redux";

import type { RootState } from "../../store";
import type { AlertTier } from "../../types";
import "./Navbar.css";

const tierColor: Record<AlertTier, string> = {
  NORMAL: "var(--alert-normal)",
  ADVISORY: "var(--alert-advisory)",
  CRITICAL: "var(--alert-critical)",
};

const tierLabel: Record<AlertTier, string> = {
  NORMAL: "All Clear",
  ADVISORY: "Advisory",
  CRITICAL: "Critical",
};

export default function Navbar() {
  const alertTier = (useSelector((state: RootState) => state.fusion.alertTier) ?? "NORMAL") as AlertTier;
  const riskScore = useSelector((state: RootState) => state.fusion.riskScore);
  const isProcessing = useSelector((state: RootState) => state.cardiac.isProcessing);
  const demoStage = useSelector((state: RootState) => state.demo.currentStage);
  const isCapturing = useSelector((state: RootState) => state.neuro.isCapturing);

  const systemStatus = useMemo(() => {
    if (isProcessing) return { label: "Processing…", dot: "processing" };
    if (isCapturing) return { label: "Capturing…", dot: "processing" };
    return { label: "Ready", dot: "ready" };
  }, [isProcessing, isCapturing]);

  return (
    <header className="navbar">
      <div className="navbar-left">
        <span className="navbar-logo-dot" aria-hidden="true" style={{ background: tierColor[alertTier] }} />
        <span className="navbar-title">Stroke Shield</span>
        <span className="navbar-divider" />
        <span className="navbar-subtitle">Digital Pre-TIA Monitor</span>
      </div>

      <div className="navbar-pills">
        {/* Risk status */}
        <div
          className={`status-pill risk-pill ${alertTier.toLowerCase()}`}
          title={`Fusion risk score: ${riskScore}`}
        >
          <span
            className="pill-dot"
            style={{ background: tierColor[alertTier] }}
          />
          Risk: {tierLabel[alertTier]} ({riskScore})
        </div>

        {/* System status */}
        <div className={`status-pill sys-pill ${systemStatus.dot}`}>
          <span className={`pill-dot ${systemStatus.dot}`} />
          {systemStatus.label}
        </div>

        {/* Demo stage — only show when not 0 */}
        {demoStage > 0 && (
          <div className="status-pill demo-pill">
            ▶ Demo Stage {demoStage + 1}/5
          </div>
        )}
      </div>

      <div className="navbar-right">
        <button type="button" className="user-btn" aria-label="User account">
          Guest
        </button>
      </div>
    </header>
  );
}
