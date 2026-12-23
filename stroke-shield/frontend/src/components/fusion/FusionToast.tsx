import { useEffect, useRef, useState } from "react";
import { useSelector } from "react-redux";
import { useNavigate } from "react-router-dom";

import type { RootState } from "../../store";
import type { AlertTier } from "../../types";

const tierIcon: Record<AlertTier, string> = {
  NORMAL:   "✓",
  ADVISORY: "!",
  CRITICAL: "⚠",
};

const tierMessage: Record<AlertTier, string> = {
  NORMAL:   "Risk score updated — within normal range",
  ADVISORY: "Risk score updated — moderate risk detected",
  CRITICAL: "Risk score updated — high risk, seek evaluation",
};

export default function FusionToast() {
  const riskScore  = useSelector((state: RootState) => state.fusion.riskScore);
  const alertTier  = (useSelector((state: RootState) => state.fusion.alertTier) ?? "NORMAL") as AlertTier;
  const navigate   = useNavigate();

  const [visible, setVisible]   = useState(false);
  const [snapshot, setSnapshot] = useState({ score: 0, tier: "NORMAL" as AlertTier });
  const prevScore  = useRef<number | null>(null);
  const timerRef   = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    // Skip initial render
    if (prevScore.current === null) {
      prevScore.current = riskScore;
      return;
    }
    if (riskScore === prevScore.current || riskScore === 0) return;
    prevScore.current = riskScore;

    setSnapshot({ score: riskScore, tier: alertTier });
    setVisible(true);
    if (timerRef.current) clearTimeout(timerRef.current);
    timerRef.current = setTimeout(() => setVisible(false), 5000);
  }, [riskScore, alertTier]);

  useEffect(() => () => { if (timerRef.current) clearTimeout(timerRef.current); }, []);

  if (!visible) return null;

  return (
    <div className={`fusion-toast-pop ${snapshot.tier.toLowerCase()}`} role="status" aria-live="polite">
      <span className="ftp-icon">{tierIcon[snapshot.tier]}</span>
      <div className="ftp-body">
        <span className="ftp-message">{tierMessage[snapshot.tier]}</span>
        <span className="ftp-score">Score: <strong>{snapshot.score}</strong></span>
      </div>
      <button
        type="button"
        className="ftp-view"
        onClick={() => { setVisible(false); navigate("/"); }}
      >
        View →
      </button>
      <button
        type="button"
        className="ftp-close"
        onClick={() => setVisible(false)}
        aria-label="Dismiss"
      >
        ✕
      </button>
    </div>
  );
}
