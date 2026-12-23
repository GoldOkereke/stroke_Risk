import { useMemo } from "react";
import { motion } from "framer-motion";

import type { AlertTier } from "../../types";
import "./RiskGauge.css";

type RiskGaugeProps = {
  value: number;
  alertTier?: AlertTier;
};

const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v));

const describeColor = (value: number) => {
  if (value >= 75) return "var(--alert-critical)";
  if (value >= 35) return "var(--alert-advisory)";
  return "var(--alert-normal)";
};

// SVG arc math — 260px viewBox, center (130,145), radius 108
// Arc starts at -220° and sweeps 260° (−130° to +130°)
const CX = 130;
const CY = 145;
const R = 108;
const START_DEG = -220; // left tip
const SWEEP_DEG = 260;  // total arc span

function polarToXY(angleDeg: number, r = R) {
  const rad = (angleDeg * Math.PI) / 180;
  return {
    x: CX + r * Math.cos(rad),
    y: CY + r * Math.sin(rad),
  };
}

// Arc path helper (large-arc is 0 for ≤180° sweep)
function arcPath(startDeg: number, endDeg: number, r = R) {
  const s = polarToXY(startDeg, r);
  const e = polarToXY(endDeg, r);
  const sweep = endDeg - startDeg;
  const largeArc = sweep > 180 ? 1 : 0;
  return `M ${s.x} ${s.y} A ${r} ${r} 0 ${largeArc} 1 ${e.x} ${e.y}`;
}

// Zone boundaries in degrees
const normalEnd  = START_DEG + SWEEP_DEG * 0.35;  // 35%
const advisoryEnd = START_DEG + SWEEP_DEG * 0.75; // 75%
const criticalEnd = START_DEG + SWEEP_DEG;         // 100%

// Zone label positions (mid-point of each arc)
const zoneMids = {
  normal:   polarToXY(START_DEG + SWEEP_DEG * 0.175, R + 18),
  advisory: polarToXY(START_DEG + SWEEP_DEG * 0.55,  R + 18),
  critical: polarToXY(START_DEG + SWEEP_DEG * 0.875, R + 18),
};

export default function RiskGauge({ value, alertTier = "NORMAL" }: RiskGaugeProps) {
  const normalized = clamp(value, 0, 100);
  const arcLength = 260;
  const progress = (normalized / 100) * arcLength;
  const needleRotation = useMemo(() => START_DEG + 90 + (normalized / 100) * SWEEP_DEG, [normalized]);
  const strokeColor = describeColor(normalized);

  return (
    <div className={`risk-gauge ${alertTier === "CRITICAL" ? "pulse" : ""}`}>
      <svg viewBox="0 0 260 175" className="risk-gauge-svg" role="img" aria-label={`Risk gauge: ${normalized}`}>
        {/* Zone coloured tracks */}
        <path
          d={arcPath(START_DEG, normalEnd)}
          fill="none"
          stroke="rgba(0,200,150,0.18)"
          strokeWidth={12}
          strokeLinecap="round"
        />
        <path
          d={arcPath(normalEnd, advisoryEnd)}
          fill="none"
          stroke="rgba(245,166,35,0.18)"
          strokeWidth={12}
          strokeLinecap="round"
        />
        <path
          d={arcPath(advisoryEnd, criticalEnd)}
          fill="none"
          stroke="rgba(255,59,92,0.18)"
          strokeWidth={12}
          strokeLinecap="round"
        />

        {/* Full track (grey background) */}
        <path
          className="risk-gauge-track"
          d="M20 145 A110 110 0 0 1 240 145"
        />

        {/* Animated fill */}
        <motion.path
          className="risk-gauge-fill"
          d="M20 145 A110 110 0 0 1 240 145"
          style={{
            stroke: strokeColor,
            strokeDasharray: arcLength,
            strokeDashoffset: arcLength - progress,
          }}
          initial={{ strokeDashoffset: arcLength }}
          animate={{ strokeDashoffset: arcLength - progress }}
          transition={{ duration: 0.8, ease: "easeOut" }}
        />

        {/* Zone boundary tick marks */}
        {[normalEnd, advisoryEnd].map((deg, i) => {
          const inner = polarToXY(deg, R - 8);
          const outer = polarToXY(deg, R + 8);
          return (
            <line
              key={i}
              x1={inner.x} y1={inner.y}
              x2={outer.x} y2={outer.y}
              stroke="var(--bg)"
              strokeWidth={2.5}
            />
          );
        })}

        {/* Zone labels */}
        <text
          x={zoneMids.normal.x}
          y={zoneMids.normal.y}
          textAnchor="middle"
          className="zone-label normal-label"
        >
          Normal
        </text>
        <text
          x={zoneMids.advisory.x}
          y={zoneMids.advisory.y}
          textAnchor="middle"
          className="zone-label advisory-label"
        >
          Advisory
        </text>
        <text
          x={zoneMids.critical.x}
          y={zoneMids.critical.y}
          textAnchor="middle"
          className="zone-label critical-label"
        >
          Critical
        </text>

        {/* Needle */}
        <motion.line
          className="risk-gauge-needle"
          x1={CX}
          y1={CY}
          x2={CX}
          y2={CY - 88}
          style={{ stroke: strokeColor, transformOrigin: `${CX}px ${CY}px` }}
          animate={{ rotate: needleRotation }}
          transition={{ type: "spring", stiffness: 120, damping: 14 }}
        />
        <circle className="risk-gauge-center" cx={CX} cy={CY} r={7} />
      </svg>

      <div className="risk-gauge-value">
        <span className="risk-gauge-number" style={{ color: strokeColor }}>
          {Math.round(normalized)}
        </span>
        <span className="risk-gauge-label">Risk Score</span>
        <span className="risk-gauge-tier" style={{ color: strokeColor }}>
          {alertTier}
        </span>
      </div>
    </div>
  );
}
