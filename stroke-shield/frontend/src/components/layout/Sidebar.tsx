import { useState } from "react";
import { NavLink } from "react-router-dom";
import { useSelector } from "react-redux";

import type { AlertTier } from "../../types";
import type { RootState } from "../../store";
import "./Sidebar.css";

type NavItem = {
  label: string;
  href: string;
  icon: string;
  badge?: string;
  description: string;
};

const NAV_ITEMS: NavItem[] = [
  { label: "Dashboard",  href: "/",           icon: "⊞", description: "Risk overview" },
  { label: "Assessment", href: "/assessment", icon: "◈", description: "Cardiac · Face & Voice · Cognitive" },
  { label: "Demo",       href: "/demo",       icon: "▶", badge: "LIVE", description: "Pre-TIA simulation" },
];

const resolveTierClass = (tier: AlertTier | undefined): string => {
  if (tier === "CRITICAL") return "sidebar-dot critical";
  if (tier === "ADVISORY") return "sidebar-dot advisory";
  return "sidebar-dot normal";
};

const tierLabel = (tier: AlertTier | undefined) => {
  if (tier === "CRITICAL") return "Critical";
  if (tier === "ADVISORY") return "Advisory";
  return "Normal";
};

export default function Sidebar() {
  const [isOpen, setIsOpen] = useState(false);
  const alertTier = useSelector((state: RootState) => state.fusion.alertTier);
  const riskScore = useSelector((state: RootState) => state.fusion.riskScore);

  return (
    <aside className={`sidebar ${isOpen ? "open" : ""}`}>
      {/* Brand */}
      <div className="sidebar-brand">
        <div className="sidebar-logo">
          <span className={resolveTierClass(alertTier)} aria-hidden="true" />
          <div className="sidebar-logo-text">
            <span className="sidebar-name">Stroke Shield</span>
            <span className="sidebar-tagline">Digital Pre-TIA Monitor</span>
          </div>
        </div>
        <button
          className="sidebar-toggle"
          type="button"
          onClick={() => setIsOpen((prev) => !prev)}
          aria-label="Toggle navigation"
        >
          {isOpen ? "✕" : "☰"}
        </button>
      </div>

      {/* Status pill */}
      <div className={`sidebar-status ${(alertTier ?? "NORMAL").toLowerCase()}`}>
        <span className={resolveTierClass(alertTier)} />
        <span className="sidebar-status-label">
          {tierLabel(alertTier)} — Score {riskScore}
        </span>
      </div>

      {/* Navigation */}
      <nav className="sidebar-nav" aria-label="Main navigation">
        {NAV_ITEMS.map((item) => (
          <NavLink
            key={item.href}
            to={item.href}
            end={item.href === "/"}
            className={({ isActive }) => `sidebar-link ${isActive ? "active" : ""}`}
          >
            <span className="sidebar-link-icon" aria-hidden="true">{item.icon}</span>
            <span className="sidebar-link-content">
              <span className="sidebar-link-label">{item.label}</span>
              <span className="sidebar-link-desc">{item.description}</span>
            </span>
            {item.badge ? (
              <span className="sidebar-badge">{item.badge}</span>
            ) : null}
          </NavLink>
        ))}
      </nav>

      {/* Footer note */}
      <div className="sidebar-footer">
        <span>Research Prototype</span>
        <span>Not a medical device</span>
      </div>
    </aside>
  );
}
