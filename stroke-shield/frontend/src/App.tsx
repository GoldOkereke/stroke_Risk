import { BrowserRouter, Route, Routes, useLocation } from "react-router-dom";
import { AnimatePresence, motion } from "framer-motion";

import "./App.css";
import ErrorBoundary from "./components/ErrorBoundary";
import FusionToast from "./components/fusion/FusionToast";
import Sidebar from "./components/layout/Sidebar";
import Navbar from "./components/layout/Navbar";
import DashboardPage from "./pages/DashboardPage";
import AssessmentPage from "./pages/AssessmentPage";
import CardiacPage from "./pages/CardiacPage";
import NeurologicalPage from "./pages/NeurologicalPage";
import NeuroTestsPage from "./pages/NeuroTestsPage";
import DemoPage from "./pages/DemoPage";

function AnimatedRoutes() {
  const location = useLocation();

  return (
    <AnimatePresence mode="wait">
      <motion.div
        key={location.pathname}
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -8 }}
        transition={{ duration: 0.2 }}
        className="route-wrapper"
      >
        <Routes location={location}>
          <Route path="/" element={<ErrorBoundary label="Dashboard"><DashboardPage /></ErrorBoundary>} />
          <Route path="/assessment" element={<ErrorBoundary label="Assessment"><AssessmentPage /></ErrorBoundary>} />
          <Route path="/cardiac" element={<ErrorBoundary label="Cardiac"><CardiacPage /></ErrorBoundary>} />
          <Route path="/neurological" element={<ErrorBoundary label="Neurological"><NeurologicalPage /></ErrorBoundary>} />
          <Route path="/neuro-tests" element={<ErrorBoundary label="Neuro Tests"><NeuroTestsPage /></ErrorBoundary>} />
          <Route path="/demo" element={<ErrorBoundary label="Demo"><DemoPage /></ErrorBoundary>} />
        </Routes>
      </motion.div>
    </AnimatePresence>
  );
}

function App() {
  return (
    <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <div className="app-shell">
        <Sidebar />
        <div className="app-main">
          <Navbar />
          <AnimatedRoutes />
          <FusionToast />
          <footer className="app-footer">
            <span>⚠ Research Prototype — Not a certified medical device.</span>
            <span>Do not use as a substitute for professional clinical diagnosis.</span>
            <span className="footer-sep">·</span>
            <span>Stroke Shield v0.1 · FYP 2025</span>
          </footer>
        </div>
      </div>
    </BrowserRouter>
  );
}

export default App;
