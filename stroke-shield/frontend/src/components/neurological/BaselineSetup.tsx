import { useEffect, useState } from "react";
import { isAxiosError } from "axios";

import { addFaceBaseline, addVoiceBaseline } from "../../api/neurologicalApi";

import "./BaselineSetup.css";

type BaselineSetupProps = {
  onComplete?: () => void;
  faceSample?: File | null;
  voiceSample?: File | null;
};

const steps = [
  "Face capture (multiple angles)",
  "Voice recording (sustained vowel)",
  "Voice recording (reading passage)",
];

export default function BaselineSetup({ onComplete, faceSample, voiceSample }: BaselineSetupProps) {
  const [currentStep, setCurrentStep] = useState(0);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const isFinalStep = currentStep === steps.length - 1;

  // Auto-dismiss toast after 5 s
  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 5000);
    return () => window.clearTimeout(t);
  }, [toast]);

  const handleNext = () => {
    setError(null);
    setStatus(null);
    setCurrentStep((prev) => Math.min(prev + 1, steps.length - 1));
  };

  const handleCreateBaseline = async () => {
    if (!faceSample) {
      const msg = "Capture at least one face photo before creating the baseline.";
      setError(msg);
      setToast(msg);
      return;
    }

    try {
      setIsSubmitting(true);
      setError(null);
      setStatus(voiceSample ? "Creating face and voice baseline…" : "Creating face baseline…");

      const requests = [addFaceBaseline(faceSample)];
      if (voiceSample) requests.push(addVoiceBaseline(voiceSample));
      await Promise.all(requests);

      setStatus("Baseline created successfully.");
      onComplete?.();
    } catch (submissionError) {
      let msg = "Unable to create the baseline. Please try again.";
      if (isAxiosError(submissionError)) {
        const code = submissionError.response?.status;
        const detail = submissionError.response?.data?.detail;
        if (code === 400) {
          msg = typeof detail === "string" && detail.trim()
            ? detail
            : "No face detected. Please capture a clear front-facing image.";
        } else if (typeof detail === "string" && detail.trim()) {
          msg = detail;
        } else if (submissionError.message) {
          msg = submissionError.message;
        }
      } else if (submissionError instanceof Error) {
        msg = submissionError.message;
      }
      setError(msg);
      setStatus(null);
      setToast(msg);
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <section className="baseline-setup">
      <header>
        <p className="baseline-step-indicator">
          Step {currentStep + 1} of {steps.length}: {steps[currentStep]}
        </p>
      </header>

      <div className="baseline-step">
        <div className="baseline-actions">
          {!isFinalStep ? (
            <button type="button" className="outline-btn" onClick={handleNext}>
              Next Step →
            </button>
          ) : (
            <button
              type="button"
              className="primary-btn"
              onClick={handleCreateBaseline}
              disabled={isSubmitting}
            >
              {isSubmitting ? "Creating…" : "Create Baseline"}
            </button>
          )}
        </div>
      </div>

      <div className="baseline-progress">
        <div>
          <span>Face sample</span>
          <strong>{faceSample ? "✓ Captured" : "Missing"}</strong>
        </div>
        <div>
          <span>Voice sample</span>
          <strong>{voiceSample ? "✓ Captured" : "Optional"}</strong>
        </div>
        <div>
          <span>Progress</span>
          <strong>{currentStep + 1}/{steps.length}</strong>
        </div>
      </div>

      {status && <div className="baseline-status">{status}</div>}
      {error  && <div className="baseline-error">{error}</div>}

      {/* Lightweight inline toast — no MUI required */}
      {toast && (
        <div className="baseline-toast" role="alert">
          <span>{toast}</span>
          <button type="button" onClick={() => setToast(null)} aria-label="Dismiss">✕</button>
        </div>
      )}
    </section>
  );
}
