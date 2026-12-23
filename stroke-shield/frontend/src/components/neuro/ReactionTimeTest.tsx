import { useEffect, useMemo, useRef, useState } from "react";

import "./ReactionTimeTest.css";

type ReactionTimeTestProps = {
  trials?: number;
  onComplete?: (results: number[]) => void;
};

const randomDelay = () => 1000 + Math.random() * 2000;

const gradeReaction = (avgMs: number) => {
  if (avgMs < 300) return "NORMAL";
  if (avgMs < 450) return "SLOW";
  return "CRITICAL";
};

export default function ReactionTimeTest({ trials = 5, onComplete }: ReactionTimeTestProps) {
  const [currentTrial, setCurrentTrial] = useState(0);
  const [results, setResults] = useState<number[]>([]);
  const [status, setStatus] = useState<"idle" | "waiting" | "ready" | "done">("idle");
  const [message, setMessage] = useState("Click start to begin.");
  const startTimeRef = useRef<number | null>(null);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const average = useMemo(() => {
    if (!results.length) return 0;
    return results.reduce((sum, value) => sum + value, 0) / results.length;
  }, [results]);

  const handleStart = () => {
    if (timerRef.current) {
      window.clearTimeout(timerRef.current);
    }
    setStatus("waiting");
    setMessage("Wait for green...");
    timerRef.current = window.setTimeout(() => {
      startTimeRef.current = performance.now();
      setStatus("ready");
      setMessage("Tap now!");
    }, randomDelay());
  };

  const handleTap = () => {
    if (status !== "ready") return;
    const now = performance.now();
    const startTime = startTimeRef.current ?? now;
    const reaction = Math.max(0, now - startTime);

    setResults((prev) => [...prev, reaction]);
    setCurrentTrial((prev) => prev + 1);

    if (currentTrial + 1 >= trials) {
      setStatus("done");
      setMessage("Completed.");
      onComplete?.([...results, reaction]);
      return;
    }

    setStatus("idle");
    setMessage("Click start for next trial.");
  };

  const fastest = results.length ? Math.min(...results) : 0;
  const slowest = results.length ? Math.max(...results) : 0;
  const grade = results.length ? gradeReaction(average) : "—";

  return (
    <section className="reaction-test">
      <div className={`reaction-area ${status}`} onClick={handleTap}>
        <p>{message}</p>
        <strong>
          Trial {Math.min(currentTrial + 1, trials)} of {trials}
        </strong>
      </div>
      <button type="button" onClick={handleStart} disabled={status === "ready"}>
        Start
      </button>
      <div className="reaction-metrics">
        <div>
          <span>Fastest</span>
          <strong>{fastest ? `${fastest.toFixed(0)} ms` : "—"}</strong>
        </div>
        <div>
          <span>Slowest</span>
          <strong>{slowest ? `${slowest.toFixed(0)} ms` : "—"}</strong>
        </div>
        <div>
          <span>Average</span>
          <strong>{average ? `${average.toFixed(0)} ms` : "—"}</strong>
        </div>
        <div>
          <span>Grade</span>
          <strong>{grade}</strong>
        </div>
      </div>
    </section>
  );
}
