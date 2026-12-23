import { useMemo, useState } from "react";

import "./TapSpeedTest.css";

type TapSpeedTestProps = {
  durationSeconds?: number;
  onComplete?: (taps: number[], rate: number) => void;
};

export default function TapSpeedTest({
  durationSeconds = 10,
  onComplete,
}: TapSpeedTestProps) {
  const [isRunning, setIsRunning] = useState(false);
  const [taps, setTaps] = useState<number[]>([]);
  const [startTime, setStartTime] = useState<number | null>(null);

  const elapsed = useMemo(() => {
    if (!startTime) return 0;
    return (performance.now() - startTime) / 1000;
  }, [startTime, taps.length]);

  const rate = useMemo(() => {
    if (!elapsed) return 0;
    return taps.length / elapsed;
  }, [taps.length, elapsed]);

  const variability = useMemo(() => {
    if (taps.length < 3) return 0;
    const intervals = taps.slice(1).map((t, i) => t - taps[i]);
    const mean = intervals.reduce((a, b) => a + b, 0) / intervals.length;
    const variance =
      intervals.reduce((a, b) => a + (b - mean) ** 2, 0) / intervals.length;
    return Math.sqrt(variance);
  }, [taps]);

  const handleStart = () => {
    setIsRunning(true);
    setTaps([]);
    setStartTime(performance.now());
  };

  const handleTap = () => {
    if (!isRunning || !startTime) return;
    const now = performance.now();
    setTaps((prev) => {
      const nextTaps = [...prev, now];
      if ((now - startTime) / 1000 >= durationSeconds) {
        setIsRunning(false);
        const nextRate = nextTaps.length / ((now - startTime) / 1000);
        onComplete?.(nextTaps, nextRate);
      }
      return nextTaps;
    });
    if ((now - startTime) / 1000 >= durationSeconds) {
      setIsRunning(false);
    }
  };

  return (
    <section className="tap-test">
      <div className={`tap-area ${isRunning ? "active" : ""}`} onClick={handleTap}>
        <p>Tap as fast as you can</p>
        <strong>{isRunning ? "Tap!" : "Ready"}</strong>
      </div>
      <button type="button" onClick={handleStart} disabled={isRunning}>
        Start
      </button>
      <div className="tap-metrics">
        <div>
          <span>Taps</span>
          <strong>{taps.length}</strong>
        </div>
        <div>
          <span>Rate</span>
          <strong>{rate.toFixed(2)} taps/s</strong>
        </div>
        <div>
          <span>Variability</span>
          <strong>{variability.toFixed(1)} ms</strong>
        </div>
      </div>
    </section>
  );
}
