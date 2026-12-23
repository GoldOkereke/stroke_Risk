import { useCallback, useEffect, useRef, useState } from "react";
import Webcam from "react-webcam";
import "./CombinedTest.css";

export type CombinedCapture = { faceFile: File; audioFile: File };

type Props = {
  loading?: boolean;
  onCapture: (capture: CombinedCapture) => void;
};

const MAX_SECONDS = 10;

export default function CombinedTest({ loading, onCapture }: Props) {
  const webcamRef = useRef<Webcam | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const streamRef = useRef<MediaStream | null>(null);
  const animRef = useRef<number>(0);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const capturedSrcRef = useRef<string | null>(null);

  const [phase, setPhase] = useState<"idle" | "recording" | "done">("idle");
  const [elapsed, setElapsed] = useState(0);
  const [level, setLevel] = useState(0);
  const [capturedSrc, setCapturedSrc] = useState<string | null>(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [camError, setCamError] = useState(false);

  const reset = useCallback(() => {
    setPhase("idle");
    setElapsed(0);
    setLevel(0);
    setCapturedSrc(null);
    capturedSrcRef.current = null;
  }, []);

  const finishRecording = useCallback(() => {
    if (timerRef.current) clearInterval(timerRef.current);
    cancelAnimationFrame(animRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());

    const mr = mediaRecorderRef.current;
    if (!mr || mr.state === "inactive") return;

    mr.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: "audio/webm" });
      const audioFile = new File([blob], "recording.webm", { type: "audio/webm" });
      const faceDataUrl = capturedSrcRef.current;

      if (faceDataUrl) {
        const [header, b64] = faceDataUrl.split(",");
        const mimeMatch = header.match(/data:(.*?);base64/);
        const mime = mimeMatch?.[1] ?? "image/jpeg";
        const raw = atob(b64 ?? "");
        const bytes = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
        const faceFile = new File([bytes], "face.jpg", { type: mime });
        onCapture({ faceFile, audioFile });
      }

      setPhase("done");
    };

    mr.stop();
  }, [onCapture]);

  useEffect(() => {
    if (phase === "recording" && elapsed >= MAX_SECONDS) {
      finishRecording();
    }
  }, [elapsed, phase, finishRecording]);

  const startRecording = useCallback(async () => {
    try {
      const audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = audioStream;

      // Audio level meter
      const ctx = new AudioContext();
      const src = ctx.createMediaStreamSource(audioStream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        analyser.getByteFrequencyData(data);
        const avg = data.reduce((a, b) => a + b, 0) / data.length / 255;
        setLevel(avg);
        animRef.current = requestAnimationFrame(tick);
      };
      tick();

      // Audio recorder
      chunksRef.current = [];
      const mr = new MediaRecorder(audioStream, { mimeType: "audio/webm" });
      mr.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      mr.start(100);
      mediaRecorderRef.current = mr;

      // Face snapshot at the moment recording starts
      const screenshot = webcamRef.current?.getScreenshot() ?? null;
      capturedSrcRef.current = screenshot;
      setCapturedSrc(screenshot);

      setElapsed(0);
      setPhase("recording");
      timerRef.current = setInterval(() => setElapsed((p) => p + 1), 1000);
    } catch {
      setCamError(true);
    }
  }, []);

  return (
    <section className="combined-test">
      <div className="face-frame">
        {phase !== "done" ? (
          <Webcam
            ref={webcamRef}
            audio={false}
            screenshotFormat="image/jpeg"
            className="face-webcam"
            onUserMedia={() => setCameraReady(true)}
            onUserMediaError={() => setCamError(true)}
          />
        ) : (
          capturedSrc && (
            <img
              src={capturedSrc}
              alt="Captured frame"
              className="face-webcam"
              style={{ objectFit: "cover" }}
            />
          )
        )}

        <div className="face-outline" />

        {phase === "recording" && (
          <div className="combined-rec-badge">
            ⏺ {elapsed}s / {MAX_SECONDS}s
          </div>
        )}

        {phase === "done" && (
          <div className="face-feedback" style={{ background: "rgba(16,120,16,0.8)" }}>
            ✓ Captured — analysing…
          </div>
        )}

        {phase === "idle" && !camError && (
          <div className="face-feedback">
            {cameraReady
              ? "Camera ready. Press Record."
              : "Starting camera…"}
          </div>
        )}

        {camError && (
          <div className="face-feedback">Camera / mic access denied.</div>
        )}
      </div>

      <p className="combined-prompt">
        Look at the camera and read aloud:{" "}
        <em>"The quick brown fox jumps over the lazy dog."</em>
      </p>

      <div className="face-actions">
        {phase === "idle" && (
          <button
            type="button"
            className="primary-btn"
            onClick={startRecording}
            disabled={loading || !cameraReady || camError}
          >
            ⏺ Record
          </button>
        )}
        {phase === "recording" && (
          <button type="button" className="outline-btn" onClick={finishRecording}>
            ⏹ Stop
          </button>
        )}
        {phase === "done" && (
          <button
            type="button"
            className="outline-btn"
            onClick={reset}
            disabled={loading}
          >
            ↺ Record Again
          </button>
        )}
      </div>

      {phase === "recording" && (
        <div className="voice-meter">
          <span>Microphone level</span>
          <div className="meter-track">
            <div
              className="meter-fill"
              style={{ width: `${Math.min(100, level * 350)}%` }}
            />
          </div>
        </div>
      )}

      {loading && (
        <div className="inline-loading">
          <div className="loading-spinner" />
          Analysing face and voice…
        </div>
      )}
    </section>
  );
}
