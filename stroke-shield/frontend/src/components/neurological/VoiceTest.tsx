import { useEffect, useMemo, useRef, useState } from "react";
import { VoiceVisualizer, useVoiceVisualizer } from "react-voice-visualizer-react19";

import "./VoiceTest.css";

type VoiceTestProps = {
  prompt?: string;
  onAnalyze?: (audioFile: File) => void;
};

const averageLevel = (data: Uint8Array | null) => {
  if (!data || data.length === 0) return 0;
  const sum = data.reduce((acc, v) => acc + v, 0);
  return sum / data.length / 255;
};

export default function VoiceTest({ prompt, onAnalyze }: VoiceTestProps) {
  const controls = useVoiceVisualizer();
  const [downloadUrl, setDownloadUrl] = useState<string | null>(null);
  const uploadRef = useRef<HTMLInputElement | null>(null);

  const level = useMemo(() => averageLevel(controls.audioData), [controls.audioData]);

  useEffect(() => {
    if (!controls.recordedBlob) return;
    const url = URL.createObjectURL(controls.recordedBlob);
    setDownloadUrl(url);
    const file = new File([controls.recordedBlob], "voice-recording.webm", {
      type: controls.recordedBlob.type || "audio/webm",
    });
    onAnalyze?.(file);
    return () => URL.revokeObjectURL(url);
  }, [controls.recordedBlob, onAnalyze]);

  const status = controls.error
    ? controls.error.message
    : controls.isProcessingStartRecording
    ? "Requesting microphone access..."
    : controls.isRecordingInProgress
    ? "Recording..."
    : controls.recordedBlob
    ? "Voice sample captured."
    : "Ready to record.";

  const handleAudioUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    setDownloadUrl(url);
    onAnalyze?.(file);
    e.target.value = "";
  };

  const handleRecordToggle = () => {
    if (controls.isRecordingInProgress) {
      controls.stopRecording();
      return;
    }
    controls.startRecording();
  };

  return (
    <section className="voice-test">
      {prompt ? <p className="voice-prompt">{prompt}</p> : null}

      <VoiceVisualizer
        controls={controls}
        height={180}
        backgroundColor="#ffffff"
        mainBarColor="var(--alert-normal)"
        secondaryBarColor="var(--alert-advisory)"
        isControlPanelShown={false}
        isDownloadAudioButtonShown={false}
        isDefaultUIShown={false}
        onlyRecording={false}
      />

      <div className="voice-status" aria-live="polite">
        {status}
      </div>

      <div className="voice-controls">
        <button
          type="button"
          className={controls.isRecordingInProgress ? "outline-btn" : "primary-btn"}
          onClick={handleRecordToggle}
          disabled={controls.isProcessingStartRecording}
        >
          {controls.isRecordingInProgress ? "⏹ Stop Recording" : "⏺ Record"}
        </button>
        <button
          type="button"
          className="outline-btn"
          onClick={() => { setDownloadUrl(null); controls.clearCanvas(); }}
          disabled={controls.isRecordingInProgress}
        >
          Clear
        </button>
        <button
          type="button"
          className="outline-btn"
          onClick={() => uploadRef.current?.click()}
          disabled={controls.isRecordingInProgress}
        >
          Upload Audio
        </button>
        <input
          ref={uploadRef}
          type="file"
          accept="audio/*"
          style={{ display: "none" }}
          onChange={handleAudioUpload}
        />
      </div>

      {downloadUrl && (
        <audio
          key={downloadUrl}
          controls
          src={downloadUrl}
          style={{ width: "100%", marginTop: "8px" }}
        />
      )}

      <div className="voice-meter">
        <span>Recording level</span>
        <div className="meter-track">
          <div className="meter-fill" style={{ width: `${level * 100}%` }} />
        </div>
      </div>
    </section>
  );
}
