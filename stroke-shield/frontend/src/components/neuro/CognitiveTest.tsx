import { useEffect, useMemo, useState } from "react";

import "./CognitiveTest.css";

type CognitiveTestProps = {
  onComplete?: (maxSpan: number) => void;
};

const buildSequence = (length: number) =>
  Array.from({ length }, () => Math.floor(Math.random() * 10));

export default function CognitiveTest({ onComplete }: CognitiveTestProps) {
  const [sequence, setSequence] = useState<number[]>([]);
  const [input, setInput] = useState("");
  const [span, setSpan] = useState(3);
  const [maxSpan, setMaxSpan] = useState(3);
  const [showing, setShowing] = useState(false);
  const [message, setMessage] = useState("Press start to begin.");

  const displaySequence = useMemo(() => sequence.join(" "), [sequence]);

  const startRound = () => {
    const next = buildSequence(span);
    setSequence(next);
    setInput("");
    setShowing(true);
    setMessage("Memorize the numbers.");
    setTimeout(() => {
      setShowing(false);
      setMessage("Type the sequence.");
    }, 3000);
  };

  useEffect(() => {
    if (!sequence.length) return;
    if (input.length === 0) return;

    if (input.replace(/\s/g, "") === sequence.join("")) {
      const newSpan = span + 1;
      setSpan(newSpan);
      setMaxSpan((prev) => Math.max(prev, newSpan));
      setMessage("Correct! Next round.");
      startRound();
    } else if (input.length >= sequence.length) {
      setMessage("Incorrect. Test complete.");
      onComplete?.(Math.max(maxSpan, span));
    }
  }, [input, sequence, span, maxSpan, onComplete]);

  return (
    <section className="cognitive-test">
      <div className="cognitive-display">
        <p>{message}</p>
        <div className="sequence">
          {showing ? displaySequence : "• • • •"}
        </div>
      </div>

      <div className="cognitive-input">
        <button type="button" onClick={startRound}>
          Start
        </button>
        <input
          type="text"
          placeholder="Enter sequence"
          value={input}
          onChange={(event) => setInput(event.target.value)}
          disabled={showing}
        />
      </div>

      <div className="cognitive-score">
        <span>Max span</span>
        <strong>{maxSpan}</strong>
      </div>
    </section>
  );
}
