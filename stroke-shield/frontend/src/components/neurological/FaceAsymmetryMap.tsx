import { useEffect, useRef } from "react";
import "./FaceAsymmetryMap.css";

type Landmark = { x: number; y: number };

type Scores = {
  mouth_droop?: number;
  eye_droop?: number;
  brow_asymmetry?: number;
  nasolabial_fold?: number;
  smile_symmetry?: number;
  overall_asymmetry?: number;
  [key: string]: number | undefined;
};

type FaceAsymmetryMapProps = {
  scores?: Scores;
  landmarks?: Landmark[];
  imageUrl?: string;
  // legacy props
  mouthDroop?: number;
  leftScore?: number;
  rightScore?: number;
};

// MediaPipe Face Mesh indices
const KEY = {
  MOUTH_LEFT:  61,
  MOUTH_RIGHT: 291,
  EYE_L:       33,
  EYE_R:       263,
  BROW_LEFT:   105,
  BROW_RIGHT:  334,
  NOSE_TIP:    1,
  CHEEK_LEFT:  116,
  CHEEK_RIGHT: 345,
} as const;

// Thresholds calibrated for actual sample data (0.01–0.07 range)
function scoreColor(score: number): string {
  if (score >= 0.05) return "#ff3b5c";    // elevated
  if (score >= 0.025) return "#f5a623";   // advisory
  return "#00c896";                        // normal
}

function drawPair(
  ctx: CanvasRenderingContext2D,
  a: Landmark, b: Landmark,
  score: number,
  W: number, H: number,
) {
  const ax = a.x * W, ay = a.y * H;
  const bx = b.x * W, by = b.y * H;
  const color = scoreColor(score);
  const r = 5.5;

  // Connecting line
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(bx, by);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.globalAlpha = 0.65;
  ctx.stroke();
  ctx.globalAlpha = 1;

  // Dots
  for (const [px, py] of [[ax, ay], [bx, by]] as [number, number][]) {
    // White halo
    ctx.beginPath();
    ctx.arc(px, py, r + 2.5, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(255,255,255,0.55)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    // Filled dot
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.92;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
}

export default function FaceAsymmetryMap({
  scores = {},
  landmarks,
  imageUrl,
  mouthDroop,
  leftScore = 0,
}: FaceAsymmetryMapProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const s: Scores = {
    mouth_droop:     scores.mouth_droop     ?? mouthDroop ?? 0,
    eye_droop:       scores.eye_droop       ?? leftScore  ?? 0,
    brow_asymmetry:  scores.brow_asymmetry  ?? 0,
    nasolabial_fold: scores.nasolabial_fold ?? 0,
    overall_asymmetry: scores.overall_asymmetry ?? 0,
    ...scores,
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const drawOverlay = () => {
      if (!landmarks || landmarks.length < 100) return;

      // Background mesh — tiny dots for all landmarks
      for (const lm of landmarks) {
        ctx.beginPath();
        ctx.arc(lm.x * W, lm.y * H, 1.2, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255,255,255,0.28)";
        ctx.fill();
      }

      // Midline
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(W / 2, H * 0.04);
      ctx.lineTo(W / 2, H * 0.96);
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();

      // Highlighted anomaly pairs — no labels on canvas
      if (landmarks[KEY.MOUTH_LEFT] && landmarks[KEY.MOUTH_RIGHT])
        drawPair(ctx, landmarks[KEY.MOUTH_LEFT], landmarks[KEY.MOUTH_RIGHT], s.mouth_droop!, W, H);

      if (landmarks[KEY.EYE_L] && landmarks[KEY.EYE_R])
        drawPair(ctx, landmarks[KEY.EYE_L], landmarks[KEY.EYE_R], s.eye_droop!, W, H);

      if (landmarks[KEY.BROW_LEFT] && landmarks[KEY.BROW_RIGHT])
        drawPair(ctx, landmarks[KEY.BROW_LEFT], landmarks[KEY.BROW_RIGHT], s.brow_asymmetry!, W, H);

      if (landmarks[KEY.CHEEK_LEFT] && landmarks[KEY.CHEEK_RIGHT])
        drawPair(ctx, landmarks[KEY.CHEEK_LEFT], landmarks[KEY.CHEEK_RIGHT], s.nasolabial_fold!, W, H);

      // Nose tip
      if (landmarks[KEY.NOSE_TIP]) {
        const n = landmarks[KEY.NOSE_TIP];
        ctx.beginPath();
        ctx.arc(n.x * W, n.y * H, 3, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255,255,255,0.6)";
        ctx.fill();
      }
    };

    const drawFallback = () => {
      ctx.fillStyle = "#12122a";
      ctx.fillRect(0, 0, W, H);
      ctx.beginPath();
      ctx.ellipse(W / 2, H * 0.5, W * 0.33, H * 0.42, 0, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(255,255,255,0.1)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      drawOverlay();
    };

    if (imageUrl) {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        const scale = Math.min(W / img.width, H / img.height);
        const dx = (W - img.width * scale) / 2;
        const dy = (H - img.height * scale) / 2;
        ctx.drawImage(img, dx, dy, img.width * scale, img.height * scale);
        ctx.fillStyle = "rgba(0,0,0,0.20)";
        ctx.fillRect(0, 0, W, H);
        drawOverlay();
      };
      img.onerror = drawFallback;
      img.src = imageUrl;
    } else {
      drawFallback();
    }
  });

  const overall = s.overall_asymmetry ?? 0;

  return (
    <div className="face-map">
      <canvas ref={canvasRef} width={480} height={400} className="face-map-canvas" />
      <div className="face-map-legend">
        <span className="fml-dot" style={{ background: "#00c896" }} /><span>Normal</span>
        <span className="fml-dot" style={{ background: "#f5a623" }} /><span>Advisory</span>
        <span className="fml-dot" style={{ background: "#ff3b5c" }} /><span>Elevated</span>
      </div>
      {overall > 0 && (
        <div className="face-map-overall" style={{ color: scoreColor(overall) }}>
          Overall asymmetry: <strong>{(overall * 100).toFixed(1)}%</strong>
        </div>
      )}
    </div>
  );
}
