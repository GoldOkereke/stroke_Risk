// Shared types for the frontend app.

export type AlertTier = "NORMAL" | "ADVISORY" | "CRITICAL";

export interface FusionResult {
  riskScore: number;
  alertTier: AlertTier;
  confidence: number;
  contributingFactors: Record<string, number>;
  recommendation: string;
}

export interface CardiacResult {
  afibProbability: number;
  prediction: "AFIB" | "NORMAL";
  confidence: number;
  signalQuality: number;
  /** Filtered signal samples returned by backend pipeline */
  waveform?: number[];
  /** Isolation Forest anomaly score (0–1) */
  cardiacIfScore?: number;
}

export interface NeuroResult {
  faceScore: number;
  voiceScore: number;
  baselineProgress: number;
}

/** Streams payload from a demo stage */
export interface DemoStreams {
  cardiacCnn: number;
  cardiacIf: number;
  facial: number;
  dysarthria: number;
  parkinsons: number;
  neuroTests: number;
}

/** Full stage payload returned by /api/demo/stage/{n} */
export interface DemoStagePayload {
  stage: number;
  riskScore: number;
  alertTier: AlertTier;
  narrative: string;
  detail: string;
  streams: DemoStreams;
  recommendation: string;
  waveform: number[];
}

export interface DemoStage {
  stage: 0 | 1 | 2 | 3 | 4;
  values: Record<string, number>;
  fusionResult: FusionResult;
}

export interface SignalUploadRequest {
  signalType: string;
  signalSource: string;
  filename?: string;
  sampleRateHz?: number;
  durationSeconds?: number;
  metadata?: Record<string, string>;
}

export interface SegmentSchema {
  hrvRmssd?: number;
  hrvSdnn?: number;
  rrIrregularity?: number;
  samples: number[];
}

export interface FilteredSignalResponse {
  signalType: string;
  signalSource: string;
  filteredSamples: number[];
  segment?: SegmentSchema;
  metadata?: Record<string, string>;
}

export interface SignalStatusResponse {
  status: string;
  message?: string;
  timestamp: string;
}

export interface FaceFeatures {
  scores: Record<string, number>;
}

/** Full result returned by /api/neurological/face/analyze */
export interface FaceAnalysisResult {
  face_detected: boolean;
  quality: number;
  features: { scores: Record<string, number> };
  anomaly_score: number | null;
  confidence: number | null;
  overall_asymmetry?: number;
  mouth_droop?: number;
  eye_droop?: number;
  brow_asymmetry?: number;
  landmarks?: { x: number; y: number }[];
}

export interface DysarthriaFeatures {
  scores: Record<string, number>;
}

export interface ParkinsonsFeatures {
  scores: Record<string, number>;
}

export interface VoiceFeatures {
  dysarthria?: DysarthriaFeatures;
  parkinsons?: ParkinsonsFeatures;
}

/** Full result returned by /api/neurological/voice/analyze */
export interface VoiceAnalysisResult {
  features: VoiceFeatures;
  scores: {
    dysarthria_score?: number;
    parkinsons_score?: number;
    overall_score?: number;
    // legacy aliases
    dysarthria?: number;
    parkinsons?: number;
    overall?: number;
  };
  overall_score?: number;
}

export interface AnomalyResult {
  score: number;
  confidence: number;
  contributingFeatures: Record<string, number>;
}
