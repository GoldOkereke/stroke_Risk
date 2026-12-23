import axios from "axios";

import type { FusionResult } from "../types";
import { API_BASE_URL } from "../utils/constants";

const api = axios.create({ baseURL: API_BASE_URL });

/**
 * The backend stores / returns FusionEngine results as snake_case dicts
 * (risk_score, alert_tier, contributing_factors with keys like afib_cnn,
 * cardiac_if, facial_if …).  This mapper normalises everything to the
 * camelCase FusionResult shape the frontend expects.
 */
function mapFusionResult(raw: Record<string, any>): FusionResult {
  const rawFactors: Record<string, number> =
    raw.contributing_factors ?? raw.contributingFactors ?? {};

  const contributingFactors: Record<string, number> = {
    cardiacCnn:  rawFactors.afib_cnn      ?? rawFactors.cardiacCnn  ?? 0,
    cardiacIf:   rawFactors.cardiac_if    ?? rawFactors.cardiacIf   ?? 0,
    facial:      rawFactors.facial_if     ?? rawFactors.facial       ?? 0,
    dysarthria:  rawFactors.dysarthria_if ?? rawFactors.dysarthria   ?? 0,
    parkinsons:  rawFactors.parkinsons_if ?? rawFactors.parkinsons   ?? 0,
    neuroTests:  rawFactors.neuro_tests   ?? rawFactors.neuroTests   ?? 0,
  };

  return {
    riskScore:            raw.risk_score   ?? raw.riskScore   ?? 0,
    alertTier:            raw.alert_tier   ?? raw.alertTier   ?? "NORMAL",
    confidence:           raw.confidence   ?? 0,
    contributingFactors,
    recommendation:       raw.recommendation ?? "",
  };
}

export interface FusionScorePayload {
  cardiacScore?:    number;
  faceScore?:       number;
  voiceScore?:      number;
  dysarthriaScore?: number;
  parkinsonsScore?: number;
  neuroTestScore?:  number;
  /** Raw stream scores using engine keys (afib_cnn, cardiac_if …) */
  scores?:          Record<string, number>;
}

export const getFusionScore = async (data: FusionScorePayload): Promise<FusionResult> => {
  const response = await api.post<Record<string, any>>("/api/fusion/score", data);
  return mapFusionResult(response.data);
};

export const getCardiacOnly = async (
  afibProbability: number,
  cardiacIf?: number,
): Promise<FusionResult> => {
  const response = await api.post<Record<string, any>>("/api/fusion/cardiac-only", {
    afibProbability,
    cardiacIf,
  });
  return mapFusionResult(response.data);
};

export const getHistory = async (): Promise<FusionResult[]> => {
  const response = await api.get<Record<string, any>[]>("/api/fusion/history");
  return response.data.map(mapFusionResult);
};

export const resetHistory = async (): Promise<void> => {
  await api.post("/api/fusion/reset");
};
