import axios from "axios";

import type { DemoStagePayload } from "../types";
import { API_BASE_URL } from "../utils/constants";

const api = axios.create({
  baseURL: API_BASE_URL,
});

export const startDemo = async (): Promise<DemoStagePayload> => {
  const response = await api.post<DemoStagePayload>("/api/demo/start");
  return response.data;
};

export const getStage = async (stageNumber: number): Promise<DemoStagePayload> => {
  const response = await api.get<DemoStagePayload>(`/api/demo/stage/${stageNumber}`);
  return response.data;
};

export const runFullDemo = async (): Promise<DemoStagePayload[]> => {
  const response = await api.post<DemoStagePayload[]>("/api/demo/run-full");
  return response.data;
};

export const getScenario = async (scenarioName: string): Promise<DemoStagePayload> => {
  const response = await api.get<DemoStagePayload>(`/api/demo/scenario/${scenarioName}`);
  return response.data;
};

export const injectToFusion = async (): Promise<void> => {
  await api.post("/api/demo/inject-to-fusion");
};
