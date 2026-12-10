import type {
  AppConfig,
  BenchmarkListResponse,
  CompareRequest,
  CompareResponse,
  HealthResponse,
  MetricsOverview,
} from "../types/api";

const API_BASE = (import.meta.env?.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail: unknown = null;
    let message = `HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      detail = body?.detail ?? body;
      if (typeof body?.detail === "string") {
        message = body.detail;
      }
    } catch {
      // Ignore non-JSON error body
    }
    throw new ApiError(response.status, message, detail);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/v1/health");
}

export function fetchConfig(): Promise<AppConfig> {
  return requestJson<AppConfig>("/api/v1/config");
}

export function postCompare(payload: CompareRequest): Promise<CompareResponse> {
  return requestJson<CompareResponse>("/api/v1/compare", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export interface FetchSamplesParams {
  category?: string;
  search?: string;
  limit?: number;
  offset?: number;
}

export function fetchSamples(params: FetchSamplesParams = {}): Promise<BenchmarkListResponse> {
  const qs = new URLSearchParams();
  if (params.category) qs.set("category", params.category);
  if (params.search) qs.set("search", params.search);
  if (params.limit !== undefined) qs.set("limit", String(params.limit));
  if (params.offset !== undefined) qs.set("offset", String(params.offset));
  const query = qs.toString();
  return requestJson<BenchmarkListResponse>(`/api/v1/samples${query ? `?${query}` : ""}`);
}

export function fetchSampleById(
  sampleId: string,
  includeGammaSweep = true
): Promise<CompareResponse> {
  const qs = new URLSearchParams({ include_gamma_sweep: String(includeGammaSweep) });
  return requestJson<CompareResponse>(
    `/api/v1/samples/${encodeURIComponent(sampleId)}?${qs.toString()}`
  );
}

export function fetchMetrics(): Promise<MetricsOverview> {
  return requestJson<MetricsOverview>("/api/v1/metrics");
}
