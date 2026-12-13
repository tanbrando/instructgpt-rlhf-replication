export type ModelKey =
  | "base"
  | "sft"
  | "ppo_pure"
  | "ppo_ptx"
  | "lc_ppo_ptx"
  | "ppo_ptx_rm_v2"
  | "ppo_ptx_g001"
  | "ppo_ptx_g020"
  | "ppo_ptx_g050"
  | string;

export type BandStatus = "in_band" | "short" | "long";
export type ModelGroup = "featured" | "baseline" | "gamma_sweep";
export type ExecutionMode = "live" | "offline_fallback";

export interface ModelMetadata {
  key: ModelKey;
  label: string;
  short_badge: string;
  subtitle: string;
  group: ModelGroup;
  is_hero: boolean;
}

export interface PresetPrompt {
  id: string;
  chip: string;
  label: string;
  category: string;
  instruction: string;
  context: string;
}

export interface SoftBandConfig {
  min: number;
  max: number;
}

export interface AppConfig {
  models: ModelMetadata[];
  presets: PresetPrompt[];
  soft_band: SoftBandConfig;
  repetition_warn_pct: number;
  modal_configured: boolean;
}

export interface CompareRequest {
  instruction: string;
  context?: string;
  max_new_tokens?: number;
  temperature?: number;
  force_offline?: boolean;
  include_gamma_sweep?: boolean;
}

export interface ModelOutput {
  model_key: ModelKey;
  response: string;
  rm_score: number | null;
  rm2_score?: number | null;
  token_length: number;
  band_status: BandStatus;
  repetition_4gram_pct: number;
  available: boolean;
}

export interface ReferenceOutput {
  response: string;
  rm_score: number | null;
  rm2_score?: number | null;
  token_length: number;
  repetition_4gram_pct: number;
}

export interface CompareResponse {
  mode: ExecutionMode;
  status_banner: string;
  matched_prompt: string;
  matched_context: string;
  matched_sample_id: string | null;
  outputs: Record<string, ModelOutput>;
  reference_output: ReferenceOutput | null;
  latency_sec: number | null;
  fallback_reason: string | null;
}

export interface BenchmarkSampleSummary {
  id: string;
  category: string;
  instruction: string;
  context_preview: string;
  query_preview: string;
}

export interface BenchmarkListResponse {
  total: number;
  categories: string[];
  items: BenchmarkSampleSummary[];
}

export interface FigureItem {
  filename: string;
  title: string;
  caption: string;
  url: string;
}

export interface GammaSweepPoint {
  gamma: number;
  model_key: string;
  label: string;
  mean_reward: number | null;
  std_reward: number | null;
  wikitext_ppl: number | null;
  delta_ppl_vs_base: number | null;
  tax_recovery_pct_vs_ppo_pure: number | null;
  win_rate_vs_sft_pct: number | null;
  win_rate_vs_base_pct: number | null;
  mean_token_length: number | null;
}

export interface OptionalEvalStatus {
  available: boolean;
  source_file: string;
  note: string;
  data: Record<string, unknown> | null;
}

export interface RewardDistributionSummary {
  count: number;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
  mean: number;
  std: number;
  kde_y: number[];
  kde_density: number[];
}

export interface MetricsOverview {
  num_samples: number;
  mean_reward: Record<string, number | null>;
  std_reward: Record<string, number | null>;
  wikitext_perplexity: Record<string, number | null>;
  mean_token_length: Record<string, number | null>;
  repetition_4gram_pct: Record<string, number | null>;
  reward_distributions?: Record<string, RewardDistributionSummary>;
  alignment_tax_analysis: Record<string, number | null>;
  win_tie_lose: Record<string, Record<string, number>>;
  gamma_sweep_points: GammaSweepPoint[];
  lc_ppo_ptx_point: GammaSweepPoint | null;
  ppo_ptx_rm_v2_point?: GammaSweepPoint | null;
  figures: FigureItem[];
  truthfulqa: OptionalEvalStatus;
  llm_judge: OptionalEvalStatus;
  human_eval: OptionalEvalStatus;
  cross_rm2?: OptionalEvalStatus | null;
}

export interface HealthResponse {
  status: "ok";
  mode: ExecutionMode;
  modal_configured: boolean;
  benchmark_samples_loaded: number;
  metrics_loaded: boolean;
}
