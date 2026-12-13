import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../App";
import * as apiClient from "../api/client";
import type { AppConfig, CompareResponse } from "../types/api";

const MOCK_CONFIG: AppConfig = {
  models: [
    { key: "ppo_ptx", label: "PPO-ptx (γ = 0.05)", short_badge: "P+", subtitle: "Baseline", group: "featured", is_hero: false },
    { key: "lc_ppo_ptx", label: "LC-PPO-ptx (Soft Band [30, 90])", short_badge: "LC", subtitle: "Soft Band", group: "featured", is_hero: true },
    { key: "ppo_ptx_rm_v2", label: "PPO-ptx (RM_v2 Debiased)", short_badge: "R2", subtitle: "Anti-Repetition", group: "featured", is_hero: false },
    { key: "base", label: "Base (Pythia-1.4B)", short_badge: "B", subtitle: "Base", group: "baseline", is_hero: false },
    { key: "sft", label: "SFT (Dolly-15k LoRA)", short_badge: "S", subtitle: "SFT", group: "baseline", is_hero: false },
    { key: "ppo_pure", label: "PPO Pure (γ = 0.0)", short_badge: "P0", subtitle: "Pure", group: "baseline", is_hero: false },
    { key: "ppo_ptx_g001", label: "PPO-ptx (γ = 0.01)", short_badge: "01", subtitle: "Sweep", group: "gamma_sweep", is_hero: false },
    { key: "ppo_ptx_g020", label: "PPO-ptx (γ = 0.20)", short_badge: "20", subtitle: "Sweep", group: "gamma_sweep", is_hero: false },
    { key: "ppo_ptx_g050", label: "PPO-ptx (γ = 0.50)", short_badge: "50", subtitle: "Sweep", group: "gamma_sweep", is_hero: false },
  ],
  presets: [
    {
      id: "preset-alignment-tax",
      chip: "Giải thích Alignment Tax & PPO-ptx",
      label: "3H",
      category: "open_qa",
      instruction: "Explain what alignment tax means in RLHF.",
      context: "",
    },
  ],
  soft_band: { min: 30, max: 90 },
  repetition_warn_pct: 10.0,
  modal_configured: false,
};

const MOCK_COMPARE_RESPONSE: CompareResponse = {
  mode: "offline_fallback",
  status_banner: "Offline Fallback Mode (nguồn: results/benchmark_full_300.csv)",
  matched_prompt: "Explain what alignment tax means in RLHF.",
  matched_context: "",
  matched_sample_id: "101",
  outputs: {
    ppo_ptx: { model_key: "ppo_ptx", response: "PPO-ptx answer", rm_score: -2.4, token_length: 72, band_status: "in_band", repetition_4gram_pct: 2.1, available: true },
    lc_ppo_ptx: { model_key: "lc_ppo_ptx", response: "LC-PPO-ptx concise answer", rm_score: -2.5, token_length: 54, band_status: "in_band", repetition_4gram_pct: 0.0, available: true },
    ppo_ptx_rm_v2: { model_key: "ppo_ptx_rm_v2", response: "", rm_score: null, token_length: 0, band_status: "short", repetition_4gram_pct: 0.0, available: false },
    base: { model_key: "base", response: "Base long answer", rm_score: -2.29, token_length: 96, band_status: "long", repetition_4gram_pct: 18.5, available: true },
    sft: { model_key: "sft", response: "SFT answer", rm_score: -2.78, token_length: 48, band_status: "in_band", repetition_4gram_pct: 0.0, available: true },
    ppo_pure: { model_key: "ppo_pure", response: "Short.", rm_score: -2.99, token_length: 12, band_status: "short", repetition_4gram_pct: 0.0, available: true },
    ppo_ptx_g001: { model_key: "ppo_ptx_g001", response: "Gamma 0.01 answer", rm_score: -2.71, token_length: 51, band_status: "in_band", repetition_4gram_pct: 1.0, available: true },
    ppo_ptx_g020: { model_key: "ppo_ptx_g020", response: "Gamma 0.20 answer", rm_score: -2.42, token_length: 75, band_status: "in_band", repetition_4gram_pct: 0.5, available: true },
    ppo_ptx_g050: { model_key: "ppo_ptx_g050", response: "Gamma 0.50 answer", rm_score: -2.41, token_length: 78, band_status: "in_band", repetition_4gram_pct: 0.0, available: true },
  },
  reference_output: {
    response: "Human reference answer about alignment tax.",
    rm_score: -2.6,
    token_length: 44,
    repetition_4gram_pct: 0.0,
  },
  latency_sec: 0,
  fallback_reason: "MODAL_ENDPOINT_URL chưa được cấu hình",
};

describe("ComparisonFlow (MOSS / KIT Borderless)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(apiClient, "fetchConfig").mockResolvedValue(MOCK_CONFIG);
  });

  it("omits top header, morphs smoothly between prompt and results, and switches views via icon buttons", async () => {
    const compareSpy = vi.spyOn(apiClient, "postCompare").mockResolvedValueOnce(MOCK_COMPARE_RESPONSE);
    const user = userEvent.setup();
    render(<App />);

    // No top header with project or model title
    expect(screen.queryByText(/INSTRUCTGPT \/\/ RLHF STUDIO/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/PYTHIA-1\.4B · LORA/i)).not.toBeInTheDocument();

    const promptLayer = screen.getByTestId("prompt-layer");
    const resultsLayer = screen.getByTestId("results-layer");
    expect(promptLayer).toHaveAttribute("data-stage-active", "true");
    expect(resultsLayer).toHaveAttribute("aria-hidden", "true");

    const chip = await screen.findByRole("button", { name: "Giải thích Alignment Tax & PPO-ptx" });
    await user.click(chip);

    await waitFor(() => expect(compareSpy).toHaveBeenCalledTimes(1));
    expect(promptLayer).toHaveAttribute("aria-hidden", "true");
    expect(resultsLayer).toHaveAttribute("data-stage-active", "true");
    expect(screen.getByText("LC-PPO-ptx concise answer")).toBeInTheDocument();
    expect(screen.queryByText("Offline Fallback")).not.toBeInTheDocument();
    expect(screen.queryByText(/Đang đối chiếu với mẫu Offline/i)).not.toBeInTheDocument();

    // Switch to 3 horizontal sections via icon button
    await user.click(screen.getByRole("button", { name: "Xem chung 3 ngăn" }));
    expect(screen.getByTestId("h-section-0")).toHaveAttribute("data-section-state", "active");

    // Open per-prompt metric comparison bar chart modal via icon button
    await user.click(screen.getByRole("button", { name: "Bảng so sánh chỉ số" }));
    expect(screen.getByRole("dialog", { name: /Biểu đồ so sánh chỉ số/i })).toBeInTheDocument();
    expect(screen.getByTestId("prompt-metrics-bar-chart")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Đóng" }));
    expect(screen.queryByRole("dialog", { name: /Biểu đồ so sánh chỉ số/i })).not.toBeInTheDocument();

    // Click prompt-again icon button -> returns smoothly to fullscreen prompt with return button
    await user.click(screen.getByRole("button", { name: "Nhập lại prompt" }));
    expect(promptLayer).toHaveAttribute("data-stage-active", "true");
    expect(resultsLayer).toHaveAttribute("aria-hidden", "true");

    await user.click(screen.getByRole("button", { name: /Quay lại kết quả/i }));
    expect(resultsLayer).toHaveAttribute("data-stage-active", "true");
  });

  it("opens 300-sample benchmark drawer from fullscreen prompt and loads selected sample", async () => {
    vi.spyOn(apiClient, "fetchSamples").mockResolvedValue({
      total: 1,
      categories: ["open_qa"],
      items: [
        {
          id: "13746",
          category: "open_qa",
          instruction: "Sample question",
          context_preview: "",
          query_preview: "Sample question",
        },
      ],
    });
    const sampleSpy = vi
      .spyOn(apiClient, "fetchSampleById")
      .mockRejectedValueOnce(new Error("Sample fetch failed"))
      .mockResolvedValueOnce(MOCK_COMPARE_RESPONSE);

    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole("button", { name: "Kho 300 mẫu" }));
    const pickBtn = await screen.findByRole("button", { name: "So sánh mẫu này" });
    await user.click(pickBtn);

    expect(await screen.findByText(/Sample fetch failed/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Thử lại" }));

    await waitFor(() => expect(sampleSpy).toHaveBeenCalledTimes(2));
    expect(await screen.findByText("LC-PPO-ptx concise answer")).toBeInTheDocument();
  });

  it("shows actionable error banner with retry button and retries fetchConfig after initial mount failure", async () => {
    vi.restoreAllMocks();
    const cfgSpy = vi
      .spyOn(apiClient, "fetchConfig")
      .mockRejectedValueOnce(new Error("Backend booting"))
      .mockResolvedValueOnce(MOCK_CONFIG);
    const compareSpy = vi
      .spyOn(apiClient, "postCompare")
      .mockRejectedValueOnce(new Error("Network error"))
      .mockResolvedValueOnce(MOCK_COMPARE_RESPONSE);

    const user = userEvent.setup();
    render(<App />);

    const textarea = screen.getByLabelText("Câu hỏi hoặc chỉ dẫn");
    await user.type(textarea, "Explain what alignment tax means in RLHF.");
    await user.click(screen.getByRole("button", { name: "So sánh mô hình" }));

    expect(await screen.findByText(/Network error/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Thử lại" }));

    await waitFor(() => expect(compareSpy).toHaveBeenCalledTimes(2));
    expect(cfgSpy).toHaveBeenCalledTimes(2);
    expect(await screen.findByText("LC-PPO-ptx concise answer")).toBeInTheDocument();
  });
});
