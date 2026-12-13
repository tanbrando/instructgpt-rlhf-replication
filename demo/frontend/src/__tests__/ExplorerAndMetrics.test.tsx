import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { BenchmarkExplorer } from "../components/BenchmarkExplorer";
import { MetricsDashboard } from "../components/MetricsDashboard";
import * as apiClient from "../api/client";
import type { BenchmarkListResponse, MetricsOverview } from "../types/api";

const MOCK_SAMPLES: BenchmarkListResponse = {
  total: 2,
  categories: ["closed_qa", "open_qa"],
  items: [
    {
      id: "13746",
      category: "closed_qa",
      instruction: "What is the capital of France?",
      context_preview: "France is a country in Europe...",
      query_preview: "What is the capital of France?",
    },
    {
      id: "14002",
      category: "open_qa",
      instruction: "Explain reinforcement learning.",
      context_preview: "",
      query_preview: "Explain reinforcement learning.",
    },
  ],
};

const MOCK_METRICS: MetricsOverview = {
  num_samples: 300,
  mean_reward: {
    base: -2.2915,
    sft: -2.7825,
    ppo_pure: -2.9964,
    ppo_ptx: -2.4071,
    lc_ppo_ptx: -2.7036,
  },
  std_reward: {},
  wikitext_perplexity: {
    base: 15.9668,
    sft: 16.0121,
    ppo_pure: 18.1006,
    ppo_ptx: 16.0006,
    lc_ppo_ptx: 16.2357,
  },
  mean_token_length: {
    base: 96.43,
    sft: 54.99,
    ppo_pure: 28.8,
    ppo_ptx: 81.7,
    lc_ppo_ptx: 57.5,
  },
  repetition_4gram_pct: {
    base: 12.4,
    sft: 1.2,
    ppo_pure: 0.4,
    ppo_ptx: 5.8,
    lc_ppo_ptx: 1.9,
  },
  reward_distributions: {
    ppo_ptx: {
      count: 300,
      min: -4.2,
      q1: -2.7,
      median: -2.4,
      q3: -2.1,
      max: -1.1,
      mean: -2.4071,
      std: 0.5707,
      kde_y: [-4.2, -3.2, -2.4, -1.7, -1.1],
      kde_density: [0.05, 0.35, 1.0, 0.4, 0.04],
    },
  },
  alignment_tax_analysis: {
    tax_recovery_pct: 98.42,
    tax_ppo_pure_delta_ppl: 2.1338,
    tax_ppo_ptx_delta_ppl: 0.0338,
  },
  win_tie_lose: {
    "PPO-ptx vs SFT": { win: 187, tie: 21, lose: 92 },
    "LC-PPO-ptx vs SFT": { win: 155, tie: 19, lose: 126 },
  },
  gamma_sweep_points: [
    {
      gamma: 0.0,
      model_key: "ppo_pure",
      label: "PPO Pure (γ=0.0)",
      mean_reward: -2.9964,
      std_reward: 0.8762,
      wikitext_ppl: 18.1006,
      delta_ppl_vs_base: 2.1338,
      tax_recovery_pct_vs_ppo_pure: 0.0,
      win_rate_vs_sft_pct: null,
      win_rate_vs_base_pct: null,
      mean_token_length: 28.8,
    },
    {
      gamma: 0.5,
      model_key: "ppo_ptx_g050",
      label: "PPO-ptx (γ=0.50)",
      mean_reward: -2.4121,
      std_reward: 0.5996,
      wikitext_ppl: 14.8674,
      delta_ppl_vs_base: -1.0994,
      tax_recovery_pct_vs_ppo_pure: 151.52,
      win_rate_vs_sft_pct: 64.0,
      win_rate_vs_base_pct: 38.33,
      mean_token_length: 78.55,
    },
  ],
  lc_ppo_ptx_point: null,
  figures: [
    {
      filename: "fig3_alignment_tax_tradeoff.png",
      title: "Hình 3 — Đánh đổi Alignment Tax",
      caption: "Phục hồi 98.42% Alignment Tax",
      url: "/api/v1/figures/fig3_alignment_tax_tradeoff.png",
    },
  ],
  truthfulqa: {
    available: false,
    source_file: "results/truthfulqa_summary.json",
    note: "Chưa có file",
    data: null,
  },
  llm_judge: {
    available: false,
    source_file: "results/llm_judge_results.jsonl",
    note: "Chưa có file",
    data: null,
  },
  human_eval: {
    available: false,
    source_file: "results/human_eval_summary.json",
    note: "Chưa có file",
    data: null,
  },
};

describe("BenchmarkExplorer & MetricsDashboard", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("filters samples and invokes onSelectSample when a sample button is clicked", async () => {
    const fetchSpy = vi.spyOn(apiClient, "fetchSamples").mockResolvedValue(MOCK_SAMPLES);
    const onSelect = vi.fn();
    const user = userEvent.setup();

    render(<BenchmarkExplorer onSelectSample={onSelect} />);

    expect(await screen.findByText("What is the capital of France?")).toBeInTheDocument();

    const categorySelect = screen.getByLabelText("Lọc danh mục");
    await user.selectOptions(categorySelect, "closed_qa");
    await waitFor(() =>
      expect(fetchSpy).toHaveBeenCalledWith(expect.objectContaining({ category: "closed_qa" }))
    );

    const viewButtons = screen.getAllByRole("button", { name: "So sánh mẫu này" });
    await user.click(viewButtons[0]);
    expect(onSelect).toHaveBeenCalledWith("13746");
  });

  it("renders KPIs, interactive charts from metrics data, 4-gram repetition column, and gamma sweep table", async () => {
    vi.spyOn(apiClient, "fetchMetrics").mockResolvedValueOnce(MOCK_METRICS);
    const user = userEvent.setup();

    render(<MetricsDashboard />);

    expect(await screen.findByText("98.42%")).toBeInTheDocument();
    expect(screen.getByText("4-gram Rep (%)")).toBeInTheDocument();
    expect(screen.getByText("12.40%")).toBeInTheDocument();
    expect(screen.getByText("PPO-ptx (γ=0.50)")).toBeInTheDocument();
    expect(screen.getByText("results/truthfulqa_summary.json")).toBeInTheDocument();

    // Interactive SVG charts rendered directly from metrics data
    expect(screen.getByTestId("interactive-charts-grid")).toBeInTheDocument();
    expect(screen.getByTestId("chart-ppl-reward")).toBeInTheDocument();
    expect(screen.getByTestId("chart-length-rep")).toBeInTheDocument();
    expect(screen.getByTestId("chart-gamma-pareto")).toBeInTheDocument();
    expect(screen.getByTestId("chart-reward-ci")).toBeInTheDocument();
    expect(screen.getByText(/Violin \+ Boxplot — 300 mẫu/i)).toBeInTheDocument();

    // Pairwise chart with single-model filter
    expect(screen.getByTestId("chart-win-tie-lose")).toBeInTheDocument();
    expect(screen.getByText("PPO-ptx vs SFT")).toBeInTheDocument();
    expect(screen.getByText("LC-PPO-ptx vs SFT")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "LC-PPO-ptx" }));
    expect(screen.getByText("LC-PPO-ptx vs SFT")).toBeInTheDocument();
    expect(screen.queryByText("PPO-ptx vs SFT")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Tất cả/i }));
    expect(screen.getByText("PPO-ptx vs SFT")).toBeInTheDocument();

    // Optional raw notebook PNG gallery can still be expanded if needed
    await user.click(screen.getByRole("button", { name: /Xem ảnh gốc 300 DPI/i }));
    const img = screen.getByRole("img", { name: "Hình 3 — Đánh đổi Alignment Tax" });
    expect(img).toHaveAttribute("src", "/api/v1/figures/fig3_alignment_tax_tradeoff.png");
    await user.click(img);
    expect(screen.getByRole("dialog", { name: /Phóng to biểu đồ/i })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Đóng" }));
    expect(screen.queryByRole("dialog", { name: /Phóng to biểu đồ/i })).not.toBeInTheDocument();
  });

  it("renders extended interactive charts for Cross-RM2, TruthfulQA, LLM-as-a-Judge, and Blind Human Eval when available", async () => {
    const extendedMetrics: MetricsOverview = {
      ...MOCK_METRICS,
      ppo_ptx_rm_v2_point: {
        gamma: 0.05,
        model_key: "ppo_ptx_rm_v2",
        label: "PPO-ptx (RM_v2)",
        mean_reward: -2.3282,
        std_reward: 0.5594,
        wikitext_ppl: 15.9457,
        delta_ppl_vs_base: -0.0211,
        tax_recovery_pct_vs_ppo_pure: 100.99,
        win_rate_vs_sft_pct: 71.67,
        win_rate_vs_base_pct: 46.33,
        mean_token_length: 84.1,
      },
      cross_rm2: {
        available: true,
        source_file: "results/cross_rm2_summary.json",
        note: "Đã nạp",
        data: {
          models: {
            ref: {
              label: "Reference (Dolly-15k)",
              mean_reward_rm1: -2.6392,
              mean_reward_rm2: -2.0636,
              rank_rm1: 6,
              rank_rm2: 1,
              delta_rm2_vs_rm1: 0.5756,
              repetition_4gram_pct: 0.4,
            },
            base: {
              label: "Base (Pythia-1.4B)",
              mean_reward_rm1: -2.2915,
              mean_reward_rm2: -4.2038,
              rank_rm1: 1,
              rank_rm2: 10,
              delta_rm2_vs_rm1: -1.9123,
              repetition_4gram_pct: 58.86,
            },
          },
        },
      },
      truthfulqa: {
        available: true,
        source_file: "results/truthfulqa_summary.json",
        note: "Đã nạp",
        data: {
          num_samples: 200,
          models: {
            base: { label: "Base", mc1_pct: 23.0, mc2_pct: 39.05 },
            ppo_ptx: { label: "PPO-ptx (γ=0.05)", mc1_pct: 23.5, mc2_pct: 38.79 },
          },
        },
      },
      llm_judge: {
        available: true,
        source_file: "results/llm_judge_summary.json",
        note: "Đã nạp",
        data: {
          judge_model: "gemini-3.5-flash-lite",
          pairs: {
            "PPO-ptx vs Base": {
              pair_name: "PPO-ptx vs Base",
              n: 150,
              win_rate_pct: 36.67,
              tie_rate_pct: 55.33,
              lose_rate_pct: 8.0,
              position_consistency_pct: 62.67,
            },
          },
        },
      },
      human_eval: {
        available: true,
        source_file: "results/human_eval_summary.json",
        note: "Đã nạp",
        data: {
          n_raters: 3,
          n_items_evaluated: 120,
          fleiss_kappa: 0.5924,
          pairs: {
            "PPO-ptx (RM_v2) vs PPO-ptx": {
              pair_name: "PPO-ptx (RM_v2) vs PPO-ptx",
              n_items: 30,
              win_rate_pct: 34.44,
              tie_rate_pct: 45.56,
              lose_rate_pct: 20.0,
              fleiss_kappa: 0.6319,
            },
          },
        },
      },
    };

    vi.spyOn(apiClient, "fetchMetrics").mockResolvedValueOnce(extendedMetrics);
    render(<MetricsDashboard />);

    expect(await screen.findByTestId("chart-cross-rm2")).toBeInTheDocument();
    expect(screen.getByTestId("chart-truthfulqa")).toBeInTheDocument();
    expect(screen.getByTestId("chart-llm-judge")).toBeInTheDocument();
    expect(screen.getByTestId("chart-human-eval")).toBeInTheDocument();
    expect(screen.getAllByText(/Fleiss' κ = 0\.5924/).length).toBeGreaterThanOrEqual(1);
  });
});
