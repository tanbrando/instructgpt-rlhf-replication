import { describe, it, expect } from "vitest";
import { computeBestMetrics } from "../utils/bestMetrics";
import type { ModelOutput } from "../types/api";

const makeOut = (overrides: Partial<ModelOutput> & { model_key: ModelOutput["model_key"] }): ModelOutput => ({
  response: "sample text",
  rm_score: -2.5,
  rm2_score: -2.8,
  token_length: 60,
  band_status: "in_band",
  repetition_4gram_pct: 5.0,
  available: true,
  ...overrides,
});

describe("computeBestMetrics", () => {
  it("picks highest RM1/RM2, lowest Rep, and closest-to-center Soft Band length", () => {
    const outputs: Record<string, ModelOutput> = {
      base: makeOut({
        model_key: "base",
        rm_score: -2.1,
        rm2_score: -4.2,
        token_length: 96,
        band_status: "long",
        repetition_4gram_pct: 58.0,
      }),
      sft: makeOut({
        model_key: "sft",
        rm_score: -2.7,
        rm2_score: -2.4,
        token_length: 58,
        band_status: "in_band",
        repetition_4gram_pct: 2.0,
      }),
      ppo_ptx: makeOut({
        model_key: "ppo_ptx",
        rm_score: -2.4,
        rm2_score: -3.1,
        token_length: 80,
        band_status: "in_band",
        repetition_4gram_pct: 2.0,
      }),
    };

    const res = computeBestMetrics(outputs);
    expect([...res.bestRm1Keys]).toEqual(["base"]);
    expect([...res.bestRm2Keys]).toEqual(["sft"]);
    expect([...res.bestLengthKeys]).toEqual(["sft"]);
    expect([...res.bestRepKeys].sort()).toEqual(["ppo_ptx", "sft"]);
  });

  it("ignores unavailable models, null/NaN scores, and respects candidateKeys", () => {
    const outputs: Record<string, ModelOutput> = {
      base: makeOut({
        model_key: "base",
        rm_score: Number.NaN,
        rm2_score: null,
        token_length: 60,
        repetition_4gram_pct: 10.0,
      }),
      sft: makeOut({
        model_key: "sft",
        rm_score: -1.0,
        rm2_score: -1.0,
        available: false,
      }),
      ppo_ptx: makeOut({
        model_key: "ppo_ptx",
        rm_score: -2.5,
        rm2_score: -2.2,
        token_length: 15,
        band_status: "short",
        repetition_4gram_pct: 4.0,
      }),
    };

    const res = computeBestMetrics(outputs, ["base", "ppo_ptx"]);
    expect([...res.bestRm1Keys]).toEqual(["ppo_ptx"]);
    expect([...res.bestRm2Keys]).toEqual(["ppo_ptx"]);
    expect([...res.bestLengthKeys]).toEqual(["base"]);
    expect([...res.bestRepKeys]).toEqual(["ppo_ptx"]);
  });
});
