import { describe, it, expect, vi, beforeEach } from "vitest";
import { ApiError, fetchSamples, postCompare } from "../api/client";

describe("API Client", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("postCompare sends JSON payload and returns typed CompareResponse", async () => {
    const mockPayload = {
      mode: "offline_fallback",
      status_banner: "Offline Fallback Mode",
      matched_prompt: "Explain alignment tax",
      matched_context: "",
      matched_sample_id: "1",
      outputs: {
        ppo_ptx: {
          model_key: "ppo_ptx",
          response: "PPO-ptx answer",
          rm_score: -2.4,
          token_length: 70,
          band_status: "in_band",
          repetition_4gram_pct: 1.5,
          available: true,
        },
      },
      reference_output: null,
      latency_sec: 0,
      fallback_reason: "offline",
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify(mockPayload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    const res = await postCompare({
      instruction: "Explain alignment tax",
      force_offline: true,
      include_gamma_sweep: true,
    });

    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/v1/compare",
      expect.objectContaining({
        method: "POST",
        headers: { "Content-Type": "application/json" },
      })
    );
    expect(res.mode).toBe("offline_fallback");
    expect(res.outputs.ppo_ptx.repetition_4gram_pct).toBe(1.5);
  });

  it("fetchSamples encodes query parameters properly", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ total: 1, categories: ["open_qa"], items: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    await fetchSamples({ category: "open_qa", search: "RLHF", limit: 20, offset: 40 });
    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/v1/samples?category=open_qa&search=RLHF&limit=20&offset=40",
      expect.any(Object)
    );
  });

  it("throws ApiError with HTTP status on non-2xx responses", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Instruction required" }), {
        status: 422,
        headers: { "Content-Type": "application/json" },
      })
    );

    await expect(postCompare({ instruction: "   " })).rejects.toSatisfy(
      (err: unknown) => err instanceof ApiError && err.status === 422
    );
  });
});
