import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ArcSpotlightView } from "../components/ArcSpotlightView";
import { ThreeColumnView } from "../components/ThreeColumnView";
import type { CompareResponse, ModelMetadata } from "../types/api";

const MODELS: ModelMetadata[] = [
  { key: "ppo_ptx", label: "PPO-ptx (γ = 0.05)", short_badge: "P+", subtitle: "Baseline", group: "featured", is_hero: false },
  { key: "lc_ppo_ptx", label: "LC-PPO-ptx (Soft Band [30, 90])", short_badge: "LC", subtitle: "Soft Band", group: "featured", is_hero: true },
  { key: "ppo_ptx_rm_v2", label: "PPO-ptx (RM_v2 Debiased)", short_badge: "R2", subtitle: "Anti-Repetition", group: "featured", is_hero: false },
  { key: "base", label: "Base (Pythia-1.4B)", short_badge: "B", subtitle: "Base", group: "baseline", is_hero: false },
  { key: "sft", label: "SFT (Dolly-15k LoRA)", short_badge: "S", subtitle: "SFT", group: "baseline", is_hero: false },
  { key: "ppo_pure", label: "PPO Pure (γ = 0.0)", short_badge: "P0", subtitle: "Pure", group: "baseline", is_hero: false },
  { key: "ppo_ptx_g001", label: "PPO-ptx (γ = 0.01)", short_badge: "01", subtitle: "Sweep", group: "gamma_sweep", is_hero: false },
  { key: "ppo_ptx_g020", label: "PPO-ptx (γ = 0.20)", short_badge: "20", subtitle: "Sweep", group: "gamma_sweep", is_hero: false },
  { key: "ppo_ptx_g050", label: "PPO-ptx (γ = 0.50)", short_badge: "50", subtitle: "Sweep", group: "gamma_sweep", is_hero: false },
];

const RESULT: CompareResponse = {
  mode: "offline_fallback",
  status_banner: "Offline Fallback Mode",
  matched_prompt: "Explain alignment tax",
  matched_context: "",
  matched_sample_id: "101",
  outputs: {
    ppo_ptx: { model_key: "ppo_ptx", response: "PPO-ptx detailed answer", rm_score: -2.4, token_length: 72, band_status: "in_band", repetition_4gram_pct: 2.0, available: true },
    lc_ppo_ptx: { model_key: "lc_ppo_ptx", response: "LC-PPO-ptx balanced answer", rm_score: -2.5, token_length: 54, band_status: "in_band", repetition_4gram_pct: 0.0, available: true },
    ppo_ptx_rm_v2: { model_key: "ppo_ptx_rm_v2", response: "", rm_score: null, token_length: 0, band_status: "short", repetition_4gram_pct: 0.0, available: false },
    base: { model_key: "base", response: "Base long repetitive answer", rm_score: -2.29, token_length: 96, band_status: "long", repetition_4gram_pct: 18.5, available: true },
    sft: { model_key: "sft", response: "SFT concise answer", rm_score: -2.78, token_length: 48, band_status: "in_band", repetition_4gram_pct: 0.0, available: true },
    ppo_pure: { model_key: "ppo_pure", response: "Short.", rm_score: -2.99, token_length: 12, band_status: "short", repetition_4gram_pct: 0.0, available: true },
    ppo_ptx_g001: { model_key: "ppo_ptx_g001", response: "Gamma 0.01 answer", rm_score: -2.71, token_length: 51, band_status: "in_band", repetition_4gram_pct: 1.0, available: true },
    ppo_ptx_g020: { model_key: "ppo_ptx_g020", response: "Gamma 0.20 answer", rm_score: -2.42, token_length: 75, band_status: "in_band", repetition_4gram_pct: 0.5, available: true },
    ppo_ptx_g050: { model_key: "ppo_ptx_g050", response: "Gamma 0.50 answer", rm_score: -2.41, token_length: 78, band_status: "in_band", repetition_4gram_pct: 0.0, available: true },
  },
  reference_output: {
    response: "Human reference answer.",
    rm_score: -2.6,
    token_length: 44,
    repetition_4gram_pct: 0.0,
  },
  latency_sec: 0,
  fallback_reason: "offline",
};

describe("ArcSpotlightView & ThreeColumnView", () => {
  it("ArcSpotlightView switches models via click, throttled wheel scroll, and Arrow keys", async () => {
    const user = userEvent.setup();
    render(
      <ArcSpotlightView
        models={MODELS.slice(0, 6)}
        result={RESULT}
        repetitionWarnPct={10.0}
      />
    );

    // Defaults to hero LC-PPO-ptx
    expect(screen.getByText("LC-PPO-ptx balanced answer")).toBeInTheDocument();

    // Click on Base in the curved arc selector
    await user.click(screen.getByRole("option", { name: /Base \(Pythia-1\.4B\)/i }));
    expect(screen.getByText("Base long repetitive answer")).toBeInTheDocument();

    // Rapid double wheel down within cooldown only advances 1 step (Base -> SFT)
    const rail = screen.getByTestId("arc-rail");
    fireEvent.wheel(rail, { deltaY: 60 });
    fireEvent.wheel(rail, { deltaY: 60 });
    expect(screen.getByText("SFT concise answer")).toBeInTheDocument();

    // Keyboard ArrowDown advances SFT -> PPO Pure
    fireEvent.keyDown(rail, { key: "ArrowDown" });
    expect(screen.getByText("Short.")).toBeInTheDocument();

    // Keyboard ArrowUp returns to SFT
    fireEvent.keyDown(rail, { key: "ArrowUp" });
    expect(screen.getByText("SFT concise answer")).toBeInTheDocument();

    // Boundary clamp: ArrowDown repeatedly stops cleanly at last model
    for (let i = 0; i < 6; i++) {
      fireEvent.keyDown(rail, { key: "ArrowDown" });
    }
    expect(screen.getByText("Short.")).toBeInTheDocument();

    // Wheel event prevents default page scrolling
    const wheelEvent = new WheelEvent("wheel", { deltaY: -60, bubbles: true, cancelable: true });
    rail.dispatchEvent(wheelEvent);
    expect(wheelEvent.defaultPrevented).toBe(true);
  });

  it("ThreeColumnView renders 3 distinct panels, unavailable fallback card, and enables gamma sweep on demand", async () => {
    const onEnableGamma = vi.fn();
    const user = userEvent.setup();
    const coreOnlyResult: CompareResponse = {
      ...RESULT,
      outputs: Object.fromEntries(
        Object.entries(RESULT.outputs).filter(([k]) => !k.startsWith("ppo_ptx_g"))
      ),
    };
    const { rerender } = render(
      <ThreeColumnView
        models={MODELS}
        result={coreOnlyResult}
        repetitionWarnPct={10.0}
        showGammaSweep={true}
        onEnableGammaSweep={onEnableGamma}
      />
    );

    expect(screen.getByText(/Đối chứng/i)).toBeInTheDocument();
    expect(screen.getByText(/Cải tiến Chính/i)).toBeInTheDocument();
    expect(screen.getByText(/Mở rộng & Tham chiếu/i)).toBeInTheDocument();
    expect(screen.getByText("Human reference answer.")).toBeInTheDocument();
    expect(screen.getByText("Chưa có dữ liệu Offline/Live")).toBeInTheDocument();

    // Even if showGammaSweep is true in draft, when gamma outputs aren't loaded yet, show the load button
    await user.click(screen.getByRole("button", { name: /Hiện thêm 3 mốc γ-Sweep/i }));
    expect(onEnableGamma).toHaveBeenCalledTimes(1);

    rerender(
      <ThreeColumnView
        models={MODELS}
        result={RESULT}
        repetitionWarnPct={10.0}
        showGammaSweep={true}
        onEnableGammaSweep={onEnableGamma}
      />
    );
    expect(screen.getByText("Gamma 0.01 answer")).toBeInTheDocument();
    expect(screen.getByText("Gamma 0.50 answer")).toBeInTheDocument();
  });
});
