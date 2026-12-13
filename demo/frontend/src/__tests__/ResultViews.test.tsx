import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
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
    lc_ppo_ptx: { model_key: "lc_ppo_ptx", response: "LC-PPO-ptx balanced answer", rm_score: -2.5, rm2_score: -2.15, token_length: 54, band_status: "in_band", repetition_4gram_pct: 0.0, available: true },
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
    rm2_score: -1.95,
    token_length: 44,
    repetition_4gram_pct: 0.0,
  },
  latency_sec: 0,
  fallback_reason: "offline",
};

describe("ArcSpotlightView & ThreeColumnView (MOSS / KIT)", () => {
  it("ArcSpotlightView renders boxless content and keeps fixed arc indentation when switching models", async () => {
    const user = userEvent.setup();
    render(
      <ArcSpotlightView
        models={MODELS.slice(0, 6)}
        result={RESULT}
        repetitionWarnPct={10.0}
      />
    );

    // Content area must be wrapped in a stationery paper card (.spotlight-paper-card)
    const article = screen.getByRole("article");
    expect(article).toHaveClass("spotlight-paper-card");
    expect(article).not.toHaveClass("spotlight-plain");
    // In RESULT, lc_ppo_ptx has optimal Soft Band length (54 tokens) and lowest Rep (0.0%) and highest RM2 (-2.1500)
    expect(screen.getByText("★ RM2 -2.1500")).toHaveClass("is-best-metric");
    expect(screen.getByText(/★ 54 tokens/)).toHaveClass("is-best-metric");
    expect(screen.getByText("★ Rep 0.0%")).toHaveClass("is-best-metric");
    expect(screen.getByText("RM2 -1.9500")).toBeInTheDocument();

    // Capture fixed --arc-x CSS custom property for every option before switching
    const optionsBefore = screen.getAllByRole("option");
    const arcXBefore = optionsBefore.map((el) => el.style.getPropertyValue("--arc-x"));
    expect(arcXBefore.every((v) => v.endsWith("px"))).toBe(true);

    // Click Base -> spotlight updates, but every option's --arc-x stays identical
    const baseOption = screen.getByRole("option", { name: /Base \(Pythia-1\.4B\)/i });
    await user.click(baseOption);
    expect(screen.getByText("Base long repetitive answer")).toBeInTheDocument();
    expect(baseOption).toHaveClass("is-active");

    const arcXAfter = screen
      .getAllByRole("option")
      .map((el) => el.style.getPropertyValue("--arc-x"));
    expect(arcXAfter).toEqual(arcXBefore);

    // Wheel prevents default page scroll & throttles rapid wheel events
    const rail = screen.getByTestId("arc-rail");
    const w1 = new WheelEvent("wheel", { deltaY: 60, bubbles: true, cancelable: true });
    const w2 = new WheelEvent("wheel", { deltaY: 60, bubbles: true, cancelable: true });
    fireEvent(rail, w1);
    fireEvent(rail, w2);
    expect(w1.defaultPrevented).toBe(true);
    expect(screen.getByText("SFT concise answer")).toBeInTheDocument();

    // Keyboard ArrowDown / ArrowUp
    fireEvent.keyDown(rail, { key: "ArrowDown" });
    expect(screen.getByText("Short.")).toBeInTheDocument();
    fireEvent.keyDown(rail, { key: "ArrowUp" });
    expect(screen.getByText("SFT concise answer")).toBeInTheDocument();
  });

  it("ThreeColumnView renders 3 horizontal full-screen sections and switches with wheel/keys while respecting inner scroll", async () => {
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

    const sec0 = screen.getByTestId("h-section-0");
    const sec1 = screen.getByTestId("h-section-1");
    const sec2 = screen.getByTestId("h-section-2");
    expect(sec0).toHaveAttribute("data-section-state", "active");
    expect(sec1).toHaveAttribute("data-section-state", "next");
    expect(sec2).toHaveAttribute("data-section-state", "next");

    // Inner scrollable card body wheel must NOT switch sections
    const cardBody = screen.getByText("Base long repetitive answer");
    Object.defineProperty(cardBody, "scrollHeight", { value: 400, configurable: true });
    Object.defineProperty(cardBody, "clientHeight", { value: 120, configurable: true });
    fireEvent(cardBody, new WheelEvent("wheel", { deltaY: 80, bubbles: true, cancelable: true }));
    expect(sec0).toHaveAttribute("data-section-state", "active");

    // Wheel on outer shell advances section 0 -> section 1
    const shell = screen.getByTestId("h-sections-shell");
    fireEvent(shell, new WheelEvent("wheel", { deltaY: 80, bubbles: true, cancelable: true }));
    expect(sec0).toHaveAttribute("data-section-state", "prev");
    expect(sec1).toHaveAttribute("data-section-state", "active");
    expect(screen.getByText("Chưa có dữ liệu Offline/Live")).toBeInTheDocument();

    // Toggle floating bottom-right Reference button in section 1
    const refBtn = screen.getByRole("button", { name: /Hiện Reference/i });
    expect(refBtn).toHaveClass("ref-float-btn");
    await user.click(refBtn);
    expect(screen.getAllByText("Human reference answer.").length).toBeGreaterThanOrEqual(1);

    // Focus one model card against Reference (2-col full-height view), then reverse back to 3 cards
    const focusBtns = screen.getAllByRole("button", { name: /So sánh với Reference/i });
    await user.click(focusBtns[0]);
    expect(screen.getByRole("button", { name: /Hiện lại cả 3 mô hình/i })).toBeInTheDocument();
    expect(screen.queryByText("LC-PPO-ptx balanced answer")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Hiện lại cả 3 mô hình/i }));
    expect(screen.getByText("LC-PPO-ptx balanced answer")).toBeInTheDocument();

    // Section 03 should NOT render Reference inline by default
    await user.click(screen.getByRole("button", { name: /Ẩn Reference/i }));
    fireEvent.keyDown(shell, { key: "ArrowDown" });
    expect(sec2).toHaveAttribute("data-section-state", "active");
    await waitFor(
      () => expect(screen.queryByText("Human reference answer.")).not.toBeInTheDocument(),
      { timeout: 1000 }
    );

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
  });
});
