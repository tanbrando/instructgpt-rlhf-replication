import React, { useEffect, useRef, useState } from "react";
import { fetchConfig, fetchSampleById, postCompare } from "./api/client";
import { ArcSpotlightView } from "./components/ArcSpotlightView";
import { BenchmarkExplorer } from "./components/BenchmarkExplorer";
import { FloatingDock, type StudioTab, type StudioTheme } from "./components/FloatingDock";
import { MetricsDashboard } from "./components/MetricsDashboard";
import { PromptComposer, type ResultLayoutMode } from "./components/PromptComposer";
import { PromptMetricsModal } from "./components/PromptMetricsModal";
import { StatusBanner } from "./components/StatusBanner";
import { ThreeColumnView } from "./components/ThreeColumnView";
import type { AppConfig, CompareResponse, PresetPrompt } from "./types/api";

type ViewStage = "prompt" | "results";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<StudioTab>("compare");
  const [theme, setTheme] = useState<StudioTheme>(() => {
    try {
      return window.localStorage.getItem("instructgpt-theme") === "dark" ? "dark" : "light";
    } catch {
      return "light";
    }
  });
  const [viewStage, setViewStage] = useState<ViewStage>("prompt");
  const [resultLayout, setResultLayout] = useState<ResultLayoutMode>("arc");
  const [sampleDrawerOpen, setSampleDrawerOpen] = useState(false);
  const [metricsModalOpen, setMetricsModalOpen] = useState(false);

  const [config, setConfig] = useState<AppConfig | null>(null);
  const [instruction, setInstruction] = useState("");
  const [context, setContext] = useState("");
  const [maxNewTokens, setMaxNewTokens] = useState(128);
  const [temperature, setTemperature] = useState(0.6);
  const [forceOffline, setForceOffline] = useState(false);
  const [includeGammaSweep, setIncludeGammaSweep] = useState(false);

  const [result, setResult] = useState<CompareResponse | null>(null);
  const [lastAction, setLastAction] = useState<
    | { type: "compare"; instruction: string; context: string; overrideGamma?: boolean }
    | { type: "sample"; sampleId: string }
    | null
  >(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const requestSeqRef = useRef(0);

  const ensureConfigLoaded = async (): Promise<void> => {
    if (config !== null) return;
    try {
      const cfg = await fetchConfig();
      setConfig(cfg);
    } catch {
      // Handled gracefully if backend is still unavailable
    }
  };

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem("instructgpt-theme", theme);
    } catch {
      // Ignore storage errors in restricted contexts
    }
  }, [theme]);

  useEffect(() => {
    let active = true;
    fetchConfig()
      .then((cfg) => {
        if (active) setConfig(cfg);
      })
      .catch(() => {
        // Handled gracefully when user runs a request
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!sampleDrawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSampleDrawerOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [sampleDrawerOpen]);

  const runCompare = async (
    targetInstruction: string,
    targetContext: string,
    overrideGamma?: boolean
  ) => {
    const cleanInst = targetInstruction.trim();
    if (!cleanInst) return;
    const reqId = ++requestSeqRef.current;
    setIsLoading(true);
    setErrorMessage(null);
    setViewStage("results");
    setLastAction({
      type: "compare",
      instruction: cleanInst,
      context: targetContext,
      overrideGamma,
    });
    try {
      const [, res] = await Promise.all([
        ensureConfigLoaded(),
        postCompare({
          instruction: cleanInst,
          context: targetContext,
          max_new_tokens: maxNewTokens,
          temperature,
          force_offline: forceOffline,
          include_gamma_sweep: overrideGamma ?? includeGammaSweep,
        }),
      ]);
      if (reqId !== requestSeqRef.current) return;
      setResult(res);
    } catch (err) {
      if (reqId !== requestSeqRef.current) return;
      setErrorMessage(err instanceof Error ? err.message : "Lỗi không xác định khi gọi API.");
    } finally {
      if (reqId === requestSeqRef.current) setIsLoading(false);
    }
  };

  const handleSelectPreset = (preset: PresetPrompt) => {
    setInstruction(preset.instruction);
    setContext(preset.context);
    void runCompare(preset.instruction, preset.context);
  };

  const handleSelectBenchmarkSample = async (sampleId: string) => {
    const reqId = ++requestSeqRef.current;
    setSampleDrawerOpen(false);
    setActiveTab("compare");
    setViewStage("results");
    setIsLoading(true);
    setErrorMessage(null);
    setIncludeGammaSweep(true);
    setLastAction({ type: "sample", sampleId });
    try {
      const [, res] = await Promise.all([
        ensureConfigLoaded(),
        fetchSampleById(sampleId, true),
      ]);
      if (reqId !== requestSeqRef.current) return;
      setResult(res);
      setInstruction(res.matched_prompt);
      setContext(res.matched_context);
    } catch (err) {
      if (reqId !== requestSeqRef.current) return;
      setErrorMessage(err instanceof Error ? err.message : "Không thể tải mẫu benchmark.");
    } finally {
      if (reqId === requestSeqRef.current) setIsLoading(false);
    }
  };

  const handleEnableGammaSweep = () => {
    setIncludeGammaSweep(true);
    if (lastAction?.type === "sample") {
      void handleSelectBenchmarkSample(lastAction.sampleId);
      return;
    }
    if (lastAction?.type === "compare") {
      void runCompare(lastAction.instruction, lastAction.context, true);
      return;
    }
    if (instruction.trim()) {
      void runCompare(instruction, context, true);
    }
  };

  const handleRetry = () => {
    if (lastAction?.type === "sample") {
      void handleSelectBenchmarkSample(lastAction.sampleId);
      return;
    }
    if (lastAction?.type === "compare") {
      void runCompare(lastAction.instruction, lastAction.context, lastAction.overrideGamma);
      return;
    }
    void runCompare(instruction, context);
  };

  const models = config?.models ?? [];
  const presets = config?.presets ?? [];
  const repetitionWarnPct = config?.repetition_warn_pct ?? 10.0;
  const isPromptActive = viewStage === "prompt";

  const sharedComposerProps = {
    presets,
    instruction,
    context,
    maxNewTokens,
    temperature,
    forceOffline,
    includeGammaSweep,
    isLoading,
    hasExistingResult: result !== null,
    resultLayout,
    onChangeInstruction: setInstruction,
    onChangeContext: setContext,
    onChangeMaxNewTokens: setMaxNewTokens,
    onChangeTemperature: setTemperature,
    onChangeForceOffline: setForceOffline,
    onChangeIncludeGammaSweep: setIncludeGammaSweep,
    onChangeResultLayout: setResultLayout,
    onOpenMetricsTable: result !== null ? () => setMetricsModalOpen(true) : undefined,
    onSelectPreset: handleSelectPreset,
    onSubmit: () => void runCompare(instruction, context),
    onExpand: () => setViewStage("prompt"),
    onReturnToResults: () => setViewStage("results"),
    onOpenSamplePicker: () => setSampleDrawerOpen(true),
  };

  return (
    <div className="studio-shell">
      {activeTab === "compare" && (
        <main className="continuous-viewport">
          {/* Layer 1: Fullscreen Minimal Prompt (morphs up & shrinks on submit) */}
          <div
            ref={(el) => {
              if (el) (el as HTMLElement & { inert: boolean }).inert = !isPromptActive;
            }}
            data-testid="prompt-layer"
            data-stage-active={String(isPromptActive)}
            aria-hidden={!isPromptActive}
            className={`stage-layer prompt-layer ${
              isPromptActive ? "is-prompt-active" : "is-prompt-minimized"
            }`}
          >
            <PromptComposer mode="fullscreen" {...sharedComposerProps} />
          </div>

          {/* Layer 2: Results Stage (morphs up & scales in from below) */}
          <div
            ref={(el) => {
              if (el) (el as HTMLElement & { inert: boolean }).inert = isPromptActive;
            }}
            data-testid="results-layer"
            data-stage-active={String(!isPromptActive)}
            aria-hidden={isPromptActive}
            className={`stage-layer results-layer ${
              !isPromptActive ? "is-results-active" : "is-results-hidden"
            }`}
          >
            <PromptComposer mode="collapsed" {...sharedComposerProps} />

            {errorMessage ? (
              <div className="error-banner" role="alert">
                <p>Không thể tải kết quả so sánh: {errorMessage}</p>
                <button type="button" className="primary-btn" onClick={handleRetry}>
                  Thử lại
                </button>
              </div>
            ) : isLoading ? (
              <div className="empty-stage">
                <div className="resp-title">Đang sinh và chấm điểm các mô hình RLHF...</div>
                <p className="resp-sub">
                  Vui lòng đợi giây lát (Live GPU mất 4–10s, Offline phản hồi tức thì).
                </p>
              </div>
            ) : (
              result && (
                <>
                  <StatusBanner
                    mode={result.mode}
                    statusBanner={result.status_banner}
                    matchedPrompt={result.matched_prompt}
                    matchedSampleId={result.matched_sample_id}
                    latencySec={result.latency_sec}
                  />

                  {resultLayout === "arc" ? (
                    <ArcSpotlightView
                      models={models}
                      result={result}
                      repetitionWarnPct={repetitionWarnPct}
                    />
                  ) : (
                    <ThreeColumnView
                      models={models}
                      result={result}
                      repetitionWarnPct={repetitionWarnPct}
                      showGammaSweep={includeGammaSweep}
                      onEnableGammaSweep={handleEnableGammaSweep}
                    />
                  )}
                </>
              )
            )}
          </div>
        </main>
      )}

      {activeTab === "metrics" && (
        <main className="metrics-scroll-pane">
          <MetricsDashboard />
        </main>
      )}

      {sampleDrawerOpen && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Kho 300 mẫu Benchmark"
          onClick={(e) => {
            if (e.target === e.currentTarget) setSampleDrawerOpen(false);
          }}
        >
          <div className="drawer-modal">
            <div className="drawer-header">
              <div>
                <div className="resp-title">Kho 300 mẫu Benchmark (Dolly-15k Test Set)</div>
                <div className="resp-sub">
                  Chọn bất kỳ mẫu nào để mở thẳng giao diện đối chiếu toàn bộ mô hình.
                </div>
              </div>
              <button
                type="button"
                className="secondary-btn"
                onClick={() => setSampleDrawerOpen(false)}
              >
                Đóng
              </button>
            </div>
            <BenchmarkExplorer
              compact
              onSelectSample={(id) => void handleSelectBenchmarkSample(id)}
            />
          </div>
        </div>
      )}

      {metricsModalOpen && result && (
        <PromptMetricsModal
          models={models}
          result={result}
          repetitionWarnPct={repetitionWarnPct}
          onClose={() => setMetricsModalOpen(false)}
        />
      )}

      <FloatingDock
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        modalConfigured={Boolean(config?.modal_configured)}
        theme={theme}
        onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
      />
    </div>
  );
};

export default App;
