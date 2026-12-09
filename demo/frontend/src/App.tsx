import React, { useEffect, useState } from "react";
import { fetchConfig, fetchSampleById, postCompare } from "./api/client";
import { BenchmarkExplorer } from "./components/BenchmarkExplorer";
import { ComparisonStage } from "./components/ComparisonStage";
import { MetricsDashboard } from "./components/MetricsDashboard";
import { PromptComposer } from "./components/PromptComposer";
import { StatusBanner } from "./components/StatusBanner";
import { TopBar, type StudioTab } from "./components/TopBar";
import type { AppConfig, CompareResponse, PresetPrompt } from "./types/api";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<StudioTab>("compare");
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [instruction, setInstruction] = useState("");
  const [context, setContext] = useState("");
  const [maxNewTokens, setMaxNewTokens] = useState(128);
  const [temperature, setTemperature] = useState(0.6);
  const [forceOffline, setForceOffline] = useState(false);
  const [includeGammaSweep, setIncludeGammaSweep] = useState(false);
  const [showReference, setShowReference] = useState(false);

  const [result, setResult] = useState<CompareResponse | null>(null);
  const [lastSubmittedPrompt, setLastSubmittedPrompt] = useState("");
  const [lastSubmittedContext, setLastSubmittedContext] = useState("");
  const [lastAction, setLastAction] = useState<
    | { type: "compare"; instruction: string; context: string; overrideGamma?: boolean }
    | { type: "sample"; sampleId: string }
    | null
  >(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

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

  const runCompare = async (
    targetInstruction: string,
    targetContext: string,
    overrideGamma?: boolean
  ) => {
    const cleanInst = targetInstruction.trim();
    if (!cleanInst) return;
    setIsLoading(true);
    setErrorMessage(null);
    setLastSubmittedPrompt(cleanInst);
    setLastSubmittedContext(targetContext);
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
      setResult(res);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Lỗi không xác định khi gọi API.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleSelectPreset = (preset: PresetPrompt) => {
    setInstruction(preset.instruction);
    setContext(preset.context);
    void runCompare(preset.instruction, preset.context);
  };

  const handleSelectBenchmarkSample = async (sampleId: string) => {
    setActiveTab("compare");
    setIsLoading(true);
    setErrorMessage(null);
    setIncludeGammaSweep(true);
    setShowReference(true);
    setLastAction({ type: "sample", sampleId });
    try {
      const [, res] = await Promise.all([
        ensureConfigLoaded(),
        fetchSampleById(sampleId, true),
      ]);
      setResult(res);
      setInstruction(res.matched_prompt);
      setContext(res.matched_context);
      setLastSubmittedPrompt(res.matched_prompt);
      setLastSubmittedContext(res.matched_context);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Không thể tải mẫu benchmark.");
    } finally {
      setIsLoading(false);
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
    void runCompare(lastSubmittedPrompt || instruction, lastSubmittedContext || context);
  };

  const models = config?.models ?? [];
  const presets = config?.presets ?? [];
  const repetitionWarnPct = config?.repetition_warn_pct ?? 10.0;

  return (
    <div className="studio-shell">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        modalConfigured={Boolean(config?.modal_configured)}
      />

      {activeTab === "compare" && (
        <main>
          <PromptComposer
            presets={presets}
            instruction={instruction}
            context={context}
            maxNewTokens={maxNewTokens}
            temperature={temperature}
            forceOffline={forceOffline}
            includeGammaSweep={includeGammaSweep}
            showReference={showReference}
            isLoading={isLoading}
            onChangeInstruction={setInstruction}
            onChangeContext={setContext}
            onChangeMaxNewTokens={setMaxNewTokens}
            onChangeTemperature={setTemperature}
            onChangeForceOffline={setForceOffline}
            onChangeIncludeGammaSweep={setIncludeGammaSweep}
            onChangeShowReference={setShowReference}
            onSelectPreset={handleSelectPreset}
            onSubmit={() => void runCompare(instruction, context)}
          />

          {result && (
            <StatusBanner
              mode={result.mode}
              statusBanner={result.status_banner}
              matchedPrompt={result.matched_prompt}
              matchedSampleId={result.matched_sample_id}
              latencySec={result.latency_sec}
            />
          )}

          <ComparisonStage
            models={models}
            result={result}
            userPrompt={lastSubmittedPrompt}
            userContext={lastSubmittedContext}
            showGammaSweep={includeGammaSweep}
            showReference={showReference}
            repetitionWarnPct={repetitionWarnPct}
            isLoading={isLoading}
            errorMessage={errorMessage}
            onRetry={handleRetry}
          />
        </main>
      )}

      {activeTab === "samples" && (
        <main>
          <BenchmarkExplorer onSelectSample={(id) => void handleSelectBenchmarkSample(id)} />
        </main>
      )}

      {activeTab === "metrics" && (
        <main>
          <MetricsDashboard />
        </main>
      )}
    </div>
  );
};

export default App;
