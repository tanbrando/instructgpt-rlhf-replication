import React, { useState } from "react";
import type { PresetPrompt } from "../types/api";

export type ResultLayoutMode = "arc" | "columns";

interface PromptComposerProps {
  mode: "fullscreen" | "collapsed";
  presets: PresetPrompt[];
  instruction: string;
  context: string;
  maxNewTokens: number;
  temperature: number;
  forceOffline: boolean;
  includeGammaSweep: boolean;
  isLoading: boolean;
  hasExistingResult: boolean;
  resultLayout: ResultLayoutMode;
  onChangeInstruction: (val: string) => void;
  onChangeContext: (val: string) => void;
  onChangeMaxNewTokens: (val: number) => void;
  onChangeTemperature: (val: number) => void;
  onChangeForceOffline: (val: boolean) => void;
  onChangeIncludeGammaSweep: (val: boolean) => void;
  onChangeResultLayout: (layout: ResultLayoutMode) => void;
  onSelectPreset: (preset: PresetPrompt) => void;
  onSubmit: () => void;
  onExpand: () => void;
  onReturnToResults: () => void;
  onOpenSamplePicker: () => void;
}

export const PromptComposer: React.FC<PromptComposerProps> = ({
  mode,
  presets,
  instruction,
  context,
  maxNewTokens,
  temperature,
  forceOffline,
  includeGammaSweep,
  isLoading,
  hasExistingResult,
  resultLayout,
  onChangeInstruction,
  onChangeContext,
  onChangeMaxNewTokens,
  onChangeTemperature,
  onChangeForceOffline,
  onChangeIncludeGammaSweep,
  onChangeResultLayout,
  onSelectPreset,
  onSubmit,
  onExpand,
  onReturnToResults,
  onOpenSamplePicker,
}) => {
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      if (instruction.trim() && !isLoading) {
        e.preventDefault();
        onSubmit();
      }
    }
  };

  const handleStageWheel = (e: React.WheelEvent<HTMLElement>) => {
    if (!hasExistingResult || advancedOpen || e.deltaY <= 24) return;
    const target = e.target as HTMLElement | null;
    if (
      target &&
      (target.tagName === "TEXTAREA" || target.closest("textarea")) &&
      target.scrollHeight > target.clientHeight + 2
    ) {
      return;
    }
    onReturnToResults();
  };

  if (mode === "collapsed") {
    return (
      <div className="collapsed-prompt-bar">
        <button
          type="button"
          className="collapsed-prompt-trigger"
          onClick={onExpand}
          title="Bấm để sửa hoặc nhập câu hỏi mới"
        >
          <span className="collapsed-prompt-text">
            {instruction.trim() || "Nhập câu hỏi mới..."}
          </span>
          <span className="collapsed-edit-hint">Đổi prompt</span>
        </button>

        <div className="layout-segmented" role="group" aria-label="Chế độ xem kết quả">
          <button
            type="button"
            className={`seg-btn ${resultLayout === "arc" ? "active" : ""}`}
            onClick={() => onChangeResultLayout("arc")}
          >
            Xem từng mô hình
          </button>
          <button
            type="button"
            className={`seg-btn ${resultLayout === "columns" ? "active" : ""}`}
            onClick={() => onChangeResultLayout("columns")}
          >
            Xem chung (3 ngăn)
          </button>
        </div>
      </div>
    );
  }

  return (
    <section
      className="prompt-fullscreen-stage"
      data-testid="prompt-fullscreen-stage"
      onWheel={handleStageWheel}
    >
      <div className="editorial-hero-stamp">
        <span className="editorial-num">01</span>
        <h1 className="editorial-hero-title">InstructGPT RLHF — So sánh Trực tiếp</h1>
      </div>

      <div className="composer-minimal-card">
        <textarea
          className="composer-textarea"
          rows={3}
          value={instruction}
          onChange={(e) => onChangeInstruction(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Nhập câu hỏi hoặc chỉ dẫn tiếng Anh, nhấn Enter để so sánh (Shift+Enter xuống dòng)..."
          aria-label="Câu hỏi hoặc chỉ dẫn"
        />

        <div className="composer-footer">
          <div className="composer-actions-left">
            <button
              type="button"
              className="secondary-btn"
              onClick={() => setAdvancedOpen((prev) => !prev)}
            >
              {advancedOpen ? "Ẩn tùy chọn" : "Tùy chọn"}
            </button>
            <button
              type="button"
              className="secondary-btn"
              onClick={onOpenSamplePicker}
            >
              Kho 300 mẫu
            </button>
          </div>

          <button
            type="button"
            className="primary-btn"
            disabled={isLoading || !instruction.trim()}
            onClick={onSubmit}
          >
            {isLoading ? "Đang so sánh..." : "So sánh mô hình"}
          </button>
        </div>

        {advancedOpen && (
          <div className="advanced-panel">
            <div>
              <label className="field-label" htmlFor="context-input">
                Ngữ cảnh phụ (Context cho Closed-QA / Summarization)
              </label>
              <textarea
                id="context-input"
                className="composer-textarea"
                rows={2}
                value={context}
                onChange={(e) => onChangeContext(e.target.value)}
                placeholder="Dán đoạn văn bản tham chiếu nếu cần..."
              />
            </div>

            <div className="advanced-grid">
              <div>
                <label className="field-label" htmlFor="max-tokens-range">
                  Max New Tokens: <strong>{maxNewTokens}</strong>
                </label>
                <input
                  id="max-tokens-range"
                  type="range"
                  className="range-input"
                  min={16}
                  max={256}
                  step={16}
                  value={maxNewTokens}
                  onChange={(e) => onChangeMaxNewTokens(Number(e.target.value))}
                />
              </div>

              <div>
                <label className="field-label" htmlFor="temperature-range">
                  Temperature: <strong>{temperature.toFixed(1)}</strong>
                </label>
                <input
                  id="temperature-range"
                  type="range"
                  className="range-input"
                  min={0}
                  max={1}
                  step={0.1}
                  value={temperature}
                  onChange={(e) => onChangeTemperature(Number(e.target.value))}
                />
              </div>
            </div>

            <div className="composer-actions-left">
              <label className="toggle-label">
                <input
                  type="checkbox"
                  checked={includeGammaSweep}
                  onChange={(e) => onChangeIncludeGammaSweep(e.target.checked)}
                />
                Kèm 3 mốc γ-Sweep (0.01 / 0.20 / 0.50)
              </label>
              <label className="toggle-label">
                <input
                  type="checkbox"
                  checked={forceOffline}
                  onChange={(e) => onChangeForceOffline(e.target.checked)}
                />
                Ép chạy Offline Fallback
              </label>
            </div>
          </div>
        )}
      </div>

      {presets.length > 0 && (
        <div className="chip-row">
          {presets.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="chip-btn"
              disabled={isLoading}
              onClick={() => onSelectPreset(preset)}
            >
              {preset.chip}
            </button>
          ))}
        </div>
      )}

      {hasExistingResult && (
        <button
          type="button"
          className="return-results-btn"
          onClick={onReturnToResults}
        >
          Quay lại kết quả ↓ (hoặc cuộn xuống)
        </button>
      )}
    </section>
  );
};
