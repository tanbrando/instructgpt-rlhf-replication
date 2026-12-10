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
  onOpenMetricsTable?: () => void;
  onSelectPreset: (preset: PresetPrompt) => void;
  onSubmit: () => void;
  onExpand: () => void;
  onReturnToResults: () => void;
  onOpenSamplePicker: () => void;
}

const IconPromptEdit: React.FC = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M12 20h9" />
    <path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4Z" />
  </svg>
);

const IconArcView: React.FC = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <rect x="3" y="5" width="11" height="14" rx="2.5" />
    <path d="M18 5c2.2 4 2.2 10 0 14" />
    <circle cx="19.5" cy="12" r="1.5" fill="currentColor" />
  </svg>
);

const IconThreeSections: React.FC = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <rect x="3" y="4" width="18" height="4" rx="1.5" />
    <rect x="3" y="10" width="18" height="4" rx="1.5" />
    <rect x="3" y="16" width="18" height="4" rx="1.5" />
  </svg>
);

const IconMetricsTable: React.FC = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <rect x="3" y="4" width="18" height="16" rx="2" />
    <path d="M3 10h18" />
    <path d="M9 4v16" />
  </svg>
);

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
  onOpenMetricsTable,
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
        <div className="collapsed-prompt-left">
          <button
            type="button"
            className="icon-btn"
            onClick={onExpand}
            aria-label="Nhập lại prompt"
            title="Nhập lại prompt"
          >
            <IconPromptEdit />
          </button>
          <button
            type="button"
            className="collapsed-prompt-trigger"
            onClick={onExpand}
            title="Bấm để sửa hoặc nhập câu hỏi mới"
          >
            <span className="collapsed-prompt-text">
              {instruction.trim() || "Nhập câu hỏi mới..."}
            </span>
          </button>
        </div>

        <div className="layout-segmented" role="group" aria-label="Chế độ xem kết quả">
          <button
            type="button"
            className={`icon-btn ${resultLayout === "arc" ? "active" : ""}`}
            onClick={() => onChangeResultLayout("arc")}
            aria-label="Xem từng mô hình"
            title="Xem từng mô hình"
          >
            <IconArcView />
          </button>
          <button
            type="button"
            className={`icon-btn ${resultLayout === "columns" ? "active" : ""}`}
            onClick={() => onChangeResultLayout("columns")}
            aria-label="Xem chung 3 ngăn"
            title="Xem chung 3 ngăn"
          >
            <IconThreeSections />
          </button>
          {onOpenMetricsTable && (
            <button
              type="button"
              className="icon-btn"
              onClick={onOpenMetricsTable}
              aria-label="Bảng so sánh chỉ số"
              title="Bảng so sánh chỉ số"
            >
              <IconMetricsTable />
            </button>
          )}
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
