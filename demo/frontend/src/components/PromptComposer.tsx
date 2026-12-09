import React, { useState } from "react";
import type { PresetPrompt } from "../types/api";

interface PromptComposerProps {
  presets: PresetPrompt[];
  instruction: string;
  context: string;
  maxNewTokens: number;
  temperature: number;
  forceOffline: boolean;
  includeGammaSweep: boolean;
  showReference: boolean;
  isLoading: boolean;
  onChangeInstruction: (val: string) => void;
  onChangeContext: (val: string) => void;
  onChangeMaxNewTokens: (val: number) => void;
  onChangeTemperature: (val: number) => void;
  onChangeForceOffline: (val: boolean) => void;
  onChangeIncludeGammaSweep: (val: boolean) => void;
  onChangeShowReference: (val: boolean) => void;
  onSelectPreset: (preset: PresetPrompt) => void;
  onSubmit: () => void;
}

export const PromptComposer: React.FC<PromptComposerProps> = ({
  presets,
  instruction,
  context,
  maxNewTokens,
  temperature,
  forceOffline,
  includeGammaSweep,
  showReference,
  isLoading,
  onChangeInstruction,
  onChangeContext,
  onChangeMaxNewTokens,
  onChangeTemperature,
  onChangeForceOffline,
  onChangeIncludeGammaSweep,
  onChangeShowReference,
  onSelectPreset,
  onSubmit,
}) => {
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && instruction.trim() && !isLoading) {
      e.preventDefault();
      onSubmit();
    }
  };

  return (
    <section>
      <div className="hero-greeting">
        <h1>So sánh các giai đoạn căn chỉnh RLHF</h1>
        <p>
          Nhập câu hỏi tiếng Anh hoặc chọn nhanh gợi ý bên dưới để đối chiếu{" "}
          <strong>PPO-ptx</strong>, <strong>LC-PPO-ptx</strong>,{" "}
          <strong>PPO-ptx (RM_v2)</strong> cùng các mốc đối chứng{" "}
          <strong>Base / SFT / PPO Pure</strong> và nhóm <strong>γ-Sweep</strong>.
        </p>
      </div>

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

      <div className="composer-shell">
        <textarea
          className="composer-textarea"
          rows={3}
          value={instruction}
          onChange={(e) => onChangeInstruction(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Nhập câu hỏi hoặc chỉ dẫn tiếng Anh (Ctrl+Enter để gửi)..."
          aria-label="Câu hỏi hoặc chỉ dẫn"
        />

        <div className="composer-footer">
          <div className="composer-toggles">
            <button
              type="button"
              className="secondary-btn"
              onClick={() => setAdvancedOpen((prev) => !prev)}
            >
              {advancedOpen ? "Ẩn tùy chọn nâng cao" : "Tùy chọn nâng cao"}
            </button>

            <label className="toggle-label">
              <input
                type="checkbox"
                checked={includeGammaSweep}
                onChange={(e) => onChangeIncludeGammaSweep(e.target.checked)}
              />
              Hiện nhóm γ-Sweep (0.01 / 0.20 / 0.50)
            </label>

            <label className="toggle-label">
              <input
                type="checkbox"
                checked={showReference}
                onChange={(e) => onChangeShowReference(e.target.checked)}
              />
              Hiện Reference (Human)
            </label>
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
                rows={3}
                value={context}
                onChange={(e) => onChangeContext(e.target.value)}
                placeholder="Dán đoạn văn bản tham chiếu nếu là bài toán Closed-QA..."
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
                  Temperature: <strong>{temperature.toFixed(1)}</strong> (0.0 = Greedy)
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

            <label className="toggle-label">
              <input
                type="checkbox"
                checked={forceOffline}
                onChange={(e) => onChangeForceOffline(e.target.checked)}
              />
              Ép chạy Offline Fallback (không gọi Modal GPU)
            </label>
          </div>
        )}
      </div>
    </section>
  );
};
