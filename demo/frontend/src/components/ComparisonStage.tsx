import React from "react";
import type { CompareResponse, ModelMetadata } from "../types/api";
import { ModelCard } from "./ModelCard";

interface ComparisonStageProps {
  models: ModelMetadata[];
  result: CompareResponse | null;
  userPrompt: string;
  userContext: string;
  showGammaSweep: boolean;
  showReference: boolean;
  repetitionWarnPct: number;
  isLoading: boolean;
  errorMessage: string | null;
  onRetry: () => void;
}

export const ComparisonStage: React.FC<ComparisonStageProps> = ({
  models,
  result,
  userPrompt,
  userContext,
  showGammaSweep,
  showReference,
  repetitionWarnPct,
  isLoading,
  errorMessage,
  onRetry,
}) => {
  if (errorMessage) {
    return (
      <div className="error-banner" role="alert">
        <p>Không thể tải kết quả so sánh: {errorMessage}</p>
        <button type="button" className="primary-btn" onClick={onRetry}>
          Thử lại
        </button>
      </div>
    );
  }

  if (isLoading) {
    return (
      <div className="empty-stage">
        <div className="resp-title">Đang sinh và chấm điểm các mô hình RLHF...</div>
        <p className="brand-sub">
          Vui lòng đợi giây lát (chế độ Live GPU thường mất 4–10 giây, Offline phản hồi tức thì).
        </p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="empty-stage">
        <div className="resp-title">
          Chọn một gợi ý ở trên hoặc nhập câu hỏi tiếng Anh để bắt đầu so sánh
        </div>
        <p className="brand-sub">
          Hệ thống sẽ hiển thị song song câu trả lời, điểm Reward Model, độ dài token theo Soft
          Band [30, 90] và tỷ lệ lặp 4-gram (Rep %).
        </p>
      </div>
    );
  }

  const featuredModels = models.filter((m) => m.group === "featured");
  const baselineModels = models.filter((m) => m.group === "baseline");
  const gammaModels = models.filter((m) => m.group === "gamma_sweep");

  const displayPrompt = (userPrompt || result.matched_prompt || "").trim();
  const displayContext = (userContext || result.matched_context || "").trim();

  return (
    <section>
      <div className="user-turn">
        <div className="user-bubble">
          <div>{displayPrompt}</div>
          {displayContext && (
            <div className="user-context-box">
              <div className="context-label">Ngữ cảnh đính kèm</div>
              <div>{displayContext}</div>
            </div>
          )}
        </div>
      </div>

      {showReference && result.reference_output && (
        <div className="reference-box">
          <div className="reference-head">
            <span>Reference (Câu trả lời chuẩn Dolly-15k)</span>
            <div className="resp-metrics">
              {result.reference_output.rm_score !== null && (
                <span className="metric-pill pill-neutral">
                  RM {result.reference_output.rm_score.toFixed(4)}
                </span>
              )}
              <span className="metric-pill pill-ok">
                {result.reference_output.token_length} tokens
              </span>
              <span className="metric-pill pill-ok">
                Rep {result.reference_output.repetition_4gram_pct.toFixed(1)}%
              </span>
            </div>
          </div>
          <div className="resp-body">{result.reference_output.response}</div>
        </div>
      )}

      <div className="group-heading">
        Nhóm trọng tâm cải tiến: PPO-ptx, LC-PPO-ptx và PPO-ptx (RM_v2)
      </div>
      <div className="grid-three">
        {featuredModels.map((m) => (
          <ModelCard
            key={m.key}
            metadata={m}
            output={result.outputs[m.key]}
            repetitionWarnPct={repetitionWarnPct}
          />
        ))}
      </div>

      <div className="group-heading">Các mốc đối chứng: Base, SFT và PPO Pure</div>
      <div className="grid-three">
        {baselineModels.map((m) => (
          <ModelCard
            key={m.key}
            metadata={m}
            output={result.outputs[m.key]}
            repetitionWarnPct={repetitionWarnPct}
          />
        ))}
      </div>

      {showGammaSweep && gammaModels.length > 0 && (
        <>
          <div className="group-heading">
            Nhóm mở rộng γ-Sweep: PPO-ptx (γ = 0.01, 0.20, 0.50)
          </div>
          <div className="grid-three">
            {gammaModels.map((m) => (
              <ModelCard
                key={m.key}
                metadata={m}
                output={result.outputs[m.key]}
                repetitionWarnPct={repetitionWarnPct}
              />
            ))}
          </div>
        </>
      )}
    </section>
  );
};
