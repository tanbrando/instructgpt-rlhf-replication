import React from "react";
import type { CompareResponse, ModelMetadata } from "../types/api";
import { ModelCard } from "./ModelCard";

interface ThreeColumnViewProps {
  models: ModelMetadata[];
  result: CompareResponse;
  repetitionWarnPct: number;
  showGammaSweep: boolean;
  onEnableGammaSweep: () => void;
}

export const ThreeColumnView: React.FC<ThreeColumnViewProps> = ({
  models,
  result,
  repetitionWarnPct,
  showGammaSweep,
  onEnableGammaSweep,
}) => {
  const baselineModels = models.filter((m) => m.group === "baseline");
  const featuredModels = models.filter((m) => m.group === "featured");
  const gammaModels = models.filter((m) => m.group === "gamma_sweep");
  const hasGammaInResult = gammaModels.some((m) => m.key in result.outputs);

  return (
    <section className="three-col-grid" aria-label="So sánh chung 3 ngăn">
      {/* Panel 01: Baseline Controls */}
      <div className="col-panel">
        <header className="col-panel-header">
          <span className="col-panel-title">Đối chứng (Baseline)</span>
          <span className="col-panel-num">01</span>
        </header>
        {baselineModels.map((m) => (
          <ModelCard
            key={m.key}
            metadata={m}
            output={result.outputs[m.key]}
            repetitionWarnPct={repetitionWarnPct}
          />
        ))}
      </div>

      {/* Panel 02: Core Improvements */}
      <div className="col-panel">
        <header className="col-panel-header">
          <span className="col-panel-title">Cải tiến Chính (PPO-ptx / LC / RM_v2)</span>
          <span className="col-panel-num">02</span>
        </header>
        {featuredModels.map((m) => (
          <ModelCard
            key={m.key}
            metadata={m}
            output={result.outputs[m.key]}
            repetitionWarnPct={repetitionWarnPct}
          />
        ))}
      </div>

      {/* Panel 03: Extended Gamma Sweep + Reference */}
      <div className="col-panel">
        <header className="col-panel-header">
          <span className="col-panel-title">Mở rộng &amp; Tham chiếu</span>
          <span className="col-panel-num">03</span>
        </header>

        {result.reference_output && (
          <div className="reference-box">
            <div className="reference-head">
              <span>Reference (Dolly-15k)</span>
              <span className="metric-pill pill-ok">
                {result.reference_output.token_length} tokens
              </span>
            </div>
            <div className="resp-body">{result.reference_output.response}</div>
          </div>
        )}

        {showGammaSweep && hasGammaInResult ? (
          gammaModels.map((m) => (
            <ModelCard
              key={m.key}
              metadata={m}
              output={result.outputs[m.key]}
              repetitionWarnPct={repetitionWarnPct}
            />
          ))
        ) : (
          <div className="resp-card">
            <div className="resp-title">Nhóm γ-Sweep (0.01 / 0.20 / 0.50)</div>
            <div className="resp-sub">
              Bật để tải thêm 3 mốc khảo sát hệ số trộn tiền huấn luyện PTX trên tập 300 mẫu.
            </div>
            <div>
              <button
                type="button"
                className="secondary-btn"
                onClick={onEnableGammaSweep}
              >
                Hiện thêm 3 mốc γ-Sweep
              </button>
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
