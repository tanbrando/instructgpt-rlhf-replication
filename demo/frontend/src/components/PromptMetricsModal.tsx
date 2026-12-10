import React, { useEffect, useState } from "react";
import type { CompareResponse, ModelMetadata } from "../types/api";

interface PromptMetricsModalProps {
  models: ModelMetadata[];
  result: CompareResponse;
  repetitionWarnPct: number;
  onClose: () => void;
}

type MetricAxis = "tokens" | "rm" | "rep";

export const PromptMetricsModal: React.FC<PromptMetricsModalProps> = ({
  models,
  result,
  repetitionWarnPct,
  onClose,
}) => {
  const [axis, setAxis] = useState<MetricAxis>("tokens");
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const rows = models.filter((m) => m.key in result.outputs && result.outputs[m.key]?.available);

  interface ChartItem {
    key: string;
    label: string;
    value: number;
    display: string;
    tone: "ok" | "warn" | "forest";
    sub: string;
  }

  const items: ChartItem[] = [];
  if (result.reference_output) {
    const ref = result.reference_output;
    if (axis === "tokens") {
      items.push({
        key: "ref",
        label: "Reference (Dolly-15k)",
        value: ref.token_length,
        display: `${ref.token_length} tok`,
        tone: "forest",
        sub: "Chuẩn tham chiếu",
      });
    } else if (axis === "rm" && ref.rm_score !== null) {
      items.push({
        key: "ref",
        label: "Reference (Dolly-15k)",
        value: ref.rm_score,
        display: ref.rm_score.toFixed(4),
        tone: "forest",
        sub: "Chuẩn tham chiếu",
      });
    } else if (axis === "rep") {
      items.push({
        key: "ref",
        label: "Reference (Dolly-15k)",
        value: ref.repetition_4gram_pct,
        display: `${ref.repetition_4gram_pct.toFixed(1)}%`,
        tone: "ok",
        sub: "Chuẩn tham chiếu",
      });
    }
  }

  for (const m of rows) {
    const out = result.outputs[m.key];
    if (!out) continue;
    if (axis === "tokens") {
      items.push({
        key: m.key,
        label: m.label,
        value: out.token_length,
        display: `${out.token_length} tok`,
        tone: out.band_status === "in_band" ? "ok" : "warn",
        sub:
          out.band_status === "in_band"
            ? "Trong Soft Band [30, 90]"
            : out.band_status === "short"
              ? "Ngắn (<30)"
              : "Dài (>90)",
      });
    } else if (axis === "rm" && out.rm_score !== null) {
      items.push({
        key: m.key,
        label: m.label,
        value: out.rm_score,
        display: out.rm_score.toFixed(4),
        tone: m.is_hero ? "forest" : "ok",
        sub: `Tokens: ${out.token_length}`,
      });
    } else if (axis === "rep") {
      items.push({
        key: m.key,
        label: m.label,
        value: out.repetition_4gram_pct,
        display: `${out.repetition_4gram_pct.toFixed(1)}%`,
        tone: out.repetition_4gram_pct >= repetitionWarnPct ? "warn" : "ok",
        sub: out.repetition_4gram_pct >= repetitionWarnPct ? "Lặp cao" : "Ít lặp",
      });
    }
  }

  // Compute normalized bar width percentage [12%, 100%]
  const values = items.map((i) => i.value);
  const minVal = values.length ? Math.min(...values) : 0;
  const maxVal = values.length ? Math.max(...values) : 1;

  const getWidthPct = (val: number): number => {
    if (axis === "rm") {
      const span = Math.max(0.01, maxVal - minVal);
      return 22 + ((val - minVal) / span) * 78;
    }
    const ceiling = Math.max(1, maxVal);
    return Math.max(8, (val / ceiling) * 100);
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Biểu đồ so sánh chỉ số của prompt hiện tại"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="drawer-modal">
        <div className="drawer-header">
          <div>
            <div className="resp-title">Biểu đồ so sánh chỉ số — Prompt hiện tại</div>
            <div className="resp-sub">{result.matched_prompt}</div>
          </div>
          <button type="button" className="secondary-btn" onClick={onClose}>
            Đóng
          </button>
        </div>

        <div className="chart-axis-tabs" role="tablist" aria-label="Chọn chỉ số biểu đồ">
          <button
            type="button"
            role="tab"
            aria-selected={axis === "tokens"}
            className={`section-dot-btn ${axis === "tokens" ? "active" : ""}`}
            onClick={() => setAxis("tokens")}
          >
            Độ dài Token (Soft Band [30, 90])
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={axis === "rm"}
            className={`section-dot-btn ${axis === "rm" ? "active" : ""}`}
            onClick={() => setAxis("rm")}
          >
            Điểm Reward Model (↑)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={axis === "rep"}
            className={`section-dot-btn ${axis === "rep" ? "active" : ""}`}
            onClick={() => setAxis("rep")}
          >
            Tỷ lệ lặp 4-gram % (↓)
          </button>
        </div>

        <div className="bar-chart-list" data-testid="prompt-metrics-bar-chart">
          {items.map((item) => {
            const wPct = getWidthPct(item.value);
            const isHovered = hoveredKey === item.key;
            return (
              <div
                key={item.key}
                className={`bar-chart-row ${isHovered ? "is-hovered" : ""}`}
                onMouseEnter={() => setHoveredKey(item.key)}
                onMouseLeave={() => setHoveredKey(null)}
              >
                <div className="bar-chart-label">
                  <strong>{item.label}</strong>
                  <span className="bar-chart-sub">{item.sub}</span>
                </div>
                <div className="bar-chart-track">
                  <div
                    className={`bar-chart-fill tone-${item.tone}`}
                    style={{ width: `${wPct.toFixed(1)}%` }}
                  />
                </div>
                <div className="bar-chart-value">{item.display}</div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
