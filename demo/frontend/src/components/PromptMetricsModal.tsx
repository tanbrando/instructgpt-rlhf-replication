import React, { useEffect, useState } from "react";
import type { CompareResponse, ModelMetadata } from "../types/api";

interface PromptMetricsModalProps {
  models: ModelMetadata[];
  result: CompareResponse;
  repetitionWarnPct: number;
  onClose: () => void;
}

interface GroupedBarItem {
  key: string;
  label: string;
  shortLabel: string;
  tokens: number;
  rm: number | null;
  rm2: number | null;
  rep: number;
  bandLabel: string;
}

export const PromptMetricsModal: React.FC<PromptMetricsModalProps> = ({
  models,
  result,
  repetitionWarnPct,
  onClose,
}) => {
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const rows = models.filter((m) => m.key in result.outputs && result.outputs[m.key]?.available);

  const items: GroupedBarItem[] = [];
  if (result.reference_output) {
    const ref = result.reference_output;
    items.push({
      key: "ref",
      label: "Reference (Dolly-15k)",
      shortLabel: "Ref",
      tokens: ref.token_length,
      rm: ref.rm_score,
      rm2: ref.rm2_score ?? null,
      rep: ref.repetition_4gram_pct,
      bandLabel: "Chuẩn tham chiếu",
    });
  }

  for (const m of rows) {
    const out = result.outputs[m.key];
    if (!out) continue;
    items.push({
      key: m.key,
      label: m.label,
      shortLabel: m.short_badge || m.label.split(" ")[0],
      tokens: out.token_length,
      rm: out.rm_score,
      rm2: out.rm2_score ?? null,
      rep: out.repetition_4gram_pct,
      bandLabel:
        out.band_status === "in_band"
          ? "Trong [30, 90]"
          : out.band_status === "short"
            ? "Ngắn (<30)"
            : "Dài (>90)",
    });
  }

  const maxTokens = Math.max(1, ...items.map((i) => i.tokens));
  const rmValues = items
    .map((i) => i.rm)
    .filter((v): v is number => v !== null && !Number.isNaN(v));
  const minRm = rmValues.length > 0 ? Math.min(...rmValues) : -5;
  const maxRm = rmValues.length > 0 ? Math.max(...rmValues) : 0;
  const rmSpan = Math.max(maxRm - minRm, 0.25);
  const maxRep = Math.max(10, ...items.map((i) => i.rep));

  const hoveredItem = items.find((i) => i.key === hoveredKey) ?? null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Biểu đồ so sánh chỉ số các mô hình cho prompt hiện tại"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="drawer-modal prompt-metrics-modal">
        <div className="drawer-header">
          <div>
            <h3>Biểu đồ so sánh chỉ số theo Prompt</h3>
            <p className="drawer-sub">
              {result.matched_prompt} (ngưỡng cảnh báo lặp: {repetitionWarnPct}%)
            </p>
          </div>
          <button type="button" className="secondary-btn" onClick={onClose}>
            Đóng
          </button>
        </div>

        <div className="grouped-legend" aria-label="Chú thích 3 cột chỉ số">
          <span className="legend-chip">
            <span className="legend-swatch swatch-tokens" />
            Tokens (0–{maxTokens})
          </span>
          <span className="legend-chip">
            <span className="legend-swatch swatch-rm" />
            RM Score (chuẩn hóa {minRm.toFixed(2)} → {maxRm.toFixed(2)})
          </span>
          <span className="legend-chip">
            <span className="legend-swatch swatch-rep" />
            Lặp 4-gram % (0–{maxRep.toFixed(0)}%)
          </span>
        </div>

        <div className="grouped-col-chart" data-testid="prompt-metrics-bar-chart">
          {items.map((item) => {
            const tokenPct = Math.max(8, (item.tokens / maxTokens) * 100);
            const rmPct =
              item.rm !== null
                ? Math.max(12, 16 + ((item.rm - minRm) / rmSpan) * 84)
                : 0;
            const repPct = Math.max(item.rep > 0 ? 10 : 4, (item.rep / maxRep) * 100);

            return (
              <div
                key={item.key}
                className={`grouped-col-item ${hoveredKey === item.key ? "is-hovered" : ""}`}
                onMouseEnter={() => setHoveredKey(item.key)}
                onMouseLeave={() => setHoveredKey(null)}
              >
                <div className="grouped-col-bars">
                  <div className="vbar-slot">
                    <span className="vbar-val">{item.tokens}</span>
                    <div
                      className="vbar-fill vbar-tokens"
                      style={{ height: `${tokenPct}%` }}
                      title={`${item.label} — Tokens: ${item.tokens}`}
                    />
                  </div>
                  <div className="vbar-slot">
                    <span className="vbar-val">
                      {item.rm !== null ? item.rm.toFixed(2) : "—"}
                    </span>
                    <div
                      className="vbar-fill vbar-rm"
                      style={{ height: `${rmPct}%` }}
                      title={`${item.label} — RM: ${item.rm !== null ? item.rm.toFixed(4) : "—"}`}
                    />
                  </div>
                  <div className="vbar-slot">
                    <span className="vbar-val">{item.rep.toFixed(0)}%</span>
                    <div
                      className="vbar-fill vbar-rep"
                      style={{ height: `${repPct}%` }}
                      title={`${item.label} — Lặp 4-gram: ${item.rep.toFixed(1)}%`}
                    />
                  </div>
                </div>
                <div className="grouped-col-label" title={item.label}>
                  {item.shortLabel}
                </div>
              </div>
            );
          })}
        </div>

        <div className="grouped-detail-bar">
          {hoveredItem ? (
            <>
              <strong>{hoveredItem.label}</strong>
              <span>Tokens: {hoveredItem.tokens} ({hoveredItem.bandLabel})</span>
              <span>RM1: {hoveredItem.rm !== null ? hoveredItem.rm.toFixed(4) : "—"}</span>
              {hoveredItem.rm2 !== null && <span>RM2: {hoveredItem.rm2.toFixed(4)}</span>}
              <span>Lặp 4-gram: {hoveredItem.rep.toFixed(1)}%</span>
            </>
          ) : (
            <span>Di chuột lên từng nhóm 3 cột để xem chi tiết thông số của mô hình.</span>
          )}
        </div>
      </div>
    </div>
  );
};
