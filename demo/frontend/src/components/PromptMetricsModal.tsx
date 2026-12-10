import React, { useEffect } from "react";
import type { CompareResponse, ModelMetadata } from "../types/api";

interface PromptMetricsModalProps {
  models: ModelMetadata[];
  result: CompareResponse;
  repetitionWarnPct: number;
  onClose: () => void;
}

export const PromptMetricsModal: React.FC<PromptMetricsModalProps> = ({
  models,
  result,
  repetitionWarnPct,
  onClose,
}) => {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const rows = models.filter((m) => m.key in result.outputs);

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Bảng so sánh chỉ số của prompt hiện tại"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="drawer-modal">
        <div className="drawer-header">
          <div>
            <div className="resp-title">Bảng so sánh chỉ số — Prompt hiện tại</div>
            <div className="resp-sub">{result.matched_prompt}</div>
          </div>
          <button type="button" className="secondary-btn" onClick={onClose}>
            Đóng
          </button>
        </div>

        <div className="data-table-wrap" style={{ marginBottom: 0 }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Mô hình</th>
                <th className="num-col">RM Score</th>
                <th className="num-col">Tokens</th>
                <th>Soft Band [30, 90]</th>
                <th className="num-col">4-gram Rep (%)</th>
              </tr>
            </thead>
            <tbody>
              {result.reference_output && (
                <tr>
                  <td>
                    <strong>Reference (Dolly-15k)</strong>
                  </td>
                  <td className="num-col">
                    {result.reference_output.rm_score !== null
                      ? result.reference_output.rm_score.toFixed(4)
                      : "—"}
                  </td>
                  <td className="num-col">{result.reference_output.token_length}</td>
                  <td>
                    <span className="metric-pill pill-ok">Chuẩn tham chiếu</span>
                  </td>
                  <td className="num-col">
                    {result.reference_output.repetition_4gram_pct.toFixed(1)}%
                  </td>
                </tr>
              )}

              {rows.map((m) => {
                const out = result.outputs[m.key];
                const avail = Boolean(out?.available);
                const bandLabel = !avail
                  ? "Chưa có dữ liệu"
                  : out.band_status === "in_band"
                    ? "Đạt [30, 90]"
                    : out.band_status === "short"
                      ? "Ngắn (<30)"
                      : "Dài (>90)";
                const bandCls = !avail
                  ? "pill-neutral"
                  : out.band_status === "in_band"
                    ? "pill-ok"
                    : "pill-warn";
                const repCls =
                  avail && out.repetition_4gram_pct >= repetitionWarnPct
                    ? "pill-warn"
                    : "pill-ok";

                return (
                  <tr key={m.key}>
                    <td>
                      <strong>{m.label}</strong>
                    </td>
                    <td className="num-col">
                      {avail && out.rm_score !== null ? out.rm_score.toFixed(4) : "—"}
                    </td>
                    <td className="num-col">{avail ? out.token_length : "—"}</td>
                    <td>
                      <span className={`metric-pill ${bandCls}`}>{bandLabel}</span>
                    </td>
                    <td className="num-col">
                      {avail ? (
                        <span className={`metric-pill ${repCls}`}>
                          {out.repetition_4gram_pct.toFixed(1)}%
                        </span>
                      ) : (
                        "—"
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
