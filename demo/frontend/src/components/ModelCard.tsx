import React, { useEffect, useRef, useState } from "react";
import type { ModelMetadata, ModelOutput } from "../types/api";
import { HighlightedResponse } from "./HighlightedResponse";

interface ModelCardProps {
  metadata: ModelMetadata;
  output?: ModelOutput;
  repetitionWarnPct: number;
  bestFlags?: {
    rm1?: boolean;
    rm2?: boolean;
    length?: boolean;
    rep?: boolean;
  };
  focusAction?: {
    isFocused: boolean;
    onToggleFocus: () => void;
  };
}

export const ModelCard: React.FC<ModelCardProps> = ({
  metadata,
  output,
  repetitionWarnPct,
  bestFlags,
  focusAction,
}) => {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const isAvailable = Boolean(output?.available);
  const rmStr =
    output?.rm_score !== null && output?.rm_score !== undefined
      ? `${output.rm_score >= 0 ? "+" : ""}${output.rm_score.toFixed(4)}`
      : "N/A";
  const rm2Str =
    output?.rm2_score !== null && output?.rm2_score !== undefined
      ? `${output.rm2_score >= 0 ? "+" : ""}${output.rm2_score.toFixed(4)}`
      : null;

  let bandText = "—";
  let bandCls = "pill-neutral";
  if (isAvailable && output) {
    if (output.band_status === "in_band") {
      bandText = `${output.token_length} tokens · trong [30, 90]`;
      bandCls = "pill-ok";
    } else if (output.band_status === "short") {
      bandText = `${output.token_length} tokens · ngắn (<30)`;
      bandCls = "pill-warn";
    } else {
      bandText = `${output.token_length} tokens · dài (>90)`;
      bandCls = "pill-warn";
    }
  }

  const repVal = output?.repetition_4gram_pct ?? 0;
  const repCls = repVal >= repetitionWarnPct ? "pill-warn" : "pill-ok";

  const handleCopy = async () => {
    if (!output?.response || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(output.response);
      setCopied(true);
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Ignore clipboard permission errors
    }
  };

  return (
    <article
      className={`resp-card ${metadata.is_hero ? "resp-card-hero" : ""} ${
        !isAvailable ? "resp-card-unavailable" : ""
      }`}
    >
      <header className="resp-head">
        <div className="resp-identity-row">
          <div className="resp-identity">
            <span className={`avatar-badge ${metadata.is_hero ? "avatar-hero" : ""}`}>
              {metadata.short_badge}
            </span>
            <div>
              <div className="resp-title">{metadata.label}</div>
              <div className="resp-sub">{metadata.subtitle}</div>
            </div>
          </div>

          <div className="card-header-actions">
            {focusAction && isAvailable && (
              <button
                type="button"
                className={`copy-btn ${focusAction.isFocused ? "is-reverse" : ""}`}
                onClick={focusAction.onToggleFocus}
                aria-label={
                  focusAction.isFocused
                    ? "Hiện lại cả 3 mô hình"
                    : "So sánh với Reference"
                }
                title={
                  focusAction.isFocused
                    ? "Hiện lại cả 3 mô hình"
                    : "Thu gọn để so sánh 2 cột với Reference"
                }
              >
                {focusAction.isFocused ? "↩ 3 mô hình" : "⇄ So với Ref"}
              </button>
            )}

            {isAvailable && (
              <button type="button" className="copy-btn" onClick={handleCopy}>
                {copied ? "Đã chép" : "Chép"}
              </button>
            )}
          </div>
        </div>

        <div className="resp-metrics">
          {isAvailable ? (
            <>
              <span
                className={`metric-pill pill-neutral ${bestFlags?.rm1 ? "is-best-metric" : ""}`}
                data-best-metric={bestFlags?.rm1 ? "true" : undefined}
                title={bestFlags?.rm1 ? "RM1 cao nhất trong các mô hình" : undefined}
              >
                {bestFlags?.rm1 ? "★ " : ""}RM1 {rmStr}
              </span>
              {rm2Str !== null && (
                <span
                  className={`metric-pill pill-rm2 ${bestFlags?.rm2 ? "is-best-metric" : ""}`}
                  data-best-metric={bestFlags?.rm2 ? "true" : undefined}
                  title={bestFlags?.rm2 ? "RM2 cao nhất trong các mô hình" : undefined}
                >
                  {bestFlags?.rm2 ? "★ " : ""}RM2 {rm2Str}
                </span>
              )}
              <span
                className={`metric-pill ${bandCls} ${bestFlags?.length ? "is-best-metric" : ""}`}
                data-best-metric={bestFlags?.length ? "true" : undefined}
                title={bestFlags?.length ? "Độ dài tối ưu nhất trong Soft Band [30, 90]" : undefined}
              >
                {bestFlags?.length ? "★ " : ""}{bandText}
              </span>
              <span
                className={`metric-pill ${repCls} ${bestFlags?.rep ? "is-best-metric" : ""}`}
                data-best-metric={bestFlags?.rep ? "true" : undefined}
                title={bestFlags?.rep ? "Tỷ lệ lặp 4-gram thấp nhất" : undefined}
              >
                {bestFlags?.rep ? "★ " : ""}Rep {repVal.toFixed(1)}%
              </span>
            </>
          ) : (
            <span className="metric-pill pill-warn">
              Chưa có dữ liệu Offline/Live
            </span>
          )}
        </div>
      </header>

      <div className="resp-body">
        {isAvailable && output ? (
          <HighlightedResponse text={output.response} />
        ) : (
          "Mô hình này chưa có phản hồi trong nguồn dữ liệu hiện tại (sẽ tự hiển thị khi cập nhật CSV hoặc Modal Live)."
        )}
      </div>
    </article>
  );
};
