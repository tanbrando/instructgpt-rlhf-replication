import React, { useEffect, useMemo, useRef, useState } from "react";
import type { CompareResponse, ModelMetadata, ModelOutput } from "../types/api";

interface ArcSpotlightViewProps {
  models: ModelMetadata[];
  result: CompareResponse;
  repetitionWarnPct: number;
}

const WHEEL_COOLDOWN_MS = 120;

function buildQuickInsight(output: ModelOutput | undefined, warnPct: number): string {
  if (!output || !output.available) {
    return "Chưa có dữ liệu phản hồi cho mô hình này trong nguồn hiện tại.";
  }
  const parts: string[] = [];
  if (output.band_status === "in_band") {
    parts.push(`Độ dài gọn trong Soft Band [30, 90] (${output.token_length} tokens)`);
  } else if (output.band_status === "short") {
    parts.push(`Cảnh báo ngắn / sụp độ dài (${output.token_length} < 30 tokens)`);
  } else {
    parts.push(`Phản hồi dài vượt ngưỡng 90 tokens (${output.token_length} tokens)`);
  }

  if (output.repetition_4gram_pct >= warnPct) {
    parts.push(`Tỷ lệ lặp 4-gram cao (${output.repetition_4gram_pct.toFixed(1)}%)`);
  } else {
    parts.push(`Ít lặp câu (Rep ${output.repetition_4gram_pct.toFixed(1)}%)`);
  }
  return parts.join(" · ");
}

export const ArcSpotlightView: React.FC<ArcSpotlightViewProps> = ({
  models,
  result,
  repetitionWarnPct,
}) => {
  const displayModels = useMemo(() => {
    const present = models.filter((m) => m.key in result.outputs);
    return present.length > 0 ? present : models;
  }, [models, result.outputs]);

  const initialIdx = useMemo(() => {
    const heroIdx = displayModels.findIndex(
      (m) => m.is_hero && result.outputs[m.key]?.available
    );
    if (heroIdx !== -1) return heroIdx;
    const firstAvail = displayModels.findIndex((m) => result.outputs[m.key]?.available);
    return firstAvail !== -1 ? firstAvail : 0;
  }, [displayModels, result.outputs]);

  const [selectedIdx, setSelectedIdx] = useState(initialIdx);
  const [copied, setCopied] = useState(false);
  const railRef = useRef<HTMLDivElement | null>(null);
  const lastWheelTsRef = useRef(0);
  const copyTimerRef = useRef<number | null>(null);
  const modelCountRef = useRef(displayModels.length);
  modelCountRef.current = displayModels.length;

  useEffect(() => {
    setSelectedIdx((prev) =>
      prev >= 0 && prev < displayModels.length ? prev : initialIdx
    );
  }, [displayModels.length, initialIdx]);

  useEffect(() => {
    const el = railRef.current;
    if (!el) return;
    const onNativeWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) < 8) return;
      e.preventDefault();
      const now = Date.now();
      if (now - lastWheelTsRef.current < WHEEL_COOLDOWN_MS) return;
      lastWheelTsRef.current = now;
      const delta = e.deltaY > 0 ? 1 : -1;
      setSelectedIdx((prev) => {
        const next = prev + delta;
        if (next < 0) return 0;
        if (next >= modelCountRef.current) return modelCountRef.current - 1;
        return next;
      });
    };
    el.addEventListener("wheel", onNativeWheel, { passive: false });
    return () => el.removeEventListener("wheel", onNativeWheel);
  }, []);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  if (displayModels.length === 0) {
    return (
      <div className="empty-stage">
        Chưa có cấu hình danh sách mô hình để hiển thị.
      </div>
    );
  }

  const safeIdx = Math.max(0, Math.min(selectedIdx, displayModels.length - 1));
  const activeModel = displayModels[safeIdx];
  const activeOutput = result.outputs[activeModel.key];
  const isAvailable = Boolean(activeOutput?.available);

  const stepSelection = (delta: number) => {
    setSelectedIdx((prev) => {
      const next = prev + delta;
      if (next < 0) return 0;
      if (next >= displayModels.length) return displayModels.length - 1;
      return next;
    });
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      stepSelection(1);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      stepSelection(-1);
    }
  };

  const handleCopy = async () => {
    if (!activeOutput?.response || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(activeOutput.response);
      setCopied(true);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Ignore clipboard permission errors
    }
  };

  const rmStr =
    activeOutput?.rm_score !== null && activeOutput?.rm_score !== undefined
      ? `${activeOutput.rm_score >= 0 ? "+" : ""}${activeOutput.rm_score.toFixed(4)}`
      : "N/A";

  const bandCls =
    activeOutput?.band_status === "in_band" ? "pill-ok" : "pill-warn";
  const bandLabel =
    activeOutput?.band_status === "in_band"
      ? `${activeOutput.token_length} tokens · trong [30, 90]`
      : activeOutput?.band_status === "short"
        ? `${activeOutput.token_length} tokens · ngắn (<30)`
        : `${activeOutput?.token_length ?? 0} tokens · dài (>90)`;

  const repVal = activeOutput?.repetition_4gram_pct ?? 0;
  const repCls = repVal >= repetitionWarnPct ? "pill-warn" : "pill-ok";

  return (
    <section className="arc-stage">
      {/* Left: Focused Editorial Spotlight Card */}
      <article className={`spotlight-card ${activeModel.is_hero ? "is-hero" : ""}`}>
        <header className="spotlight-top-meta">
          <div className="resp-identity">
            <span className="spotlight-index">
              {String(safeIdx + 1).padStart(2, "0")}
            </span>
            <div>
              <div className="spotlight-title">{activeModel.label}</div>
              <div className="spotlight-sub">{activeModel.subtitle}</div>
            </div>
          </div>

          {isAvailable && (
            <button type="button" className="copy-btn" onClick={handleCopy}>
              {copied ? "Đã chép" : "Chép"}
            </button>
          )}
        </header>

        <div className="resp-metrics">
          {isAvailable ? (
            <>
              <span className="metric-pill pill-neutral">RM {rmStr}</span>
              <span className={`metric-pill ${bandCls}`}>{bandLabel}</span>
              <span className={`metric-pill ${repCls}`}>
                Rep {repVal.toFixed(1)}%
              </span>
            </>
          ) : (
            <span className="metric-pill pill-warn">
              Chưa có dữ liệu Offline/Live
            </span>
          )}
        </div>

        <div className="insight-strip">
          {buildQuickInsight(activeOutput, repetitionWarnPct)}
        </div>

        <div className="spotlight-body">
          {isAvailable
            ? activeOutput?.response
            : "Mô hình này chưa có phản hồi trong nguồn dữ liệu hiện tại (sẽ tự hiển thị khi cập nhật CSV hoặc Modal Live)."}
        </div>

        {result.reference_output && (
          <div className="reference-box">
            <div className="reference-head">
              <span>Reference (Câu trả lời chuẩn Dolly-15k)</span>
              <span className="metric-pill pill-ok">
                {result.reference_output.token_length} tokens
              </span>
            </div>
            <div className="resp-body">{result.reference_output.response}</div>
          </div>
        )}
      </article>

      {/* Right: Curved Vertical Arc Wheel Selector (inspired by Image 2) */}
      <div
        ref={railRef}
        className="arc-rail-wrap"
        data-testid="arc-rail"
        tabIndex={0}
        role="listbox"
        aria-label="Chọn mô hình theo cung tròn"
        onKeyDown={handleKeyDown}
      >
        <svg
          className="arc-curve-svg"
          viewBox="0 0 110 460"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <path
            d="M 10 10 Q 104 230 10 450"
            fill="none"
            stroke="#1d6b87"
            strokeWidth="1.5"
            strokeDasharray="3 5"
          />
        </svg>

        <div className="arc-items-list">
          {displayModels.map((model, idx) => {
            const offset = idx - safeIdx;
            const curveShiftX = Math.min(44, offset * offset * 8);
            const scale = offset === 0 ? 1.04 : Math.max(0.9, 1 - Math.abs(offset) * 0.03);
            const itemOut = result.outputs[model.key];
            const itemStat = itemOut?.available
              ? `${itemOut.token_length} tok · Rep ${itemOut.repetition_4gram_pct.toFixed(0)}%`
              : "Chưa có dữ liệu";

            return (
              <button
                key={model.key}
                type="button"
                role="option"
                aria-selected={idx === safeIdx}
                className={`arc-item-btn ${idx === safeIdx ? "is-active" : ""}`}
                style={{
                  transform: `translateX(${-curveShiftX}px) scale(${scale})`,
                }}
                onClick={() => setSelectedIdx(idx)}
              >
                <span className="arc-item-labels">
                  <span className="arc-item-name">{model.label}</span>
                  <span className="arc-item-stat">{itemStat}</span>
                </span>
                <span className="arc-item-badge">{model.short_badge}</span>
              </button>
            );
          })}
        </div>

        <div className="arc-scroll-hint">
          Lăn chuột · Bấm chọn · Phím ↑ / ↓ ({safeIdx + 1}/{displayModels.length})
        </div>
      </div>
    </section>
  );
};
