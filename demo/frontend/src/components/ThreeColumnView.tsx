import React, { useEffect, useMemo, useRef, useState } from "react";
import type { CompareResponse, ModelMetadata } from "../types/api";
import { computeBestMetrics } from "../utils/bestMetrics";
import { ModelCard } from "./ModelCard";

interface ThreeColumnViewProps {
  models: ModelMetadata[];
  result: CompareResponse;
  repetitionWarnPct: number;
  showGammaSweep: boolean;
  onEnableGammaSweep: () => void;
}

const SECTION_COOLDOWN_MS = 220;
const SECTION_COUNT = 3;

function isInsideScrollableBody(target: EventTarget | null): boolean {
  let node = target as HTMLElement | null;
  while (node) {
    if (
      (node.classList?.contains("resp-body") || node.classList?.contains("reference-box")) &&
      node.scrollHeight > node.clientHeight + 2
    ) {
      return true;
    }
    node = node.parentElement;
  }
  return false;
}

export const ThreeColumnView: React.FC<ThreeColumnViewProps> = ({
  models,
  result,
  repetitionWarnPct,
  showGammaSweep,
  onEnableGammaSweep,
}) => {
  const [activeSection, setActiveSection] = useState(0);
  const [showRefPanel, setShowRefPanel] = useState(false);
  const [openingRef, setOpeningRef] = useState(false);
  const [closingRef, setClosingRef] = useState(false);
  const [focusedModelKey, setFocusedModelKey] = useState<string | null>(null);
  const [returningFromFocus, setReturningFromFocus] = useState(false);
  const shellRef = useRef<HTMLElement | null>(null);
  const lastWheelTsRef = useRef(0);
  const returnTimerRef = useRef<number | null>(null);
  const refAnimTimerRef = useRef<number | null>(null);

  const baselineModels = models.filter((m) => m.group === "baseline");
  const featuredModels = models.filter((m) => m.group === "featured");
  const gammaModels = models.filter((m) => m.group === "gamma_sweep");
  const hasGammaInResult = gammaModels.some((m) => m.key in result.outputs);
  const hasRef = Boolean(result.reference_output);
  const bestMetrics = useMemo(
    () => computeBestMetrics(result.outputs),
    [result.outputs]
  );

  const getBestFlags = (key: string) => ({
    rm1: bestMetrics.bestRm1Keys.has(key),
    rm2: bestMetrics.bestRm2Keys.has(key),
    length: bestMetrics.bestLengthKeys.has(key),
    rep: bestMetrics.bestRepKeys.has(key),
  });

  useEffect(() => {
    setFocusedModelKey(null);
    setReturningFromFocus(false);
    setOpeningRef(false);
    setClosingRef(false);
  }, [activeSection, result.matched_prompt]);

  useEffect(() => {
    return () => {
      if (returnTimerRef.current !== null) {
        window.clearTimeout(returnTimerRef.current);
      }
      if (refAnimTimerRef.current !== null) {
        window.clearTimeout(refAnimTimerRef.current);
      }
    };
  }, []);

  const toggleRefPanel = () => {
    if (refAnimTimerRef.current !== null) {
      window.clearTimeout(refAnimTimerRef.current);
    }
    if (showRefPanel) {
      setFocusedModelKey(null);
      setOpeningRef(false);
      setClosingRef(true);
      setShowRefPanel(false);
      refAnimTimerRef.current = window.setTimeout(() => {
        setClosingRef(false);
        refAnimTimerRef.current = null;
      }, 360);
    } else {
      setClosingRef(false);
      setOpeningRef(true);
      setShowRefPanel(true);
      refAnimTimerRef.current = window.setTimeout(() => {
        setOpeningRef(false);
        refAnimTimerRef.current = null;
      }, 420);
    }
  };

  const triggerReturnFromFocus = () => {
    setReturningFromFocus(true);
    setFocusedModelKey(null);
    if (returnTimerRef.current !== null) {
      window.clearTimeout(returnTimerRef.current);
    }
    returnTimerRef.current = window.setTimeout(() => {
      setReturningFromFocus(false);
      returnTimerRef.current = null;
    }, 450);
  };

  const stepSection = (delta: number) => {
    setActiveSection((prev) => {
      const next = prev + delta;
      if (next < 0) return 0;
      if (next >= SECTION_COUNT) return SECTION_COUNT - 1;
      return next;
    });
  };

  useEffect(() => {
    const el = shellRef.current;
    if (!el) return;
    const onNativeWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) < 12) return;
      if (isInsideScrollableBody(e.target)) return;
      e.preventDefault();
      const now = Date.now();
      if (now - lastWheelTsRef.current < SECTION_COOLDOWN_MS) return;
      lastWheelTsRef.current = now;
      stepSection(e.deltaY > 0 ? 1 : -1);
    };
    el.addEventListener("wheel", onNativeWheel, { passive: false });
    return () => el.removeEventListener("wheel", onNativeWheel);
  }, []);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      stepSection(1);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      stepSection(-1);
    }
  };

  const sectionState = (idx: number): "active" | "prev" | "next" => {
    if (idx === activeSection) return "active";
    return idx < activeSection ? "prev" : "next";
  };

  const sectionTabs = [
    { idx: 0, label: "01 Đối chứng" },
    { idx: 1, label: "02 Cải tiến" },
    { idx: 2, label: "03 Mở rộng" },
  ];

  const renderSectionHeader = (num: string, title: string) => (
    <header className="h-section-header">
      <div className="h-section-title-group">
        <span className="col-panel-num">{num}</span>
        <span className="col-panel-title">{title}</span>
      </div>
      <div className="h-section-dots" role="tablist" aria-label="Chuyển ngăn so sánh">
        {sectionTabs.map((tab) => (
          <button
            key={tab.idx}
            type="button"
            role="tab"
            aria-selected={activeSection === tab.idx}
            className={`section-dot-btn ${activeSection === tab.idx ? "active" : ""}`}
            onClick={() => setActiveSection(tab.idx)}
          >
            {tab.label}
          </button>
        ))}
      </div>
    </header>
  );

  const renderReferencePanel = (isSideBySide: boolean) => {
    if (!result.reference_output) return null;
    const wideAnimClass = returningFromFocus
      ? "is-returning-focus"
      : closingRef
        ? "is-closing-ref"
        : openingRef
          ? "is-opening-ref"
          : "";
    return (
      <div
        className={`reference-box ${
          isSideBySide
            ? "reference-box-col focus-right-ref"
            : `reference-box-wide ${wideAnimClass}`
        }`}
      >
        <div className="reference-head">
          <span>Reference (Dolly-15k)</span>
          <div className="resp-metrics">
            {result.reference_output.rm_score !== null && (
              <span className="metric-pill pill-neutral">
                RM1 {result.reference_output.rm_score.toFixed(4)}
              </span>
            )}
            {result.reference_output.rm2_score !== null &&
              result.reference_output.rm2_score !== undefined && (
                <span className="metric-pill pill-rm2">
                  RM2 {result.reference_output.rm2_score.toFixed(4)}
                </span>
              )}
            <span className="metric-pill pill-ok">
              {result.reference_output.token_length} tokens
            </span>
          </div>
        </div>
        <div className="resp-body">{result.reference_output.response}</div>
      </div>
    );
  };

  const renderSectionCards = (sectionModels: ModelMetadata[]) => {
    const focusedModel =
      showRefPanel && hasRef && focusedModelKey
        ? sectionModels.find((m) => m.key === focusedModelKey)
        : undefined;

    if (focusedModel) {
      return (
        <div className="two-col-focus-row">
          <div className="focus-left-slot">
            <ModelCard
              key={focusedModel.key}
              metadata={focusedModel}
              output={result.outputs[focusedModel.key]}
              repetitionWarnPct={repetitionWarnPct}
              bestFlags={getBestFlags(focusedModel.key)}
              focusAction={{
                isFocused: true,
                onToggleFocus: triggerReturnFromFocus,
              }}
            />
          </div>
          {renderReferencePanel(true)}
        </div>
      );
    }

    return (
      <>
        <div
          className={`h-section-cards-row ${
            hasRef && showRefPanel ? "has-ref-open" : ""
          } ${returningFromFocus ? "is-returning-focus" : ""}`}
        >
          {sectionModels.map((m) => (
            <ModelCard
              key={m.key}
              metadata={m}
              output={result.outputs[m.key]}
              repetitionWarnPct={repetitionWarnPct}
              bestFlags={getBestFlags(m.key)}
              focusAction={
                showRefPanel && hasRef
                  ? {
                      isFocused: false,
                      onToggleFocus: () => {
                        setOpeningRef(false);
                        setClosingRef(false);
                        setReturningFromFocus(false);
                        setFocusedModelKey(m.key);
                      },
                    }
                  : undefined
              }
            />
          ))}
        </div>

        {hasRef && (showRefPanel || closingRef) && renderReferencePanel(false)}
      </>
    );
  };

  const canShowFloatRef =
    hasRef && (activeSection !== 2 || (showGammaSweep && hasGammaInResult));

  return (
    <section
      ref={shellRef}
      className="h-sections-shell"
      data-testid="h-sections-shell"
      tabIndex={0}
      aria-label="So sánh chung 3 ngăn ngang"
      onKeyDown={handleKeyDown}
    >
      {/* Horizontal Section 01: Baseline */}
      <div
        ref={(el) => {
          if (el) (el as HTMLElement & { inert: boolean }).inert = activeSection !== 0;
        }}
        className="h-section-slide"
        data-testid="h-section-0"
        data-section-state={sectionState(0)}
        aria-hidden={activeSection !== 0}
      >
        {renderSectionHeader("01", "Đối chứng (Baseline)")}
        {renderSectionCards(baselineModels)}
      </div>

      {/* Horizontal Section 02: Core Improvements */}
      <div
        ref={(el) => {
          if (el) (el as HTMLElement & { inert: boolean }).inert = activeSection !== 1;
        }}
        className="h-section-slide"
        data-testid="h-section-1"
        data-section-state={sectionState(1)}
        aria-hidden={activeSection !== 1}
      >
        {renderSectionHeader("02", "Cải tiến Chính (PPO-ptx / LC / RM_v2)")}
        {renderSectionCards(featuredModels)}
      </div>

      {/* Horizontal Section 03: Extended Gamma Sweep (no inline Reference) */}
      <div
        ref={(el) => {
          if (el) (el as HTMLElement & { inert: boolean }).inert = activeSection !== 2;
        }}
        className="h-section-slide"
        data-testid="h-section-2"
        data-section-state={sectionState(2)}
        aria-hidden={activeSection !== 2}
      >
        {renderSectionHeader("03", "Mở rộng (γ-Sweep)")}

        {showGammaSweep && hasGammaInResult ? (
          renderSectionCards(gammaModels)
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

      {canShowFloatRef && (
        <button
          type="button"
          className={`ref-float-btn ${showRefPanel ? "is-active-ref" : ""}`}
          onClick={toggleRefPanel}
        >
          {showRefPanel ? "Ẩn Reference" : "Hiện Reference"}
        </button>
      )}
    </section>
  );
};
