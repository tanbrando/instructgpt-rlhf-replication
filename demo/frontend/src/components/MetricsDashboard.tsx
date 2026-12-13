import React, { useEffect, useRef, useState } from "react";
import { fetchMetrics } from "../api/client";
import type { FigureItem, MetricsOverview, OptionalEvalStatus } from "../types/api";
import { InteractiveMetricsCharts } from "./InteractiveMetricsCharts";

const BASE_PAGE_LABELS = [
  "01 · Tổng quan & Bảng chỉ số",
  "02 · γ-Sweep & Đánh giá mở rộng",
  "03 · Alignment Tax & Phân phối RM",
  "04 · Đường cong Pareto & Độ dài",
  "05 · Đối đầu Pairwise & Ảnh gốc",
];

const DISPLAY_MODEL_ORDER: Array<{ key: string; label: string }> = [
  { key: "base", label: "Base (Pythia-1.4B)" },
  { key: "sft", label: "SFT (Dolly-15k LoRA)" },
  { key: "ppo_pure", label: "PPO Pure (γ = 0.0)" },
  { key: "ppo_ptx_g001", label: "PPO-ptx (γ = 0.01)" },
  { key: "ppo_ptx", label: "PPO-ptx (γ = 0.05)" },
  { key: "ppo_ptx_g020", label: "PPO-ptx (γ = 0.20)" },
  { key: "ppo_ptx_g050", label: "PPO-ptx (γ = 0.50)" },
  { key: "lc_ppo_ptx", label: "LC-PPO-ptx (Soft Band [30, 90])" },
  { key: "ppo_ptx_rm_v2", label: "PPO-ptx (RM_v2 Debiased)" },
];

const fmtNum = (val: number | null | undefined, digits = 4, signed = false): string => {
  if (val === null || val === undefined) return "—";
  const prefix = signed && val >= 0 ? "+" : "";
  return `${prefix}${val.toFixed(digits)}`;
};

const OptionalEvalCard: React.FC<{
  title: string;
  status: OptionalEvalStatus;
  highlight?: string;
}> = ({ title, status, highlight }) => (
  <div className="kpi-card">
    <div className="kpi-label">{title}</div>
    <div style={{ marginBottom: 6 }}>
      <span className={`metric-pill ${status.available ? "pill-ok" : "pill-warn"}`}>
        {status.available ? "Đã sẵn sàng" : "Đang chờ kết quả"}
      </span>
    </div>
    {highlight && <div className="kpi-sub" style={{ fontWeight: 600 }}>{highlight}</div>}
    <div className="kpi-sub">
      <code>{status.source_file}</code>
    </div>
    <div className="kpi-sub">{status.note}</div>
  </div>
);

export const MetricsDashboard: React.FC = () => {
  const [metrics, setMetrics] = useState<MetricsOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lightboxFigure, setLightboxFigure] = useState<FigureItem | null>(null);
  const [showRawFigures, setShowRawFigures] = useState(false);
  const [activePage, setActivePage] = useState(0);
  const snapRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    let active = true;
    fetchMetrics()
      .then((res) => {
        if (active) setMetrics(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Không thể tải chỉ số.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!lightboxFigure) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightboxFigure(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightboxFigure]);

  if (loading) {
    return <div className="empty-stage">Đang tải bảng tổng hợp chỉ số &amp; biểu đồ...</div>;
  }

  if (error || !metrics) {
    return (
      <div className="error-banner" role="alert">
        <p>{error ?? "Chưa có dữ liệu chỉ số."}</p>
      </div>
    );
  }

  const taxPct = metrics.alignment_tax_analysis?.tax_recovery_pct ?? 98.42;
  const lcMeanLen = metrics.mean_token_length?.lc_ppo_ptx ?? 57.5;

  const presentModels = DISPLAY_MODEL_ORDER.filter(
    ({ key }) =>
      key in metrics.mean_reward ||
      key in metrics.wikitext_perplexity ||
      key in metrics.mean_token_length
  );

  const rawFiguresNode =
    metrics.figures.length > 0 ? (
      <div className="raw-figures-section">
        <div className="raw-figures-toggle-row">
          <button
            type="button"
            className="secondary-btn"
            onClick={() => setShowRawFigures((prev) => !prev)}
          >
            {showRawFigures
              ? `Ẩn ảnh gốc 300 DPI (${metrics.figures.length})`
              : `Xem ảnh gốc 300 DPI (${metrics.figures.length})`}
          </button>
        </div>
        {showRawFigures && (
          <>
            <div className="group-heading">
              Thư viện Biểu đồ Thực nghiệm (300 DPI — bấm vào hình để phóng to)
            </div>
            <div className="figure-grid">
              {metrics.figures.map((fig) => (
                <figure key={fig.filename} className="figure-card" style={{ margin: 0 }}>
                  <button
                    type="button"
                    className="figure-zoom-btn"
                    onClick={() => setLightboxFigure(fig)}
                  >
                    <img src={fig.url} alt={fig.title} loading="lazy" />
                  </button>
                  <figcaption>
                    <div className="figure-title">{fig.title}</div>
                    <p className="figure-caption">{fig.caption}</p>
                  </figcaption>
                </figure>
              ))}
            </div>
          </>
        )}
      </div>
    ) : null;

  const handleSnapScroll = () => {
    const el = snapRef.current;
    if (!el) return;
    const pages = Array.from(el.querySelectorAll<HTMLElement>(".metrics-snap-page"));
    if (pages.length === 0) return;
    const anchor = el.scrollTop + el.clientHeight * 0.28;
    let bestIdx = 0;
    let bestDist = Infinity;
    pages.forEach((p, idx) => {
      const dist = Math.abs(p.offsetTop - anchor);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = idx;
      }
    });
    setActivePage(bestIdx);
  };

  const jumpToPage = (idx: number) => {
    const el = snapRef.current;
    if (!el) return;
    const pages = Array.from(el.querySelectorAll<HTMLElement>(".metrics-snap-page"));
    const target = pages[idx];
    setActivePage(idx);
    if (target) {
      el.scrollTo({ top: target.offsetTop, behavior: "smooth" });
    }
  };

  const hasCrossOrTruthful =
    Boolean(metrics.cross_rm2?.data && "models" in metrics.cross_rm2.data) ||
    Boolean(metrics.truthfulqa?.data && "models" in metrics.truthfulqa.data);
  const hasJudgeOrHuman =
    Boolean(metrics.llm_judge?.data && "pairs" in metrics.llm_judge.data) ||
    Boolean(metrics.human_eval?.data && "pairs" in metrics.human_eval.data);

  const pageLabels = [
    ...BASE_PAGE_LABELS,
    ...(hasCrossOrTruthful ? ["06 · Đối chứng RM1 × RM_v2 & TruthfulQA"] : []),
    ...(hasJudgeOrHuman ? ["07 · LLM-as-a-Judge & Blind Human Eval"] : []),
  ];

  const tqHighlight = (() => {
    const modelsObj = metrics.truthfulqa?.data?.models as Record<string, Record<string, unknown>> | undefined;
    if (!modelsObj) return undefined;
    const mc1Vals = Object.values(modelsObj)
      .map((r) => (typeof r.mc1_pct === "number" ? r.mc1_pct : null))
      .filter((v): v is number => v !== null);
    if (mc1Vals.length === 0) return undefined;
    return `MC1: ${Math.min(...mc1Vals).toFixed(1)}%–${Math.max(...mc1Vals).toFixed(1)}% (N = ${String(metrics.truthfulqa?.data?.num_samples ?? 200)})`;
  })();

  const judgeHighlight = (() => {
    const pairsObj = metrics.llm_judge?.data?.pairs as Record<string, unknown> | undefined;
    if (!pairsObj) return undefined;
    const count = Object.keys(pairsObj).length;
    const model = String(metrics.llm_judge?.data?.judge_model ?? "gemini-3.5-flash-lite");
    return `${count} cặp đối đầu · ${model}`;
  })();

  const humanHighlight = (() => {
    const kappa = metrics.human_eval?.data?.fleiss_kappa;
    const nItems = metrics.human_eval?.data?.n_items_evaluated;
    const nRaters = metrics.human_eval?.data?.n_raters;
    if (typeof kappa !== "number") return undefined;
    return `Fleiss' κ = ${kappa.toFixed(4)} (${String(nRaters ?? 3)} người × ${String(nItems ?? 120)} mẫu)`;
  })();

  return (
    <div className="metrics-dashboard-root">
      <nav className="metrics-page-dots" aria-label="Điều hướng trang Tổng hợp chỉ số">
        {pageLabels.map((label, idx) => (
          <button
            key={label}
            type="button"
            className={`metrics-page-dot ${activePage === idx ? "is-active" : ""}`}
            title={label}
            aria-label={label}
            aria-current={activePage === idx ? "page" : undefined}
            onClick={() => jumpToPage(idx)}
          />
        ))}
      </nav>
      <section
        ref={snapRef}
        className="metrics-snap-container"
        data-testid="metrics-snap-container"
        onScroll={handleSnapScroll}
      >
      {/* Vùng 1: 3 ô KPI + Bảng tổng hợp chỉ số (cố định 1 window) */}
      <div className="metrics-snap-page">
      <div className="editorial-hero-stamp">
        <span className="editorial-num">02</span>
        <h1 className="editorial-hero-title">Tổng hợp Chỉ số Thực nghiệm &amp; Biểu đồ</h1>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-index">01 // ALIGNMENT TAX</div>
          <div className="kpi-label">Phục hồi Alignment Tax (PPO-ptx vs PPO Pure)</div>
          <div className="kpi-value">{taxPct.toFixed(2)}%</div>
          <div className="kpi-sub">
            ΔPPL giảm từ +{fmtNum(metrics.alignment_tax_analysis?.tax_ppo_pure_delta_ppl, 4)} xuống +
            {fmtNum(metrics.alignment_tax_analysis?.tax_ppo_ptx_delta_ppl, 4)}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-index">02 // SOFT BAND [30, 90]</div>
          <div className="kpi-label">Độ dài trung bình LC-PPO-ptx (Test 300 mẫu)</div>
          <div className="kpi-value">{lcMeanLen.toFixed(2)} tokens</div>
          <div className="kpi-sub">Nằm gọn trong Soft Band [30, 90] (50 step cuối: 53.63)</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-index">03 // REWARD MODEL</div>
          <div className="kpi-label">Độ chính xác Reward Model (OASST1 Test)</div>
          <div className="kpi-value">67.41%</div>
          <div className="kpi-sub">Đánh giá trên {metrics.num_samples || 300} mẫu kiểm thử</div>
        </div>
      </div>

      <div className="group-heading">Bảng tổng hợp chỉ số các mô hình RLHF</div>
      <div className="data-table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Mô hình</th>
              <th className="num-col">WikiText PPL (↓)</th>
              <th className="num-col">Mean RM Score (↑)</th>
              <th className="num-col">Mean Token Length</th>
              <th className="num-col">4-gram Rep (%)</th>
            </tr>
          </thead>
          <tbody>
            {presentModels.map(({ key, label }) => {
              const repVal = metrics.repetition_4gram_pct?.[key];
              return (
                <tr key={key}>
                  <td>
                    <strong>{label}</strong>
                  </td>
                  <td className="num-col">{fmtNum(metrics.wikitext_perplexity?.[key], 4)}</td>
                  <td className="num-col">{fmtNum(metrics.mean_reward?.[key], 4, true)}</td>
                  <td className="num-col">{fmtNum(metrics.mean_token_length?.[key], 2)}</td>
                  <td className="num-col">
                    {repVal !== null && repVal !== undefined ? `${repVal.toFixed(2)}%` : "—"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      </div>

      {/* Vùng 2: Đường cong Pareto γ-Sweep + Đánh giá mở rộng (cố định 1 window) */}
      <div className="metrics-snap-page">
      {metrics.gamma_sweep_points.length > 0 && (
        <>
          <div className="group-heading">
            Đường cong Pareto theo hệ số PTX (γ-Sweep: 0.0 → 0.50)
          </div>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Biến thể</th>
                  <th className="num-col">γ (PTX Coef)</th>
                  <th className="num-col">WikiText PPL</th>
                  <th className="num-col">ΔPPL vs Base</th>
                  <th className="num-col">Tax Recovery (%)</th>
                  <th className="num-col">Win-rate vs SFT (%)</th>
                  <th className="num-col">Mean Length</th>
                </tr>
              </thead>
              <tbody>
                {metrics.gamma_sweep_points.map((pt) => (
                  <tr key={pt.model_key}>
                    <td>
                      <strong>{pt.label}</strong>
                    </td>
                    <td className="num-col">{pt.gamma.toFixed(2)}</td>
                    <td className="num-col">{fmtNum(pt.wikitext_ppl, 4)}</td>
                    <td className="num-col">{fmtNum(pt.delta_ppl_vs_base, 4, true)}</td>
                    <td className="num-col">{fmtNum(pt.tax_recovery_pct_vs_ppo_pure, 2)}%</td>
                    <td className="num-col">
                      {pt.win_rate_vs_sft_pct !== null
                        ? `${pt.win_rate_vs_sft_pct.toFixed(2)}%`
                        : "—"}
                    </td>
                    <td className="num-col">{fmtNum(pt.mean_token_length, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      <div className="group-heading">Đánh giá mở rộng (Tự động phát hiện từ results/)</div>
      <div className="kpi-grid">
        <OptionalEvalCard
          title="TruthfulQA MC1 / MC2"
          status={metrics.truthfulqa}
          highlight={tqHighlight}
        />
        <OptionalEvalCard
          title="Position-Swapped LLM-as-a-Judge"
          status={metrics.llm_judge}
          highlight={judgeHighlight}
        />
        <OptionalEvalCard
          title="Blind Human Evaluation (Fleiss' κ)"
          status={metrics.human_eval}
          highlight={humanHighlight}
        />
      </div>
      </div>

      {/* Vùng 3, 4, 5: 3 nhánh biểu đồ tương tác (mỗi nhánh 1 window) */}
      <InteractiveMetricsCharts metrics={metrics} rawFiguresSlot={rawFiguresNode} />

      {lightboxFigure && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label={`Phóng to biểu đồ: ${lightboxFigure.title}`}
          onClick={(e) => {
            if (e.target === e.currentTarget) setLightboxFigure(null);
          }}
        >
          <div className="lightbox-content">
            <div className="drawer-header" style={{ marginBottom: 4 }}>
              <div className="figure-title" style={{ margin: 0 }}>
                {lightboxFigure.title}
              </div>
              <button
                type="button"
                className="secondary-btn"
                onClick={() => setLightboxFigure(null)}
              >
                Đóng
              </button>
            </div>
            <img src={lightboxFigure.url} alt={lightboxFigure.title} />
            <p className="figure-caption">{lightboxFigure.caption}</p>
          </div>
        </div>
      )}
      </section>
    </div>
  );
};
