import { useMemo, useState } from "react";
import type { GammaSweepPoint, MetricsOverview } from "../types/api";

interface InteractiveMetricsChartsProps {
  metrics: MetricsOverview;
}

interface TooltipState {
  title: string;
  lines: string[];
  xPct: number;
  yPct: number;
}

const MODEL_ORDER: Array<{ key: string; shortLabel: string; color: string }> = [
  { key: "base", shortLabel: "Base", color: "#5c6760" },
  { key: "sft", shortLabel: "SFT", color: "#3d6b56" },
  { key: "ppo_pure", shortLabel: "PPO Pure", color: "#8a5a36" },
  { key: "ppo_ptx", shortLabel: "PPO-ptx", color: "#0f5132" },
  { key: "lc_ppo_ptx", shortLabel: "LC-PPO", color: "#197149" },
  { key: "ppo_ptx_rm_v2", shortLabel: "RM_v2", color: "#2d8a61" },
];

const WIN_COLOR = "#0f5132";
const TIE_COLOR = "#8b988e";
const LOSE_COLOR = "#b0653b";

function formatNumber(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return val.toFixed(digits);
}

export function InteractiveMetricsCharts({ metrics }: InteractiveMetricsChartsProps) {
  const [pplTooltip, setPplTooltip] = useState<TooltipState | null>(null);
  const [lenTooltip, setLenTooltip] = useState<TooltipState | null>(null);
  const [paretoTooltip, setParetoTooltip] = useState<TooltipState | null>(null);

  const modelPoints = useMemo(() => {
    return MODEL_ORDER.map((m) => ({
      ...m,
      reward: metrics.mean_reward[m.key] ?? null,
      std: metrics.std_reward[m.key] ?? null,
      ppl: metrics.wikitext_perplexity[m.key] ?? null,
      tokens: metrics.mean_token_length[m.key] ?? null,
      rep4: metrics.repetition_4gram_pct[m.key] ?? null,
    })).filter(
      (item) =>
        item.reward !== null ||
        item.ppl !== null ||
        item.tokens !== null ||
        item.rep4 !== null
    );
  }, [metrics]);

  const pplScatterPoints = useMemo(() => {
    const valid = modelPoints.filter(
      (m): m is typeof m & { ppl: number; reward: number } =>
        m.ppl !== null && m.reward !== null
    );
    if (valid.length === 0) return { points: [], xMin: 0, xMax: 1, yMin: -5, yMax: 0 };

    const ppls = valid.map((v) => v.ppl);
    const rewards = valid.map((v) => v.reward);
    const rawXMin = Math.min(...ppls);
    const rawXMax = Math.max(...ppls);
    const rawYMin = Math.min(...rewards);
    const rawYMax = Math.max(...rewards);
    const xPad = Math.max((rawXMax - rawXMin) * 0.18, 0.8);
    const yPad = Math.max((rawYMax - rawYMin) * 0.2, 0.4);
    const xMin = Math.max(0, rawXMin - xPad);
    const xMax = rawXMax + xPad;
    const yMin = rawYMin - yPad;
    const yMax = rawYMax + yPad;

    const plotLeft = 48;
    const plotRight = 336;
    const plotTop = 20;
    const plotBottom = 166;

    const points = valid.map((item) => {
      const xRatio = (item.ppl - xMin) / Math.max(xMax - xMin, 1e-6);
      const yRatio = (item.reward - yMin) / Math.max(yMax - yMin, 1e-6);
      const cx = plotLeft + xRatio * (plotRight - plotLeft);
      const cy = plotBottom - yRatio * (plotBottom - plotTop);
      return { ...item, cx, cy };
    });

    return { points, xMin, xMax, yMin, yMax };
  }, [modelPoints]);

  const paretoData = useMemo(() => {
    const sorted = [...metrics.gamma_sweep_points]
      .filter((p): p is GammaSweepPoint & { wikitext_ppl: number; mean_reward: number } =>
        p.wikitext_ppl !== null && p.mean_reward !== null
      )
      .sort((a, b) => a.gamma - b.gamma);

    const lcPoint =
      metrics.lc_ppo_ptx_point &&
      metrics.lc_ppo_ptx_point.wikitext_ppl !== null &&
      metrics.lc_ppo_ptx_point.mean_reward !== null
        ? metrics.lc_ppo_ptx_point
        : null;

    const all = lcPoint ? [...sorted, lcPoint] : sorted;
    if (all.length === 0) return { linePoints: [], lcPoint: null, polyline: "" };

    const ppls = all.map((p) => p.wikitext_ppl as number);
    const rewards = all.map((p) => p.mean_reward as number);
    const rawXMin = Math.min(...ppls);
    const rawXMax = Math.max(...ppls);
    const rawYMin = Math.min(...rewards);
    const rawYMax = Math.max(...rewards);
    const xPad = Math.max((rawXMax - rawXMin) * 0.18, 0.6);
    const yPad = Math.max((rawYMax - rawYMin) * 0.22, 0.35);
    const xMin = Math.max(0, rawXMin - xPad);
    const xMax = rawXMax + xPad;
    const yMin = rawYMin - yPad;
    const yMax = rawYMax + yPad;

    const plotLeft = 48;
    const plotRight = 336;
    const plotTop = 20;
    const plotBottom = 166;

    const mapPoint = (p: GammaSweepPoint) => {
      const xRatio = ((p.wikitext_ppl ?? xMin) - xMin) / Math.max(xMax - xMin, 1e-6);
      const yRatio = ((p.mean_reward ?? yMin) - yMin) / Math.max(yMax - yMin, 1e-6);
      return {
        ...p,
        cx: plotLeft + xRatio * (plotRight - plotLeft),
        cy: plotBottom - yRatio * (plotBottom - plotTop),
      };
    };

    const linePoints = sorted.map(mapPoint);
    const polyline = linePoints.map((pt) => `${pt.cx.toFixed(1)},${pt.cy.toFixed(1)}`).join(" ");
    const mappedLc = lcPoint ? mapPoint(lcPoint) : null;

    return { linePoints, lcPoint: mappedLc, polyline };
  }, [metrics]);

  const winRates = useMemo(() => {
    const entries = Object.entries(metrics.win_tie_lose || {});
    return entries.map(([pair, counts]) => {
      const win = counts.win ?? 0;
      const tie = counts.tie ?? 0;
      const lose = counts.lose ?? 0;
      const total = Math.max(win + tie + lose, 1);
      return {
        pair,
        win,
        tie,
        lose,
        winPct: (win / total) * 100,
        tiePct: (tie / total) * 100,
        losePct: (lose / total) * 100,
      };
    });
  }, [metrics.win_tie_lose]);

  const maxTokens = Math.max(
    1,
    ...modelPoints.map((m) => m.tokens ?? 0)
  );
  const maxRep = Math.max(
    1,
    ...modelPoints.map((m) => m.rep4 ?? 0)
  );

  return (
    <div className="interactive-charts-grid" data-testid="interactive-charts-grid">
      {/* Chart 1: Reward vs WikiText Perplexity Scatter */}
      <section className="interactive-chart-card" data-testid="chart-ppl-reward">
        <div className="interactive-chart-head">
          <div>
            <div className="interactive-chart-title">Reward vs WikiText Perplexity</div>
            <div className="interactive-chart-sub">
              Góc trên-trái (Reward cao, PPL thấp) đạt cân bằng alignment tối ưu
            </div>
          </div>
        </div>

        <div className="interactive-svg-wrap">
          <svg
            className="interactive-svg"
            viewBox="0 0 360 198"
            role="img"
            aria-label="Biểu đồ tương tác Reward và WikiText Perplexity"
          >
            <line x1="48" y1="20" x2="48" y2="166" className="svg-axis-line" />
            <line x1="48" y1="166" x2="336" y2="166" className="svg-axis-line" />
            <text x="192" y="190" textAnchor="middle" className="svg-axis-label">
              WikiText-2 Perplexity (thấp hơn = ít Alignment Tax)
            </text>
            <text
              x="14"
              y="95"
              textAnchor="middle"
              transform="rotate(-90 14 95)"
              className="svg-axis-label"
            >
              Mean RM
            </text>

            {pplScatterPoints.points.map((pt) => (
              <g
                key={pt.key}
                className="svg-point-group"
                onMouseEnter={() =>
                  setPplTooltip({
                    title: pt.shortLabel,
                    lines: [
                      `RM: ${formatNumber(pt.reward, 3)}`,
                      `PPL: ${formatNumber(pt.ppl, 2)}`,
                    ],
                    xPct: (pt.cx / 360) * 100,
                    yPct: (pt.cy / 198) * 100,
                  })
                }
                onMouseLeave={() => setPplTooltip(null)}
              >
                <circle
                  cx={pt.cx}
                  cy={pt.cy}
                  r={7}
                  fill={pt.color}
                  className="svg-scatter-dot"
                />
                <text
                  x={pt.cx}
                  y={pt.cy - 11}
                  textAnchor="middle"
                  className="svg-point-label"
                >
                  {pt.shortLabel}
                </text>
              </g>
            ))}
          </svg>

          {pplTooltip && (
            <div
              className="chart-hover-tooltip"
              style={{
                left: `${Math.min(Math.max(pplTooltip.xPct, 18), 80)}%`,
                top: `${Math.max(pplTooltip.yPct - 12, 6)}%`,
              }}
            >
              <strong>{pplTooltip.title}</strong>
              {pplTooltip.lines.map((line) => (
                <span key={line}>{line}</span>
              ))}
            </div>
          )}
        </div>
      </section>

      {/* Chart 2: Mean Token Length & 4-gram Repetition */}
      <section className="interactive-chart-card" data-testid="chart-length-rep">
        <div className="interactive-chart-head">
          <div>
            <div className="interactive-chart-title">Độ dài Token & Tỷ lệ Lặp 4-gram</div>
            <div className="interactive-chart-sub">
              So sánh độ dài trung bình và hiện tượng repetition collapse giữa các mô hình
            </div>
          </div>
        </div>

        <div className="dual-bar-list">
          {modelPoints.map((m) => {
            const tokWidth = m.tokens !== null ? Math.max((m.tokens / maxTokens) * 100, 3) : 0;
            const repWidth = m.rep4 !== null ? Math.max((m.rep4 / maxRep) * 100, 2) : 0;
            return (
              <div
                key={m.key}
                className="dual-bar-row"
                onMouseEnter={() =>
                  setLenTooltip({
                    title: m.shortLabel,
                    lines: [
                      `Độ dài TB: ${formatNumber(m.tokens, 1)} tokens`,
                      `Lặp 4-gram: ${formatNumber(m.rep4, 2)}%`,
                    ],
                    xPct: 55,
                    yPct: 16,
                  })
                }
                onMouseLeave={() => setLenTooltip(null)}
              >
                <span className="dual-bar-label">{m.shortLabel}</span>
                <div className="dual-bar-tracks">
                  <div className="dual-bar-track">
                    <div
                      className="dual-bar-fill fill-tokens"
                      style={{ width: `${tokWidth}%` }}
                    />
                    <span className="dual-bar-num">
                      {m.tokens !== null ? `${formatNumber(m.tokens, 1)} tok` : "—"}
                    </span>
                  </div>
                  <div className="dual-bar-track">
                    <div
                      className="dual-bar-fill fill-rep"
                      style={{ width: `${repWidth}%` }}
                    />
                    <span className="dual-bar-num">
                      {m.rep4 !== null ? `Rep ${formatNumber(m.rep4, 2)}%` : "—"}
                    </span>
                  </div>
                </div>
              </div>
            );
          })}

          {lenTooltip && (
            <div
              className="chart-hover-tooltip"
              style={{ right: "12px", top: "10px" }}
            >
              <strong>{lenTooltip.title}</strong>
              {lenTooltip.lines.map((line) => (
                <span key={line}>{line}</span>
              ))}
            </div>
          )}
        </div>
      </section>

      {/* Chart 3: Gamma-Sweep Pareto Curve */}
      <section className="interactive-chart-card" data-testid="chart-gamma-pareto">
        <div className="interactive-chart-head">
          <div>
            <div className="interactive-chart-title">Đường cong Pareto γ-Sweep</div>
            <div className="interactive-chart-sub">
              Quỹ đạo đánh đổi PPL vs RM khi tăng γ từ 0.0 đến 0.50 (+ điểm LC-PPO-ptx)
            </div>
          </div>
        </div>

        <div className="interactive-svg-wrap">
          <svg
            className="interactive-svg"
            viewBox="0 0 360 198"
            role="img"
            aria-label="Biểu đồ đường cong Pareto gamma-sweep"
          >
            <line x1="48" y1="20" x2="48" y2="166" className="svg-axis-line" />
            <line x1="48" y1="166" x2="336" y2="166" className="svg-axis-line" />
            <text x="192" y="190" textAnchor="middle" className="svg-axis-label">
              WikiText-2 Perplexity
            </text>
            <text
              x="14"
              y="95"
              textAnchor="middle"
              transform="rotate(-90 14 95)"
              className="svg-axis-label"
            >
              Mean RM
            </text>

            {paretoData.polyline && (
              <polyline
                fill="none"
                stroke="#0f5132"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
                points={paretoData.polyline}
              />
            )}

            {paretoData.linePoints.map((pt) => (
              <g
                key={pt.model_key}
                className="svg-point-group"
                onMouseEnter={() =>
                  setParetoTooltip({
                    title: pt.label,
                    lines: [
                      `γ = ${pt.gamma}`,
                      `RM: ${formatNumber(pt.mean_reward, 3)} | PPL: ${formatNumber(pt.wikitext_ppl, 2)}`,
                      `Tax rec: ${formatNumber(pt.tax_recovery_pct_vs_ppo_pure, 1)}%`,
                    ],
                    xPct: (pt.cx / 360) * 100,
                    yPct: (pt.cy / 198) * 100,
                  })
                }
                onMouseLeave={() => setParetoTooltip(null)}
              >
                <circle
                  cx={pt.cx}
                  cy={pt.cy}
                  r={6}
                  fill="#0f5132"
                  className="svg-scatter-dot"
                />
                <text
                  x={pt.cx}
                  y={pt.cy - 10}
                  textAnchor="middle"
                  className="svg-point-label"
                >
                  γ={pt.gamma}
                </text>
              </g>
            ))}

            {paretoData.lcPoint && (
              <g
                className="svg-point-group"
                onMouseEnter={() =>
                  setParetoTooltip({
                    title: paretoData.lcPoint!.label,
                    lines: [
                      `RM: ${formatNumber(paretoData.lcPoint!.mean_reward, 3)}`,
                      `PPL: ${formatNumber(paretoData.lcPoint!.wikitext_ppl, 2)}`,
                    ],
                    xPct: (paretoData.lcPoint!.cx / 360) * 100,
                    yPct: (paretoData.lcPoint!.cy / 198) * 100,
                  })
                }
                onMouseLeave={() => setParetoTooltip(null)}
              >
                <rect
                  x={paretoData.lcPoint.cx - 6}
                  y={paretoData.lcPoint.cy - 6}
                  width={12}
                  height={12}
                  rx={3}
                  fill="#1f7a4c"
                />
                <text
                  x={paretoData.lcPoint.cx}
                  y={paretoData.lcPoint.cy - 10}
                  textAnchor="middle"
                  className="svg-point-label"
                >
                  LC-PPO
                </text>
              </g>
            )}
          </svg>

          {paretoTooltip && (
            <div
              className="chart-hover-tooltip"
              style={{
                left: `${Math.min(Math.max(paretoTooltip.xPct, 18), 80)}%`,
                top: `${Math.max(paretoTooltip.yPct - 14, 6)}%`,
              }}
            >
              <strong>{paretoTooltip.title}</strong>
              {paretoTooltip.lines.map((line) => (
                <span key={line}>{line}</span>
              ))}
            </div>
          )}
        </div>
      </section>

      {/* Optional Chart 4: Win / Tie / Lose stacked bars when data is present */}
      {winRates.length > 0 && (
        <section className="interactive-chart-card" data-testid="chart-win-tie-lose">
          <div className="interactive-chart-head">
            <div>
              <div className="interactive-chart-title">Tỷ lệ Win / Tie / Lose (RM Judge)</div>
              <div className="interactive-chart-sub">
                So sánh đối đầu trực tiếp dựa trên Reward Model score
              </div>
            </div>
          </div>

          <div className="win-rate-list">
            {winRates.map((item) => (
              <div key={item.pair} className="win-rate-row">
                <div className="win-rate-meta">
                  <span>{item.pair}</span>
                  <span>
                    W {item.win} / T {item.tie} / L {item.lose}
                  </span>
                </div>
                <div className="win-rate-bar">
                  <div
                    style={{ width: `${item.winPct}%`, background: WIN_COLOR }}
                    title={`Win: ${item.win}`}
                  />
                  <div
                    style={{ width: `${item.tiePct}%`, background: TIE_COLOR }}
                    title={`Tie: ${item.tie}`}
                  />
                  <div
                    style={{ width: `${item.losePct}%`, background: LOSE_COLOR }}
                    title={`Lose: ${item.lose}`}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
