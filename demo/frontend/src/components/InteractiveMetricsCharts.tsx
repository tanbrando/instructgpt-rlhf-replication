import { useMemo, useState, type ReactNode } from "react";
import type { GammaSweepPoint, MetricsOverview } from "../types/api";

interface InteractiveMetricsChartsProps {
  metrics: MetricsOverview;
  rawFiguresSlot?: ReactNode;
}

interface TooltipState {
  title: string;
  lines: string[];
  xPct: number;
  yPct: number;
}

const FULL_MODEL_ORDER: Array<{ key: string; shortLabel: string; color: string }> = [
  { key: "base", shortLabel: "Base", color: "#8c8c8c" },
  { key: "sft", shortLabel: "SFT", color: "#3b82b6" },
  { key: "ppo_pure", shortLabel: "PPO (γ=0)", color: "#a67cc4" },
  { key: "ppo_ptx_g001", shortLabel: "γ=0.01", color: "#4ac1d3" },
  { key: "ppo_ptx", shortLabel: "γ=0.05", color: "#4caf50" },
  { key: "ppo_ptx_g020", shortLabel: "γ=0.20", color: "#bcbd45" },
  { key: "ppo_ptx_g050", shortLabel: "γ=0.50", color: "#9c7065" },
  { key: "lc_ppo_ptx", shortLabel: "LC-PPO", color: "#e38ac4" },
  { key: "ppo_ptx_rm_v2", shortLabel: "RM_v2", color: "#0f5132" },
];

const WIN_COLOR = "#389e48";
const TIE_COLOR = "#c4ccd4";
const LOSE_COLOR = "#d94848";

function formatNumber(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return val.toFixed(digits);
}

export function InteractiveMetricsCharts({
  metrics,
  rawFiguresSlot,
}: InteractiveMetricsChartsProps) {
  const [fig3Tooltip, setFig3Tooltip] = useState<TooltipState | null>(null);
  const [lenTooltip, setLenTooltip] = useState<TooltipState | null>(null);
  const [paretoTooltip, setParetoTooltip] = useState<TooltipState | null>(null);
  const [ciTooltip, setCiTooltip] = useState<TooltipState | null>(null);
  const [selectedPairModel, setSelectedPairModel] = useState<string | null>(null);

  const modelPoints = useMemo(() => {
    return FULL_MODEL_ORDER.map((m) => ({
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

  // Figure 3: Dual-axis Bar (Mean Reward) + Red Diamond Line (WikiText-2 PPL)
  const fig3Data = useMemo(() => {
    const valid = modelPoints.filter((m) => m.reward !== null || m.ppl !== null);
    if (valid.length === 0) return { items: [], rmMin: -3.5, rmMax: -1.8, pplMin: 14, pplMax: 19 };

    const rewards = valid.map((v) => v.reward).filter((v): v is number => v !== null);
    const ppls = valid.map((v) => v.ppl).filter((v): v is number => v !== null);

    const rmMin = rewards.length > 0 ? Math.min(...rewards) - 0.35 : -3.5;
    const rmMax = rewards.length > 0 ? Math.max(...rewards) + 0.35 : -1.8;
    const pplMin = ppls.length > 0 ? Math.min(...ppls) - 0.9 : 14;
    const pplMax = ppls.length > 0 ? Math.max(...ppls) + 0.9 : 19;

    const left = 48;
    const right = 392;
    const top = 26;
    const bottom = 274;
    const span = right - left;
    const step = span / Math.max(valid.length, 1);
    const barW = Math.min(28, step * 0.56);

    const items = valid.map((m, idx) => {
      const cx = left + step * (idx + 0.5);
      const rmRatio =
        m.reward !== null ? (m.reward - rmMin) / Math.max(rmMax - rmMin, 1e-6) : 0;
      const barTop = bottom - rmRatio * (bottom - top);
      const pplRatio =
        m.ppl !== null ? (m.ppl - pplMin) / Math.max(pplMax - pplMin, 1e-6) : null;
      const pplY = pplRatio !== null ? bottom - pplRatio * (bottom - top) : null;
      return { ...m, cx, barW, barTop, bottom, pplY };
    });

    const pplPath = items
      .filter((i): i is typeof i & { pplY: number } => i.pplY !== null)
      .map((i) => `${i.cx.toFixed(1)},${i.pplY.toFixed(1)}`)
      .join(" ");

    return { items, pplPath, rmMin, rmMax, pplMin, pplMax, top, bottom, left, right };
  }, [modelPoints]);

  // Figure 6: Gamma-Sweep Dual-Axis Curve across categorical gamma steps
  const fig6Data = useMemo(() => {
    const sorted = [...metrics.gamma_sweep_points]
      .filter((p): p is GammaSweepPoint => p.mean_reward !== null || p.wikitext_ppl !== null)
      .sort((a, b) => a.gamma - b.gamma);

    const lcPoint = metrics.lc_ppo_ptx_point ?? null;
    const basePpl = metrics.wikitext_perplexity["base"] ?? null;
    if (sorted.length === 0) {
      return { points: [], rmPolyline: "", pplPolyline: "", lcMapped: null, basePplY: null };
    }

    const allRewards = [
      ...sorted.map((p) => p.mean_reward),
      lcPoint?.mean_reward ?? null,
    ].filter((v): v is number => v !== null);
    const allPpls = [
      ...sorted.map((p) => p.wikitext_ppl),
      lcPoint?.wikitext_ppl ?? null,
      basePpl,
    ].filter((v): v is number => v !== null);

    const rmMin = allRewards.length > 0 ? Math.min(...allRewards) - 0.2 : -3.2;
    const rmMax = allRewards.length > 0 ? Math.max(...allRewards) + 0.25 : -2.1;
    const pplMin = allPpls.length > 0 ? Math.min(...allPpls) - 0.9 : 14;
    const pplMax = allPpls.length > 0 ? Math.max(...allPpls) + 0.9 : 19;

    const left = 52;
    const right = 388;
    const top = 26;
    const bottom = 274;
    const span = right - left;

    const mapYReward = (r: number) =>
      bottom - ((r - rmMin) / Math.max(rmMax - rmMin, 1e-6)) * (bottom - top);
    const mapYPpl = (p: number) =>
      bottom - ((p - pplMin) / Math.max(pplMax - pplMin, 1e-6)) * (bottom - top);

    const points = sorted.map((p, idx) => {
      const cx =
        sorted.length === 1
          ? (left + right) / 2
          : left + (idx / (sorted.length - 1)) * span;
      return {
        ...p,
        cx,
        rmY: p.mean_reward !== null ? mapYReward(p.mean_reward) : null,
        pplY: p.wikitext_ppl !== null ? mapYPpl(p.wikitext_ppl) : null,
      };
    });

    const rmPolyline = points
      .filter((pt): pt is typeof pt & { rmY: number } => pt.rmY !== null)
      .map((pt) => `${pt.cx.toFixed(1)},${pt.rmY.toFixed(1)}`)
      .join(" ");

    const pplPolyline = points
      .filter((pt): pt is typeof pt & { pplY: number } => pt.pplY !== null)
      .map((pt) => `${pt.cx.toFixed(1)},${pt.pplY.toFixed(1)}`)
      .join(" ");

    const g005 = points.find((pt) => Math.abs(pt.gamma - 0.05) < 1e-6) ?? points[Math.floor(points.length / 2)];
    const lcMapped =
      lcPoint && g005
        ? {
            ...lcPoint,
            cx: g005.cx,
            rmY: lcPoint.mean_reward !== null ? mapYReward(lcPoint.mean_reward) : null,
            pplY: lcPoint.wikitext_ppl !== null ? mapYPpl(lcPoint.wikitext_ppl) : null,
          }
        : null;

    const basePplY = basePpl !== null ? mapYPpl(basePpl) : null;

    return {
      points,
      rmPolyline,
      pplPolyline,
      lcMapped,
      basePpl,
      basePplY,
      rmMin,
      rmMax,
      pplMin,
      pplMax,
    };
  }, [metrics]);

  // Figure 1 Reconstruction: Real 300-sample KDE Violin + Boxplot (or honest Mean ± SD fallback when unmocked)
  const rewardCiData = useMemo(() => {
    const distMap = metrics.reward_distributions ?? {};
    const distOrder: Array<{ key: string; shortLabel: string; color: string }> = [
      { key: "ref", shortLabel: "Ref", color: "#e88b4f" },
      ...FULL_MODEL_ORDER,
    ];
    const hasEmpirical = distOrder.some((m) => Boolean(distMap[m.key]?.kde_y?.length));

    const left = 46;
    const right = 394;
    const top = 22;
    const bottom = 274;

    if (hasEmpirical) {
      const valid = distOrder
        .map((m) => ({ ...m, dist: distMap[m.key] }))
        .filter((m): m is typeof m & { dist: NonNullable<typeof m.dist> } =>
          Boolean(m.dist && m.dist.kde_y.length > 1)
        );
      if (valid.length === 0) return { hasEmpirical: true, items: [], yMin: -5, yMax: 0 };

      const yMin = Math.min(...valid.map((v) => v.dist.kde_y[0])) - 0.15;
      const yMax = Math.max(...valid.map((v) => v.dist.kde_y[v.dist.kde_y.length - 1])) + 0.15;
      const step = (right - left) / Math.max(valid.length, 1);
      const maxHalfW = Math.min(18, step * 0.38);
      const mapY = (v: number) =>
        bottom - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * (bottom - top);

      const items = valid.map((m, idx) => {
        const cx = left + step * (idx + 0.5);
        const { kde_y, kde_density } = m.dist;
        const rightPts: string[] = [];
        const leftPts: string[] = [];
        for (let i = 0; i < kde_y.length; i++) {
          const yPx = mapY(kde_y[i]);
          const halfW = maxHalfW * (kde_density[i] ?? 0);
          rightPts.push(`${(cx + halfW).toFixed(1)},${yPx.toFixed(1)}`);
          leftPts.unshift(`${(cx - halfW).toFixed(1)},${yPx.toFixed(1)}`);
        }
        return {
          key: m.key,
          shortLabel: m.shortLabel,
          color: m.color,
          cx,
          violinPath: `M ${rightPts.join(" L ")} L ${leftPts.join(" L ")} Z`,
          yMedian: mapY(m.dist.median),
          yMean: mapY(m.dist.mean),
          yBoxTop: mapY(m.dist.q3),
          yBoxBottom: mapY(m.dist.q1),
          yWhiskerTop: mapY(m.dist.max),
          yWhiskerBottom: mapY(m.dist.min),
          reward: m.dist.mean,
          std: m.dist.std,
          median: m.dist.median,
          q1: m.dist.q1,
          q3: m.dist.q3,
          count: m.dist.count,
        };
      });
      return { hasEmpirical: true, items, yMin, yMax };
    }

    const valid = modelPoints.filter(
      (m): m is typeof m & { reward: number } => m.reward !== null
    );
    if (valid.length === 0) return { hasEmpirical: false, items: [], yMin: -5, yMax: 0 };

    const lows = valid.map((m) => m.reward - (m.std ?? 0));
    const highs = valid.map((m) => m.reward + (m.std ?? 0));
    const yMin = Math.min(...lows) - 0.3;
    const yMax = Math.max(...highs) + 0.3;
    const step = (right - left) / Math.max(valid.length, 1);
    const mapY = (v: number) =>
      bottom - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * (bottom - top);

    const items = valid.map((m, idx) => {
      const cx = left + step * (idx + 0.5);
      const sd = m.std ?? 0;
      return {
        key: m.key,
        shortLabel: m.shortLabel,
        color: m.color,
        cx,
        violinPath: "",
        yMedian: mapY(m.reward),
        yMean: mapY(m.reward),
        yBoxTop: mapY(m.reward + sd),
        yBoxBottom: mapY(m.reward - sd),
        yWhiskerTop: mapY(m.reward + sd),
        yWhiskerBottom: mapY(m.reward - sd),
        reward: m.reward,
        std: sd,
        median: m.reward,
        q1: m.reward,
        q3: m.reward,
        count: 0,
      };
    });

    return { hasEmpirical: false, items, yMin, yMax };
  }, [metrics.reward_distributions, modelPoints]);

  // Figure 2: Pairwise Win / Tie / Lose rates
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

  const maxTokens = Math.max(1, ...modelPoints.map((m) => m.tokens ?? 0));
  const maxRep = Math.max(1, ...modelPoints.map((m) => m.rep4 ?? 0));

  const pairModels = useMemo(() => {
    const seen = new Set<string>();
    winRates.forEach((item) => {
      item.pair.split(" vs ").forEach((part) => {
        const clean = part.trim();
        if (clean) seen.add(clean);
      });
    });
    return Array.from(seen);
  }, [winRates]);

  const filteredWinRates = useMemo(() => {
    if (!selectedPairModel) return winRates;
    return winRates.filter((item) =>
      item.pair
        .split(" vs ")
        .map((s) => s.trim())
        .includes(selectedPairModel)
    );
  }, [winRates, selectedPairModel]);

  const renderWinRateColumn = (rows: typeof winRates, showDetails = false) => (
    <div className="win-rate-list">
      {rows.map((item) => (
        <div key={item.pair} className={`win-rate-row ${showDetails ? "is-detailed" : ""}`}>
          <span className="win-rate-pair" title={item.pair}>
            {item.pair}
          </span>
          <div className="win-rate-bar-wrap">
            <div className="win-rate-bar">
              <div
                className="win-seg"
                style={{ width: `${item.winPct}%`, background: WIN_COLOR }}
                title={`Win: ${item.win} (${item.winPct.toFixed(1)}%)`}
              >
                {item.winPct >= 14 ? `${item.winPct.toFixed(1)}%` : ""}
              </div>
              <div
                className="win-seg win-seg-tie"
                style={{ width: `${item.tiePct}%`, background: TIE_COLOR }}
                title={`Tie: ${item.tie} (${item.tiePct.toFixed(1)}%)`}
              >
                {item.tiePct >= 10 ? `${item.tiePct.toFixed(1)}%` : ""}
              </div>
              <div
                className="win-seg"
                style={{ width: `${item.losePct}%`, background: LOSE_COLOR }}
                title={`Lose: ${item.lose} (${item.losePct.toFixed(1)}%)`}
              >
                {item.losePct >= 14 ? `${item.losePct.toFixed(1)}%` : ""}
              </div>
            </div>
            <div className="win-parity-line" aria-hidden="true" />
          </div>
          {showDetails && (
            <span className="win-rate-detail-text">
              W {item.winPct.toFixed(1)}% · T {item.tiePct.toFixed(1)}% · L {item.losePct.toFixed(1)}%
            </span>
          )}
        </div>
      ))}
    </div>
  );

  const winMid = Math.ceil(filteredWinRates.length / 2);

  return (
    <div className="interactive-charts-branches" data-testid="interactive-charts-grid">
      {/* Nhánh biểu đồ 1: Alignment Tax Trade-off + Phân phối Reward Score */}
      <div className="metrics-snap-page chart-branch-pair">
      {/* Chart 1 (Figure 3 Reconstruction): Alignment Tax Trade-off (Bar RM + Line PPL) */}
      <section className="interactive-chart-card" data-testid="chart-ppl-reward">
        <div className="interactive-chart-head">
          <div>
            <div className="interactive-chart-title">
              Alignment Tax Trade-off — Mean Reward (↑) vs WikiText PPL (↓)
            </div>
            <div className="interactive-chart-sub">
              Phục dựng Figure 3: Cột màu = Mean RM Score (trục trái) · Đường đỏ = WikiText-2 PPL (trục phải)
            </div>
          </div>
        </div>

        <div className="interactive-svg-wrap">
          <svg
            className="interactive-svg"
            viewBox="0 0 440 310"
            role="img"
            aria-label="Biểu đồ Alignment Tax Trade-off Mean Reward và WikiText Perplexity"
          >
            <line x1="48" y1="26" x2="48" y2="274" className="svg-axis-line" />
            <line x1="392" y1="26" x2="392" y2="274" className="svg-axis-line" />
            <line x1="48" y1="274" x2="392" y2="274" className="svg-axis-line" />

            <text
              x="14"
              y="150"
              textAnchor="middle"
              transform="rotate(-90 14 150)"
              className="svg-axis-label"
            >
              Mean RM (↑)
            </text>
            <text
              x="426"
              y="150"
              textAnchor="middle"
              transform="rotate(90 426 150)"
              className="svg-axis-label"
              style={{ fill: "var(--chart-ppl-line)" }}
            >
              WikiText PPL (↓)
            </text>

            {fig3Data.items.map((item) => (
              <g
                key={item.key}
                className="svg-point-group"
                onMouseEnter={() =>
                  setFig3Tooltip({
                    title: item.shortLabel,
                    lines: [
                      `Mean RM: ${formatNumber(item.reward, 3)}`,
                      `WikiText PPL: ${formatNumber(item.ppl, 2)}`,
                    ],
                    xPct: (item.cx / 440) * 100,
                    yPct: (Math.min(item.barTop, item.pplY ?? item.barTop) / 310) * 100,
                  })
                }
                onMouseLeave={() => setFig3Tooltip(null)}
              >
                <rect
                  x={item.cx - item.barW / 2}
                  y={item.barTop}
                  width={item.barW}
                  height={Math.max(4, item.bottom - item.barTop)}
                  rx={3}
                  fill={item.color}
                  fillOpacity={0.86}
                />
                <text
                  x={item.cx}
                  y={item.barTop - 5}
                  textAnchor="middle"
                  className="svg-point-label"
                >
                  {formatNumber(item.reward, 2)}
                </text>
                <text
                  x={item.cx}
                  y={292}
                  textAnchor="middle"
                  className="svg-axis-label"
                >
                  {item.shortLabel}
                </text>
              </g>
            ))}

            {fig3Data.pplPath && (
              <polyline
                fill="none"
                stroke="var(--chart-ppl-line)"
                strokeWidth="2.2"
                points={fig3Data.pplPath}
              />
            )}

            {fig3Data.items.map((item) =>
              item.pplY !== null ? (
                <g key={`${item.key}-ppl`} pointerEvents="none">
                  <polygon
                    points={`${item.cx},${item.pplY - 5} ${item.cx + 5},${item.pplY} ${item.cx},${item.pplY + 5} ${item.cx - 5},${item.pplY}`}
                    fill="var(--chart-ppl-line)"
                  />
                  <text
                    x={item.cx}
                    y={item.pplY + 14}
                    textAnchor="middle"
                    className="svg-ppl-tag"
                  >
                    {formatNumber(item.ppl, 2)}
                  </text>
                </g>
              ) : null
            )}
          </svg>

          {fig3Tooltip && (
            <div
              className="chart-hover-tooltip"
              style={{
                left: `${Math.min(Math.max(fig3Tooltip.xPct, 18), 82)}%`,
                top: `${Math.max(fig3Tooltip.yPct - 8, 8)}%`,
              }}
            >
              <strong>{fig3Tooltip.title}</strong>
              {fig3Tooltip.lines.map((line) => (
                <span key={line}>{line}</span>
              ))}
            </div>
          )}
        </div>
      </section>

      {/* Chart 4 (Figure 1 Reconstruction): Real Empirical Violin + Boxplot (or Mean ± SD) */}
      <section className="interactive-chart-card" data-testid="chart-reward-ci">
        <div className="interactive-chart-head">
          <div>
            <div className="interactive-chart-title">
              {rewardCiData.hasEmpirical
                ? "Phân phối Reward Score (Violin + Boxplot — 300 mẫu)"
                : "Phân phối Reward Score (Mean ± SD)"}
            </div>
            <div className="interactive-chart-sub">
              {rewardCiData.hasEmpirical
                ? "Phục dựng Figure 1 từ dữ liệu 300 mẫu thực nghiệm (KDE thực + Q1 / Median / Q3)"
                : "Điểm trung bình và độ lệch chuẩn trên tập kiểm thử"}
            </div>
          </div>
        </div>

        <div className="interactive-svg-wrap">
          <svg
            className="interactive-svg"
            viewBox="0 0 440 310"
            role="img"
            aria-label="Biểu đồ phân phối Reward Score"
          >
            <line x1="46" y1="22" x2="46" y2="274" className="svg-axis-line" />
            <line x1="46" y1="274" x2="394" y2="274" className="svg-axis-line" />
            <text
              x="14"
              y="148"
              textAnchor="middle"
              transform="rotate(-90 14 148)"
              className="svg-axis-label"
            >
              Frozen RM Score
            </text>

            {rewardCiData.items.map((item) => (
              <g
                key={item.key}
                className="svg-point-group"
                onMouseEnter={() =>
                  setCiTooltip({
                    title: item.shortLabel,
                    lines: rewardCiData.hasEmpirical
                      ? [
                          `Median: ${formatNumber(item.median, 3)} | Mean: ${formatNumber(item.reward, 3)}`,
                          `Q1: ${formatNumber(item.q1, 3)} | Q3: ${formatNumber(item.q3, 3)} (n=${item.count})`,
                        ]
                      : [
                          `Mean: ${formatNumber(item.reward, 4)}`,
                          `Std Dev: ±${formatNumber(item.std, 4)}`,
                        ],
                    xPct: (item.cx / 440) * 100,
                    yPct: (item.yMedian / 310) * 100,
                  })
                }
                onMouseLeave={() => setCiTooltip(null)}
              >
                {rewardCiData.hasEmpirical && item.violinPath ? (
                  <>
                    <path
                      d={item.violinPath}
                      fill={item.color}
                      fillOpacity={0.58}
                      stroke={item.color}
                      strokeWidth="1.4"
                    />
                    <line
                      x1={item.cx}
                      y1={item.yWhiskerTop}
                      x2={item.cx}
                      y2={item.yWhiskerBottom}
                      stroke="var(--chart-box-stroke)"
                      strokeWidth="1.2"
                    />
                    <rect
                      x={item.cx - 4}
                      y={item.yBoxTop}
                      width={8}
                      height={Math.max(4, item.yBoxBottom - item.yBoxTop)}
                      rx={2}
                      fill="rgba(255, 255, 255, 0.94)"
                      stroke="var(--chart-box-stroke)"
                      strokeWidth="1"
                    />
                    <line
                      x1={item.cx - 4}
                      y1={item.yMedian}
                      x2={item.cx + 4}
                      y2={item.yMedian}
                      stroke="#18221c"
                      strokeWidth="1.6"
                    />
                  </>
                ) : (
                  <>
                    <line
                      x1={item.cx}
                      y1={item.yWhiskerTop}
                      x2={item.cx}
                      y2={item.yWhiskerBottom}
                      stroke={item.color}
                      strokeWidth="3"
                      strokeLinecap="round"
                    />
                    <line
                      x1={item.cx - 6}
                      y1={item.yWhiskerTop}
                      x2={item.cx + 6}
                      y2={item.yWhiskerTop}
                      stroke={item.color}
                      strokeWidth="2"
                    />
                    <line
                      x1={item.cx - 6}
                      y1={item.yWhiskerBottom}
                      x2={item.cx + 6}
                      y2={item.yWhiskerBottom}
                      stroke={item.color}
                      strokeWidth="2"
                    />
                    <circle cx={item.cx} cy={item.yMean} r={5.5} fill={item.color} />
                  </>
                )}
                <text
                  x={item.cx}
                  y={292}
                  textAnchor="middle"
                  className="svg-axis-label"
                >
                  {item.shortLabel}
                </text>
              </g>
            ))}
          </svg>

          {ciTooltip && (
            <div
              className="chart-hover-tooltip"
              style={{
                left: `${Math.min(Math.max(ciTooltip.xPct, 18), 82)}%`,
                top: `${Math.max(ciTooltip.yPct - 10, 8)}%`,
              }}
            >
              <strong>{ciTooltip.title}</strong>
              {ciTooltip.lines.map((line) => (
                <span key={line}>{line}</span>
              ))}
            </div>
          )}
        </div>
      </section>
      </div>

      {/* Nhánh biểu đồ 2: Gamma-Sweep Pareto + Độ dài Token & Lặp 4-gram */}
      <div className="metrics-snap-page chart-branch-pair">
      {/* Chart 2 (Figure 6 Reconstruction): Gamma-Sweep Dual-Axis Curve */}
      <section className="interactive-chart-card" data-testid="chart-gamma-pareto">
        <div className="interactive-chart-head">
          <div>
            <div className="interactive-chart-title">
              γ-Sweep Pareto Trade-off — Reward (↑) vs WikiText PPL (↓)
            </div>
            <div className="interactive-chart-sub">
              Phục dựng Figure 6: Xanh dương = RM Reward · Đỏ nét đứt = PPL · Sao/Vuông = LC-PPO-ptx
            </div>
          </div>
        </div>

        <div className="interactive-svg-wrap">
          <svg
            className="interactive-svg"
            viewBox="0 0 440 310"
            role="img"
            aria-label="Biểu đồ đường cong Pareto gamma-sweep"
          >
            <line x1="52" y1="26" x2="52" y2="274" className="svg-axis-line" />
            <line x1="388" y1="26" x2="388" y2="274" className="svg-axis-line" />
            <line x1="52" y1="274" x2="388" y2="274" className="svg-axis-line" />

            <text
              x="14"
              y="150"
              textAnchor="middle"
              transform="rotate(-90 14 150)"
              className="svg-axis-label"
              style={{ fill: "var(--chart-rm-line)" }}
            >
              Mean RM (↑)
            </text>
            <text
              x="426"
              y="150"
              textAnchor="middle"
              transform="rotate(90 426 150)"
              className="svg-axis-label"
              style={{ fill: "var(--chart-ppl-line)" }}
            >
              WikiText PPL (↓)
            </text>

            {fig6Data.basePplY !== null && (
              <>
                <line
                  x1="52"
                  y1={fig6Data.basePplY}
                  x2="388"
                  y2={fig6Data.basePplY}
                  stroke="#7f8c8d"
                  strokeWidth="1.2"
                  strokeDasharray="3 3"
                />
                <text
                  x="384"
                  y={fig6Data.basePplY - 4}
                  textAnchor="end"
                  className="svg-axis-label"
                >
                  Base PPL ({formatNumber(fig6Data.basePpl, 2)})
                </text>
              </>
            )}

            {fig6Data.rmPolyline && (
              <polyline
                fill="none"
                stroke="var(--chart-rm-line)"
                strokeWidth="2.4"
                points={fig6Data.rmPolyline}
              />
            )}

            {fig6Data.pplPolyline && (
              <polyline
                fill="none"
                stroke="var(--chart-ppl-line)"
                strokeWidth="2.2"
                strokeDasharray="5 4"
                points={fig6Data.pplPolyline}
              />
            )}

            {fig6Data.points.map((pt) => (
              <g
                key={pt.model_key}
                className="svg-point-group"
                onMouseEnter={() =>
                  setParetoTooltip({
                    title: pt.label,
                    lines: [
                      `γ = ${pt.gamma}`,
                      `RM: ${formatNumber(pt.mean_reward, 3)} | PPL: ${formatNumber(pt.wikitext_ppl, 2)}`,
                      `Tax recovery: ${formatNumber(pt.tax_recovery_pct_vs_ppo_pure, 1)}%`,
                    ],
                    xPct: (pt.cx / 440) * 100,
                    yPct: ((pt.rmY ?? pt.pplY ?? 140) / 310) * 100,
                  })
                }
                onMouseLeave={() => setParetoTooltip(null)}
              >
                {pt.rmY !== null && (
                  <>
                    <circle cx={pt.cx} cy={pt.rmY} r={5.5} fill="var(--chart-rm-line)" />
                    <text
                      x={pt.cx}
                      y={pt.rmY - 9}
                      textAnchor="middle"
                      className="svg-point-label"
                      style={{ fill: "var(--chart-rm-line)" }}
                    >
                      {formatNumber(pt.mean_reward, 3)}
                    </text>
                  </>
                )}
                {pt.pplY !== null && (
                  <>
                    <polygon
                      points={`${pt.cx},${pt.pplY - 5} ${pt.cx + 5},${pt.pplY} ${pt.cx},${pt.pplY + 5} ${pt.cx - 5},${pt.pplY}`}
                      fill="var(--chart-ppl-line)"
                    />
                    <text
                      x={pt.cx}
                      y={pt.pplY + 14}
                      textAnchor="middle"
                      className="svg-ppl-tag"
                    >
                      {formatNumber(pt.wikitext_ppl, 2)}
                    </text>
                  </>
                )}
                <text x={pt.cx} y={292} textAnchor="middle" className="svg-axis-label">
                  γ={pt.gamma}
                </text>
              </g>
            ))}

            {fig6Data.lcMapped && (
              <g
                className="svg-point-group"
                onMouseEnter={() =>
                  setParetoTooltip({
                    title: fig6Data.lcMapped!.label,
                    lines: [
                      `RM: ${formatNumber(fig6Data.lcMapped!.mean_reward, 3)}`,
                      `PPL: ${formatNumber(fig6Data.lcMapped!.wikitext_ppl, 2)}`,
                    ],
                    xPct: (fig6Data.lcMapped!.cx / 440) * 100,
                    yPct: ((fig6Data.lcMapped!.rmY ?? 140) / 310) * 100,
                  })
                }
                onMouseLeave={() => setParetoTooltip(null)}
              >
                {fig6Data.lcMapped.rmY !== null && (
                  <polygon
                    points={`${fig6Data.lcMapped.cx},${fig6Data.lcMapped.rmY - 7} ${fig6Data.lcMapped.cx + 2.5},${fig6Data.lcMapped.rmY - 2} ${fig6Data.lcMapped.cx + 7},${fig6Data.lcMapped.rmY - 2} ${fig6Data.lcMapped.cx + 3.5},${fig6Data.lcMapped.rmY + 2} ${fig6Data.lcMapped.cx + 5},${fig6Data.lcMapped.rmY + 7} ${fig6Data.lcMapped.cx},${fig6Data.lcMapped.rmY + 4} ${fig6Data.lcMapped.cx - 5},${fig6Data.lcMapped.rmY + 7} ${fig6Data.lcMapped.cx - 3.5},${fig6Data.lcMapped.rmY + 2} ${fig6Data.lcMapped.cx - 7},${fig6Data.lcMapped.rmY - 2} ${fig6Data.lcMapped.cx - 2.5},${fig6Data.lcMapped.rmY - 2}`}
                    fill="#2e7d32"
                  />
                )}
                {fig6Data.lcMapped.pplY !== null && (
                  <rect
                    x={fig6Data.lcMapped.cx - 5}
                    y={fig6Data.lcMapped.pplY - 5}
                    width={10}
                    height={10}
                    rx={2}
                    fill="#ef6c00"
                  />
                )}
              </g>
            )}
          </svg>

          {paretoTooltip && (
            <div
              className="chart-hover-tooltip"
              style={{
                left: `${Math.min(Math.max(paretoTooltip.xPct, 18), 82)}%`,
                top: `${Math.max(paretoTooltip.yPct - 10, 8)}%`,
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

      {/* Chart 3: Token Length & 4-gram Repetition */}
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
      </div>

      {/* Nhánh biểu đồ 3: Pairwise Win/Tie/Lose chia 2 cột + Ảnh gốc 300 DPI */}
      {(winRates.length > 0 || rawFiguresSlot) && (
        <div className="metrics-snap-page chart-branch-single">
          {winRates.length > 0 && (
            <section
              className="interactive-chart-card interactive-chart-wide"
              data-testid="chart-win-tie-lose"
            >
              <div className="interactive-chart-head">
                <div>
                  <div className="interactive-chart-title">
                    Pairwise Win / Tie / Lose Rates (InstructGPT Style)
                  </div>
                  <div className="interactive-chart-sub">
                    Chọn 1 mô hình để lọc các cặp liên quan hoặc xem toàn bộ (50% Parity · Xanh = Win · Xám = Tie · Đỏ = Lose)
                  </div>
                </div>
              </div>

              <div className="win-filter-bar" role="group" aria-label="Lọc theo mô hình Pairwise">
                <button
                  type="button"
                  className={`win-filter-chip ${selectedPairModel === null ? "is-active" : ""}`}
                  onClick={() => setSelectedPairModel(null)}
                >
                  Tất cả ({winRates.length})
                </button>
                {pairModels.map((modelName) => {
                  const active = selectedPairModel === modelName;
                  return (
                    <button
                      key={modelName}
                      type="button"
                      className={`win-filter-chip ${active ? "is-active" : ""}`}
                      onClick={() => setSelectedPairModel(active ? null : modelName)}
                    >
                      {modelName}
                    </button>
                  );
                })}
              </div>

              {selectedPairModel || filteredWinRates.length <= 6 ? (
                <div className="win-rate-single-col">
                  {renderWinRateColumn(filteredWinRates, true)}
                </div>
              ) : (
                <div className="win-rate-split-grid">
                  {renderWinRateColumn(filteredWinRates.slice(0, winMid))}
                  {renderWinRateColumn(filteredWinRates.slice(winMid))}
                </div>
              )}
            </section>
          )}
          {rawFiguresSlot}
        </div>
      )}
    </div>
  );
}
