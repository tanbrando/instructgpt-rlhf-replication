import type { ModelOutput } from "../types/api";

export interface BestMetricWinners {
  bestRm1Keys: Set<string>;
  bestRm2Keys: Set<string>;
  bestLengthKeys: Set<string>;
  bestRepKeys: Set<string>;
}

const EPS = 1e-4;
const BAND_MIN = 30;
const BAND_MAX = 90;
const BAND_CENTER = 60;

function lengthPenalty(tokens: number): [number, number] {
  const distOutside =
    tokens < BAND_MIN ? BAND_MIN - tokens : tokens > BAND_MAX ? tokens - BAND_MAX : 0;
  return [distOutside, Math.abs(tokens - BAND_CENTER)];
}

export function computeBestMetrics(
  outputs: Record<string, ModelOutput>,
  candidateKeys?: string[]
): BestMetricWinners {
  const keys = (candidateKeys ?? Object.keys(outputs)).filter(
    (k) => Boolean(outputs[k]?.available)
  );

  const bestRm1Keys = new Set<string>();
  const bestRm2Keys = new Set<string>();
  const bestLengthKeys = new Set<string>();
  const bestRepKeys = new Set<string>();

  if (keys.length === 0) {
    return { bestRm1Keys, bestRm2Keys, bestLengthKeys, bestRepKeys };
  }

  let maxRm1 = -Infinity;
  for (const k of keys) {
    const v = outputs[k].rm_score;
    if (typeof v === "number" && Number.isFinite(v) && v > maxRm1) maxRm1 = v;
  }
  if (maxRm1 > -Infinity) {
    for (const k of keys) {
      const v = outputs[k].rm_score;
      if (typeof v === "number" && Number.isFinite(v) && Math.abs(v - maxRm1) <= EPS) {
        bestRm1Keys.add(k);
      }
    }
  }

  let maxRm2 = -Infinity;
  for (const k of keys) {
    const v = outputs[k].rm2_score;
    if (typeof v === "number" && Number.isFinite(v) && v > maxRm2) maxRm2 = v;
  }
  if (maxRm2 > -Infinity) {
    for (const k of keys) {
      const v = outputs[k].rm2_score;
      if (typeof v === "number" && Number.isFinite(v) && Math.abs(v - maxRm2) <= EPS) {
        bestRm2Keys.add(k);
      }
    }
  }

  let minRep = Infinity;
  for (const k of keys) {
    const v = outputs[k].repetition_4gram_pct;
    if (v < minRep) minRep = v;
  }
  if (minRep < Infinity) {
    for (const k of keys) {
      if (Math.abs(outputs[k].repetition_4gram_pct - minRep) <= EPS) {
        bestRepKeys.add(k);
      }
    }
  }

  let bestLenScore: [number, number] | null = null;
  for (const k of keys) {
    const score = lengthPenalty(outputs[k].token_length);
    if (
      bestLenScore === null ||
      score[0] < bestLenScore[0] ||
      (score[0] === bestLenScore[0] && score[1] < bestLenScore[1])
    ) {
      bestLenScore = score;
    }
  }
  if (bestLenScore !== null) {
    for (const k of keys) {
      const score = lengthPenalty(outputs[k].token_length);
      if (score[0] === bestLenScore[0] && score[1] === bestLenScore[1]) {
        bestLengthKeys.add(k);
      }
    }
  }

  return { bestRm1Keys, bestRm2Keys, bestLengthKeys, bestRepKeys };
}
