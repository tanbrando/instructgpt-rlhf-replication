export interface TextSegment {
  text: string;
  repeated: boolean;
}

const MARKER_LINE_RE = /^\s*###\s*(Explanation|Example|Output|Task|Instruction|Input|Response)\s*:/i;

function normalizeUnit(unit: string): string {
  return unit
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function extractFourGrams(normText: string): string[] {
  const words = normText.split(" ").filter(Boolean);
  if (words.length < 4) return [];
  const grams: string[] = [];
  for (let i = 0; i <= words.length - 4; i++) {
    grams.push(words.slice(i, i + 4).join(" "));
  }
  return grams;
}

/**
 * Splits a model response into clean vs repeated segments (from 2nd occurrence onward
 * or degeneration marker lines) so presenters can visually spot repetition at a glance.
 */
export function segmentRepeatedText(text: string): TextSegment[] {
  if (!text) return [];

  // Split preserving newlines and sentence boundaries
  const parts = text.split(/(\n+|(?<=[.!?])\s+)/);
  const seenUnits = new Set<string>();
  const seenGrams = new Set<string>();
  const rawSegments: TextSegment[] = [];

  for (const part of parts) {
    if (!part) continue;
    if (/^\s+$/.test(part)) {
      rawSegments.push({ text: part, repeated: false });
      continue;
    }

    const isMarker = MARKER_LINE_RE.test(part);
    const norm = normalizeUnit(part);
    const grams = extractFourGrams(norm);

    let isRepeated = isMarker;
    if (!isRepeated && norm.length >= 12) {
      if (seenUnits.has(norm)) {
        isRepeated = true;
      } else if (grams.length >= 2) {
        const matchedCount = grams.filter((g) => seenGrams.has(g)).length;
        if (matchedCount / grams.length >= 0.5) {
          isRepeated = true;
        }
      }
    }

    if (norm.length >= 12) {
      seenUnits.add(norm);
    }
    for (const g of grams) {
      seenGrams.add(g);
    }

    rawSegments.push({ text: part, repeated: isRepeated });
  }

  // Merge adjacent segments with same repeated flag
  const merged: TextSegment[] = [];
  for (const seg of rawSegments) {
    const prev = merged[merged.length - 1];
    if (prev && prev.repeated === seg.repeated) {
      prev.text += seg.text;
    } else {
      merged.push({ ...seg });
    }
  }
  return merged;
}
