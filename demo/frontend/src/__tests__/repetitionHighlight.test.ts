import { describe, it, expect } from "vitest";
import { segmentRepeatedText } from "../utils/repetitionHighlight";

describe("segmentRepeatedText", () => {
  it("marks repeated sentences and marker loops from the second occurrence onward", () => {
    const input =
      "Anime is a Japanese art form. Anime is a Japanese art form.\n### Explanation:\nExtra text.";
    const segments = segmentRepeatedText(input);
    const repeated = segments.filter((s) => s.repeated).map((s) => s.text);
    const clean = segments.filter((s) => !s.repeated).map((s) => s.text);

    expect(clean.join("")).toContain("Anime is a Japanese art form.");
    expect(repeated.join(" ")).toContain("Anime is a Japanese art form.");
    expect(repeated.join(" ")).toContain("### Explanation:");
  });

  it("returns a single non-repeated segment for clean unique text", () => {
    const segments = segmentRepeatedText("RLHF aligns language models with human preferences.");
    expect(segments.every((s) => !s.repeated)).toBe(true);
  });
});
