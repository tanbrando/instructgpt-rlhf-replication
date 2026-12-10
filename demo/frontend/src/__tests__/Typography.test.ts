import { describe, it, expect } from "vitest";
// @ts-expect-error node:fs is available in Vitest runtime without @types/node
import fs from "node:fs";
// @ts-expect-error node:path is available in Vitest runtime without @types/node
import path from "node:path";
// @ts-expect-error node:process is available in Vitest runtime without @types/node
import nodeProcess from "node:process";

const FRONTEND_DIR = nodeProcess.cwd();

describe("MOSS / KIT Typography & Borderless Theme", () => {
  it("index.html loads Inter and JetBrains Mono with display=swap", () => {
    const html = fs.readFileSync(path.join(FRONTEND_DIR, "index.html"), "utf-8");
    expect(html).toContain("fonts.googleapis.com");
    expect(html).toContain("family=Inter:");
    expect(html).toContain("JetBrains+Mono");
    expect(html).toContain("display=swap");
  });

  it("studio.css defines MOSS/KIT color tokens, Inter font, and contains zero box borders", () => {
    const css = fs.readFileSync(
      path.join(FRONTEND_DIR, "src", "styles", "studio.css"),
      "utf-8"
    );
    expect(css.toLowerCase()).toContain("#5b6b4f");
    expect(css.toLowerCase()).toContain("#c7d1be");
    expect(css.toLowerCase()).toContain("#dfd9cc");
    expect(css.toLowerCase()).toContain("#edeae0");
    expect(css.toLowerCase()).toContain("#2e342a");
    expect(css).toMatch(/--font-ui:\s*"Inter"[^;]*sans-serif;/);
    expect(css).toMatch(/--font-mono:\s*"JetBrains Mono"[^;]*monospace;/);
    expect(css).toContain("tabular-nums");

    // Ensure zero solid/dashed borders remain on UI elements
    expect(css).not.toMatch(/\bborder(?:-(?:top|right|bottom|left))?:\s*[1-9]\d*(?:\.\d+)?px\s+solid/i);
    expect(css).not.toMatch(/\bborder(?:-(?:top|right|bottom|left))?:\s*[1-9]\d*(?:\.\d+)?px\s+dashed/i);
  });
});
