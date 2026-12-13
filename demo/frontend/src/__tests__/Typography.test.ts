import { describe, it, expect } from "vitest";
// @ts-expect-error node:fs is available in Vitest runtime without @types/node
import fs from "node:fs";
// @ts-expect-error node:path is available in Vitest runtime without @types/node
import path from "node:path";
// @ts-expect-error node:process is available in Vitest runtime without @types/node
import nodeProcess from "node:process";

const FRONTEND_DIR = nodeProcess.cwd();

describe("CALM / SYSTEM Typography, Scrollbar & Borderless Theme", () => {
  it("index.html loads Inter and JetBrains Mono with display=swap", () => {
    const html = fs.readFileSync(path.join(FRONTEND_DIR, "index.html"), "utf-8");
    expect(html).toContain("fonts.googleapis.com");
    expect(html).toContain("family=Inter:");
    expect(html).toContain("JetBrains+Mono");
    expect(html).toContain("display=swap");
  });

  it("studio.css defines CALM/SYSTEM Forest green, hidden scrollbars, 100vh lock, and zero box borders", () => {
    const css = fs.readFileSync(
      path.join(FRONTEND_DIR, "src", "styles", "studio.css"),
      "utf-8"
    );
    expect(css.toLowerCase()).toContain("#0f5132");
    expect(css.toLowerCase()).toContain("#b7d9c1");
    expect(css.toLowerCase()).toContain("#faf9f4");
    expect(css.toLowerCase()).toContain("#d6d3c8");
    expect(css).toContain("scrollbar-width: none");
    expect(css).toContain("::-webkit-scrollbar");
    expect(css).toContain("height: 100vh");
    expect(css).toMatch(/--font-ui:\s*"Inter"[^;]*sans-serif;/);
    expect(css).toMatch(/--font-mono:\s*"JetBrains Mono"[^;]*monospace;/);
    expect(css).toContain("tabular-nums");

    // Ensure zero solid/dashed borders remain on UI elements
    expect(css).not.toMatch(/\bborder(?:-(?:top|right|bottom|left))?:\s*[1-9]\d*(?:\.\d+)?px\s+solid/i);
    expect(css).not.toMatch(/\bborder(?:-(?:top|right|bottom|left))?:\s*[1-9]\d*(?:\.\d+)?px\s+dashed/i);
  });

  it("studio.css uses generous page/3-col padding, intersecting sketch frame, and height bounds", () => {
    const css = fs.readFileSync(
      path.join(FRONTEND_DIR, "src", "styles", "studio.css"),
      "utf-8"
    );
    expect(css).toContain(".spotlight-paper-card");
    expect(css).toContain(".spotlight-paper-card::before");
    expect(css).toContain(".spotlight-paper-card::after");
    expect(css).toMatch(/\.studio-shell\s*\{[^}]*padding:\s*24px\s+44px\s+28px/s);
    expect(css).toMatch(/\.h-section-slide\s*\{[^}]*padding:\s*20px\s+18px\s+26px/s);
    expect(css).toMatch(/\.spotlight-paper-card\s*\{[^}]*border-radius:\s*0/s);
    expect(css).toMatch(/\.spotlight-paper-card\s*\{[^}]*min-height:[^;]+;\s*max-height:\s*100%/s);
    expect(css).toMatch(/\.resp-card\s*\{[^}]*border-radius:\s*0/s);
  });
});
