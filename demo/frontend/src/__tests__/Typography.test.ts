import { describe, it, expect } from "vitest";
// @ts-expect-error node:fs is available in Vitest runtime without @types/node
import fs from "node:fs";
// @ts-expect-error node:path is available in Vitest runtime without @types/node
import path from "node:path";
// @ts-expect-error node:process is available in Vitest runtime without @types/node
import nodeProcess from "node:process";

const FRONTEND_DIR = nodeProcess.cwd();

describe("Sky-Editorial Typography Configuration", () => {
  it("index.html loads Playfair Display, Be Vietnam Pro, and JetBrains Mono with display=swap", () => {
    const html = fs.readFileSync(path.join(FRONTEND_DIR, "index.html"), "utf-8");
    expect(html).toContain("fonts.googleapis.com");
    expect(html).toContain("Playfair+Display");
    expect(html).toContain("Be+Vietnam+Pro");
    expect(html).toContain("JetBrains+Mono");
    expect(html).toContain("display=swap");
  });

  it("studio.css defines --font-display, --font-ui, --font-mono with fallbacks and applies them", () => {
    const css = fs.readFileSync(
      path.join(FRONTEND_DIR, "src", "styles", "studio.css"),
      "utf-8"
    );
    expect(css).toMatch(/--font-display:\s*"Playfair Display"[^;]*serif;/);
    expect(css).toMatch(/--font-ui:\s*"Be Vietnam Pro"[^;]*sans-serif;/);
    expect(css).toMatch(/--font-mono:\s*"JetBrains Mono"[^;]*monospace;/);
    expect(css).toMatch(/font-family:\s*var\(--font-display\)/);
    expect(css).toMatch(/font-family:\s*var\(--font-mono\)/);
    expect(css).toContain("tabular-nums");
  });
});
