import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FloatingDock } from "../components/FloatingDock";

describe("FloatingDock", () => {
  it("starts hidden and smoothly reveals when pointer approaches bottom edge", () => {
    Object.defineProperty(window, "innerHeight", { value: 800, configurable: true });
    const onSelect = vi.fn();
    render(
      <FloatingDock activeTab="compare" onSelectTab={onSelect} modalConfigured={false} />
    );

    const nav = screen.getByRole("navigation", { name: "Điều hướng chính" });
    expect(nav).toHaveAttribute("data-visible", "false");

    fireEvent.mouseMove(window, { clientY: 780 });
    expect(nav).toHaveAttribute("data-visible", "true");

    fireEvent.mouseMove(window, { clientY: 120 });
    expect(nav).toHaveAttribute("data-visible", "false");
  });

  it("renders exactly 2 main tabs, stays visible on keyboard focus, and switches tabs", async () => {
    const onSelect = vi.fn();
    const user = userEvent.setup();
    render(
      <FloatingDock activeTab="compare" onSelectTab={onSelect} modalConfigured={true} />
    );

    const nav = screen.getByRole("navigation", { name: "Điều hướng chính" });
    const compareBtn = screen.getByRole("button", { name: "So sánh trực tiếp" });
    const metricsBtn = screen.getByRole("button", { name: "Tổng hợp chỉ số" });
    expect(screen.getAllByRole("button")).toHaveLength(2);

    fireEvent.focus(metricsBtn);
    expect(nav).toHaveAttribute("data-visible", "true");

    fireEvent.blur(metricsBtn, { relatedTarget: null });
    expect(nav).toHaveAttribute("data-visible", "false");

    await user.click(metricsBtn);
    expect(onSelect).toHaveBeenCalledWith("metrics");
    expect(compareBtn).toBeInTheDocument();
  });

  it("renders icon-based theme toggle button when onToggleTheme is provided", async () => {
    const onSelect = vi.fn();
    const onToggleTheme = vi.fn();
    const user = userEvent.setup();
    render(
      <FloatingDock
        activeTab="compare"
        onSelectTab={onSelect}
        modalConfigured={false}
        theme="light"
        onToggleTheme={onToggleTheme}
      />
    );

    const toggleBtn = screen.getByRole("button", { name: /Chuyển sang chế độ tối/i });
    expect(toggleBtn).toHaveAttribute("aria-pressed", "false");
    await user.click(toggleBtn);
    expect(onToggleTheme).toHaveBeenCalledTimes(1);
  });
});
