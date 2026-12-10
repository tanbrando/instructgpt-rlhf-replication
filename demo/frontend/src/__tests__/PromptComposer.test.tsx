import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { PromptComposer } from "../components/PromptComposer";
import type { PresetPrompt } from "../types/api";

const PRESETS: PresetPrompt[] = [
  {
    id: "p1",
    chip: "Giải thích Alignment Tax",
    label: "3H",
    category: "open_qa",
    instruction: "Explain alignment tax in RLHF.",
    context: "",
  },
];

function makeBaseProps(overrides: Partial<React.ComponentProps<typeof PromptComposer>> = {}) {
  return {
    mode: "fullscreen" as const,
    presets: PRESETS,
    instruction: "Explain alignment tax",
    context: "",
    maxNewTokens: 128,
    temperature: 0.6,
    forceOffline: false,
    includeGammaSweep: false,
    isLoading: false,
    hasExistingResult: false,
    resultLayout: "arc" as const,
    onChangeInstruction: vi.fn(),
    onChangeContext: vi.fn(),
    onChangeMaxNewTokens: vi.fn(),
    onChangeTemperature: vi.fn(),
    onChangeForceOffline: vi.fn(),
    onChangeIncludeGammaSweep: vi.fn(),
    onChangeResultLayout: vi.fn(),
    onOpenMetricsTable: vi.fn(),
    onSelectPreset: vi.fn(),
    onSubmit: vi.fn(),
    onExpand: vi.fn(),
    onReturnToResults: vi.fn(),
    onOpenSamplePicker: vi.fn(),
    ...overrides,
  };
}

describe("PromptComposer", () => {
  it("submits on Enter in fullscreen mode and allows Shift+Enter for newline", async () => {
    const onSubmit = vi.fn();
    const user = userEvent.setup();
    render(<PromptComposer {...makeBaseProps({ onSubmit })} />);

    const textarea = screen.getByLabelText("Câu hỏi hoặc chỉ dẫn");
    await user.click(textarea);
    await user.keyboard("{Shift>}{Enter}{/Shift}");
    expect(onSubmit).not.toHaveBeenCalled();

    await user.keyboard("{Enter}");
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });

  it("shows return-to-results button and returns on wheel down when result exists, ignoring scrollable textarea wheel", async () => {
    const onReturnToResults = vi.fn();
    const user = userEvent.setup();
    render(
      <PromptComposer
        {...makeBaseProps({ hasExistingResult: true, onReturnToResults })}
      />
    );

    const returnBtn = screen.getByRole("button", { name: /Quay lại kết quả/i });
    await user.click(returnBtn);
    expect(onReturnToResults).toHaveBeenCalledTimes(1);

    // Wheel inside a scrollable textarea must NOT trigger return
    const textarea = screen.getByLabelText("Câu hỏi hoặc chỉ dẫn");
    Object.defineProperty(textarea, "scrollHeight", { value: 300, configurable: true });
    Object.defineProperty(textarea, "clientHeight", { value: 100, configurable: true });
    fireEvent.wheel(textarea, { deltaY: 80 });
    expect(onReturnToResults).toHaveBeenCalledTimes(1);

    // Wheel on outer fullscreen stage triggers return
    const stage = screen.getByTestId("prompt-fullscreen-stage");
    fireEvent.wheel(stage, { deltaY: 80 });
    expect(onReturnToResults).toHaveBeenCalledTimes(2);

    // When Advanced Options are open, wheel must NOT jump back to results
    await user.click(screen.getByRole("button", { name: "Tùy chọn" }));
    fireEvent.wheel(stage, { deltaY: 80 });
    expect(onReturnToResults).toHaveBeenCalledTimes(2);
  });

  it("renders transparent 1-row bar with icon-based prompt-again and view-mode switches", async () => {
    const onExpand = vi.fn();
    const onChangeResultLayout = vi.fn();
    const onOpenMetricsTable = vi.fn();
    const user = userEvent.setup();
    render(
      <PromptComposer
        {...makeBaseProps({
          mode: "collapsed",
          hasExistingResult: true,
          onExpand,
          onChangeResultLayout,
          onOpenMetricsTable,
        })}
      />
    );

    const promptAgainIconBtn = screen.getByRole("button", { name: "Nhập lại prompt" });
    expect(promptAgainIconBtn.querySelector("svg")).not.toBeNull();
    await user.click(promptAgainIconBtn);
    expect(onExpand).toHaveBeenCalledTimes(1);

    const arcBtn = screen.getByRole("button", { name: "Xem từng mô hình" });
    const colsBtn = screen.getByRole("button", { name: "Xem chung 3 ngăn" });
    const tableBtn = screen.getByRole("button", { name: "Bảng so sánh chỉ số" });
    expect(arcBtn.querySelector("svg")).not.toBeNull();
    expect(colsBtn.querySelector("svg")).not.toBeNull();
    expect(tableBtn.querySelector("svg")).not.toBeNull();

    await user.click(colsBtn);
    expect(onChangeResultLayout).toHaveBeenCalledWith("columns");
    await user.click(tableBtn);
    expect(onOpenMetricsTable).toHaveBeenCalledTimes(1);
  });
});
