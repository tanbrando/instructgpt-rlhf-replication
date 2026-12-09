import React from "react";

export type StudioTab = "compare" | "samples" | "metrics";

interface TopBarProps {
  activeTab: StudioTab;
  onSelectTab: (tab: StudioTab) => void;
  modalConfigured: boolean;
}

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onSelectTab,
  modalConfigured,
}) => {
  return (
    <header className="studio-topbar">
      <div className="studio-brand">
        <span className="brand-mark">RL</span>
        <div>
          <div className="brand-title">InstructGPT RLHF Studio</div>
          <div className="brand-sub">
            Pythia-1.4B + LoRA · So sánh 6–9 Mô hình &amp; Phân tích Alignment Tax
          </div>
        </div>
      </div>

      <div className="topbar-right">
        <nav className="tab-nav" aria-label="Điều hướng chính">
          <button
            type="button"
            className={`tab-btn ${activeTab === "compare" ? "active" : ""}`}
            onClick={() => onSelectTab("compare")}
          >
            So sánh trực tiếp
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "samples" ? "active" : ""}`}
            onClick={() => onSelectTab("samples")}
          >
            Kho 300 mẫu Benchmark
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "metrics" ? "active" : ""}`}
            onClick={() => onSelectTab("metrics")}
          >
            Tổng hợp chỉ số &amp; Biểu đồ
          </button>
        </nav>

        <span className="status-pill">
          <span
            className={`status-dot ${modalConfigured ? "dot-live" : "dot-offline"}`}
          />
          {modalConfigured ? "Live Modal T4" : "Offline Fallback"}
        </span>
      </div>
    </header>
  );
};
