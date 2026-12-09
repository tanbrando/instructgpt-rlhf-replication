import React, { useEffect, useState } from "react";

export type StudioTab = "compare" | "metrics";

interface FloatingDockProps {
  activeTab: StudioTab;
  onSelectTab: (tab: StudioTab) => void;
  modalConfigured: boolean;
}

const REVEAL_THRESHOLD_PX = 96;
const HIDE_THRESHOLD_PX = 140;

export const FloatingDock: React.FC<FloatingDockProps> = ({
  activeTab,
  onSelectTab,
  modalConfigured,
}) => {
  const [nearBottom, setNearBottom] = useState(false);
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    const handleMouseMove = (event: MouseEvent) => {
      const distFromBottom = window.innerHeight - event.clientY;
      if (distFromBottom <= REVEAL_THRESHOLD_PX) {
        setNearBottom(true);
      } else if (distFromBottom > HIDE_THRESHOLD_PX) {
        setNearBottom(false);
      }
    };

    const handleMouseLeave = () => {
      setNearBottom(false);
    };

    window.addEventListener("mousemove", handleMouseMove, { passive: true });
    document.addEventListener("mouseleave", handleMouseLeave);
    return () => {
      window.removeEventListener("mousemove", handleMouseMove);
      document.removeEventListener("mouseleave", handleMouseLeave);
    };
  }, []);

  const isVisible = nearBottom || hovered || focused;

  return (
    <div
      className="floating-dock-zone"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <div
        className={`dock-edge-hint ${isVisible ? "is-hidden" : ""}`}
        aria-hidden="true"
        onClick={() => setNearBottom(true)}
      />

      <nav
        className={`floating-dock-pill ${isVisible ? "is-visible" : ""}`}
        aria-label="Điều hướng chính"
        data-visible={String(isVisible)}
        onFocus={() => setFocused(true)}
        onBlur={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            setFocused(false);
          }
        }}
      >
        <button
          type="button"
          className={`dock-tab-btn ${activeTab === "compare" ? "active" : ""}`}
          onClick={() => onSelectTab("compare")}
        >
          So sánh trực tiếp
        </button>

        <button
          type="button"
          className={`dock-tab-btn ${activeTab === "metrics" ? "active" : ""}`}
          onClick={() => onSelectTab("metrics")}
        >
          Tổng hợp chỉ số
        </button>

        <span
          className="dock-mode-indicator"
          title={modalConfigured ? "Đã cấu hình Live Modal T4" : "Chế độ Offline Fallback"}
        >
          <span className={`status-dot ${modalConfigured ? "dot-live" : "dot-offline"}`} />
          {modalConfigured ? "Live T4" : "Offline"}
        </span>
      </nav>
    </div>
  );
};
