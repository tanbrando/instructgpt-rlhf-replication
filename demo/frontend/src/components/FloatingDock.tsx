import React, { useEffect, useState } from "react";

export type StudioTab = "compare" | "metrics";
export type StudioTheme = "light" | "dark";

interface FloatingDockProps {
  activeTab: StudioTab;
  onSelectTab: (tab: StudioTab) => void;
  modalConfigured: boolean;
  theme?: StudioTheme;
  onToggleTheme?: () => void;
}

const REVEAL_THRESHOLD_PX = 96;
const HIDE_THRESHOLD_PX = 140;

export const FloatingDock: React.FC<FloatingDockProps> = ({
  activeTab,
  onSelectTab,
  modalConfigured,
  theme = "light",
  onToggleTheme,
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

        {onToggleTheme && (
          <button
            type="button"
            className="dock-theme-btn"
            onClick={onToggleTheme}
            title={theme === "dark" ? "Chuyển sang chế độ sáng" : "Chuyển sang chế độ tối"}
            aria-label={theme === "dark" ? "Chuyển sang chế độ sáng" : "Chuyển sang chế độ tối"}
            aria-pressed={theme === "dark"}
          >
            {theme === "dark" ? (
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <circle cx="12" cy="12" r="4" />
                <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
              </svg>
            ) : (
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
              </svg>
            )}
          </button>
        )}
      </nav>
    </div>
  );
};
