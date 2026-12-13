import React from "react";
import type { ExecutionMode } from "../types/api";

interface StatusBannerProps {
  mode: ExecutionMode;
  statusBanner: string;
  matchedPrompt?: string;
  matchedSampleId?: string | null;
  latencySec?: number | null;
}

export const StatusBanner: React.FC<StatusBannerProps> = ({
  mode,
  statusBanner,
  latencySec,
}) => {
  if (mode !== "live") {
    return null;
  }

  return (
    <div className="status-banner-wrap">
      <div className="status-banner-line">
        <span className="status-pill">
          <span className="status-dot dot-live" />
          Live GPU (Modal T4)
        </span>
        <span>{statusBanner}</span>
        {latencySec !== null && latencySec !== undefined && (
          <span className="metric-pill pill-neutral">{latencySec.toFixed(2)}s</span>
        )}
      </div>
    </div>
  );
};
