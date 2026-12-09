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
  matchedPrompt,
  matchedSampleId,
  latencySec,
}) => {
  const isLive = mode === "live";

  return (
    <div className="status-banner-wrap">
      <div className="status-banner-line">
        <span className="status-pill">
          <span className={`status-dot ${isLive ? "dot-live" : "dot-offline"}`} />
          {isLive ? "Live GPU (Modal T4)" : "Offline Fallback"}
        </span>
        <span>{statusBanner}</span>
        {isLive && latencySec !== null && latencySec !== undefined && (
          <span className="metric-pill pill-neutral">{latencySec.toFixed(2)}s</span>
        )}
      </div>
      {!isLive && matchedPrompt && (
        <div className="matched-note">
          Đang đối chiếu với mẫu Offline
          {matchedSampleId ? ` (#${matchedSampleId})` : ""}:{" "}
          <span>{matchedPrompt}</span>
        </div>
      )}
    </div>
  );
};
