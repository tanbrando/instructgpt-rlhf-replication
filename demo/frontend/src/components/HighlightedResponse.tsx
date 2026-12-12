import React, { useMemo } from "react";
import { segmentRepeatedText } from "../utils/repetitionHighlight";

interface HighlightedResponseProps {
  text: string;
  enabled?: boolean;
}

export const HighlightedResponse: React.FC<HighlightedResponseProps> = ({
  text,
  enabled = true,
}) => {
  const segments = useMemo(
    () => (enabled ? segmentRepeatedText(text) : [{ text, repeated: false }]),
    [text, enabled]
  );

  return (
    <>
      {segments.map((seg, idx) =>
        seg.repeated ? (
          <mark key={idx} className="rep-highlight" title="Đoạn/dòng bị lặp">
            {seg.text}
          </mark>
        ) : (
          <React.Fragment key={idx}>{seg.text}</React.Fragment>
        )
      )}
    </>
  );
};
