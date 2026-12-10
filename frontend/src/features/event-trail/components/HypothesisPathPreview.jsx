/** The complete chronological path carried by a hovered alternative. */
import React from 'react';
import { frameUrl } from '../../../api/media';
const MS_PER_SECOND = 1000;
const TIME_DECIMALS = 2;

const HypothesisPathPreview = ({ previewAlternative }) => {
  const path = previewAlternative?.path;
  if (!path) return null;
  return (
    <div className="hypothesis-path-preview" data-testid="hypothesis-path-preview">
      <h3>Previewing Complete Path</h3>
      {path.frame_ids.map((frameId, i) => (
        <div className="hypothesis-path-preview-item" key={i}>
          <span>E{i + 1}</span>
          <img className="event-trail-thumb" src={frameUrl(frameId)} alt={`Preview frame ${frameId}`} />
          <span>{frameId}</span>
          <span>{(path.timestamps_ms[i] / MS_PER_SECOND).toFixed(TIME_DECIMALS)}s</span>
        </div>
      ))}
    </div>
  );
};
export default HypothesisPathPreview;
