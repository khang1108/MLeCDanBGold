/** Alternative occurrences for one focused event, without mutating on preview. */
import React from 'react';
import { frameUrl } from '../../../api/media';
const MS_PER_SECOND = 1000;
const TIME_DECIMALS = 2;
/** Same precision as the path scores in the results grid. */
const SCORE_DECIMALS = 3;

const HypothesisAlternatives = ({ eventIndex = 0, alternatives = [], previewAlternative, pending = false, setPreviewAlternative, useAlternative: onUseAlternative, rejectAlternative }) => (
  <div className="hypothesis-alternatives" aria-label="Alternative Occurrences">
    {alternatives.length === 0 && <p role="status">No distinct alternative occurrences found for E{eventIndex + 1} under the current constraints.</p>}
    <div className="hypothesis-alternatives-strip" role="list">
      {alternatives.map((alt) => (
        <div role="listitem" key={alt.frame_id} className={`hypothesis-alt-card ${previewAlternative?.frame_id === alt.frame_id ? 'active' : ''}`}
          onMouseEnter={() => setPreviewAlternative?.(alt)} onMouseLeave={() => setPreviewAlternative?.(null)}>
          <img className="hypothesis-alt-img" src={frameUrl(alt.frame_id)} alt={`Alternative frame ${alt.frame_id}`} />
          <span>{alt.frame_id}</span>
          <span>{(alt.timestamp_ms / MS_PER_SECOND).toFixed(TIME_DECIMALS)}s</span>
          <span>Score: {Number.isFinite(alt.score) ? alt.score.toFixed(SCORE_DECIMALS) : "—"}</span>
          {alt.is_current && <span className="alt-badge badge-current">Current</span>}
          <button type="button" disabled={pending} onFocus={() => setPreviewAlternative?.(alt)} onClick={() => onUseAlternative?.(eventIndex, alt)}>Use</button>
          <button type="button" disabled={pending} onClick={() => rejectAlternative?.(eventIndex, alt)}>Reject alternative</button>
        </div>
      ))}
    </div>
  </div>
);
export default HypothesisAlternatives;
