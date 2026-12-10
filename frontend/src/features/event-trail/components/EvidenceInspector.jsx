/** Evidence for one event index in the accepted decoded path. */
import React from 'react';
import { frameUrl } from '../../../api/media';
const MS_PER_SECOND = 1000;
const TIME_DECIMALS = 2;

const EvidenceInspector = ({ eventIndex, event, path, anchored = false, rejected = 0, pending = false, keep, rejectFrame, clearAnchor, focusEvent, onUse }) => {
  const frameId = path?.frame_ids[eventIndex];
  const timestamp = path?.timestamps_ms[eventIndex];
  return (
    <div className="event-trail-inspector">
      <h3>E{eventIndex + 1}: {typeof event === 'string' ? event : event?.text}</h3>
      {frameId && <img className="event-trail-inspector-img" src={frameUrl(frameId)} alt={`Selected frame ${frameId}`} />}
      <p>{frameId} · {Number.isFinite(timestamp) ? `${(timestamp / MS_PER_SECOND).toFixed(TIME_DECIMALS)}s` : '—'}</p>
      {anchored && <span className="event-trail-badge badge-approved">Anchor Locked</span>}
      <p>Rejected: {rejected}</p>
      <div className="event-trail-actions-row">
        <button type="button" disabled={pending || !frameId || !keep} onClick={() => keep(eventIndex)}>Keep</button>
        <button type="button" disabled={pending || !frameId || !rejectFrame} onClick={() => rejectFrame(eventIndex, frameId)}>Reject</button>
        {anchored && <button type="button" disabled={pending} onClick={() => clearAnchor?.(eventIndex)}>Clear</button>}
        <button type="button" disabled={pending} onClick={() => focusEvent?.(eventIndex)}>Alternatives</button>
        <button type="button" disabled={pending || !onUse} onClick={() => onUse?.(eventIndex)}>Use this frame</button>
      </div>
    </div>
  );
};
export default EvidenceInspector;
