/** Ordered event evidence from the current decoded path. */
import React from 'react';
import { frameUrl } from '../../../api/media';
const MS_PER_SECOND = 1000;
const TIME_DECIMALS = 2;

const EventRail = ({ events = [], path, anchored = new Set(), rejected = [], focusedEvent = null, onSelectEvent, horizontal = false }) => (
  <div className={`event-trail-rail ${horizontal ? 'horizontal' : ''}`}>
    <div className="event-trail-rail-header">Temporal Event Sequence</div>
    <div className={`event-trail-rail-list ${horizontal ? 'horizontal' : ''}`}>
      {events.map((event, i) => (
        <button type="button" key={i} data-testid={`event-rail-item-E${i + 1}`}
          className={`event-trail-rail-item ${horizontal ? 'horizontal' : ''} ${focusedEvent === i ? 'selected' : ''} ${anchored.has(i) ? 'approved' : ''}`}
          onClick={() => onSelectEvent?.(i)}>
          <span className="event-trail-event-tag">E{i + 1}</span>
          <span className="event-trail-event-text">{typeof event === 'string' ? event : event.text}</span>
          {path?.frame_ids[i] && <img className="event-trail-thumb" src={frameUrl(path.frame_ids[i])} alt={`Frame ${path.frame_ids[i]}`} />}
          <span>{Number.isFinite(path?.timestamps_ms[i]) ? `${(path.timestamps_ms[i] / MS_PER_SECOND).toFixed(TIME_DECIMALS)}s` : '—'}</span>
          {anchored.has(i) && <span className="event-trail-badge badge-approved">Anchor</span>}
          {rejected[i] > 0 && <span>Rejected: {rejected[i]}</span>}
        </button>
      ))}
    </div>
  </div>
);
export default EventRail;
