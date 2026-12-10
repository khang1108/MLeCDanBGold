/** Browser-held trail controls; refusals keep the accepted path visible. */
import React from 'react';
import { TRAIL_STATUS_MESSAGES } from '../../../api/trail';
import EventRail from './EventRail';
import EvidenceInspector from './EvidenceInspector';
import HypothesisAlternatives from './HypothesisAlternatives';
import HypothesisPathPreview from './HypothesisPathPreview';

const EventTrailPanel = ({ context, result, refusal, pending = false, error, focusedEvent, alternatives = [], previewAlternative,
  canUndo = false, anchored = new Set(), rejected = [], keep, rejectFrame, clearAnchor, focusEvent,
  useAlternative, rejectAlternative, setPreviewAlternative, undo, onUse, onSubmit, onExitTrail, hideRail = false }) => {
  if (!context || !result) return null;
  const activeIndex = Number.isInteger(focusedEvent) ? focusedEvent : 0;
  return (
    <section className="event-trail-panel" aria-label="Hypothesis Explorer">
      <div className="event-trail-header">
        <h2 className="event-trail-heading">Hypothesis Explorer</h2>
        <button type="button" onClick={onExitTrail}>Exit</button>
      </div>
      {refusal && <div className="event-trail-error-banner" role="alert">{TRAIL_STATUS_MESSAGES[refusal]}</div>}
      {error && <div className="event-trail-error-banner" role="alert">{error}</div>}
      {!hideRail && <EventRail events={context.events} path={result.path} anchored={anchored} rejected={rejected} focusedEvent={activeIndex} onSelectEvent={focusEvent} />}
      <EvidenceInspector eventIndex={activeIndex} event={context.events[activeIndex]} path={result.path}
        anchored={anchored.has(activeIndex)} rejected={rejected[activeIndex] || 0} pending={pending}
        keep={keep} rejectFrame={rejectFrame} clearAnchor={clearAnchor} focusEvent={focusEvent} onUse={onUse} />
      <HypothesisAlternatives eventIndex={activeIndex} alternatives={alternatives} previewAlternative={previewAlternative} pending={pending}
        setPreviewAlternative={setPreviewAlternative} useAlternative={useAlternative} rejectAlternative={rejectAlternative} />
      <HypothesisPathPreview previewAlternative={previewAlternative} />
      <div className="event-trail-footer-actions">
        <button type="button" disabled={pending || !canUndo} onClick={undo}>Undo</button>
        <button type="button" disabled={pending || !onSubmit || !Number.isFinite(result.path?.timestamps_ms[activeIndex])} onClick={() => onSubmit(activeIndex)}>Submit</button>
      </div>
    </section>
  );
};
export default EventTrailPanel;
