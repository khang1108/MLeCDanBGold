/** EventTrail re-decoding on an Evidence Snapshot; the request carries the full constraint set. */
import { requestJson } from './client';

export const TRAIL_STATUS_MESSAGES = {
  ok: '',
  contradictory_conditions: 'These constraints contradict each other or the event order.',
  no_indexed_frames: 'No keyframe is left inside the allowed time for some event.',
  no_valid_path: 'No chronological path satisfies these constraints.',
};

const hasRows = (rows) => Array.isArray(rows) && rows.some((row) => row.length > 0);

// Own-property check so prototype keys such as "toString" are not accepted as statuses.
const isKnownStatus = (status) => (
  typeof status === 'string' && Object.prototype.hasOwnProperty.call(TRAIL_STATUS_MESSAGES, status)
);

export const decodeTrail = async ({
  snapshotId, videoId, anchors, exclusions = [], rejectedFrames = [], focusEvent = null, signal,
} = {}) => {
  const body = { snapshot_id: snapshotId, video_id: videoId, anchors };
  if (hasRows(exclusions)) body.exclusions = exclusions;
  if (hasRows(rejectedFrames)) body.rejected_frames = rejectedFrames;
  if (Number.isInteger(focusEvent)) body.focus_event = focusEvent;
  const payload = await requestJson('/trail/decode', { method: 'POST', body, signal });
  if (!isKnownStatus(payload?.status) || !Array.isArray(payload?.alternatives)) {
    throw new Error('Trail server returned an invalid response');
  }
  return payload;
};
