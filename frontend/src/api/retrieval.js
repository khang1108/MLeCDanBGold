/** Multi-event search; the response's snapshot_id keys later /trail/decode calls. */
import { requestJson } from './client';

const wireEvent = (event) => {
  const out = {};
  const text = String(event?.text ?? '').trim();
  if (text) out.text = text;
  if (Array.isArray(event?.referenceImages) && event.referenceImages.length > 0) {
    out.reference_images = event.referenceImages;
  }
  return out;
};

export const searchEvents = async ({ events, topPaths, userId, signal } = {}) => {
  if (!Array.isArray(events) || events.length === 0) throw new Error('At least one event is required');
  const body = { events: events.map(wireEvent) };
  if (Number.isInteger(topPaths) && topPaths > 0) body.top_paths = topPaths;
  const user = String(userId ?? '').trim();
  if (user) body.user_id = user;
  const payload = await requestJson('/search', { method: 'POST', body, signal });
  if (typeof payload?.snapshot_id !== 'string' || !Array.isArray(payload?.paths)) {
    throw new Error('Search server returned an invalid response');
  }
  return payload;
};
