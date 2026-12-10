/** Keyframe, video-stream and timeline URLs from canonical identity (frame_id = "video_id/timestamp_ms"). */
import { API_BASE_URL, requestJson } from './client';

const STREAM_BASE_URL = (process.env.REACT_APP_STREAM_API_BASE_URL || API_BASE_URL).replace(/\/+$/, '');
const ID_SEPARATOR = '/';

export const frameUrlAt = (videoId, timestampMs) => (
  `${API_BASE_URL}/frames/${encodeURIComponent(videoId)}/${timestampMs}`
);

export const frameUrl = (frameId) => {
  const split = typeof frameId === 'string' ? frameId.lastIndexOf(ID_SEPARATOR) : -1;
  if (split <= 0) return null;
  return frameUrlAt(frameId.slice(0, split), frameId.slice(split + 1));
};

export const streamUrl = (videoId) => `${STREAM_BASE_URL}/videos/${encodeURIComponent(videoId)}/stream`;

export const listVideoFrames = async (videoId, { signal } = {}) => {
  const payload = await requestJson(`/videos/${encodeURIComponent(videoId)}/frames`, { signal });
  if (!Array.isArray(payload)) throw new Error('Timeline server returned an invalid response');
  return payload;
};

/** Frame closest to `timestampMs` in a time-sorted list (earlier one on ties). */
export const nearestFrame = (frames, timestampMs) => {
  if (!Array.isArray(frames) || frames.length === 0) return null;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (frames[mid].timestamp_ms < timestampMs) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && timestampMs - frames[lo - 1].timestamp_ms <= frames[lo].timestamp_ms - timestampMs) {
    return frames[lo - 1];
  }
  return frames[lo];
};
