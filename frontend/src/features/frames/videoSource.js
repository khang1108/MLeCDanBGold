/** Video labels and stream URLs preserve canonical video identity. */
import { streamUrl } from '../../api/media';

export const displayVideoId = (videoId) => String(videoId || '') || 'Unknown video';

export const getStreamVideoUrl = (videoId, timestampMs) => {
  const canonicalVideoId = String(videoId || '').trim();
  const timestamp = Number(timestampMs);
  if (!canonicalVideoId || !Number.isInteger(timestamp) || timestamp < 0) return null;
  return streamUrl(canonicalVideoId);
};
