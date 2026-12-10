import { frameUrl, frameUrlAt, streamUrl, listVideoFrames, nearestFrame } from './media';
import { API_BASE_URL } from './client';

beforeEach(() => { global.fetch = jest.fn(); });

const respond = (status, body) => global.fetch.mockResolvedValueOnce({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: () => null },
  json: async () => body,
});

it('builds frame and stream URLs from canonical ids', () => {
  expect(frameUrl('clip one/1500')).toBe(`${API_BASE_URL}/frames/clip%20one/1500`);
  expect(frameUrlAt('v', 0)).toBe(`${API_BASE_URL}/frames/v/0`);
  expect(streamUrl('clip one')).toMatch(/\/videos\/clip%20one\/stream$/);
  expect(frameUrl('')).toBeNull();
});
it('lists a video timeline', async () => {
  respond(200, [{ frame_id: 'v/0', timestamp_ms: 0, context: '' }]);
  const frames = await listVideoFrames('v');
  expect(global.fetch.mock.calls[0][0]).toMatch(/\/videos\/v\/frames$/);
  expect(frames).toHaveLength(1);
});
it('snaps to the nearest frame, earlier on ties', () => {
  const frames = [0, 1000, 2000].map((t) => ({ frame_id: `v/${t}`, timestamp_ms: t }));
  expect(nearestFrame(frames, 1400).frame_id).toBe('v/1000');
  expect(nearestFrame(frames, 1500).frame_id).toBe('v/1000');
  expect(nearestFrame(frames, 1501).frame_id).toBe('v/2000');
  expect(nearestFrame(frames, -5).frame_id).toBe('v/0');
  expect(nearestFrame(frames, 99999).frame_id).toBe('v/2000');
  expect(nearestFrame([], 10)).toBeNull();
});
