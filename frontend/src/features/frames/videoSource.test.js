const savedStreamBase = process.env.REACT_APP_STREAM_API_BASE_URL;
delete process.env.REACT_APP_STREAM_API_BASE_URL;
const { displayVideoId, getStreamVideoUrl } = require('./videoSource');
afterAll(() => {
  if (savedStreamBase === undefined) delete process.env.REACT_APP_STREAM_API_BASE_URL;
  else process.env.REACT_APP_STREAM_API_BASE_URL = savedStreamBase;
});
test('preserves canonical ids in labels and streams', () => {
  const id = 'L21_a_b.folder2.L21_V001';
  expect(displayVideoId(id)).toBe(id);
  expect(new URL(getStreamVideoUrl(id, 5000)).pathname).toBe(`/videos/${id}/stream`);
});
test('rejects invalid stream coordinates', () => {
  expect(getStreamVideoUrl('', 0)).toBeNull();
  expect(getStreamVideoUrl('v', -1)).toBeNull();
  expect(getStreamVideoUrl('v', 1.5)).toBeNull();
});
