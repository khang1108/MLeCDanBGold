import { searchEvents } from './retrieval';

beforeEach(() => { global.fetch = jest.fn(); });

const respond = (status, body) => global.fetch.mockResolvedValueOnce({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: () => null },
  json: async () => body,
});

it('sends text, reference images, top_paths and user_id', async () => {
  respond(200, { snapshot_id: 'snap-1', paths: [] });
  await searchEvents({
    events: [{ text: ' red car ', referenceImages: [] }, { text: '', referenceImages: ['data:image/jpeg;base64,AAA'] }],
    topPaths: 7, userId: ' op-1 ',
  });
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({
    events: [{ text: 'red car' }, { reference_images: ['data:image/jpeg;base64,AAA'] }],
    top_paths: 7, user_id: 'op-1',
  });
});
it('omits optional fields', async () => {
  respond(200, { snapshot_id: 's', paths: [] });
  await searchEvents({ events: [{ text: 'x' }] });
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({ events: [{ text: 'x' }] });
});
it('needs at least one event', async () => {
  await expect(searchEvents({ events: [] })).rejects.toThrow('At least one event');
});
it('validates the response', async () => {
  respond(200, { paths: [] });
  await expect(searchEvents({ events: [{ text: 'x' }] })).rejects.toThrow(/invalid response/);
});
