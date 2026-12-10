import { hypothesize } from './hypothesis';

beforeEach(() => { global.fetch = jest.fn(); });

const respond = (status, body) => global.fetch.mockResolvedValueOnce({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: () => null },
  json: async () => body,
});

it('posts the trimmed query', async () => {
  respond(200, { events: [{ text: 'a cat', start_char: 0, end_char: 5 }], grounded: true });
  const result = await hypothesize({ query: '  a cat  ' });
  expect(global.fetch.mock.calls[0][0]).toMatch(/\/hypothesis$/);
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({ query: 'a cat' });
  expect(result.grounded).toBe(true);
});
it('rejects blank queries without calling the server', async () => {
  await expect(hypothesize({ query: '  ' })).rejects.toThrow('Query is empty');
  expect(global.fetch).not.toHaveBeenCalled();
});
it('rejects malformed responses', async () => {
  respond(200, { events: 'nope' });
  await expect(hypothesize({ query: 'x' })).rejects.toThrow(/invalid response/);
});
