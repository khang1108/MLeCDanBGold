import { requestJson } from './client';

const respond = (status, body) => global.fetch.mockResolvedValueOnce({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: () => null },
  json: async () => body,
});

describe('client', () => {
  beforeEach(() => {
    global.fetch = jest.fn();
  });

  afterEach(() => {
    jest.resetAllMocks();
  });

  it('reads the Rust error envelope', async () => {
    respond(422, { error: { code: 'invalid_events', message: 'event 0 has neither text nor reference images' } });
    await expect(requestJson('/search', { method: 'POST', body: {} })).rejects.toMatchObject({
      status: 422, code: 'invalid_events', message: 'event 0 has neither text nor reference images',
    });
  });

  it('propagates a 409 code such as task_changed', async () => {
    respond(409, { error: { code: 'task_changed', message: 'DRES moved on to task "k2"; check before submitting' } });
    await expect(requestJson('/submit', { method: 'POST', body: {} })).rejects.toMatchObject({
      status: 409, code: 'task_changed',
    });
  });

  it('falls back to the HTTP status without an envelope', async () => {
    respond(502, { unexpected: true });
    const error = await requestJson('/health').catch((e) => e);
    expect(error.message).toBe('Request failed with HTTP 502');
    expect(error.status).toBe(502);
    expect(error.code).toBeUndefined();
  });

  it('reports a network failure as unreachable', async () => {
    global.fetch.mockRejectedValueOnce(new TypeError('Failed to fetch'));
    await expect(requestJson('/health')).rejects.toThrow('Could not reach the backend: Failed to fetch');
  });

  it('sends JSON bodies to the path under the base URL', async () => {
    respond(200, { ok: true });
    await expect(requestJson('/submit', { method: 'POST', body: { a: 1 } })).resolves.toEqual({ ok: true });
    const [url, options] = global.fetch.mock.calls[0];
    expect(url).toMatch(/\/submit$/);
    expect(options).toMatchObject({ method: 'POST', body: '{"a":1}' });
  });
});
