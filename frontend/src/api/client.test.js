import { requestJson } from './client';

const respond = (status, body) => global.fetch.mockResolvedValueOnce({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: () => null },
  json: async () => body,
});

describe('client structured errors', () => {
  beforeEach(() => {
    global.fetch = jest.fn();
  });

  it('reads the Rust error envelope', async () => {
    respond(422, { error: { code: 'invalid_events', message: 'event 0 has neither text nor reference images' } });
    await expect(requestJson('/search', { method: 'POST', body: {} })).rejects.toMatchObject({
      status: 422, code: 'invalid_events', message: 'event 0 has neither text nor reference images',
    });
  });

  afterEach(() => {
    jest.resetAllMocks();
  });

  test('propagates non-DRES structured error codes such as TRAIL_REVISION_CONFLICT', async () => {
    global.fetch.mockResolvedValueOnce({
      ok: false,
      status: 409,
      headers: { get: () => null },
      json: async () => ({
        detail: {
          code: 'TRAIL_REVISION_CONFLICT',
          message: 'Expected trail revision 2 but session is at 3',
        },
      }),
    });

    await expect(requestJson('/api/v1/event-trail/s1/actions')).rejects.toMatchObject({
      status: 409,
      code: 'TRAIL_REVISION_CONFLICT',
      message: 'Expected trail revision 2 but session is at 3',
    });
  });
});
