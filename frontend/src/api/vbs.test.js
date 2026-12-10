import { connectVbsSession, disconnectVbsSession, getVbsSessionStatus } from './vbs';

const response = (payload, status = 200) => ({
  ok: status >= 200 && status < 300,
  status,
  json: jest.fn().mockResolvedValue(payload),
});

afterEach(() => jest.restoreAllMocks());

test('connect sends only the participant ID and accepts a safe session status', async () => {
  jest.spyOn(global, 'fetch').mockResolvedValue(response({
    user_id: 'team-a', connected: true, dres_session: 'private', credential: 'private',
  }));

  await expect(connectVbsSession(' team-a ')).resolves.toEqual({ user_id: 'team-a', connected: true });
  expect(global.fetch).toHaveBeenCalledWith(
    expect.stringContaining('/api/v1/vbs/session/connect'),
    expect.objectContaining({ method: 'POST', body: JSON.stringify({ user_id: 'team-a' }) }),
  );
});

test('status and disconnect address an encoded participant ID without exposing credentials', async () => {
  jest.spyOn(global, 'fetch')
    .mockResolvedValueOnce(response({ user_id: 'team/a', connected: true }))
    .mockResolvedValueOnce(response({ user_id: 'team/a', connected: false }));

  await expect(getVbsSessionStatus('team/a')).resolves.toEqual({ user_id: 'team/a', connected: true });
  await expect(disconnectVbsSession('team/a')).resolves.toEqual({ user_id: 'team/a', connected: false });
  expect(global.fetch.mock.calls[0][0]).toContain('/api/v1/vbs/session/team%2Fa');
  expect(global.fetch.mock.calls[1][0]).toContain('/api/v1/vbs/session/team%2Fa');
  expect(global.fetch.mock.calls[1][1].method).toBe('DELETE');
  expect(JSON.stringify(global.fetch.mock.calls)).not.toMatch(/credential|password|token|session_id/i);
});
