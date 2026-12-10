import { connectDres, getDresSession, disconnectDres, listEvaluations, getCurrentTask, submitAnswer } from './dres';

beforeEach(() => { global.fetch = jest.fn(); });

const respond = (status, body) => global.fetch.mockResolvedValueOnce({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: () => null },
  json: async () => body,
});

it('drives the session resource', async () => {
  respond(200, { user_id: 'op 1', connected: true });
  await connectDres(' op 1 ');
  expect(global.fetch.mock.calls[0][0]).toMatch(/\/dres\/session\/op%201$/);
  expect(global.fetch.mock.calls[0][1].method).toBe('POST');
  respond(200, { user_id: 'op 1', connected: false });
  await disconnectDres('op 1');
  expect(global.fetch.mock.calls[1][1].method).toBe('DELETE');
  respond(200, { user_id: 'op 1', connected: true });
  expect((await getDresSession('op 1')).connected).toBe(true);
});
it('maps evaluations and the current task to camelCase', async () => {
  respond(200, [{ id: 'e', name: 'VBS', kind: 'SYNC', status: 'ACTIVE',
    task_templates: [{ name: 'k1', task_group: 'KIS', task_type: 'KIS-V', duration: 300 }] }]);
  expect((await listEvaluations('op'))[0].taskTemplates[0]).toEqual({ name: 'k1', taskGroup: 'KIS', taskType: 'KIS-V', duration: 300 });
  respond(200, { evaluation_id: 'e', name: 'k1', task_group: 'KIS', task_type: 'KIS-V', duration: null });
  expect(await getCurrentTask('op')).toEqual({ evaluationId: 'e', name: 'k1', taskGroup: 'KIS', taskType: 'KIS-V', duration: null });
});
it('submits one KIS answer and validates the outcome', async () => {
  respond(200, { state: 'recorded', verdict: 'CORRECT', message: 'DRES recorded the answer' });
  const outcome = await submitAnswer({ userId: 'op', videoId: 'v', timestampMs: 1234, taskName: 'k1' });
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({ user_id: 'op', video_id: 'v', timestamp_ms: 1234, task_name: 'k1' });
  expect(outcome.state).toBe('recorded');
  await expect(submitAnswer({ userId: 'op', videoId: 'v', timestampMs: -1 })).rejects.toThrow(/timestamp/);
  respond(200, { state: 'RECORDED' });
  await expect(submitAnswer({ userId: 'op', videoId: 'v', timestampMs: 1 })).rejects.toThrow(/invalid/);
});
it('requires a user id', async () => {
  await expect(connectDres('  ')).rejects.toThrow('A VBS User ID is required');
});
