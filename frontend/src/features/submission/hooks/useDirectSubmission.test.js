import { act, renderHook } from '@testing-library/react';
import { submitAnswer } from '../../../api/dres';
import { TASK_CHANGED_MESSAGE, UNKNOWN_OUTCOME_HINT, outcomeText, useDirectSubmission } from './useDirectSubmission';

jest.mock('../../../api/dres', () => ({ submitAnswer: jest.fn() }));

const TASK = { evaluationId: 'eval-1', name: 'kis-1', taskGroup: 'KIS', taskType: 'KIS-V', duration: 300 };

const openAndSubmit = async (onSessionRejected = jest.fn()) => {
  const hook = renderHook(() => useDirectSubmission({ userId: 'team-a', currentTask: TASK, onSessionRejected }));
  act(() => hook.result.current.open({ video_id: 'V01', timestamp_ms: 5000 }));
  await act(async () => { await hook.result.current.submit({ timestampMs: 5200 }); });
  return hook;
};

beforeEach(() => { jest.clearAllMocks(); });

test('open fills the dialog from the frame and the current task', () => {
  const { result } = renderHook(() => useDirectSubmission({ userId: 'team-a', currentTask: TASK }));
  act(() => result.current.open({ video_id: 'V01', timestamp_ms: 5000 }));
  expect(result.current.dialog).toMatchObject({
    userId: 'team-a', videoId: 'V01', videoIdLocked: true, timestampMs: 5000, taskName: 'kis-1', task: TASK,
  });
});

test('open without a connected participant asks to connect first', () => {
  const { result } = renderHook(() => useDirectSubmission({ userId: '' }));
  act(() => result.current.open({ video_id: 'V01', timestamp_ms: 5000 }));
  expect(result.current.dialog).toBeNull();
  expect(result.current.openError).toMatch(/connect a VBS participant/i);
});

test('recorded shows the verdict and sends the task name once', async () => {
  submitAnswer.mockResolvedValueOnce({ state: 'recorded', verdict: 'CORRECT', message: 'Recorded by DRES.' });
  const { result } = await openAndSubmit();

  expect(submitAnswer).toHaveBeenCalledTimes(1);
  expect(submitAnswer).toHaveBeenCalledWith({ userId: 'team-a', videoId: 'V01', timestampMs: 5200, taskName: 'kis-1' });
  expect(result.current.dialog.outcome.state).toBe('recorded');
  expect(outcomeText(result.current.dialog.outcome)).toBe('Recorded by DRES. Verdict: CORRECT.');
});

test('auth_rejected invalidates the cached session', async () => {
  submitAnswer.mockResolvedValueOnce({ state: 'not_recorded', reason: 'auth_rejected', message: 'DRES rejected the session' });
  const onSessionRejected = jest.fn();
  const { result } = await openAndSubmit(onSessionRejected);

  expect(onSessionRejected).toHaveBeenCalledWith('team-a');
  expect(outcomeText(result.current.dialog.outcome)).toBe('DRES rejected the session');
});

test('a rejected answer does not invalidate the session', async () => {
  submitAnswer.mockResolvedValueOnce({ state: 'not_recorded', reason: 'rejected', message: 'duplicate' });
  const onSessionRejected = jest.fn();
  await openAndSubmit(onSessionRejected);
  expect(onSessionRejected).not.toHaveBeenCalled();
});

test('unknown tells the operator to check DRES and is never retried', async () => {
  submitAnswer.mockResolvedValueOnce({ state: 'unknown', message: 'DRES outcome is unknown (timeout).' });
  const { result } = await openAndSubmit();

  expect(submitAnswer).toHaveBeenCalledTimes(1);
  expect(outcomeText(result.current.dialog.outcome)).toBe(`DRES outcome is unknown (timeout). ${UNKNOWN_OUTCOME_HINT}`);
});

test('409 task_changed is shown clearly and is never retried', async () => {
  submitAnswer.mockRejectedValueOnce(Object.assign(new Error('DRES moved on to task "kis-2"'), { status: 409, code: 'task_changed' }));
  const { result } = await openAndSubmit();

  expect(submitAnswer).toHaveBeenCalledTimes(1);
  expect(result.current.dialog.outcome).toBeNull();
  expect(result.current.dialog.error).toBe(TASK_CHANGED_MESSAGE);
  expect(result.current.dialog.submitting).toBe(false);
});
