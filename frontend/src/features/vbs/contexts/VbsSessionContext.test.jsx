import React from 'react';
import { act, render, screen, waitFor } from '@testing-library/react';
import {
  VbsSessionProvider,
  useVbsSession,
} from './VbsSessionContext';
import { connectDres, getDresSession, getCurrentTask } from '../../../api/dres';

jest.mock('../../../api/dres', () => ({
  connectDres: jest.fn(),
  disconnectDres: jest.fn(),
  getDresSession: jest.fn(),
  getCurrentTask: jest.fn(),
}));

const KIS_TASK = { evaluationId: 'eval-1', name: 'kis-1', taskGroup: 'KIS', taskType: 'KIS-V', duration: 300 };

const Probe = () => {
  const session = useVbsSession();
  window.vbsSessionProbe = session;
  return (
    <div>
      <output data-testid="state">{session.connectionState}</output>
      <output data-testid="draft">{session.draftUserId}</output>
      <output data-testid="connected">{session.connectedUserId}</output>
      <output data-testid="task">{session.currentTask?.name || ''}</output>
      <output data-testid="task-error">{session.taskError}</output>
    </div>
  );
};

beforeEach(() => {
  localStorage.clear();
  jest.clearAllMocks();
  getCurrentTask.mockResolvedValue(KIS_TASK);
});

afterEach(() => { delete window.vbsSessionProbe; });

test('keeps the draft local until the backend handshake succeeds', async () => {
  let resolveConnect;
  connectDres.mockReturnValueOnce(new Promise((resolve) => { resolveConnect = resolve; }));
  render(<VbsSessionProvider><Probe /></VbsSessionProvider>);
  act(() => window.vbsSessionProbe.setDraftUserId('team-a'));

  await act(async () => { window.vbsSessionProbe.connect(); });
  expect(screen.getByTestId('state').textContent).toBe('connecting');
  expect(localStorage.getItem('hcmai_user_id')).toBeNull();
  await act(async () => {
    resolveConnect({ user_id: 'team-a', connected: true });
  });

  expect(screen.getByTestId('connected').textContent).toBe('team-a');
  expect(localStorage.getItem('hcmai_user_id')).toBe('team-a');
  expect(localStorage.length).toBe(1);
});

test('loads the current DRES task after connecting', async () => {
  connectDres.mockResolvedValueOnce({ user_id: 'team-a', connected: true });
  render(<VbsSessionProvider><Probe /></VbsSessionProvider>);
  act(() => window.vbsSessionProbe.setDraftUserId('team-a'));
  await act(async () => { await window.vbsSessionProbe.connect(); });

  await waitFor(() => expect(screen.getByTestId('task').textContent).toBe('kis-1'));
  expect(getCurrentTask).toHaveBeenCalledWith('team-a');
  expect(window.vbsSessionProbe.currentTask).toEqual(KIS_TASK);
});

test('a failed task lookup clears the task and keeps the reason', async () => {
  connectDres.mockResolvedValueOnce({ user_id: 'team-a', connected: true });
  getCurrentTask.mockRejectedValueOnce(Object.assign(new Error('no active task'), { code: 'no_active_task' }));
  render(<VbsSessionProvider><Probe /></VbsSessionProvider>);
  act(() => window.vbsSessionProbe.setDraftUserId('team-a'));
  await act(async () => { await window.vbsSessionProbe.connect(); });

  await waitFor(() => expect(screen.getByTestId('task-error').textContent).toBe('no active task'));
  expect(screen.getByTestId('task').textContent).toBe('');

  await act(async () => { await window.vbsSessionProbe.refreshTask(); });
  expect(screen.getByTestId('task').textContent).toBe('kis-1');
  expect(screen.getByTestId('task-error').textContent).toBe('');
});

test('revalidates a stored identity and reconnects if the cached backend session is absent', async () => {
  localStorage.setItem('hcmai_user_id', 'team-a');
  getDresSession.mockResolvedValueOnce({ user_id: 'team-a', connected: false });
  connectDres.mockResolvedValueOnce({ user_id: 'team-a', connected: true });

  render(<VbsSessionProvider><Probe /></VbsSessionProvider>);

  expect(screen.getByTestId('state').textContent).toBe('connecting');
  await waitFor(() => expect(screen.getByTestId('connected').textContent).toBe('team-a'));
  expect(getDresSession).toHaveBeenCalledWith('team-a');
  expect(connectDres).toHaveBeenCalledWith('team-a');
  await waitFor(() => expect(screen.getByTestId('task').textContent).toBe('kis-1'));
});

test('retains a previously handshaken identity for history when reconnect fails', async () => {
  localStorage.setItem('hcmai_user_id', 'team-a');
  getDresSession.mockRejectedValueOnce(new Error('backend unavailable'));

  render(<VbsSessionProvider><Probe /></VbsSessionProvider>);

  await waitFor(() => expect(screen.getByTestId('state').textContent).toBe('error'));
  expect(screen.getByTestId('connected').textContent).toBe('');
  expect(screen.getByTestId('draft').textContent).toBe('team-a');
  expect(localStorage.getItem('hcmai_user_id')).toBe('team-a');
});

test('invalidates a rejected participant session and requires a later explicit connect', async () => {
  localStorage.setItem('hcmai_user_id', 'team-a');
  getDresSession.mockResolvedValueOnce({ user_id: 'team-a', connected: true });
  render(<VbsSessionProvider><Probe /></VbsSessionProvider>);

  await waitFor(() => expect(screen.getByTestId('connected').textContent).toBe('team-a'));
  await waitFor(() => expect(screen.getByTestId('task').textContent).toBe('kis-1'));
  expect(connectDres).not.toHaveBeenCalled();
  act(() => window.vbsSessionProbe.invalidateSession('team-a'));

  expect(screen.getByTestId('connected').textContent).toBe('');
  expect(screen.getByTestId('state').textContent).toBe('editing');
  expect(screen.getByTestId('task').textContent).toBe('');
  expect(localStorage.getItem('hcmai_user_id')).toBeNull();
  expect(connectDres).not.toHaveBeenCalled();
});
