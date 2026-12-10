import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import VbsUserControl from './VbsUserControl';
import { VbsSessionProvider } from '../contexts/VbsSessionContext';
import { connectDres, disconnectDres, getCurrentTask } from '../../../api/dres';

jest.mock('../../../api/dres', () => ({
  connectDres: jest.fn(),
  disconnectDres: jest.fn(),
  getDresSession: jest.fn(),
  getCurrentTask: jest.fn(),
}));

beforeEach(() => {
  localStorage.clear();
  jest.clearAllMocks();
  connectDres.mockResolvedValue({ user_id: 'team-a', connected: true });
  disconnectDres.mockResolvedValue({ user_id: 'team-a', connected: false });
  getCurrentTask.mockResolvedValue({ evaluationId: 'e', name: 'kis-1', taskGroup: 'KIS', taskType: 'KIS-V', duration: 300 });
});

test('OK disconnects and returns keyboard focus to the unlocked User ID input', async () => {
  const inputRef = React.createRef();
  render(
    <VbsSessionProvider>
      <VbsUserControl inputRef={inputRef} />
    </VbsSessionProvider>,
  );

  const userId = screen.getByLabelText('User ID');
  fireEvent.change(userId, { target: { value: 'team-a' } });
  fireEvent.click(screen.getByRole('button', { name: 'Connect' }));
  await screen.findByRole('button', { name: 'OK' });

  fireEvent.click(screen.getByRole('button', { name: 'OK' }));
  await waitFor(() => expect(userId.disabled).toBe(false));
  await waitFor(() => expect(document.activeElement).toBe(userId));
  expect(disconnectDres).toHaveBeenCalledWith('team-a');
});

test('shows only the DRES connection state, never a result-log status', async () => {
  render(
    <VbsSessionProvider>
      <VbsUserControl />
    </VbsSessionProvider>,
  );

  const status = screen.getByRole('status', { name: 'DRES status' });
  expect(status.textContent).toBe('Disconnected');
  fireEvent.change(screen.getByLabelText('User ID'), { target: { value: 'team-a' } });
  fireEvent.click(screen.getByRole('button', { name: 'Connect' }));
  expect(status.textContent).toBe('Connecting');
  await screen.findByRole('button', { name: 'OK' });
  expect(status.textContent).toBe('Connected');
  expect(screen.queryByText(/log sent|log failed/i)).toBeNull();

  fireEvent.click(screen.getByRole('button', { name: 'OK' }));
  await waitFor(() => expect(status.textContent).toBe('Disconnected'));
});
