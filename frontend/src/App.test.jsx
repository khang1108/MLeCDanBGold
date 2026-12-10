import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import App from "./App";
import { getCurrentTask, submitAnswer } from "./api/dres";

import { decodeTrail } from './api/trail';
import { hypothesize } from './api/hypothesis';
import { searchEvents } from './api/retrieval';
jest.mock('./api/trail', () => ({ ...jest.requireActual('./api/trail'), decodeTrail: jest.fn() }));
jest.mock('./api/hypothesis', () => ({ hypothesize: jest.fn() }));
jest.mock('./api/retrieval', () => ({ searchEvents: jest.fn() }));
let mockRealWorkspace = false;

const jsonResponse = (payload, status = 200) => ({
  ok: status >= 200 && status < 300,
  status,
  json: jest.fn().mockResolvedValue(payload),
});

jest.mock("./features/search/components/SearchWorkspace", () => (
  function FakeUnifiedWorkspace(props) {
    if (mockRealWorkspace) {
      const Workspace = jest.requireActual('./features/search/components/SearchWorkspace').default;
      return <Workspace {...props} />;
    }
    const { onFrameClick, onOpenSubmission, userId, onQueryChange } = props;
    const frame = {
      frame_id: "V01/5000",
      video_id: "V01",
      timestamp_ms: 5000,
      eventText: null,
    };
    const path = { video_id: "V01", score: 0.9, frame_ids: ["V01/5000"], timestamps_ms: [5000] };
    return (
      <div>
        Unified search workspace
        <button
          type="button"
          onClick={() => onFrameClick({
            frame,
            trailContext: { snapshotId: "snap_1", videoId: "V01", path, events: ["woman enters"] },
          })}
        >
          Open inspector
        </button>
        <button
          type="button"
          onClick={() => onQueryChange?.('committed search clue')}
        >
          Set committed query
        </button>
        <button
          type="button"
          onClick={() => onOpenSubmission?.({ videoId: 'V01', startMs: 5000, endMs: 5000 })}
        >
          Submit result to DRES
        </button>
        <output data-testid="query-user-id">{userId || ''}</output>
      </div>
    );
  }
));
jest.mock("./api/dres", () => ({
  ...jest.requireActual("./api/dres"),
  getCurrentTask: jest.fn(),
  submitAnswer: jest.fn(),
}));
jest.mock("./features/health/hooks/useHealthCheck", () => ({
  useHealthCheck: () => ({ isHealthy: true, healthData: {} }),
}));


beforeEach(() => {
  mockRealWorkspace = false;
  decodeTrail.mockReset();
  localStorage.clear();
  getCurrentTask.mockReset().mockResolvedValue({
    evaluationId: 'eval-1', name: 'KIS task', taskGroup: 'KIS', taskType: 'KIS-V', duration: 300,
  });
  submitAnswer.mockReset().mockResolvedValue({
    state: 'recorded', verdict: 'CORRECT', message: 'Recorded by DRES.',
  });
  jest.spyOn(global, 'fetch').mockImplementation(async (_url, options = {}) => {
    if (String(_url).includes('/dres/session/')) {
      return jsonResponse({ user_id: 'team-a', connected: options.method !== 'DELETE' });
    }
    return jsonResponse({ files: [] });
  });
});

afterEach(() => {
  jest.restoreAllMocks();
});

test("mounts one shared search workspace without task tabs", () => {
  render(<App />);

  expect(screen.getByText("Unified search workspace")).toBeTruthy();
  expect(screen.queryByRole("navigation", { name: "Task selection" })).toBeNull();
  expect(screen.getByText(/connect a VBS participant before submitting/i)).toBeTruthy();
});

test("the frame inspector has no direct legacy submission action", () => {
  render(<App />);

  fireEvent.click(screen.getByRole("button", { name: "Open inspector" }));
  expect(screen.queryByRole("button", { name: /submit current frame/i })).toBeNull();
});

test("inspector receives committed query context when frame inspector is opened", () => {
  render(<App />);

  fireEvent.click(screen.getByRole("button", { name: "Set committed query" }));
  fireEvent.click(screen.getByRole("button", { name: "Open inspector" }));
  expect(screen.getByText("committed search clue")).toBeTruthy();
});

test('opens the editable direct-submission popup after participant connection and sends once', async () => {
  render(<App />);
  const userId = screen.getByLabelText('User ID');
  fireEvent.change(userId, { target: { value: 'team-a' } });
  fireEvent.keyDown(userId, { key: 'Enter', code: 'Enter' });
  await screen.findByRole('button', { name: 'OK' });
  await waitFor(() => expect(screen.getByTestId('query-user-id').textContent).toBe('team-a'));
  await waitFor(() => expect(getCurrentTask).toHaveBeenCalledWith('team-a'));
  await act(async () => {});

  fireEvent.click(screen.getByRole('button', { name: 'Submit result to DRES' }));

  await screen.findByRole('dialog', { name: 'Submit one answer' });
  expect(screen.getByText('Task: KIS task')).toBeTruthy();
  expect(screen.getByRole('textbox', { name: 'Video id' }).value).toBe('V01');
  expect(screen.getByRole('textbox', { name: 'Video id' }).readOnly).toBe(true);
  const timestamp = screen.getByRole('textbox', { name: 'timestamp_ms' });
  expect(timestamp.value).toBe('5000');
  expect(screen.queryByText(/Submit all/i)).toBeNull();

  fireEvent.change(timestamp, { target: { value: '-1' } });
  expect(screen.getByRole('button', { name: 'Submit' }).disabled).toBe(true);
  fireEvent.change(timestamp, { target: { value: '5200' } });
  fireEvent.click(screen.getByRole('button', { name: 'Submit' }));

  await waitFor(() => expect(submitAnswer).toHaveBeenCalledTimes(1));
  expect(submitAnswer).toHaveBeenCalledWith({
    userId: 'team-a', videoId: 'V01', timestampMs: 5200, taskName: 'KIS task',
  });
  expect(await screen.findByText('Recorded by DRES. Verdict: CORRECT.')).toBeTruthy();
});

test('clears the connected participant after DRES rejects the private session', async () => {
  submitAnswer.mockResolvedValueOnce({
    state: 'not_recorded',
    reason: 'auth_rejected',
    message: 'DRES rejected this participant session; reconnect before submitting again',
  });
  render(<App />);
  const userId = screen.getByLabelText('User ID');
  fireEvent.change(userId, { target: { value: 'team-a' } });
  fireEvent.keyDown(userId, { key: 'Enter', code: 'Enter' });
  await screen.findByRole('button', { name: 'OK' });
  fireEvent.click(screen.getByRole('button', { name: 'Submit result to DRES' }));
  await screen.findByRole('dialog', { name: 'Submit one answer' });
  fireEvent.click(screen.getByRole('button', { name: 'Submit' }));

  await screen.findByText(/rejected this participant session/i);
  await waitFor(() => expect(userId.disabled).toBe(false));
  expect(localStorage.getItem('hcmai_user_id')).toBeNull();
  expect(screen.getByText(/connect a VBS participant before submitting/i)).toBeTruthy();
});

test('shows a 409 task_changed refusal as an alert and does not resubmit', async () => {
  submitAnswer.mockRejectedValueOnce(Object.assign(
    new Error('DRES moved on to task "other"; check before submitting'),
    { status: 409, code: 'task_changed' },
  ));
  render(<App />);
  const userId = screen.getByLabelText('User ID');
  fireEvent.change(userId, { target: { value: 'team-a' } });
  fireEvent.keyDown(userId, { key: 'Enter', code: 'Enter' });
  await screen.findByRole('button', { name: 'OK' });
  await waitFor(() => expect(getCurrentTask).toHaveBeenCalledWith('team-a'));
  await act(async () => {});
  fireEvent.click(screen.getByRole('button', { name: 'Submit result to DRES' }));
  await screen.findByRole('dialog', { name: 'Submit one answer' });
  fireEvent.click(screen.getByRole('button', { name: 'Submit' }));

  const alert = await screen.findByText('DRES moved to another task: refresh and check before submitting');
  expect(alert.getAttribute('role')).toBe('alert');
  expect(submitAnswer).toHaveBeenCalledTimes(1);
});

test('persists and locks the User ID only after the backend handshake', async () => {
  render(<App />);
  const userId = screen.getByLabelText('User ID');
  fireEvent.change(userId, { target: { value: 'team-a' } });

  expect(localStorage.getItem('hcmai_user_id')).toBeNull();
  expect(screen.getByTestId('query-user-id').textContent).toBe('');
  fireEvent.keyDown(userId, { key: 'Enter', code: 'Enter' });

  await waitFor(() => expect(global.fetch).toHaveBeenCalledWith(
    expect.stringContaining('/dres/session/team-a'),
    expect.objectContaining({ method: 'POST' }),
  ));
  await waitFor(() => expect(userId.disabled).toBe(true));
  expect(screen.getByRole('button', { name: 'OK' })).toBeTruthy();
  expect(localStorage.getItem('hcmai_user_id')).toBe('team-a');
  expect(screen.getByTestId('query-user-id').textContent).toBe('team-a');

  fireEvent.click(screen.getByRole('button', { name: 'OK' }));
  await waitFor(() => expect(userId.disabled).toBe(false));
  expect(localStorage.getItem('hcmai_user_id')).toBeNull();
  expect(global.fetch).toHaveBeenCalledWith(
    expect.stringContaining('/dres/session/team-a'),
    expect.objectContaining({ method: 'DELETE' }),
  );
  expect(screen.getByTestId('query-user-id').textContent).toBe('');
});

test('does not display retired tabs (Query, Workspace, Image Search, Database)', () => {
  render(<App />);
  expect(screen.queryByRole('button', { name: 'Query' })).toBeNull();
  expect(screen.queryByRole('button', { name: 'Workspace' })).toBeNull();
  expect(screen.queryByRole('button', { name: 'Image Search' })).toBeNull();
  expect(screen.queryByRole('button', { name: 'Database' })).toBeNull();
});

test('revalidates a stored User ID before marking the session connected', async () => {
  localStorage.setItem('hcmai_user_id', 'team-stored');
  let resolveStatus;
  global.fetch.mockImplementation((url, options = {}) => {
    if (String(url).includes('/dres/session/team-stored') && options.method === 'GET') {
      return new Promise((resolve) => { resolveStatus = resolve; });
    }
    return jsonResponse({ files: [] });
  });
  render(<App />);

  const userId = screen.getByLabelText('User ID');
  expect(userId.value).toBe('team-stored');
  expect(screen.getAllByText('Connecting…').length).toBeGreaterThan(0);
  expect(screen.getByTestId('query-user-id').textContent).toBe('');
  expect(global.fetch).toHaveBeenCalledWith(
    expect.stringContaining('/dres/session/team-stored'),
    expect.objectContaining({ method: 'GET' }),
  );

  resolveStatus(jsonResponse({ user_id: 'team-stored', connected: true }));
  await waitFor(() => expect(userId.disabled).toBe(true));
  await waitFor(() => expect(screen.getByTestId('query-user-id').textContent).toBe('team-stored'));
  expect(localStorage.getItem('hcmai_user_id')).toBe('team-stored');
});

test('failed reload reconnection retains history identity but leaves the input unlocked', async () => {
  localStorage.setItem('hcmai_user_id', 'team-stale');
  global.fetch.mockImplementation((url, options = {}) => (
    String(url).includes('/dres/session/team-stale') && options.method === 'GET'
      ? jsonResponse({ error: { code: 'dres_unavailable', message: 'DRES session is unavailable' } }, 502)
      : jsonResponse({ files: [] })
  ));
  render(<App />);

  const userId = screen.getByLabelText('User ID');
  expect(userId.disabled).toBe(true);
  await waitFor(() => expect(userId.disabled).toBe(false));
  expect(userId.value).toBe('team-stale');
  expect(localStorage.getItem('hcmai_user_id')).toBe('team-stale');
  expect(screen.getByTestId('query-user-id').textContent).toBe('');
});

test('leaves a failed session editable without persisting or using that identity', async () => {
  global.fetch.mockImplementation((url, options = {}) => (
    String(url).includes('/dres/session/unknown-member') && options.method === 'POST'
      ? jsonResponse({ error: { code: 'unknown_user', message: 'operator has no DRES credential mapping' } }, 403)
      : jsonResponse({ files: [] })
  ));
  render(<App />);

  const userId = screen.getByLabelText('User ID');
  fireEvent.change(userId, { target: { value: 'unknown-member' } });
  fireEvent.keyDown(userId, { key: 'Enter', code: 'Enter' });

  expect(await screen.findByRole('alert')).toBeTruthy();
  expect(userId.disabled).toBe(false);
  expect(localStorage.getItem('hcmai_user_id')).toBeNull();
  expect(screen.getByTestId('query-user-id').textContent).toBe('');
  expect(screen.queryByLabelText(/password|username|credential/i)).toBeNull();
});

test('opens the inspector on the selected frame without the disconnected trail', async () => {
  render(<App />);

  fireEvent.click(screen.getByRole("button", { name: "Open inspector" }));
  await act(async () => {});
  expect(screen.getByRole("button", { name: "Close popup" })).toBeTruthy();
  expect(screen.getByText("V01")).toBeTruthy();
  expect(screen.queryByRole('region', { name: /hypothesis explorer/i })).toBeNull();
});

test('keyboard shortcut Ctrl+I focuses User ID input', () => {
  render(<App />);
  const userIdInput = screen.getByLabelText('User ID');
  expect(document.activeElement).not.toBe(userIdInput);

  // Press Ctrl+I
  fireEvent.keyDown(window, { key: 'i', code: 'KeyI', ctrlKey: true });
  expect(document.activeElement).toBe(userIdInput);
});


test('search, inspect and Reject E1 re-decodes the snapshot and shows the new frame', async () => {
  mockRealWorkspace = true;
  const path = { video_id: 'V01', score: 1, frame_ids: ['V01/5000'], timestamps_ms: [5000] };
  hypothesize.mockResolvedValue({ grounded: true, events: [{ text: 'woman enters', start_char: 0, end_char: 12 }] });
  searchEvents.mockResolvedValue({ snapshot_id: 'snap-1', paths: [path] });
  decodeTrail.mockResolvedValue({ status: 'ok', path: { ...path, frame_ids: ['V01/7000'], timestamps_ms: [7000] }, alternatives: [] });
  render(<App />);
  fireEvent.change(document.getElementById('event-query'), { target: { value: 'woman enters' } });
  fireEvent.click(screen.getByRole('button', { name: 'Analyze' }));
  await screen.findByTestId('query-hypothesis-editor');
  fireEvent.click(document.querySelector('.query-search-btn'));
  fireEvent.click(await screen.findByAltText('Frame V01/5000'));
  // Explore decodes once with focus on E1 (the unchanged path), then Reject re-decodes.
  decodeTrail.mockResolvedValueOnce({ status: 'ok', path, alternatives: [] });
  fireEvent.click(screen.getByRole('button', { name: 'Explore' }));
  await waitFor(() => expect(decodeTrail).toHaveBeenCalledWith(expect.objectContaining({ focusEvent: 0 })));
  await waitFor(() => expect(screen.getByRole('button', { name: 'Reject' })).not.toBeDisabled());
  fireEvent.click(screen.getByRole('button', { name: 'Reject' }));
  await waitFor(() => expect(decodeTrail).toHaveBeenCalledWith(expect.objectContaining({
    snapshotId: 'snap-1', videoId: 'V01', anchors: [null], rejectedFrames: [['V01/5000']], exclusions: [[]],
  })));
  expect(await screen.findByAltText('Selected frame V01/7000')).toBeInTheDocument();
});
