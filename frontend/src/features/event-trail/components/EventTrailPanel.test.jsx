import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import EventTrailPanel from './EventTrailPanel';
import { TRAIL_STATUS_MESSAGES } from '../../../api/trail';

const path = { video_id: 'v', frame_ids: ['v/1000', 'v/3000'], timestamps_ms: [1000, 3000] };
const props = {
  context: { snapshotId: 's', videoId: 'v', events: ['woman enters', 'woman sits'], path },
  result: { status: 'ok', path, alternatives: [] },
};

test('renders ordered events and current evidence and focuses by event index', () => {
  const focusEvent = jest.fn();
  render(<EventTrailPanel {...props} focusEvent={focusEvent} />);
  expect(screen.getByRole('heading', { name: 'Hypothesis Explorer' })).toBeInTheDocument();
  expect(screen.getByText('woman sits')).toBeInTheDocument();
  expect(screen.getByAltText('Selected frame v/1000')).toBeInTheDocument();
  fireEvent.click(screen.getByTestId('event-rail-item-E2'));
  expect(focusEvent).toHaveBeenCalledWith(1);
  expect(focusEvent).toHaveBeenCalledTimes(1);
});

test('Keep, Reject, Clear and Alternatives use the focused event and canonical frame', () => {
  const keep = jest.fn();
  const rejectFrame = jest.fn();
  const clearAnchor = jest.fn();
  const focusEvent = jest.fn();
  const onUse = jest.fn();
  render(<EventTrailPanel {...props} focusedEvent={1} anchored={new Set([1])} rejected={[0, 2]}
    keep={keep} rejectFrame={rejectFrame} clearAnchor={clearAnchor} focusEvent={focusEvent} onUse={onUse} />);
  expect(screen.getByText('Anchor Locked')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Keep' }));
  fireEvent.click(screen.getByRole('button', { name: 'Reject' }));
  fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
  fireEvent.click(screen.getByRole('button', { name: 'Alternatives' }));
  fireEvent.click(screen.getByRole('button', { name: 'Use this frame' }));
  expect(keep).toHaveBeenCalledWith(1);
  expect(rejectFrame).toHaveBeenCalledWith(1, 'v/3000');
  expect(clearAnchor).toHaveBeenCalledWith(1);
  expect(focusEvent).toHaveBeenCalledWith(1);
  expect(onUse).toHaveBeenCalledWith(1);
});

test('refusal and errors preserve visible accepted evidence', () => {
  render(<EventTrailPanel {...props} refusal="no_valid_path" error="Network unavailable" />);
  expect(screen.getByText(TRAIL_STATUS_MESSAGES.no_valid_path)).toBeInTheDocument();
  expect(screen.getByText('Network unavailable')).toBeInTheDocument();
  expect(screen.getByAltText('Selected frame v/1000')).toBeInTheDocument();
});

test('Undo requires history, pending disables changes, and submit identifies the focused index', () => {
  const undo = jest.fn();
  const onSubmit = jest.fn();
  const onExitTrail = jest.fn();
  const { rerender } = render(<EventTrailPanel {...props} undo={undo} onSubmit={onSubmit} />);
  expect(screen.getByRole('button', { name: 'Undo' })).toBeDisabled();
  rerender(<EventTrailPanel {...props} canUndo focusedEvent={1} undo={undo} onSubmit={onSubmit} onExitTrail={onExitTrail} />);
  fireEvent.click(screen.getByRole('button', { name: 'Undo' }));
  fireEvent.click(screen.getByRole('button', { name: 'Submit' }));
  fireEvent.click(screen.getByRole('button', { name: 'Exit' }));
  expect(undo).toHaveBeenCalledTimes(1);
  expect(onSubmit).toHaveBeenCalledWith(1);
  expect(onExitTrail).toHaveBeenCalledTimes(1);
  rerender(<EventTrailPanel {...props} canUndo pending onSubmit={onSubmit} />);
  for (const name of ['Keep', 'Reject', 'Alternatives', 'Undo', 'Submit']) {
    expect(screen.getByRole('button', { name })).toBeDisabled();
  }
});

test('renders the alternative complete path with parallel identity and timestamp arrays', () => {
  render(<EventTrailPanel {...props} previewAlternative={{ frame_id: 'v/2000', path: { frame_ids: ['v/2000', 'v/4000'], timestamps_ms: [2000, 4000] } }} />);
  expect(screen.getByTestId('hypothesis-path-preview')).toBeInTheDocument();
  expect(screen.getByAltText('Preview frame v/4000')).toBeInTheDocument();
  expect(screen.getByText('4.00s')).toBeInTheDocument();
});
