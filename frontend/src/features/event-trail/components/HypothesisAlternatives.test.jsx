import React from 'react';
import { render, screen, fireEvent, within } from '@testing-library/react';
import HypothesisAlternatives from './HypothesisAlternatives';

const alternatives = [
  { frame_id: 'v/1000', timestamp_ms: 1000, score: 0.95, is_current: true, exclusion_window: [500, 1500] },
  { frame_id: 'v/70000', timestamp_ms: 70000, score: 0.88, is_current: false, exclusion_window: [69000, 71000] },
];

test('hover previews without mutation and leaving clears the preview', () => {
  const setPreviewAlternative = jest.fn();
  const useAlternative = jest.fn();
  render(<HypothesisAlternatives alternatives={alternatives} setPreviewAlternative={setPreviewAlternative} useAlternative={useAlternative} />);
  const card = screen.getAllByRole('listitem')[1];
  fireEvent.mouseEnter(card);
  expect(setPreviewAlternative).toHaveBeenCalledWith(alternatives[1]);
  expect(useAlternative).not.toHaveBeenCalled();
  fireEvent.mouseLeave(card);
  expect(setPreviewAlternative).toHaveBeenLastCalledWith(null);
});

test('renders canonical thumbnails, time, score and current badge', () => {
  render(<HypothesisAlternatives alternatives={alternatives} />);
  expect(screen.getByText('Current')).toBeInTheDocument();
  expect(screen.getByText('70.00s')).toBeInTheDocument();
  expect(screen.getByText('Score: 0.880')).toBeInTheDocument();
  expect(screen.getByAltText('Alternative frame v/1000')).toHaveAttribute('src', expect.stringContaining('/frames/v/1000'));
});

test('Use and Reject pass event index and the complete alternative', () => {
  const useAlternative = jest.fn();
  const rejectAlternative = jest.fn();
  render(<HypothesisAlternatives eventIndex={1} alternatives={alternatives} useAlternative={useAlternative} rejectAlternative={rejectAlternative} />);
  const card = within(screen.getAllByRole('listitem')[1]);
  fireEvent.click(card.getByRole('button', { name: 'Use' }));
  fireEvent.click(card.getByRole('button', { name: 'Reject alternative' }));
  expect(useAlternative).toHaveBeenCalledWith(1, alternatives[1]);
  expect(rejectAlternative).toHaveBeenCalledWith(1, alternatives[1]);
});

test('pending disables actions and empty alternatives explain the focused event', () => {
  const { rerender } = render(<HypothesisAlternatives alternatives={alternatives} pending />);
  screen.getAllByRole('button').forEach((button) => expect(button).toBeDisabled());
  rerender(<HypothesisAlternatives eventIndex={1} />);
  expect(screen.getByRole('status')).toHaveTextContent('No distinct alternative occurrences found for E2');
});
