import React from 'react';
import { render, screen, fireEvent, within } from '@testing-library/react';
import QueryHypothesisEditor, { computeTextBoundaries } from './QueryHypothesisEditor';

import { fromHypothesis, applyEventAction } from '../events';

describe('QueryHypothesisEditor component', () => {
  const baseState = fromHypothesis({
    grounded: true,
    events: [
      { text: 'người đàn ông đi vào', start_char: 0, end_char: 20 },
      { text: 'quán cà phê', start_char: 21, end_char: 32 },
    ],
  });

  const withImages = (images) => images.reduce(
    (state, image) => applyEventAction(state, { type: 'attach_image', event_id: 'E1', image }),
    fromHypothesis({ grounded: true, events: [{ text: 'person enters room' }] }),
  );

  test('renders the events without a revision badge or preview controls', () => {
    render(<QueryHypothesisEditor state={baseState} />);

    expect(screen.getByText('người đàn ông đi vào')).toBeInTheDocument();
    expect(screen.getByText('quán cà phê')).toBeInTheDocument();
    expect(screen.queryByText(/Rev \d/i)).toBeNull();
    expect(screen.queryByRole('button', { name: /apply$/i })).toBeNull();
    expect(screen.queryByTestId('not-grounded-note')).toBeNull();
  });

  test('renders nothing when there are no events', () => {
    const { container } = render(<QueryHypothesisEditor state={{ events: [], history: [] }} />);
    expect(container.firstChild).toBeNull();
  });

  test('shows a not-grounded note for a single whole-query fallback event', () => {
    render(<QueryHypothesisEditor state={{ events: [{ id: 'E1', text: 'whole query', images: [] }], grounded: false, history: [] }} />);
    expect(screen.getByTestId('not-grounded-note').textContent).toMatch(/not grounded \(whole query\)/);
  });

  test('Search runs only on the explicit button and shows progress', () => {
    const onSearch = jest.fn();
    const { rerender } = render(<QueryHypothesisEditor state={baseState} onSearch={onSearch} />);

    fireEvent.click(screen.getByRole('button', { name: /^search$/i }));
    expect(onSearch).toHaveBeenCalledTimes(1);

    rerender(<QueryHypothesisEditor state={baseState} onSearch={onSearch} isSearching />);
    expect(screen.getByRole('button', { name: /searching/i })).toBeDisabled();
  });

  test('Undo is enabled only with local history and calls onUndo', () => {
    const onUndo = jest.fn();
    const { rerender } = render(<QueryHypothesisEditor state={baseState} onUndo={onUndo} />);
    expect(screen.getByRole('button', { name: /undo/i })).toBeDisabled();

    const edited = applyEventAction(baseState, { type: 'edit', event_id: 'E1', text: 'x' });
    rerender(<QueryHypothesisEditor state={edited} onUndo={onUndo} />);
    fireEvent.click(screen.getByRole('button', { name: /undo/i }));
    expect(onUndo).toHaveBeenCalledTimes(1);
  });

  test.each([
    ['edit', () => {
      fireEvent.click(within(screen.getByTestId('hypothesis-event-E1')).getByTitle('Edit event text'));
      const input = screen.getByDisplayValue('người đàn ông đi vào');
      fireEvent.change(input, { target: { value: 'người đàn ông bước vào' } });
      fireEvent.click(screen.getByRole('button', { name: /apply edit/i }));
    }, { type: 'edit', event_id: 'E1', text: 'người đàn ông bước vào' }],
    ['split', () => {
      fireEvent.click(within(screen.getByTestId('hypothesis-event-E1')).getByTitle('Split this event into two sequential events'));
      fireEvent.click(screen.getByRole('button', { name: /apply split/i }));
    }, expect.objectContaining({ type: 'split', event_id: 'E1', image_assignments: {} })],
    ['merge', () => {
      fireEvent.click(within(screen.getByTestId('hypothesis-event-E1')).getByTitle('Merge with E2'));
    }, { type: 'merge', left_event_id: 'E1', right_event_id: 'E2' }],
    ['reorder', () => {
      fireEvent.click(within(screen.getByTestId('hypothesis-event-E1')).getByRole('button', { name: 'Move event later' }));
    }, { type: 'reorder', event_ids: ['E2', 'E1'] }],
    ['add', () => {
      fireEvent.click(screen.getByRole('button', { name: /add event at start/i }));
      fireEvent.change(screen.getByPlaceholderText('New event description...'), {
        target: { value: 'a new clue' },
      });
      fireEvent.click(screen.getByRole('button', { name: /^add$/i }));
    }, { type: 'add', position: 0, text: 'a new clue' }],
  ])('emits the %s action through onAction', (_name, perform, expected) => {
    const onAction = jest.fn();
    render(<QueryHypothesisEditor state={baseState} onAction={onAction} />);

    perform();

    expect(onAction).toHaveBeenCalledWith(expected);
  });

  test('emitted actions are accepted by applyEventAction', () => {
    const onAction = jest.fn();
    render(<QueryHypothesisEditor state={baseState} onAction={onAction} />);
    fireEvent.click(within(screen.getByTestId('hypothesis-event-E1')).getByTitle('Merge with E2'));

    const next = applyEventAction(baseState, onAction.mock.calls[0][0]);
    expect(next.events.map((e) => e.text)).toEqual(['người đàn ông đi vào quán cà phê']);
  });

  test('requires explicit left/right assignment for every split image and sends it', () => {
    const onAction = jest.fn();
    const state = withImages([
      { id: 'img-left', dataUrl: 'data:image/png;base64,AAA' },
      { id: 'img-right', dataUrl: 'data:image/png;base64,BBB' },
    ]);

    render(<QueryHypothesisEditor state={state} onAction={onAction} />);
    fireEvent.click(within(screen.getByTestId('hypothesis-event-E1')).getByTitle('Split this event into two sequential events'));

    const applySplit = screen.getByRole('button', { name: /apply split/i });
    expect(applySplit).toBeDisabled();
    fireEvent.click(screen.getByLabelText('Assign img-left to left child'));
    fireEvent.click(screen.getByLabelText('Assign img-right to right child'));
    expect(applySplit).not.toBeDisabled();
    fireEvent.click(applySplit);

    expect(onAction).toHaveBeenCalledWith(expect.objectContaining({
      type: 'split',
      image_assignments: {
        'img-left': ['left'],
        'img-right': ['right'],
      },
    }));
  });

  test('computeTextBoundaries extracts correct word and character boundaries', () => {
    const wordResult = computeTextBoundaries('two cars collide');
    expect(wordResult.type).toBe('words');
    expect(wordResult.words).toHaveLength(3);
    expect(wordResult.boundaries).toHaveLength(2);
    expect(wordResult.boundaries[0]).toEqual(expect.objectContaining({
      index: 4,
      prevWord: 'two',
      nextWord: 'cars',
    }));

    const charResult = computeTextBoundaries('run');
    expect(charResult.type).toBe('chars');
    expect(charResult.boundaries).toHaveLength(2);
    expect(charResult.boundaries[0].index).toBe(1);

    expect(computeTextBoundaries('')).toEqual(expect.objectContaining({ type: 'none' }));
    expect(computeTextBoundaries('a')).toEqual(expect.objectContaining({ type: 'none' }));
  });

  test('allows clicking interactive text boundaries to set split point', () => {
    const onAction = jest.fn();
    render(<QueryHypothesisEditor state={baseState} onAction={onAction} />);

    // Open split mode on E1: "người đàn ông đi vào"
    fireEvent.click(within(screen.getByTestId('hypothesis-event-E1')).getByTitle('Split this event into two sequential events'));

    // Find cut buttons
    const cutBetweenNguoiAndDan = screen.getByRole('button', {
      name: /split between "người" and "đàn"/i,
    });
    expect(cutBetweenNguoiAndDan).toBeInTheDocument();

    // Click to split between "người" and "đàn" (offset 6)
    fireEvent.click(cutBetweenNguoiAndDan);

    // Verify preview updates
    const previewContainer = document.querySelector('.split-text-preview');
    expect(within(previewContainer).getByText('người')).toBeInTheDocument();
    expect(within(previewContainer).getByText('đàn ông đi vào')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /apply split/i }));

    expect(onAction).toHaveBeenCalledWith(expect.objectContaining({
      type: 'split',
      event_id: 'E1',
      split_at: 6,
    }));
  });

  test('renders attached event images from dataUrl and triggers onRemoveImage', () => {
    const onRemoveImage = jest.fn();
    const state = withImages([{ id: 'img-1', dataUrl: 'data:image/png;base64,AAA' }]);

    render(<QueryHypothesisEditor state={state} onRemoveImage={onRemoveImage} />);

    expect(screen.getByTestId('event-image-img-1')).toBeInTheDocument();
    expect(screen.getByAltText('Reference img-1').getAttribute('src')).toBe('data:image/png;base64,AAA');

    fireEvent.click(screen.getByRole('button', { name: /remove image img-1/i }));

    expect(onRemoveImage).toHaveBeenCalledWith('E1', 'img-1');
  });
});
