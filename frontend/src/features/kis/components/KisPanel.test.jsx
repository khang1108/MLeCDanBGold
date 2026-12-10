import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import KisPanel from './KisPanel';
import { applyEventAction, createEventsState, fromHypothesis } from '../events';

const TWO_EVENTS = applyEventAction(
  fromHypothesis({
    grounded: true,
    events: [{ text: 'woman enters' }, { text: 'chef appears' }],
  }),
  { type: 'attach_image', event_id: 'E1', image: { id: 'img-1', dataUrl: 'data:image/png;base64,AAA' } },
);
const ONE_EVENT = fromHypothesis({ grounded: true, events: [{ text: 'woman enters the kitchen' }] });

describe('KisPanel', () => {
  test('renders the editor with local events once they exist', () => {
    render(<KisPanel eventsState={TWO_EVENTS} onDraftChange={jest.fn()} />);
    expect(screen.getByTestId('query-hypothesis-editor')).toBeTruthy();
    expect(screen.getByText('woman enters')).toBeTruthy();
    expect(screen.getByText('chef appears')).toBeTruthy();
    expect(screen.queryByText(/Rev \d/)).toBeNull();
  });

  test('does not render the editor without events', () => {
    render(<KisPanel eventsState={createEventsState()} />);
    expect(screen.queryByTestId('query-hypothesis-editor')).toBeNull();
  });

  test('editor actions and undo go to onAction and onUndo', () => {
    const onAction = jest.fn();
    const onUndo = jest.fn();
    const edited = applyEventAction(TWO_EVENTS, { type: 'edit', event_id: 'E2', text: 'chef cooks' });
    render(<KisPanel eventsState={edited} onAction={onAction} onUndo={onUndo} />);

    fireEvent.click(screen.getByTitle('Merge with E2'));
    expect(onAction).toHaveBeenCalledWith({ type: 'merge', left_event_id: 'E1', right_event_id: 'E2' });

    fireEvent.click(screen.getByRole('button', { name: /undo/i }));
    expect(onUndo).toHaveBeenCalledTimes(1);
  });

  test('the editor Search button calls onSearch', () => {
    const onSearch = jest.fn();
    render(<KisPanel eventsState={TWO_EVENTS} onSearch={onSearch} />);
    const editor = screen.getByTestId('query-hypothesis-editor');
    fireEvent.click(editor.querySelector('.query-search-btn'));
    expect(onSearch).toHaveBeenCalledTimes(1);
  });

  test('asks for an event target when an image is attached with several events', () => {
    const file = new File(['png-bytes'], 'chef.png', { type: 'image/png' });
    const onAttachImage = jest.fn();
    render(<KisPanel eventsState={TWO_EVENTS} onAttachImage={onAttachImage} />);
    fireEvent.change(screen.getByLabelText('Attach image'), { target: { files: [file] } });
    expect(screen.getByText(/attach image to/i)).toBeTruthy();
    expect(onAttachImage).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'E2' }));
    expect(onAttachImage).toHaveBeenCalledWith('E2', file);
  });

  test('a single event is the attach target directly', () => {
    const file = new File(['png-bytes'], 'solo.png', { type: 'image/png' });
    const onAttachImage = jest.fn();
    render(<KisPanel eventsState={ONE_EVENT} onAttachImage={onAttachImage} />);
    fireEvent.change(screen.getByLabelText('Attach image'), { target: { files: [file] } });
    expect(onAttachImage).toHaveBeenCalledWith('E1', file);
  });

  test('attaching an image before events exist is disabled', () => {
    const onAttachImage = jest.fn();
    render(<KisPanel eventsState={createEventsState()} draft="woman enters" onAttachImage={onAttachImage} />);
    expect(screen.getByLabelText('Attach image').disabled).toBe(true);
  });

  test('E2: scoped draft + pasted image targets E2', () => {
    const file = new File(['png-bytes'], 'pasted.png', { type: 'image/png' });
    const onAttachImage = jest.fn();
    render(<KisPanel eventsState={TWO_EVENTS} draft="E2: chef wears black hat" onAttachImage={onAttachImage} />);

    fireEvent.paste(screen.getByRole('textbox'), {
      clipboardData: { items: [{ type: 'image/png', getAsFile: () => file }] },
    });

    expect(onAttachImage).toHaveBeenCalledWith('E2', file);
  });

  test('renders event thumbnails from dataUrl and removes them by image id', () => {
    const onRemoveImage = jest.fn();
    render(<KisPanel eventsState={TWO_EVENTS} onRemoveImage={onRemoveImage} />);
    expect(screen.getByAltText('Reference img-1').getAttribute('src')).toBe('data:image/png;base64,AAA');

    fireEvent.click(screen.getByRole('button', { name: /remove image img-1/i }));
    expect(onRemoveImage).toHaveBeenCalledWith('E1', 'img-1');
  });

  test('composer button analyzes a draft, and searches when the draft is empty', () => {
    const { rerender } = render(<KisPanel eventsState={TWO_EVENTS} draft="a new query" />);
    expect(screen.getByRole('button', { name: 'Analyze' })).toBeTruthy();

    rerender(<KisPanel eventsState={TWO_EVENTS} draft="" />);
    expect(screen.getAllByRole('button', { name: 'Search' }).length).toBeGreaterThan(0);
  });

  test('Enter in the composer submits the draft', () => {
    const onSubmit = jest.fn();
    render(<KisPanel eventsState={createEventsState()} draft="woman enters" onSubmit={onSubmit} />);
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });

  test('calls onReset when reset button is clicked', () => {
    const onReset = jest.fn();
    render(<KisPanel eventsState={TWO_EVENTS} onReset={onReset} />);
    fireEvent.click(screen.getByRole('button', { name: /new search/i }));
    expect(onReset).toHaveBeenCalled();
  });

  test('renders collapse button when onCollapse is provided and calls it on click', () => {
    const onCollapse = jest.fn();
    render(<KisPanel eventsState={TWO_EVENTS} onCollapse={onCollapse} />);
    fireEvent.click(screen.getByRole('button', { name: /collapse kis search panel/i }));
    expect(onCollapse).toHaveBeenCalledTimes(1);
  });

  test('renders HCMUS logo and MLeCDanBGold 2026 watermark in initial idle state', () => {
    render(<KisPanel eventsState={createEventsState()} />);
    expect(screen.getByTestId('kis-watermark-badge')).toBeTruthy();
    expect(screen.getByAltText(/HCMUS - Ho Chi Minh University of Science/i)).toBeTruthy();
    expect(screen.getByText(/MLeCDanBGold · 2026/i)).toBeTruthy();
  });

  test('pasting an image onto the panel targets the only event', () => {
    const file = new File(['png-bytes'], 'panel-pasted.png', { type: 'image/png' });
    const onAttachImage = jest.fn();
    render(<KisPanel eventsState={ONE_EVENT} onAttachImage={onAttachImage} />);

    fireEvent.paste(screen.getByTestId('kis-panel'), {
      clipboardData: { items: [{ type: 'image/png', getAsFile: () => file }] },
    });

    expect(onAttachImage).toHaveBeenCalledWith('E1', file);
  });

  test('shows the error', () => {
    render(<KisPanel eventsState={createEventsState()} error="LLM unavailable" />);
    expect(screen.getByRole('alert').textContent).toContain('LLM unavailable');
  });
});
