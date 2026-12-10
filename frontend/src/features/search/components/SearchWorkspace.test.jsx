import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { hypothesize } from '../../../api/hypothesis';
import { searchEvents } from '../../../api/retrieval';
import SearchWorkspace, { parseRetrievalDescription } from './SearchWorkspace';

jest.mock('../../../api/hypothesis', () => ({ hypothesize: jest.fn() }));
jest.mock('../../../api/retrieval', () => ({ searchEvents: jest.fn() }));

const renderSearch = (props) => render(<SearchWorkspace {...props} />);

const PATH = {
  video_id: 'V01',
  score: 0.9,
  frame_ids: ['V01/1000', 'V01/5000'],
  timestamps_ms: [1000, 5000],
};
const searchResponse = (paths = [PATH], snapshotId = 'snap-1') => ({ snapshot_id: snapshotId, paths });
const hypothesis = (texts) => ({
  grounded: true,
  events: texts.map((text) => ({ text, start_char: 0, end_char: text.length })),
});

beforeEach(() => {
  hypothesize.mockReset();
  searchEvents.mockReset();
  hypothesize.mockImplementation(({ query }) => Promise.resolve(hypothesis([query])));
});

const typeDraft = (text) => {
  fireEvent.change(document.getElementById('event-query'), { target: { value: text } });
};

const submitDraft = async (text) => {
  typeDraft(text);
  fireEvent.click(screen.getByRole('button', { name: 'Analyze' }));
  await screen.findByTestId('query-hypothesis-editor');
};

const clickSearch = () => {
  fireEvent.click(document.querySelector('.query-search-btn'));
};

test('defaults plain descriptions to KIS', () => {
  expect(parseRetrievalDescription('a red vehicle passes')).toEqual({
    query: 'a red vehicle passes',
  });
});

test('renders one KIS clue input owned by the unified panel', () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });

  expect(document.querySelectorAll('#event-query')).toHaveLength(1);
  expect(screen.queryByLabelText('KIS Chat Assistant')).toBeNull();
});

test('composer submit calls hypothesize and renders editable events without searching', async () => {
  hypothesize.mockResolvedValueOnce(hypothesis(['a man opens a door', 'a dog runs']));
  renderSearch({ topK: 20, setTopK: jest.fn() });

  await submitDraft('a man opens a door, then a dog runs');

  expect(hypothesize).toHaveBeenCalledWith(expect.objectContaining({ query: 'a man opens a door, then a dog runs' }));
  expect(screen.getByText('a man opens a door')).toBeTruthy();
  expect(screen.getByText('a dog runs')).toBeTruthy();
  expect(searchEvents).not.toHaveBeenCalled();
});

test('Search sends toSearchEvents with topPaths and userId', async () => {
  hypothesize.mockResolvedValueOnce(hypothesis(['a man opens a door', 'a dog runs']));
  searchEvents.mockResolvedValueOnce(searchResponse());
  renderSearch({ topK: 7, setTopK: jest.fn(), userId: ' team-a ' });

  await submitDraft('a man opens a door, then a dog runs');
  clickSearch();

  await waitFor(() => expect(searchEvents).toHaveBeenCalledWith(expect.objectContaining({
    events: [
      { text: 'a man opens a door', referenceImages: [] },
      { text: 'a dog runs', referenceImages: [] },
    ],
    topPaths: 7,
    userId: 'team-a',
  })));
  expect(await screen.findByAltText('Frame V01/5000')).toBeTruthy();
});

test('a hypothesis failure falls back to one event and shows the error', async () => {
  hypothesize.mockRejectedValueOnce(new Error('LLM unavailable'));
  renderSearch({ topK: 20, setTopK: jest.fn() });

  await submitDraft('a woman sings on a stage');

  expect(screen.getByText('a woman sings on a stage')).toBeTruthy();
  expect(screen.getByText(/LLM unavailable/)).toBeTruthy();
  expect(screen.getByTestId('not-grounded-note')).toBeTruthy();
});

test('an E1:/E2: draft skips hypothesize', async () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });

  await submitDraft('E1: a chef cuts vegetables\nE2: a chef cooks on a pan');

  expect(hypothesize).not.toHaveBeenCalled();
  expect(screen.getByText('a chef cuts vegetables')).toBeTruthy();
  expect(screen.getByText('a chef cooks on a pan')).toBeTruthy();
});

test('Enter submits the draft while Shift+Enter stays in the textarea', async () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });
  const textarea = document.getElementById('event-query');
  typeDraft('E1: a person enters the room');

  expect(fireEvent.keyDown(textarea, { key: 'Enter', code: 'Enter', shiftKey: true })).toBe(true);
  expect(screen.queryByTestId('query-hypothesis-editor')).toBeNull();
  expect(fireEvent.keyDown(textarea, { key: 'Enter', code: 'Enter', shiftKey: false })).toBe(false);

  expect(await screen.findByText('a person enters the room')).toBeTruthy();
});

test('an empty composer with events runs the search from the composer button', async () => {
  searchEvents.mockResolvedValueOnce(searchResponse());
  renderSearch({ topK: 20, setTopK: jest.fn() });
  await submitDraft('E1: a red boat');

  const composerButton = document.querySelector('.kis-chat-send-btn');
  expect(composerButton.textContent).toBe('Search');
  fireEvent.click(composerButton);

  await waitFor(() => expect(searchEvents).toHaveBeenCalledTimes(1));
});

test('an edit after a search shows the stale banner until the next search', async () => {
  searchEvents
    .mockResolvedValueOnce(searchResponse())
    .mockResolvedValueOnce(searchResponse([{ ...PATH, frame_ids: ['V01/1000', 'V01/9000'], timestamps_ms: [1000, 9000] }], 'snap-2'));
  renderSearch({ topK: 20, setTopK: jest.fn() });
  await submitDraft('E1: person walking\nE2: person sits');
  clickSearch();
  expect(await screen.findByAltText('Frame V01/5000')).toBeTruthy();
  expect(screen.queryByTestId('stale-results-notice')).toBeNull();

  fireEvent.click(screen.getAllByTitle('Edit event text')[0]);
  fireEvent.change(screen.getByDisplayValue('person walking'), { target: { value: 'person walking slowly' } });
  fireEvent.click(screen.getByRole('button', { name: /apply edit/i }));

  expect(await screen.findByTestId('stale-results-notice')).toBeTruthy();
  expect(screen.getByAltText('Frame V01/5000')).toBeTruthy();

  fireEvent.click(screen.getByRole('button', { name: /update results/i }));
  await waitFor(() => expect(searchEvents).toHaveBeenLastCalledWith(expect.objectContaining({
    events: [
      { text: 'person walking slowly', referenceImages: [] },
      { text: 'person sits', referenceImages: [] },
    ],
  })));
  expect(await screen.findByAltText('Frame V01/9000')).toBeTruthy();
  expect(screen.queryByTestId('stale-results-notice')).toBeNull();
});

test('undo restores the previous events', async () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });
  await submitDraft('E1: a cat\nE2: a dog');

  fireEvent.click(screen.getByTitle('Merge with E2'));
  expect(screen.getByText('a cat a dog')).toBeTruthy();

  fireEvent.click(screen.getByRole('button', { name: /undo/i }));
  expect(screen.getByText('a cat')).toBeTruthy();
  expect(screen.getByText('a dog')).toBeTruthy();
});

test('clicking a card calls onFrameClick with the frame, snapshot and path', async () => {
  const onFrameClick = jest.fn();
  searchEvents.mockResolvedValueOnce(searchResponse());
  renderSearch({ topK: 20, setTopK: jest.fn(), onFrameClick });
  await submitDraft('E1: a man opens a door\nE2: a dog runs');
  clickSearch();

  fireEvent.click(await screen.findByAltText('Frame V01/5000'));

  expect(onFrameClick).toHaveBeenCalledWith({
    frame: { frame_id: 'V01/5000', video_id: 'V01', timestamp_ms: 5000, eventText: 'a dog runs' },
    query: 'a dog runs',
    trailContext: {
      snapshotId: 'snap-1',
      videoId: 'V01',
      path: PATH,
      events: ['a man opens a door', 'a dog runs'],
    },
  });
});

test('an attached reference image is sent as a data URL', async () => {
  searchEvents.mockResolvedValueOnce(searchResponse());
  renderSearch({ topK: 20, setTopK: jest.fn() });
  await submitDraft('E1: a red boat');

  const file = new File(['dummy content'], 'query_photo.jpg', { type: 'image/jpeg' });
  fireEvent.change(screen.getByLabelText('Attach image'), { target: { files: [file] } });
  await screen.findByTestId(/^event-image-/);

  clickSearch();
  await waitFor(() => expect(searchEvents).toHaveBeenCalledWith(expect.objectContaining({
    events: [{ text: 'a red boat', referenceImages: [expect.stringMatching(/^data:image\/jpeg;base64,/)] }],
  })));
});

test('keeps current results visible while the next search is pending', async () => {
  let resolveSecond;
  searchEvents
    .mockResolvedValueOnce(searchResponse())
    .mockImplementationOnce(() => new Promise((resolve) => { resolveSecond = resolve; }));
  renderSearch({ topK: 20, setTopK: jest.fn() });
  await submitDraft('E1: first\nE2: second');
  clickSearch();
  expect(await screen.findByAltText('Frame V01/5000')).toBeTruthy();

  clickSearch();
  expect(screen.getByAltText('Frame V01/5000')).toBeTruthy();

  await act(async () => {
    resolveSecond(searchResponse([{ ...PATH, frame_ids: ['V01/1000', 'V01/7000'], timestamps_ms: [1000, 7000] }]));
  });
  expect(await screen.findByAltText('Frame V01/7000')).toBeTruthy();
});

test('keeps previous results when the next search fails', async () => {
  searchEvents
    .mockResolvedValueOnce(searchResponse())
    .mockRejectedValueOnce(new Error('Network error (500)'));
  renderSearch({ topK: 20, setTopK: jest.fn() });
  await submitDraft('E1: first\nE2: second');
  clickSearch();
  expect(await screen.findByAltText('Frame V01/5000')).toBeTruthy();

  clickSearch();
  expect(await screen.findByText('Network error (500)')).toBeTruthy();
  expect(screen.getByAltText('Frame V01/5000')).toBeTruthy();
});

test('typing a draft does not invoke onQueryChange; a successful search publishes the query text', async () => {
  const onQueryChange = jest.fn();
  searchEvents.mockResolvedValueOnce(searchResponse());
  renderSearch({ topK: 20, setTopK: jest.fn(), onQueryChange });

  typeDraft('draft typing...');
  expect(onQueryChange).not.toHaveBeenCalled();

  await submitDraft('a committed query');
  expect(onQueryChange).not.toHaveBeenCalled();
  clickSearch();
  await waitFor(() => expect(onQueryChange).toHaveBeenCalledWith('a committed query'));
});

test('does not render the retired query-helper control', () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });
  expect(screen.queryByRole('button', { name: /suggest query/i })).toBeNull();
});

test('does not render a shared answer workspace in the search sidebar', () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });

  expect(screen.queryByRole('region', { name: /answer workspace/i })).toBeNull();
});

test('opens one direct answer from a result frame using its exact timestamp', async () => {
  const onOpenSubmission = jest.fn();
  searchEvents.mockResolvedValueOnce(searchResponse([{
    video_id: 'V01', score: 0.9, frame_ids: ['V01/12345'], timestamps_ms: [12_345],
  }]));
  renderSearch({ topK: 20, setTopK: jest.fn(), onOpenSubmission });
  await submitDraft('E1: boat');
  clickSearch();

  fireEvent.click(await screen.findByRole('button', { name: 'Submit this frame to DRES' }));
  expect(onOpenSubmission).toHaveBeenCalledWith({ videoId: 'V01', startMs: 12_345, endMs: 12_345 });
});

test('New Search resets the draft and events', async () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });
  await submitDraft('E1: a cat');

  typeDraft('test draft');
  fireEvent.click(screen.getByRole('button', { name: 'New Search' }));

  expect(document.getElementById('event-query').value).toBe('');
  expect(screen.queryByTestId('query-hypothesis-editor')).toBeNull();
});

test('shows gif loader in place of welcome empty state while search is in progress', async () => {
  let resolveSearch;
  searchEvents.mockImplementationOnce(() => new Promise((resolve) => { resolveSearch = resolve; }));

  renderSearch({ topK: 20, setTopK: jest.fn() });
  expect(screen.getByTestId('hcmus-copyright-badge')).toBeTruthy();
  expect(screen.queryByTestId('gif-loader')).toBeNull();

  await submitDraft('E1: test search');
  clickSearch();

  expect(await screen.findByTestId('gif-loader')).toBeTruthy();
  expect(screen.queryByTestId('hcmus-copyright-badge')).toBeNull();

  await act(async () => { resolveSearch(searchResponse()); });
  expect(await screen.findByAltText('Frame V01/5000')).toBeTruthy();
  expect(screen.queryByTestId('gif-loader')).toBeNull();
});

test('keyboard shortcut Ctrl+B toggles KIS chat panel collapse state', () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });
  const chatSidebar = screen.getByRole('complementary', { name: 'KIS search' });
  expect(chatSidebar.classList.contains('collapsed')).toBe(false);

  // Press Ctrl+B to collapse
  fireEvent.keyDown(window, { key: 'b', code: 'KeyB', ctrlKey: true });
  expect(chatSidebar.classList.contains('collapsed')).toBe(true);

  // Press Ctrl+B again to expand
  fireEvent.keyDown(window, { key: 'b', code: 'KeyB', ctrlKey: true });
  expect(chatSidebar.classList.contains('collapsed')).toBe(false);
});

test('keyboard shortcut Ctrl+Alt+B toggles options sidebar collapse state', () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });
  const optionsSidebar = document.querySelector('.adhoc-sidebar');
  expect(optionsSidebar.classList.contains('collapsed')).toBe(false);

  // Press Ctrl+Alt+B to collapse
  fireEvent.keyDown(window, { key: 'b', code: 'KeyB', ctrlKey: true, altKey: true });
  expect(optionsSidebar.classList.contains('collapsed')).toBe(true);

  // Press Ctrl+Alt+B again to expand
  fireEvent.keyDown(window, { key: 'b', code: 'KeyB', ctrlKey: true, altKey: true });
  expect(optionsSidebar.classList.contains('collapsed')).toBe(false);
});

test('keyboard shortcut Ctrl+K focuses chat textarea and auto-expands panel if collapsed', async () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });
  const chatSidebar = screen.getByRole('complementary', { name: 'KIS search' });

  // First collapse the chat panel
  fireEvent.keyDown(window, { key: 'b', code: 'KeyB', ctrlKey: true });
  expect(chatSidebar.classList.contains('collapsed')).toBe(true);

  // Press Ctrl+K
  fireEvent.keyDown(window, { key: 'k', code: 'KeyK', ctrlKey: true });
  expect(chatSidebar.classList.contains('collapsed')).toBe(false);

  await waitFor(() => {
    expect(document.activeElement).toBe(document.getElementById('event-query'));
  });
});

test('keyboard shortcut Ctrl+N resets query and triggers new search', async () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });
  const textarea = document.getElementById('event-query');
  fireEvent.change(textarea, { target: { value: 'some unfinished query' } });
  expect(textarea.value).toBe('some unfinished query');

  // Press Ctrl+N
  fireEvent.keyDown(window, { key: 'n', code: 'KeyN', ctrlKey: true });

  await waitFor(() => {
    expect(document.getElementById('event-query').value).toBe('');
    expect(document.activeElement).toBe(document.getElementById('event-query'));
  });
});

test('allows resizing chat sidebar with drag, keyboard, and double click to reset', async () => {
  const { container } = renderSearch();

  const resizer = screen.getByRole('separator', { name: /resize chat panel/i });
  expect(resizer).toBeInTheDocument();

  const sidebar = container.querySelector('.kis-chat-sidebar');
  expect(sidebar).toHaveStyle({ width: '340px' });

  // Mouse drag: start at x=1000, move to x=900 (dragging left increases width by 100px)
  fireEvent.mouseDown(resizer, { clientX: 1000 });
  expect(document.body.classList.contains('is-resizing-chat')).toBe(true);

  fireEvent.mouseMove(window, { clientX: 900 });
  expect(sidebar).toHaveStyle({ width: '440px' });

  fireEvent.mouseUp(window, { clientX: 900 });
  expect(document.body.classList.contains('is-resizing-chat')).toBe(false);
  expect(localStorage.getItem('hcmai_chat_width')).toBe('440');

  // Double click resets to default 340px
  fireEvent.doubleClick(resizer);
  expect(sidebar).toHaveStyle({ width: '340px' });
  expect(localStorage.getItem('hcmai_chat_width')).toBe('340');

  // Keyboard navigation: ArrowLeft increases width
  fireEvent.keyDown(resizer, { key: 'ArrowLeft' });
  expect(sidebar).toHaveStyle({ width: '364px' });

  // ArrowRight decreases width
  fireEvent.keyDown(resizer, { key: 'ArrowRight' });
  expect(sidebar).toHaveStyle({ width: '340px' });

  // Enter resets to default
  fireEvent.keyDown(resizer, { key: 'Enter' });
  expect(sidebar).toHaveStyle({ width: '340px' });
});

