import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { searchKis, uploadKisImage } from '../../../api/kis';
import {
  openQueryHypothesis,
  previewQueryHypothesis,
  commitQueryHypothesis,
  undoQueryHypothesis,
} from '../../../api/queryHypothesis';
import {
  openFeedbackSession,
  sendFeedbackTurn,
  undoFeedback,
} from '../../../api/feedback';
import SearchWorkspace, { parseRetrievalDescription } from './SearchWorkspace';

jest.mock('../../../api/kis', () => ({
  ...jest.requireActual('../../../api/kis'),
  searchKis: jest.fn(),
  uploadKisImage: jest.fn(),
}));
jest.mock('../../../api/queryHypothesis', () => ({
  openQueryHypothesis: jest.fn(),
  previewQueryHypothesis: jest.fn(),
  commitQueryHypothesis: jest.fn(),
  undoQueryHypothesis: jest.fn(),
}));
jest.mock('../../../api/feedback', () => ({
  openFeedbackSession: jest.fn(),
  sendFeedbackTurn: jest.fn(),
  undoFeedback: jest.fn(),
}));
const renderSearch = (props) => render(<SearchWorkspace {...props} />);

beforeEach(() => {
  searchKis.mockReset();
  uploadKisImage.mockReset();
  openQueryHypothesis.mockReset();
  openQueryHypothesis.mockImplementation(({ text }) => Promise.resolve({
    session_id: 'qh_test_session',
    query_revision: 1,
    intent: {
      revision: 1,
      query_text: text,
      entities: [],
      events: [{ id: 'E1', text }],
      temporal_edges: [],
    },
    can_undo: false,
  }));
  previewQueryHypothesis.mockReset();
  commitQueryHypothesis.mockReset();
  undoQueryHypothesis.mockReset();
  openFeedbackSession.mockReset();
  sendFeedbackTurn.mockReset();
  undoFeedback.mockReset();
});

const SEARCH_LATENCY = {
  query_ms: 1,
  retrieval_ms: 2,
  alignment_ms: 3,
  materialization_ms: 1,
  total_ms: 7,
};

const mockKisResponse = ({
  results = [],
  inputs = ['test'],
  events = [{ id: 'E1', text: 'test' }],
  queryText = 'test',
  revision = 1,
  warnings = [],
  latency = SEARCH_LATENCY,
  operationSummary = { kind: 'initial_resolve', affected_event_ids: ['E1'] },
  evidenceSnapshotId = 'snap_1',
} = {}) => ({
  intent: {
    revision,
    inputs,
    query_text: queryText,
    entities: [],
    events,
    temporal_edges: [],
  },
  evidence_snapshot_id: evidenceSnapshotId,
  operation_summary: operationSummary,
  results,
  warnings,
  latency,
});

const submit = (eventDescription) => {
  fireEvent.change(document.getElementById('event-query'), {
    target: { value: eventDescription },
  });
  fireEvent.click(screen.getByRole('button', { name: /^(search|update|rewrite|feedback)$/i }));
};

test.each([
  ['a red vehicle passes', { kind: 'search_only' }],
  ['E1: a person enters the room', { kind: 'search_only' }],
])('routes %s through frame search', async (
  description,
  expectedOp,
) => {
  searchKis.mockResolvedValueOnce(mockKisResponse({ inputs: [description], queryText: description }));
  renderSearch({ topK: 20, setTopK: jest.fn() });
  submit(description);

  await waitFor(() => expect(searchKis).toHaveBeenCalledWith(
    expect.objectContaining({ operation: expect.objectContaining(expectedOp), topK: 20 }),
  ));
  expect(await screen.findByText('No frames found matching your query')).toBeTruthy();
});

test('Enter submits E1-prefixed text while Shift+Enter stays in the textarea', async () => {
  searchKis.mockResolvedValueOnce(mockKisResponse({
    inputs: ['E1: a person enters the room'],
    queryText: 'E1: a person enters the room',
  }));
  renderSearch({ topK: 20, setTopK: jest.fn() });
  const textarea = document.getElementById('event-query');
  fireEvent.change(textarea, { target: { value: 'E1: a person enters the room' } });

  expect(fireEvent.keyDown(textarea, { key: 'Enter', code: 'Enter', shiftKey: true })).toBe(true);
  expect(searchKis).not.toHaveBeenCalled();
  expect(fireEvent.keyDown(textarea, { key: 'Enter', code: 'Enter', shiftKey: false })).toBe(false);

  await waitFor(() => expect(searchKis).toHaveBeenCalledWith(
    expect.objectContaining({
      operation: expect.objectContaining({
        kind: 'search_only',
      }),
      topK: 20,
    }),
  ));
});

test('sends the selected Dense and BM25 modes with KIS search', async () => {
  searchKis.mockResolvedValueOnce(mockKisResponse({
    inputs: ['a lexical-only query'],
    queryText: 'a lexical-only query',
  }));
  renderSearch({ topK: 20, setTopK: jest.fn() });

  fireEvent.click(screen.getByRole('switch', { name: /use dense retrieval/i }));
  submit('a lexical-only query');

  await waitFor(() => expect(searchKis).toHaveBeenCalledWith(
    expect.objectContaining({
      operation: expect.objectContaining({ kind: 'search_only' }),
      topK: 20,
      useDense: false,
      useBm25: true,
    }),
  ));
});

test('defaults plain descriptions to KIS', () => {
  expect(parseRetrievalDescription('a red vehicle passes')).toEqual({
    query: 'a red vehicle passes',
  });
});

test('renders one KIS clue input owned by the unified panel', () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });

  expect(screen.getAllByPlaceholderText('Search or add another clue…')).toHaveLength(1);
  expect(screen.queryByLabelText('KIS Chat Assistant')).toBeNull();
});

test('active KIS results preserve backend fps when the user opens a frame', async () => {
  const onFrameClick = jest.fn();
  searchKis.mockResolvedValueOnce(mockKisResponse({
    inputs: ['red boat'],
    queryText: 'red boat',
    results: [{
      rank: 1,
      frame_id: 'frame-kis',
      video_id: 'L21_a_b.folder2.L21_V001',
      frame_idx: 300,
      frame_ids: ['frame-kis'],
      fps: 29.97,
      timestamp_ms: 10_010,
      caption: 'A red boat',
      scores: { final: 0.91 },
    }],
  }));
  renderSearch({ topK: 20, setTopK: jest.fn(), onFrameClick });
  submit('red boat');

  const frameImage = await screen.findByAltText('Frame frame-kis');
  fireEvent.click(frameImage);

  expect(onFrameClick).toHaveBeenCalledWith(expect.objectContaining({
    frame: expect.objectContaining({
      video_id: 'L21_a_b.folder2.L21_V001',
      frame_idx: 300,
      fps: 29.97,
    }),
  }));
});

test('omits eventTrailContext when evidence_snapshot_id is null', async () => {
  const onFrameClick = jest.fn();
  const response = mockKisResponse({
    inputs: ['red boat'],
    queryText: 'red boat',
    results: [{
      result_id: 'r_1',
      frame_id: 'frame-degraded',
      video_id: 'V01',
      frame_idx: 100,
      timestamp_ms: 10_010,
      score: 0.9,
    }],
    evidenceSnapshotId: null,
  });
  searchKis.mockResolvedValueOnce(response);
  renderSearch({ topK: 20, setTopK: jest.fn(), onFrameClick });
  submit('red boat');

  fireEvent.click(await screen.findByAltText('Frame frame-degraded'));

  expect(onFrameClick).toHaveBeenCalledWith(expect.objectContaining({
    frame: expect.objectContaining({ frame_id: 'frame-degraded' }),
  }));
});

const frameResult = (id) => ({
  frame_id: id,
  video_id: 'V01',
  frame_idx: id === 'frame-1' ? 100 : 200,
  timestamp_ms: id === 'frame-1' ? 4_000 : 8_000,
  fps: 25,
  caption: id,
  score: 0.9,
  scores: { final: 0.9 },
});

test('keeps committed results visible while the next revision is pending', async () => {
  let resolveSecond;
  searchKis
    .mockResolvedValueOnce(mockKisResponse({ queryText: 'first', revision: 1, results: [frameResult('frame-1')] }))
    .mockImplementationOnce(() => new Promise((resolve) => { resolveSecond = resolve; }));

  renderSearch({ topK: 20, setTopK: jest.fn() });
  submit('first');
  expect(await screen.findByAltText('Frame frame-1')).toBeTruthy();

  submit('E2: second');
  expect(screen.getByAltText('Frame frame-1')).toBeTruthy();

  resolveSecond(mockKisResponse({ queryText: 'second', revision: 2, results: [frameResult('frame-2')] }));
  expect(await screen.findByAltText('Frame frame-2')).toBeTruthy();
});

test('keeps previous committed results and retains draft when next revision fails', async () => {
  searchKis
    .mockResolvedValueOnce(mockKisResponse({ queryText: 'first', revision: 1, results: [frameResult('frame-1')] }))
    .mockRejectedValueOnce(new Error('Network error (500)'));

  renderSearch({ topK: 20, setTopK: jest.fn() });
  submit('first');
  expect(await screen.findByAltText('Frame frame-1')).toBeTruthy();

  submit('E2: second clue');
  expect(await screen.findByText('Network error (500)')).toBeTruthy();
  expect(screen.getByAltText('Frame frame-1')).toBeTruthy();
  const input = document.getElementById('event-query');
  expect(input.value).toBe('E2: second clue');
});

test('preserves committed warnings while the next revision is pending and fails', async () => {
  let rejectSecond;
  searchKis
    .mockResolvedValueOnce(mockKisResponse({
      queryText: 'first',
      revision: 1,
      warnings: ['first response warning'],
      results: [frameResult('frame-1')],
    }))
    .mockImplementationOnce(() => new Promise((resolve, reject) => {
      rejectSecond = reject;
    }));

  renderSearch({ topK: 20, setTopK: jest.fn() });
  submit('first');
  expect(await screen.findByText('first response warning')).toBeTruthy();

  submit('E2: second clue');
  expect(screen.getByText('first response warning')).toBeTruthy();

  rejectSecond(new Error('second request failed'));
  expect(await screen.findByText('second request failed')).toBeTruthy();
  expect(screen.getByText('first response warning')).toBeTruthy();
  expect(screen.getByAltText('Frame frame-1')).toBeTruthy();
});

test('typing a new draft does not invoke onQueryChange; successful search calls onQueryChange with committed queryText', async () => {
  const onQueryChange = jest.fn();
  searchKis.mockResolvedValueOnce(mockKisResponse({
    queryText: 'committed query text',
    revision: 1,
    results: [frameResult('frame-1')],
  }));

  renderSearch({ topK: 20, setTopK: jest.fn(), onQueryChange });

  const input = document.getElementById('event-query');
  fireEvent.change(input, { target: { value: 'draft typing...' } });
  expect(onQueryChange).not.toHaveBeenCalled();

  fireEvent.click(screen.getByRole('button', { name: 'Search' }));
  await waitFor(() => expect(onQueryChange).toHaveBeenCalledWith('committed query text'));
});

test('successful search publishes the active query hypothesis revision separately from query text', async () => {
  const onQueryRevisionChange = jest.fn();
  searchKis.mockResolvedValueOnce(mockKisResponse({
    queryText: 'revisioned query',
    revision: 7,
  }));

  renderSearch({ topK: 20, setTopK: jest.fn(), onQueryRevisionChange });
  submit('revisioned query');

  await waitFor(() => expect(onQueryRevisionChange).toHaveBeenCalledWith(7));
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
  searchKis.mockResolvedValueOnce(mockKisResponse({
    inputs: ['boat'],
    queryText: 'boat',
    results: [{
      frame_id: 'search-time-frame',
      video_id: 'V01',
      frame_idx: 3,
      timestamp_ms: 12_345,
      frame_ids: ['search-time-frame'],
      timestamps_ms: [12_345],
      scores: { final: 0.9 },
    }],
  }));
  renderSearch({ topK: 20, setTopK: jest.fn(), onOpenSubmission });
  submit('boat');

  fireEvent.click(await screen.findByRole('button', { name: 'Submit this frame to DRES' }));
  expect(onOpenSubmission).toHaveBeenCalledWith({ videoId: 'V01', startMs: 12_345, endMs: 12_345 });
});

test('attaches image via composer and executes multimodal KIS search on submit', async () => {
  uploadKisImage.mockResolvedValueOnce({
    asset_id: 'ast_test_1',
    file_name: 'query_photo.jpg',
  });
  searchKis.mockResolvedValueOnce(mockKisResponse({
    results: [{
      frame_id: 'img-result-1',
      video_id: 'V02',
      frame_idx: 10,
      timestamp_ms: 2000,
      frame_ids: ['img-result-1'],
      timestamps_ms: [2000],
      score: 0.95,
      scores: { visual: 0.95 },
    }],
  }));

  renderSearch({ topK: 20, setTopK: jest.fn(), userId: 'team-a' });

  // Attach an image file via the unified composer
  const testFile = new File(['dummy content'], 'query_photo.jpg', { type: 'image/jpeg' });
  const fileInput = screen.getByLabelText(/attach image/i);
  fireEvent.change(fileInput, { target: { files: [testFile] } });

  await waitFor(() => expect(uploadKisImage).toHaveBeenCalledWith(
    expect.objectContaining({ imageFile: testFile }),
  ));

  const searchBtn = await screen.findByRole('button', { name: 'Search' });
  await waitFor(() => expect(searchBtn.disabled).toBe(false));

  // Submit search
  fireEvent.click(searchBtn);

  await waitFor(() => expect(searchKis).toHaveBeenCalledWith(
    expect.objectContaining({
      operation: expect.objectContaining({
        kind: 'initial_resolve',
        image_refs: expect.arrayContaining([expect.objectContaining({ asset_id: 'ast_test_1' })]),
      }),
      topK: 20,
      userId: 'team-a',
    }),
  ));

  expect(await screen.findByAltText('Frame img-result-1')).toBeTruthy();
});

test('opens the real hypothesis with text and staged images before searching', async () => {
  const opened = {
    session_id: 'qh_text_image_session',
    query_revision: 4,
    intent: {
      revision: 4,
      query_text: 'person beside car',
      entities: [],
      events: [{ id: 'E1', text: 'person beside car', images: [{ asset_id: 'ast_text_image' }] }],
      temporal_edges: [],
    },
    can_undo: false,
  };
  uploadKisImage.mockResolvedValueOnce({
    asset_id: 'ast_text_image',
    file_name: 'query_photo.jpg',
  });
  openQueryHypothesis.mockResolvedValueOnce(opened);
  searchKis.mockResolvedValueOnce(mockKisResponse({
    revision: 4,
    queryText: 'person beside car',
    events: opened.intent.events,
    results: [],
  }));

  renderSearch({ topK: 20, setTopK: jest.fn() });
  const testFile = new File(['dummy content'], 'query_photo.jpg', { type: 'image/jpeg' });
  fireEvent.change(screen.getByLabelText(/attach image/i), { target: { files: [testFile] } });
  await waitFor(() => expect(uploadKisImage).toHaveBeenCalled());
  fireEvent.change(document.getElementById('event-query'), {
    target: { value: 'person beside car' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Search' }));

  await waitFor(() => expect(openQueryHypothesis).toHaveBeenCalledWith(expect.objectContaining({
    text: 'person beside car',
    imageRefs: [{ asset_id: 'ast_text_image', file_name: 'query_photo.jpg' }],
  })));
  await waitFor(() => expect(searchKis).toHaveBeenCalledWith(expect.objectContaining({
    queryHypothesisSessionId: 'qh_text_image_session',
    baseIntent: null,
    expectedRevision: 4,
    operation: { kind: 'search_only' },
  })));
});

test('Search-only rerun when only retrieval controls change with active intent', async () => {
  const initialResponse = mockKisResponse({
    queryText: 'red boat',
    events: [{ id: 'E1', text: 'red boat' }],
    revision: 1,
    results: [{
      frame_id: 'boat-1',
      video_id: 'V01',
      frame_idx: 10,
      timestamp_ms: 1000,
      frame_ids: ['boat-1'],
      timestamps_ms: [1000],
    }],
  });
  searchKis.mockResolvedValue(initialResponse);

  const { rerender } = renderSearch({ topK: 20, setTopK: jest.fn() });
  submit('red boat');

  await waitFor(() => expect(searchKis).toHaveBeenCalledTimes(1));

  // Rerender with changed topK without a draft
  rerender(<SearchWorkspace topK={50} setTopK={jest.fn()} />);

  await waitFor(() => expect(searchKis).toHaveBeenCalledWith(
    expect.objectContaining({
      operation: { kind: 'search_only' },
      topK: 50,
      expectedRevision: 1,
    }),
  ));
});

test('New Search resets KIS session', async () => {
  renderSearch({ topK: 20, setTopK: jest.fn() });

  const textarea = document.getElementById('event-query');
  fireEvent.change(textarea, { target: { value: 'test draft' } });
  expect(textarea.value).toBe('test draft');

  // Click New Search
  fireEvent.click(screen.getByRole('button', { name: 'New Search' }));

  expect(document.getElementById('event-query').value).toBe('');
});

test('shows gif loader in place of welcome empty state while search is in progress', async () => {
  let resolveSearch;
  searchKis.mockImplementationOnce(() => new Promise((resolve) => { resolveSearch = resolve; }));

  renderSearch({ topK: 20, setTopK: jest.fn() });
  expect(screen.getByTestId('hcmus-copyright-badge')).toBeTruthy();
  expect(screen.queryByTestId('gif-loader')).toBeNull();

  submit('test search');

  expect(await screen.findByTestId('gif-loader')).toBeTruthy();
  expect(screen.queryByTestId('hcmus-copyright-badge')).toBeNull();

  resolveSearch(mockKisResponse({ queryText: 'test search', revision: 1, results: [frameResult('frame-1')] }));
  expect(await screen.findByAltText('Frame frame-1')).toBeTruthy();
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

test('asserts a stale-results notice appears after a committed query edit and disappears after a new search at that revision', async () => {
  searchKis.mockResolvedValueOnce(mockKisResponse({
    queryText: 'person walking',
    revision: 1,
    results: [frameResult('frame-1')],
  }));

  renderSearch({ topK: 20, setTopK: jest.fn() });
  submit('person walking');

  expect(await screen.findByAltText('Frame frame-1')).toBeTruthy();
  expect(screen.queryByTestId('stale-results-notice')).toBeNull();

  previewQueryHypothesis.mockResolvedValueOnce({
    base_revision: 1,
    intent: {
      revision: 2,
      query_text: 'person walking slowly',
      events: [{ id: 'E1', text: 'person walking slowly', origin: 'user_override' }],
    },
  });

  commitQueryHypothesis.mockResolvedValueOnce({
    session_id: 'qh_snap_1',
    query_revision: 2,
    intent: {
      revision: 2,
      query_text: 'person walking slowly',
      events: [{ id: 'E1', text: 'person walking slowly', origin: 'user_override' }],
    },
    can_undo: true,
  });

  fireEvent.click(screen.getByTitle('Edit event text'));
  const editInput = screen.getByDisplayValue('test');
  fireEvent.change(editInput, { target: { value: 'person walking slowly' } });
  fireEvent.click(screen.getByRole('button', { name: /preview edit/i }));

  const applyBtn = await screen.findByRole('button', { name: /apply/i });
  fireEvent.click(applyBtn);

  const staleNotices = await screen.findAllByTestId('stale-results-notice');
  expect(staleNotices.length).toBeGreaterThanOrEqual(1);
  expect(screen.getByAltText('Frame frame-1')).toBeTruthy();

  searchKis.mockResolvedValueOnce(mockKisResponse({
    queryText: 'person walking slowly',
    revision: 2,
    results: [frameResult('frame-2')],
  }));

  const updateBtn = screen.getByRole('button', { name: /update results/i });
  fireEvent.click(updateBtn);

  await waitFor(() => expect(searchKis).toHaveBeenCalledWith(
    expect.objectContaining({
      operation: { kind: 'search_only' },
      expectedRevision: 2,
    }),
  ));

  expect(await screen.findByAltText('Frame frame-2')).toBeTruthy();
  expect(screen.queryAllByTestId('stale-results-notice')).toHaveLength(0);
});

test('chat query proposal opens hypothesis preview without replacing current intent', async () => {
  const currentEvents = [{ id: 'E1', text: 'woman walks' }, { id: 'E2', text: 'woman sits' }];
  searchKis.mockResolvedValueOnce(mockKisResponse({
    queryText: 'woman walks then sits',
    revision: 1,
    events: currentEvents,
    results: [frameResult('frame-1')],
  }));

  openFeedbackSession.mockResolvedValueOnce({
    session_id: 'fb_session_1',
    feedback_revision: 1,
    state: {
      assistant_message: 'Session opened.',
      intent: { revision: 1, events: currentEvents },
      can_undo: false,
    },
  });

  sendFeedbackTurn.mockResolvedValueOnce({
    session_id: 'fb_session_1',
    feedback_revision: 2,
    status: 'proposal',
    intent: { revision: 2, events: currentEvents },
    query_proposal: { action: { type: 'split', event_id: 'E2', split_at: 12, image_assignments: {} } },
  });

  previewQueryHypothesis.mockResolvedValueOnce({
    base_revision: 1,
    intent: {
      revision: 2,
      events: [
        { id: 'E1', text: 'woman walks' },
        { id: 'E2', text: 'woman sits' },
        { id: 'E3', text: 'down' },
      ],
    },
  });

  renderSearch({ topK: 20, setTopK: jest.fn() });
  submit('woman walks then sits');
  await screen.findByAltText('Frame frame-1');

  // send natural language feedback message
  const chatInput = document.getElementById('event-query');
  fireEvent.change(chatInput, { target: { value: 'split event 2' } });
  fireEvent.click(screen.getByRole('button', { name: /^(search|update|rewrite|feedback)$/i }));

  expect(await screen.findByText(/proposed query changes/i)).toBeInTheDocument();
  expect(screen.getByText(/rev 1 → 2/i)).toBeInTheDocument();
});

test('opens a real query hypothesis before the initial KIS search and uses its exact revision', async () => {
  const opened = {
    session_id: 'qh_real_session',
    query_revision: 7,
    intent: {
      revision: 7,
      query_text: 'a red vehicle passes',
      entities: [],
      events: [{ id: 'E1', text: 'a red vehicle passes' }],
      temporal_edges: [],
    },
    can_undo: false,
  };
  openQueryHypothesis.mockResolvedValueOnce(opened);
  searchKis.mockResolvedValueOnce(mockKisResponse({
    revision: 7,
    queryText: 'a red vehicle passes',
    events: opened.intent.events,
    results: [],
  }));

  renderSearch({ topK: 20, setTopK: jest.fn() });
  submit('a red vehicle passes');

  await waitFor(() => expect(openQueryHypothesis).toHaveBeenCalledWith(expect.objectContaining({
    text: 'a red vehicle passes',
  })));
  await waitFor(() => expect(searchKis).toHaveBeenCalledWith(expect.objectContaining({
    queryHypothesisSessionId: 'qh_real_session',
    baseIntent: null,
    expectedRevision: 7,
    operation: { kind: 'search_only' },
  })));
  expect(openQueryHypothesis.mock.invocationCallOrder[0])
    .toBeLessThan(searchKis.mock.invocationCallOrder[0]);
});

test('does not fabricate a query hypothesis session from the evidence snapshot', async () => {
  openQueryHypothesis.mockResolvedValueOnce({
    session_id: 'qh_real_session',
    query_revision: 1,
    intent: { revision: 1, query_text: 'query', events: [{ id: 'E1', text: 'query' }] },
  });
  searchKis.mockResolvedValueOnce(mockKisResponse({
    revision: 1,
    evidenceSnapshotId: 'snapshot-only',
    queryText: 'query',
    events: [{ id: 'E1', text: 'query' }],
  }));

  renderSearch({ topK: 20, setTopK: jest.fn() });
  submit('query');
  await screen.findByText('No frames found matching your query');

  expect(screen.queryByTestId('query-hypothesis-editor')).toBeInTheDocument();
  expect(openQueryHypothesis).toHaveBeenCalledTimes(1);
  expect(searchKis).toHaveBeenCalledWith(expect.objectContaining({
    queryHypothesisSessionId: 'qh_real_session',
  }));
});

test('migrates image attachment to Query Hypothesis mutation when session is active and avoids dead patch_events', async () => {
  openQueryHypothesis.mockResolvedValueOnce({
    session_id: 'qh_active_1',
    query_revision: 1,
    intent: { revision: 1, query_text: 'dog running', events: [{ id: 'E1', text: 'dog running', images: [] }] },
    can_undo: false,
  });
  searchKis.mockResolvedValueOnce(mockKisResponse({
    revision: 1,
    query_hypothesis_session_id: 'qh_active_1',
    events: [{ id: 'E1', text: 'dog running' }],
    results: [frameResult('frame-1')],
  }));

  renderSearch({ topK: 20, setTopK: jest.fn() });
  submit('dog running');

  expect(await screen.findByAltText('Frame frame-1')).toBeTruthy();
  expect(screen.getByTestId('query-hypothesis-editor')).toBeInTheDocument();

  uploadKisImage.mockResolvedValueOnce({
    asset_id: 'ast_qh_img',
    file_name: 'dog.jpg',
  });
  commitQueryHypothesis.mockResolvedValueOnce({
    session_id: 'qh_active_1',
    query_revision: 2,
    intent: {
      revision: 2,
      query_text: 'dog running',
      events: [{ id: 'E1', text: 'dog running', images: [{ asset_id: 'ast_qh_img' }] }],
    },
    can_undo: true,
  });

  const testFile = new File(['dog image content'], 'dog.jpg', { type: 'image/jpeg' });
  const fileInput = screen.getByLabelText(/^attach image$/i);
  fireEvent.change(fileInput, { target: { files: [testFile] } });

  await waitFor(() => expect(uploadKisImage).toHaveBeenCalledWith(
    expect.objectContaining({ imageFile: testFile }),
  ));
  await waitFor(() => expect(commitQueryHypothesis).toHaveBeenCalledWith(
    'qh_active_1',
    1,
    expect.objectContaining({
      type: 'attach_image',
      event_id: 'E1',
      image: expect.objectContaining({ asset_id: 'ast_qh_img' }),
    }),
  ));

  // Verify results become stale and next search sends search_only, never patch_events
  const staleNotices = await screen.findAllByTestId('stale-results-notice');
  expect(staleNotices.length).toBeGreaterThanOrEqual(1);

  searchKis.mockResolvedValueOnce(mockKisResponse({
    revision: 2,
    query_hypothesis_session_id: 'qh_active_1',
    events: [{ id: 'E1', text: 'dog running' }],
    results: [frameResult('frame-2')],
  }));

  const updateBtn = screen.getByRole('button', { name: /update results/i });
  fireEvent.click(updateBtn);

  await waitFor(() => expect(searchKis).toHaveBeenLastCalledWith(expect.objectContaining({
    queryHypothesisSessionId: 'qh_active_1',
    expectedRevision: 2,
    operation: { kind: 'search_only' },
  })));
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

