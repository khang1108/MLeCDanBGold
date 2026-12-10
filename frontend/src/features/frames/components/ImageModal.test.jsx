import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import ImageModal from './ImageModal';
import { listVideoFrames } from '../../../api/media';
jest.mock('../../../api/media', () => ({
  ...jest.requireActual('../../../api/media'),
  listVideoFrames: jest.fn(),
}));
beforeEach(() => {
  listVideoFrames.mockResolvedValue([
    { frame_id: 'L21_V001/2000', timestamp_ms: 2000 },
    { frame_id: 'L21_V001/7000', timestamp_ms: 7000 },
    { frame_id: 'L21_V001/12000', timestamp_ms: 12000 },
  ]);
});

const frame = {
  frame_id: 'L21_V001/5000',
  video_id: 'L21_V001',
  frame_idx: 125,
  fps: 25,
  timestamp_ms: 5_000,
  caption: 'A frame caption',
  scores: { final: 0.9 },
};

test('streams the canonical video at the selected timestamp', async () => {
  render(<ImageModal frame={frame} onClose={jest.fn()} />);

  const video = await screen.findByLabelText('Video for L21_V001');
  expect(video.tagName).toBe('VIDEO');
  expect(video.getAttribute('src')).toMatch(/\/videos\/L21_V001\/stream$/);
  expect(video.hasAttribute('controls')).toBe(false);
  expect(screen.getByRole('slider', { name: 'Video timeline' })).toBeTruthy();
  expect(screen.getByText('Frame Inspector')).toBeTruthy();
  expect(screen.getByText('L21_V001')).toBeTruthy();
  expect(screen.getByText('5000 ms')).toBeTruthy();
  expect(screen.queryByText('Video Controls')).toBeNull();
  expect(screen.queryByRole('button', { name: /submit/i })).toBeNull();
});

test('shows the active query above the frame inspector without a label', () => {
  render(
    <ImageModal
      frame={frame}
      query={'a person enters the room E1 and sits down'}
      onClose={jest.fn()}
    />,
  );

  expect(screen.getByRole('status', { name: 'Current query' })).toBeTruthy();
  expect(screen.getByText('a person enters the room E1 and sits down')).toBeTruthy();
  expect(screen.queryByText('Current query')).toBeNull();
});

test('updates the stream URL when the selected timestamp changes', async () => {
  const { rerender } = render(<ImageModal frame={frame} onClose={jest.fn()} />);

  rerender(<ImageModal frame={{ ...frame, timestamp_ms: 5_200 }} onClose={jest.fn()} />);

  const video = await screen.findByLabelText('Video for L21_V001');
  expect(video.getAttribute('src')).toMatch(/\/videos\/L21_V001\/stream$/);
});

test('seeks the raw stream to the selected source timestamp after metadata loads', async () => {
  render(<ImageModal frame={frame} onClose={jest.fn()} />);

  const video = await screen.findByLabelText('Video for L21_V001');
  let currentTime = 0;
  Object.defineProperty(video, 'duration', { configurable: true, value: 30 });
  Object.defineProperty(video, 'currentTime', {
    configurable: true,
    get: () => currentTime,
    set: (value) => { currentTime = value; },
  });

  fireEvent.loadedMetadata(video);

  expect(currentTime).toBe(5);
  expect(screen.getByText('5000 ms')).toBeTruthy();
});

test('keeps canonical metadata while seeking manual inspection to the requested time', async () => {
  render(
    <ImageModal
      frame={{ ...frame, timestamp_ms: 5_000, metadata: { caption: 'Canonical evidence' } }}
      initialTimestampMs={12_000}
      onClose={jest.fn()}
    />,
  );

  const video = await screen.findByLabelText('Video for L21_V001');
  let currentTime = 0;
  Object.defineProperty(video, 'duration', { configurable: true, value: 30 });
  Object.defineProperty(video, 'currentTime', {
    configurable: true,
    get: () => currentTime,
    set: (value) => { currentTime = value; },
  });

  fireEvent.loadedMetadata(video);

  expect(currentTime).toBe(12);
  expect(screen.getByText('Frame Inspector')).toBeTruthy();
  expect(screen.getByText('L21_V001')).toBeTruthy();
  expect(screen.getByText('12000 ms')).toBeTruthy();
});

test('keeps metadata on playback time while hover preview stays non-seeking', async () => {
  render(<ImageModal frame={{ ...frame, timestamp_ms: 2_000 }} onClose={jest.fn()} />);

  const video = await screen.findByLabelText('Video for L21_V001');
  let currentTime = 0;
  Object.defineProperty(video, 'duration', { configurable: true, value: 10 });
  Object.defineProperty(video, 'currentTime', {
    configurable: true,
    get: () => currentTime,
    set: (value) => { currentTime = value; },
  });
  fireEvent.loadedMetadata(video);

  const timeline = screen.getByTestId('video-timeline-track');
  Object.defineProperty(timeline, 'getBoundingClientRect', {
    configurable: true,
    value: () => ({ left: 0, width: 200, top: 0, right: 200, bottom: 10, height: 10 }),
  });
  fireEvent.mouseMove(timeline, { clientX: 160 });

  expect(currentTime).toBe(2);
  expect(screen.getByText('2000 ms')).toBeTruthy();

  fireEvent.change(screen.getByRole('slider', { name: 'Video timeline' }), {
    target: { value: '8' },
  });
  expect(currentTime).toBe(8);
  expect(screen.getByText('8000 ms')).toBeTruthy();
});

test('does not render a frame index overlay on the video', async () => {
  render(<ImageModal frame={frame} onClose={jest.fn()} />);

  expect(await screen.findByLabelText('Video for L21_V001')).toBeTruthy();
  expect(screen.queryByText(/keyframe/i)).toBeNull();
});

test('renders custom stream controls with a hover-preview timeline', async () => {
  render(<ImageModal frame={frame} onClose={jest.fn()} />);

  const video = await screen.findByLabelText('Video for L21_V001');
  expect(video.hasAttribute('controls')).toBe(false);
  expect(screen.getByRole('button', { name: 'Play video' })).toBeTruthy();
  expect(screen.getByRole('slider', { name: 'Video timeline' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Unmute video' })).toBeTruthy();
  expect(screen.getByRole('slider', { name: 'Video volume' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Enter fullscreen' })).toBeTruthy();
  expect(screen.queryByText('Hover timeline for frame preview')).toBeNull();
});

test('toggles playback with Space when the inspector has focus', async () => {
  render(<ImageModal frame={frame} onClose={jest.fn()} />);

  const video = await screen.findByLabelText('Video for L21_V001');
  video.play = jest.fn(() => Promise.resolve());
  const modalCard = document.querySelector('.modal-card');
  fireEvent.keyDown(modalCard, { key: ' ' });

  expect(video.play).toHaveBeenCalledTimes(1);
});

test('starts progressive playback automatically without waiting for the full file', async () => {
  render(<ImageModal frame={frame} onClose={jest.fn()} />);

  const video = await screen.findByLabelText('Video for L21_V001');
  expect(video.autoplay).toBe(true);
  expect(video.muted).toBe(true);
  expect(video.preload).toBe('metadata');
});

test('uses source time for metadata while keeping Frame Inspector in the header', async () => {
  render(<ImageModal frame={{ ...frame, fps: 30 }} onClose={jest.fn()} />);

  const video = await screen.findByLabelText('Video for L21_V001');
  Object.defineProperty(video, 'currentTime', { configurable: true, value: 5.2 });
  fireEvent.timeUpdate(video);

  expect(screen.getByText('5200 ms')).toBeTruthy();
  expect(screen.getByText('Frame Inspector')).toBeTruthy();
  expect(screen.getByText('L21_V001')).toBeTruthy();
});

test('submits current video_id and playback timestamp when submit button is clicked', async () => {
  const onOpenSubmission = jest.fn();
  render(
    <ImageModal
      frame={{ ...frame, fps: 30 }}
      onOpenSubmission={onOpenSubmission}
      onClose={jest.fn()}
    />,
  );

  const video = await screen.findByLabelText('Video for L21_V001');
  Object.defineProperty(video, 'currentTime', { configurable: true, value: 5.2 });
  fireEvent.timeUpdate(video);

  const submitButtons = screen.getAllByRole('button', { name: /submit/i });
  expect(submitButtons.length).toBeGreaterThan(0);
  fireEvent.click(submitButtons[0]);

  expect(onOpenSubmission).toHaveBeenCalledWith({
    videoId: 'L21_V001',
    startMs: 5200,
    endMs: 5200,
  });
});

test('does not render redundant video controls shortcuts card', () => {
  render(<ImageModal frame={frame} onClose={jest.fn()} />);

  expect(screen.queryByText('Video Controls')).toBeNull();
  expect(screen.queryByText(/Play \/ Pause/i)).toBeNull();
});

test('shows an unavailable message when the stream cannot be built', async () => {
  render(<ImageModal frame={{ ...frame, video_id: '' }} onClose={jest.fn()} />);

  expect(await screen.findByText(/Video playback is unavailable/i)).toBeTruthy();
  expect(screen.queryByRole('img')).toBeNull();
});

test('requires canonical timestamp instead of deriving seek time from frame_idx', async () => {
  render(<ImageModal frame={{ ...frame, scores: undefined, timestamp_ms: undefined }} onClose={jest.fn()} />);

  expect(await screen.findByText(/missing timestamp_ms/i)).toBeTruthy();
  expect(screen.queryByTitle('Video for L21_V001')).toBeNull();
  expect(screen.queryByText('Timestamp')).toBeNull();
});

test('supports manual video inspection without inventing frame identity', async () => {
  render(<ImageModal frame={{ video_id: 'V01', timestamp_ms: 12_000 }} onClose={jest.fn()} />);

  expect(await screen.findByLabelText('Video for V01')).toBeTruthy();
  expect(screen.getByText('Frame Inspector')).toBeTruthy();
  expect(screen.getByText('V01')).toBeTruthy();
  expect(screen.getByText('12000 ms')).toBeTruthy();
  expect(screen.queryByText('Internal frame ID')).toBeNull();
  expect(screen.queryByText('BTC frame index')).toBeNull();
  expect(screen.queryByRole('button', { name: /submit current frame/i })).toBeNull();
});

test('shows keyframe fallback preview when video stream errors', async () => {
  render(<ImageModal frame={frame} onClose={jest.fn()} />);

  const video = await screen.findByLabelText('Video for L21_V001');
  fireEvent.error(video);

  expect(await screen.findByText(/Showing keyframe preview/i)).toBeTruthy();
  expect(screen.getByRole('img', { name: `Frame ${frame.frame_id}` })).toBeTruthy();
});

test('closes the inspector when Escape is pressed', () => {
  const onClose = jest.fn();
  const { unmount } = render(<ImageModal frame={frame} onClose={onClose} />);

  fireEvent.keyDown(window, { key: 'Escape' });

  expect(onClose).toHaveBeenCalledTimes(1);
  unmount();
});



test('toggles theater / expanded player mode on button click and keyboard shortcut T', () => {
  render(
    <ImageModal
      frame={{ frame_id: 'f_test', video_id: 'L21_V001', timestamp_ms: 1000 }}
      onClose={jest.fn()}
    />
  );

  const modalCard = document.querySelector('.modal-card');
  expect(modalCard.classList.contains('is-theater-mode')).toBe(false);

  // Click Expand button
  const expandBtn = screen.getAllByRole('button', { name: /expand player/i })[0];
  fireEvent.click(expandBtn);
  expect(modalCard.classList.contains('is-theater-mode')).toBe(true);

  // Re-toggle via 't' key
  fireEvent.keyDown(modalCard, { key: 't' });
  expect(modalCard.classList.contains('is-theater-mode')).toBe(false);
});

test('toggles fit mode between contain and cover (fill) on button click and key C', () => {
  render(
    <ImageModal
      frame={{ frame_id: 'f_test', video_id: 'L21_V001', timestamp_ms: 1000 }}
      onClose={jest.fn()}
    />
  );

  const viewerCol = document.querySelector('.modal-viewer-column');
  expect(viewerCol.classList.contains('fit-contain')).toBe(true);

  // Click Fill frame button
  const fillBtn = screen.getAllByRole('button', { name: /fill frame/i })[0];
  fireEvent.click(fillBtn);
  expect(viewerCol.classList.contains('fit-cover')).toBe(true);

  // Toggle back with key 'c'
  const modalCard = document.querySelector('.modal-card');
  fireEvent.keyDown(modalCard, { key: 'c' });
  expect(viewerCol.classList.contains('fit-contain')).toBe(true);
});

test('renders title on top row and 2 action buttons (Explore and Submit) on second row', () => {
  render(
    <ImageModal
      frame={{ frame_id: 'f_test', video_id: 'L21_V001', timestamp_ms: 1000 }}
      onClose={jest.fn()}
      onOpenSubmission={jest.fn()}
      eventTrail={{
        context: { events: ['E1'] },
        open: jest.fn(),
      }}
    />
  );

  const topRow = document.querySelector('.inspector-header-top');
  expect(topRow).toBeInTheDocument();
  expect(topRow.querySelector('.inspector-title')).toHaveTextContent('Frame Inspector');
  expect(topRow.querySelector('.inspector-close-btn')).toBeInTheDocument();

  const actionsRow = document.querySelector('.inspector-header-actions');
  expect(actionsRow).toBeInTheDocument();
  const exploreBtn = actionsRow.querySelector('.btn-trail-row-start');
  expect(exploreBtn).toBeInTheDocument();
  expect(exploreBtn).toHaveTextContent('Explore');

  const submitBtn = actionsRow.querySelector('.inspector-header-submit-btn');
  expect(submitBtn).toBeInTheDocument();
  expect(submitBtn).toHaveTextContent('Submit');
});

test('loads the timeline once per video and aborts when the video changes or closes', async () => {
  const { rerender, unmount } = render(<ImageModal frame={frame} onClose={jest.fn()} />);
  await waitFor(() => expect(listVideoFrames).toHaveBeenCalled());
  const signal = listVideoFrames.mock.calls[0][1].signal;
  const calls = listVideoFrames.mock.calls.length;
  rerender(<ImageModal frame={{ ...frame, timestamp_ms: 6000 }} onClose={jest.fn()} />);
  expect(listVideoFrames).toHaveBeenCalledTimes(calls);
  rerender(<ImageModal frame={{ ...frame, video_id: 'other' }} onClose={jest.fn()} />);
  expect(signal.aborted).toBe(true);
  const nextSignal = listVideoFrames.mock.calls[calls][1].signal;
  unmount();
  expect(nextSignal.aborted).toBe(true);
});

const path = { video_id: 'L21_V001', frame_ids: ['L21_V001/2000', 'L21_V001/7000'], timestamps_ms: [2000, 7000] };
const context = { snapshotId: 'snap', videoId: 'L21_V001', path, events: ['first event', 'second event'] };
const trail = (overrides = {}) => ({
  context, result: { status: 'ok', path, alternatives: [] }, focusedEvent: 0,
  anchored: new Set(), rejected: [0, 0], alternatives: [], pending: false,
  keep: jest.fn(), rejectFrame: jest.fn(), clearAnchor: jest.fn(), focusEvent: jest.fn(),
  close: jest.fn(), ...overrides,
});

test('Explore opens the selected search context without a request wrapper', () => {
  const open = jest.fn();
  render(<ImageModal frame={frame} onClose={jest.fn()} trailContext={context} eventTrail={{ context, open }} />);
  fireEvent.click(screen.getByRole('button', { name: 'Explore' }));
  expect(open).toHaveBeenCalledWith(context);
});

test('Explore focuses the clicked frame\'s event so alternatives load from a decode', () => {
  const open = jest.fn();
  const focusEvent = jest.fn();
  const onPath = { ...frame, frame_id: 'L21_V001/7000', video_id: 'L21_V001', timestamp_ms: 7000 };
  render(<ImageModal frame={onPath} onClose={jest.fn()} trailContext={context} eventTrail={{ context, open, focusEvent }} />);
  fireEvent.click(screen.getByRole('button', { name: 'Explore' }));
  expect(open).toHaveBeenCalledWith(context);
  expect(focusEvent).toHaveBeenCalledWith(1);
});

test('Explore falls back to the first event when the frame is not on the path', () => {
  const focusEvent = jest.fn();
  render(<ImageModal frame={frame} onClose={jest.fn()} trailContext={context} eventTrail={{ context, open: jest.fn(), focusEvent }} />);
  fireEvent.click(screen.getByRole('button', { name: 'Explore' }));
  expect(focusEvent).toHaveBeenCalledWith(0);
});

test('renders path events and sends index-based focus and feedback', () => {
  const eventTrail = trail();
  render(<ImageModal frame={frame} onClose={jest.fn()} eventTrail={eventTrail} />);
  fireEvent.click(screen.getByTestId('event-rail-item-E2'));
  expect(eventTrail.focusEvent).toHaveBeenCalledWith(1);
  fireEvent.click(screen.getByRole('button', { name: 'Keep' }));
  expect(eventTrail.keep).toHaveBeenCalledWith(0);
});

test('Use this frame resolves the nearest canonical frame for the focused index', async () => {
  const useFrame = jest.fn();
  render(<ImageModal frame={frame} onClose={jest.fn()} eventTrail={trail({ focusedEvent: 1, useFrame })} />);
  const video = screen.getByLabelText('Video for L21_V001');
  await waitFor(() => expect(screen.getByRole('button', { name: /use this frame/i })).toBeEnabled());
  video.currentTime = 12.345;
  fireEvent.click(screen.getByRole('button', { name: /use this frame/i }));
  expect(useFrame).toHaveBeenCalledWith(1, 'L21_V001/12000');
});

test('trail submission uses the focused path timestamp and hides inspector submit', () => {
  const onOpenSubmission = jest.fn();
  render(<ImageModal frame={frame} onClose={jest.fn()} onOpenSubmission={onOpenSubmission} eventTrail={trail({ focusedEvent: 1 })} />);
  expect(screen.queryByRole('button', { name: 'Submit this frame to DRES' })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: /^submit$/i }));
  expect(onOpenSubmission).toHaveBeenCalledWith({ videoId: 'L21_V001', startMs: 7000, endMs: 7000 });
});

test('Exit closes the local trail', () => {
  const close = jest.fn();
  render(<ImageModal frame={frame} onClose={jest.fn()} eventTrail={trail({ close })} />);
  fireEvent.click(screen.getByRole('button', { name: 'Exit' }));
  expect(close).toHaveBeenCalledTimes(1);
});

test('keeps the inspector error visible before a trail opens', () => {
  render(<ImageModal frame={frame} onClose={jest.fn()} eventTrail={{ context, error: 'Search expired', open: jest.fn() }} />);
  expect(screen.getByRole('alert')).toHaveTextContent('Search expired');
});

test('disables manual Use when the timeline cannot be loaded', async () => {
  listVideoFrames.mockRejectedValueOnce(new Error('unavailable'));
  render(<ImageModal frame={frame} onClose={jest.fn()} eventTrail={trail()} />);
  await screen.findByText('No keyframe near this time');
  expect(screen.getByRole('button', { name: /use this frame/i })).toBeDisabled();
});
