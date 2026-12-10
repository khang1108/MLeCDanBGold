import {
  createEventsState, fromHypothesis, fromManualDraft, applyEventAction, undoEvents, canUndo, toSearchEvents, MAX_UNDO_STEPS,
} from './events';

const two = () => fromHypothesis({
  grounded: true,
  events: [{ text: 'a man opens a door', start_char: 0, end_char: 18 }, { text: 'a dog runs', start_char: 25, end_char: 35 }],
});
const texts = (s) => s.events.map((e) => e.text);

it('starts empty and loads a hypothesis', () => {
  expect(createEventsState().events).toEqual([]);
  const s = two();
  expect(s.events.map((e) => e.id)).toEqual(['E1', 'E2']);
  expect(s.grounded).toBe(true);
  expect(canUndo(s)).toBe(false);
});

it('parses manual E#: drafts, else one event', () => {
  expect(texts(fromManualDraft('E1: a cat\nE2: a dog'))).toEqual(['a cat', 'a dog']);
  expect(texts(fromManualDraft('just one scene'))).toEqual(['just one scene']);
  expect(fromManualDraft('just one scene').grounded).toBe(false);
});

it('edits, splits, merges, reorders and adds', () => {
  let s = applyEventAction(two(), { type: 'edit', event_id: 'E2', text: 'a dog sleeps' });
  expect(texts(s)).toEqual(['a man opens a door', 'a dog sleeps']);
  s = applyEventAction(s, { type: 'split', event_id: 'E1', split_at: 5, image_assignments: {} });
  expect(texts(s)).toEqual(['a man', 'opens a door', 'a dog sleeps']);
  s = applyEventAction(s, { type: 'merge', left_event_id: s.events[0].id, right_event_id: s.events[1].id });
  expect(texts(s)).toEqual(['a man opens a door', 'a dog sleeps']);
  s = applyEventAction(s, { type: 'reorder', event_ids: [s.events[1].id, s.events[0].id] });
  expect(texts(s)).toEqual(['a dog sleeps', 'a man opens a door']);
  s = applyEventAction(s, { type: 'add', position: 1, text: 'a car passes' });
  expect(texts(s)).toEqual(['a dog sleeps', 'a car passes', 'a man opens a door']);
  expect(new Set(s.events.map((e) => e.id)).size).toBe(3);
});

it('ignores invalid actions without recording history', () => {
  const s = two();
  [
    { type: 'edit', event_id: 'E9', text: 'x' },
    { type: 'edit', event_id: 'E1', text: '   ' },
    { type: 'split', event_id: 'E1', split_at: 0, image_assignments: {} },
    { type: 'merge', left_event_id: 'E2', right_event_id: 'E1' },
    { type: 'reorder', event_ids: ['E1'] },
    { type: 'add', position: 7, text: 'x' },
    { type: 'nope' },
  ].forEach((action) => expect(applyEventAction(s, action)).toBe(s));
});

it('moves images on split and keeps them on merge', () => {
  let s = applyEventAction(two(), { type: 'attach_image', event_id: 'E1', image: { id: 'img1', dataUrl: 'data:a' } });
  s = applyEventAction(s, { type: 'attach_image', event_id: 'E1', image: { id: 'img2', dataUrl: 'data:b' } });
  s = applyEventAction(s, { type: 'split', event_id: 'E1', split_at: 5, image_assignments: { img2: ['right'] } });
  expect(s.events[0].images.map((i) => i.id)).toEqual(['img1']);
  expect(s.events[1].images.map((i) => i.id)).toEqual(['img2']);
  s = applyEventAction(s, { type: 'merge', left_event_id: s.events[0].id, right_event_id: s.events[1].id });
  expect(s.events[0].images.map((i) => i.id)).toEqual(['img1', 'img2']);
  s = applyEventAction(s, { type: 'detach_image', event_id: s.events[0].id, image_id: 'img1' });
  expect(s.events[0].images.map((i) => i.id)).toEqual(['img2']);
});

it('undoes step by step with bounded history', () => {
  let s = applyEventAction(two(), { type: 'edit', event_id: 'E1', text: 'x' });
  s = applyEventAction(s, { type: 'edit', event_id: 'E1', text: 'y' });
  s = undoEvents(s);
  expect(texts(s)[0]).toBe('x');
  s = undoEvents(undoEvents(s));
  expect(texts(s)[0]).toBe('a man opens a door');
  for (let i = 0; i < MAX_UNDO_STEPS + 5; i += 1) s = applyEventAction(s, { type: 'edit', event_id: 'E1', text: `t${i}` });
  expect(s.history.length).toBe(MAX_UNDO_STEPS);
});

it('builds search events', () => {
  const s = applyEventAction(two(), { type: 'attach_image', event_id: 'E2', image: { id: 'i', dataUrl: 'data:x' } });
  expect(toSearchEvents(s.events)).toEqual([
    { text: 'a man opens a door', referenceImages: [] },
    { text: 'a dog runs', referenceImages: ['data:x'] },
  ]);
});
