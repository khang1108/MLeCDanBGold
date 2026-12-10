/**
 * Editable event list of a KIS query, held entirely in the browser (spec §5.5:
 * hypothesis edits, revisions and undo are frontend state). Pure functions;
 * every successful action pushes the previous events onto a bounded history.
 * Event ids ('E1', 'E2', …) are UI keys only; order is array order.
 */
import { extractEventPatches } from './parser';

export const MAX_UNDO_STEPS = 50;
const EVENT_ID_PREFIX = 'E';
const SIDE_LEFT = 'left';
const SIDE_RIGHT = 'right';

const withIds = (texts) => texts.map((text, index) => ({ id: `${EVENT_ID_PREFIX}${index + 1}`, text, images: [] }));

export const createEventsState = () => ({ events: [], grounded: false, history: [], nextId: 1 });

const fromTexts = (texts, grounded) => ({
  events: withIds(texts), grounded, history: [], nextId: texts.length + 1,
});

export const fromHypothesis = (hypothesis) => fromTexts(
  (hypothesis?.events || []).map((e) => String(e.text || '').trim()).filter(Boolean),
  Boolean(hypothesis?.grounded),
);

/** `E1: … E2: …` drafts become those events; anything else is one event. */
export const fromManualDraft = (text) => {
  const patches = extractEventPatches(text);
  const texts = patches.length > 0 ? patches.map((p) => p.instruction.trim()).filter(Boolean) : [String(text || '').trim()].filter(Boolean);
  return fromTexts(texts, false);
};

const indexOf = (events, id) => events.findIndex((e) => e.id === id);

const commit = (state, events, nextId = state.nextId) => ({
  ...state,
  events,
  nextId,
  history: [...state.history, state.events].slice(-MAX_UNDO_STEPS),
});

const splitImages = (images, assignments) => {
  const left = [];
  const right = [];
  images.forEach((image) => {
    const sides = assignments?.[image.id] || [];
    const toRight = sides.includes(SIDE_RIGHT);
    const toLeft = sides.includes(SIDE_LEFT) || !toRight;
    if (toLeft) left.push(image);
    if (toRight) right.push(image);
  });
  return [left, right];
};

/** Apply one editor action; invalid actions return `state` unchanged (same object). */
export const applyEventAction = (state, action) => {
  const { events } = state;
  switch (action?.type) {
    case 'edit': {
      const i = indexOf(events, action.event_id);
      const text = String(action.text || '').trim();
      if (i < 0 || !text) return state;
      return commit(state, events.map((e, k) => (k === i ? { ...e, text } : e)));
    }
    case 'split': {
      const i = indexOf(events, action.event_id);
      if (i < 0) return state;
      const at = Number(action.split_at);
      const left = events[i].text.slice(0, at).trim();
      const right = events[i].text.slice(at).trim();
      if (!Number.isInteger(at) || !left || !right) return state;
      const [leftImages, rightImages] = splitImages(events[i].images, action.image_assignments);
      const newId = `${EVENT_ID_PREFIX}${state.nextId}`;
      const next = [...events];
      next.splice(i, 1, { ...events[i], text: left, images: leftImages }, { id: newId, text: right, images: rightImages });
      return commit(state, next, state.nextId + 1);
    }
    case 'merge': {
      const i = indexOf(events, action.left_event_id);
      if (i < 0 || events[i + 1]?.id !== action.right_event_id) return state;
      const merged = { ...events[i], text: `${events[i].text} ${events[i + 1].text}`, images: [...events[i].images, ...events[i + 1].images] };
      const next = [...events];
      next.splice(i, 2, merged);
      return commit(state, next);
    }
    case 'reorder': {
      const ids = action.event_ids || [];
      if (ids.length !== events.length || new Set(ids).size !== ids.length) return state;
      const next = ids.map((id) => events.find((e) => e.id === id));
      if (next.some((e) => !e)) return state;
      return commit(state, next);
    }
    case 'add': {
      const text = String(action.text || '').trim();
      if (!text || !Number.isInteger(action.position) || action.position < 0 || action.position > events.length) return state;
      const next = [...events];
      next.splice(action.position, 0, { id: `${EVENT_ID_PREFIX}${state.nextId}`, text, images: [] });
      return commit(state, next, state.nextId + 1);
    }
    case 'attach_image': {
      const i = indexOf(events, action.event_id);
      if (i < 0 || !action.image?.id || !action.image?.dataUrl) return state;
      return commit(state, events.map((e, k) => (k === i ? { ...e, images: [...e.images, action.image] } : e)));
    }
    case 'detach_image': {
      const i = indexOf(events, action.event_id);
      if (i < 0 || !events[i].images.some((img) => img.id === action.image_id)) return state;
      return commit(state, events.map((e, k) => (k === i ? { ...e, images: e.images.filter((img) => img.id !== action.image_id) } : e)));
    }
    default:
      return state;
  }
};

export const canUndo = (state) => state.history.length > 0;

export const undoEvents = (state) => {
  if (!canUndo(state)) return state;
  return { ...state, events: state.history[state.history.length - 1], history: state.history.slice(0, -1) };
};

export const toSearchEvents = (events) => events.map((e) => ({ text: e.text, referenceImages: e.images.map((i) => i.dataUrl) }));

let imageCounter = 0;
/** Read an image file as a data URL for `reference_images`. */
export const readImageFile = (file) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => { imageCounter += 1; resolve({ id: `img-${Date.now()}-${imageCounter}`, dataUrl: String(reader.result) }); };
  reader.onerror = () => reject(new Error('Could not read the image file'));
  reader.readAsDataURL(file);
});
