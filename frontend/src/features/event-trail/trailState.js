/**
 * EventTrail constraints held in the browser (spec §5.4: the server is
 * stateless; undo is the client dropping the last constraint). Pure functions.
 * Only constraints the server decoded with status "ok" are accepted; a refusal
 * keeps the last valid constraints and path.
 */
export const MAX_TRAIL_UNDO = 50;
const STATUS_OK = 'ok';

export const emptyConstraints = (eventCount) => ({
  anchors: Array(eventCount).fill(null),
  exclusions: Array.from({ length: eventCount }, () => []),
  rejectedFrames: Array.from({ length: eventCount }, () => []),
});

const replaceRow = (rows, i, row) => rows.map((r, k) => (k === i ? row : r));

export const withAnchor = (c, i, frameId) => ({ ...c, anchors: c.anchors.map((a, k) => (k === i ? frameId : a)) });

export const withRejectedFrame = (c, i, frameId) => ({
  ...c,
  anchors: c.anchors.map((a, k) => (k === i && a === frameId ? null : a)),
  rejectedFrames: replaceRow(c.rejectedFrames, i, [...c.rejectedFrames[i], frameId]),
});

export const withExclusion = (c, i, window) => ({ ...c, exclusions: replaceRow(c.exclusions, i, [...c.exclusions[i], window]) });

export const createTrailState = (context) => ({
  context,
  constraints: emptyConstraints(context.path.frame_ids.length),
  history: [],
  result: { status: STATUS_OK, path: context.path, alternatives: [] },
  refusal: null,
});

export const trailRequest = (state, constraints, focusEvent) => ({
  snapshotId: state.context.snapshotId,
  videoId: state.context.videoId,
  anchors: constraints.anchors,
  exclusions: constraints.exclusions,
  rejectedFrames: constraints.rejectedFrames,
  focusEvent: Number.isInteger(focusEvent) ? focusEvent : null,
});

/** Fold a decode result in. Same constraints = a focus refresh (no history entry). */
export const accept = (state, constraints, result) => {
  if (result.status !== STATUS_OK) return { ...state, refusal: result.status };
  const changed = constraints !== state.constraints;
  return {
    ...state,
    constraints,
    result,
    refusal: null,
    history: changed ? [...state.history, state.constraints].slice(-MAX_TRAIL_UNDO) : state.history,
  };
};

/** Previous accepted constraints to re-decode, or null when there is nothing to undo. */
export const undoStep = (state) => {
  if (state.history.length === 0) return null;
  const constraints = state.history[state.history.length - 1];
  return { state: { ...state, history: state.history.slice(0, -1), constraints, refusal: null }, constraints };
};

export const anchoredEvents = (state) => new Set(
  state.constraints.anchors.map((a, i) => (a ? i : -1)).filter((i) => i >= 0),
);

export const rejectedCounts = (state) => state.constraints.rejectedFrames.map(
  (row, i) => row.length + state.constraints.exclusions[i].length,
);
