import {
  createTrailState, emptyConstraints, withAnchor, withRejectedFrame, withExclusion,
  trailRequest, accept, undoStep, anchoredEvents, rejectedCounts, MAX_TRAIL_UNDO,
} from './trailState';

const context = { snapshotId: 's', videoId: 'v', path: { video_id: 'v', score: 1, frame_ids: ['v/1000', 'v/3000'], timestamps_ms: [1000, 3000] }, events: ['a', 'b'] };
const ok = (frameIds) => ({ status: 'ok', path: { video_id: 'v', score: 1, frame_ids: frameIds, timestamps_ms: [] }, alternatives: [] });

it('starts from the search path with empty constraints', () => {
  const s = createTrailState(context);
  expect(s.constraints).toEqual(emptyConstraints(2));
  expect(s.result.path.frame_ids).toEqual(['v/1000', 'v/3000']);
  expect(s.history).toEqual([]);
});

it('builds constraint rows immutably', () => {
  const c0 = emptyConstraints(2);
  const c1 = withAnchor(c0, 1, 'v/2000');
  const c2 = withRejectedFrame(c1, 0, 'v/1000');
  const c3 = withExclusion(c2, 0, [500, 1500]);
  expect(c0).toEqual(emptyConstraints(2));
  expect(c3).toEqual({ anchors: [null, 'v/2000'], rejectedFrames: [['v/1000'], []], exclusions: [[[500, 1500]], []] });
  expect(withRejectedFrame(withAnchor(c0, 0, 'v/1000'), 0, 'v/1000').anchors[0]).toBeNull();
});

it('maps state to a decode request', () => {
  const s = createTrailState(context);
  expect(trailRequest(s, withAnchor(s.constraints, 0, 'v/1000'), 1)).toEqual({
    snapshotId: 's', videoId: 'v', anchors: ['v/1000', null], exclusions: [[], []], rejectedFrames: [[], []], focusEvent: 1,
  });
});

it('accepts ok results and keeps the last valid state on refusals', () => {
  const s0 = createTrailState(context);
  const c1 = withRejectedFrame(s0.constraints, 0, 'v/1000');
  const s1 = accept(s0, c1, ok(['v/2000', 'v/3000']));
  expect(s1.constraints).toEqual(c1);
  expect(s1.result.path.frame_ids).toEqual(['v/2000', 'v/3000']);
  expect(s1.refusal).toBeNull();
  expect(s1.history).toHaveLength(1);

  const refused = accept(s1, withExclusion(c1, 0, [0, 9999]), { status: 'no_indexed_frames', path: null, alternatives: [] });
  expect(refused.constraints).toEqual(c1);
  expect(refused.result.path.frame_ids).toEqual(['v/2000', 'v/3000']);
  expect(refused.refusal).toBe('no_indexed_frames');
  expect(refused.history).toHaveLength(1);
});

it('undoes to the previous accepted constraints', () => {
  const s0 = createTrailState(context);
  const s1 = accept(s0, withAnchor(s0.constraints, 1, 'v/3000'), ok(['v/1000', 'v/3000']));
  const { state, constraints } = undoStep(s1);
  expect(constraints).toEqual(emptyConstraints(2));
  expect(state.history).toHaveLength(0);
  expect(undoStep(s0)).toBeNull();
});

it('derives anchored and rejected counts', () => {
  const s0 = createTrailState(context);
  const c = withExclusion(withRejectedFrame(withAnchor(s0.constraints, 1, 'v/3000'), 0, 'v/1000'), 0, [1, 2]);
  const s1 = accept(s0, c, ok(['v/2000', 'v/3000']));
  expect([...anchoredEvents(s1)]).toEqual([1]);
  expect(rejectedCounts(s1)).toEqual([2, 0]);
});

it('bounds history', () => {
  let s = createTrailState(context);
  for (let i = 0; i < MAX_TRAIL_UNDO + 3; i += 1) s = accept(s, withAnchor(s.constraints, 0, `v/${i}`), ok(['v/1', 'v/2']));
  expect(s.history).toHaveLength(MAX_TRAIL_UNDO);
});
