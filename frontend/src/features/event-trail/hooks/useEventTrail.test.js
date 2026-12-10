import { act, renderHook } from '@testing-library/react';
import { decodeTrail } from '../../../api/trail';
import { useEventTrail } from './useEventTrail';

jest.mock('../../../api/trail');

const context = {
  snapshotId: 's', videoId: 'v', events: ['a', 'b'],
  path: { video_id: 'v', frame_ids: ['v/1000', 'v/3000'], timestamps_ms: [1000, 3000] },
};
const ok = (path = context.path, alternatives = []) => ({ status: 'ok', path, alternatives });
const opened = () => {
  const hook = renderHook(() => useEventTrail());
  act(() => hook.result.current.open(context));
  return hook;
};
beforeEach(() => { jest.resetAllMocks(); decodeTrail.mockResolvedValue(ok()); });

it('opens locally and Keep anchors the current path frame', async () => {
  const { result } = opened();
  expect(decodeTrail).not.toHaveBeenCalled();
  await act(async () => result.current.keep(0));
  expect(decodeTrail).toHaveBeenCalledWith(expect.objectContaining({
    snapshotId: 's', videoId: 'v', anchors: ['v/1000', null], focusEvent: null,
  }));
  expect([...result.current.anchored]).toEqual([0]);
  expect(result.current.canUndo).toBe(true);
});

it('preserves the accepted result and constraints on a refusal', async () => {
  const { result } = opened();
  const original = result.current.result;
  decodeTrail.mockResolvedValue({ status: 'no_valid_path', path: null, alternatives: [] });
  await act(async () => result.current.rejectFrame(0, 'v/1000'));
  expect(result.current.result).toBe(original);
  expect(result.current.refusal).toBe('no_valid_path');
  expect(result.current.canUndo).toBe(false);
  expect(result.current.rejected).toEqual([0, 0]);
});

it('loads focused alternatives without adding history', async () => {
  const { result } = opened();
  const alternatives = [{ frame_id: 'v/2000' }];
  decodeTrail.mockResolvedValue(ok(context.path, alternatives));
  await act(async () => result.current.focusEvent(0));
  expect(result.current.focusedEvent).toBe(0);
  expect(result.current.alternatives).toEqual(alternatives);
  expect(result.current.canUndo).toBe(false);
  expect(decodeTrail).toHaveBeenCalledWith(expect.objectContaining({ focusEvent: 0 }));
});

it('undo re-decodes the previous accepted constraints without pushing history', async () => {
  const { result } = opened();
  await act(async () => result.current.keep(0));
  await act(async () => result.current.undo());
  expect(decodeTrail).toHaveBeenLastCalledWith(expect.objectContaining({ anchors: [null, null] }));
  expect(result.current.canUndo).toBe(false);
  expect([...result.current.anchored]).toEqual([]);
});

it('ignores responses superseded by another request or a newly opened trail', async () => {
  const { result } = opened();
  let resolveFirst;
  decodeTrail.mockImplementationOnce(() => new Promise((resolve) => { resolveFirst = resolve; }));
  let first;
  act(() => { first = result.current.keep(0); });
  await act(async () => result.current.keep(1));
  await act(async () => { resolveFirst(ok()); await first; });
  expect([...result.current.anchored]).toEqual([1]);
});

it('keeps evidence visible and explains an expired snapshot', async () => {
  const { result } = opened();
  decodeTrail.mockRejectedValue({ status: 404, code: 'unknown_snapshot' });
  await act(async () => result.current.keep(0));
  expect(result.current.error).toBe('This search expired on the server; search again');
  expect(result.current.result.path).toEqual(context.path);
});

it('uses frame identity, alternative windows, clears anchors and keeps focused requests', async () => {
  const { result } = opened();
  await act(async () => result.current.focusEvent(1));
  await act(async () => result.current.useAlternative(1, { frame_id: 'v/4000' }));
  await act(async () => result.current.rejectAlternative(0, { exclusion_window: [500, 1500] }));
  expect(decodeTrail).toHaveBeenLastCalledWith(expect.objectContaining({
    anchors: [null, 'v/4000'], exclusions: [[[500, 1500]], []], focusEvent: 1,
  }));
  await act(async () => result.current.clearAnchor(1));
  expect(result.current.anchored.size).toBe(0);
});

it('does not consume undo history on a refused undo', async () => {
  const { result } = opened();
  await act(async () => result.current.keep(0));
  decodeTrail.mockResolvedValue({ status: 'no_valid_path', path: null, alternatives: [] });
  await act(async () => result.current.undo());
  expect(result.current.canUndo).toBe(true);
  expect([...result.current.anchored]).toEqual([0]);
});
