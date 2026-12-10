/** Browser-owned EventTrail constraints; only successful decodes replace evidence. */
import { useCallback, useEffect, useRef, useState } from 'react';
import { decodeTrail } from '../../../api/trail';
import {
  createTrailState, withAnchor, withRejectedFrame, withExclusion,
  trailRequest, accept, undoStep, anchoredEvents, rejectedCounts,
} from '../trailState';

const STATUS_OK = 'ok';
const EXPIRY_MESSAGE = 'This search expired on the server; search again';

export const useEventTrail = () => {
  const [state, setState] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(null);
  const [focusedEvent, setFocusedEvent] = useState(null);
  const [previewAlternative, setPreviewAlternative] = useState(null);
  const stateRef = useRef(null);
  const focusRef = useRef(null);
  const generationRef = useRef(0);
  const abortRef = useRef(null);

  const invalidate = useCallback(() => {
    generationRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
  }, []);

  useEffect(() => () => invalidate(), [invalidate]);

  const replaceState = useCallback((next) => {
    stateRef.current = next;
    setState(next);
  }, []);

  const close = useCallback(() => {
    invalidate();
    replaceState(null);
    setPending(false);
    setError(null);
    focusRef.current = null;
    setFocusedEvent(null);
    setPreviewAlternative(null);
  }, [invalidate, replaceState]);

  const open = useCallback((context) => {
    close();
    replaceState(createTrailState(context));
  }, [close, replaceState]);

  const run = useCallback(async (nextConstraints, focus, undoState = null) => {
    const current = stateRef.current;
    if (!current) return null;
    invalidate();
    const generation = generationRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setPending(true);
    setError(null);
    setPreviewAlternative(null);
    try {
      const result = await decodeTrail({
        ...trailRequest(current, nextConstraints, focus), signal: controller.signal,
      });
      if (generation !== generationRef.current || controller.signal.aborted) return null;
      // Undo is transactional too: a refusal retains the current accepted history.
      const base = result.status === STATUS_OK && undoState ? undoState : stateRef.current;
      replaceState(accept(base, nextConstraints, result));
      return result;
    } catch (err) {
      if (generation !== generationRef.current || controller.signal.aborted) return null;
      setError(err?.code === 'unknown_snapshot' ? EXPIRY_MESSAGE : (err?.message || 'Failed to decode trail'));
      return null;
    } finally {
      if (generation === generationRef.current) {
        abortRef.current = null;
        setPending(false);
      }
    }
  }, [invalidate, replaceState]);

  const change = (transform) => {
    const current = stateRef.current;
    return current ? run(transform(current.constraints), focusRef.current) : null;
  };
  const anchorFrame = (i, frameId) => change((c) => withAnchor(c, i, frameId));
  const focusEvent = (i) => {
    focusRef.current = i;
    setFocusedEvent(i);
    return stateRef.current ? run(stateRef.current.constraints, i) : null;
  };
  const undo = () => {
    const previous = stateRef.current && undoStep(stateRef.current);
    return previous ? run(previous.constraints, focusRef.current, previous.state) : null;
  };

  return {
    context: state?.context || null,
    result: state?.result || null,
    refusal: state?.refusal || null,
    pending, error, focusedEvent, previewAlternative,
    alternatives: state?.result.alternatives || [],
    canUndo: Boolean(state?.history.length),
    anchored: state ? anchoredEvents(state) : new Set(),
    rejected: state ? rejectedCounts(state) : [],
    open, close, useFrame: anchorFrame, focusEvent, setPreviewAlternative, undo,
    keep: (i) => anchorFrame(i, stateRef.current?.result.path.frame_ids[i]),
    useAlternative: (i, alt) => anchorFrame(i, alt.frame_id),
    rejectFrame: (i, frameId) => change((c) => withRejectedFrame(c, i, frameId)),
    rejectAlternative: (i, alt) => change((c) => withExclusion(c, i, alt.exclusion_window)),
    clearAnchor: (i) => anchorFrame(i, null),
  };
};
