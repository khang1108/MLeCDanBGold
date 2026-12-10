/**
 * Query page orchestration for KIS retrieval and multimodal search.
 *
 * Retrieval contracts remain owned by the existing API modules.
 */
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { searchKis, uploadKisImage } from '../../../api/kis';
import { openFeedbackSession, sendFeedbackTurn, undoFeedback } from '../../../api/feedback';
import {
  openQueryHypothesis,
  previewQueryHypothesis,
  commitQueryHypothesis,
  undoQueryHypothesis,
} from '../../../api/queryHypothesis';
import KisPanel from '../../kis/components/KisPanel';
import {
  createInitialQueryHypothesisState,
  receivePreview,
  clearPreview,
  receiveOpenedHypothesis,
  receiveCommit,
  isResultsStale,
} from '../../kis/queryHypothesisSession';
import {
  createInitialKisSessionState,
  setDraft,
  stageImage,
  unstageImage,
  prepareSemanticRequest,
  prepareSearchOnlyRequest,
  commitSearchSuccess,
  commitSearchFailure,
  resetKisSession,
} from '../../kis/session';
import {
  createInitialFeedbackSession,
  initFeedbackSession,
  startFeedbackTurn,
  applyFeedbackSuccess,
  applyFeedbackFailure,
  applyUndoSuccess,
  setSelectedContext,
  clearSelectedContext,
  resetFeedbackSession,
} from '../../kis/feedbackSession';
import { parseComposerDraft } from '../../kis/parser';
import FramesBox from '../../frames/components/FramesBox';
import ToolBox from '../../search-controls/components/ToolBox';

export const parseRetrievalDescription = (description) => {
  const query = description.trim();
  return query ? { query } : null;
};

const DEFAULT_CHAT_WIDTH = 340;
const MIN_CHAT_WIDTH = 260;
const MAX_CHAT_WIDTH = 850;
const CHAT_COLLAPSE_THRESHOLD = 160;

const SearchWorkspace = ({
  topK = 20,
  setTopK,
  queryInputRef,
  onFocusQueryInput,
  onBlurQueryInput,
  renderExtraActions,
  onFrameClick,
  onOpenSubmission,
  isSubmissionOpening = false,
  userId,
  onQueryChange,
  onQueryRevisionChange,
  isActive = true,
  onExplorationInvalidated,
  onEventTrailInvalidated,
  eventTrailAnnotations = {},
  eventTrail = null,
  selectedTask = null,
  setSelectedTask,
  evaluations = [],
}) => {
  const notifyEventTrailInvalidated = useCallback(() => {
    onEventTrailInvalidated?.();
    onExplorationInvalidated?.();
  }, [onEventTrailInvalidated, onExplorationInvalidated]);
  const [kisSession, setKisSession] = useState(createInitialKisSessionState);
  const [queryHypothesisState, setQueryHypothesisState] = useState(createInitialQueryHypothesisState);
  const [feedbackSession, setFeedbackSession] = useState(createInitialFeedbackSession);
  const [useDense, setUseDense] = useState(true);
  const [useBm25, setUseBm25] = useState(true);
  const [resultType, setResultType] = useState(null);
  const [frames, setFrames] = useState([]);
  const [kisEvents, setKisEvents] = useState([]);
  const [warnings, setWarnings] = useState([]);
  const [searchLatencyMs, setSearchLatencyMs] = useState(null);
  const [error, setError] = useState(null);
  const [isSearching, setIsSearching] = useState(false);
  const requestRef = useRef(null);
  const liveEventTrailContextRef = useRef(null);
  const prevControlsRef = useRef({ topK, useDense, useBm25 });
  const localQueryInputRef = useRef(null);

  const [gridSize, setGridSize] = useState(() => {
    try {
      return localStorage.getItem('hcmai_grid_size') || 'normal';
    } catch {
      return 'normal';
    }
  });

  const [isOptionsCollapsed, setIsOptionsCollapsed] = useState(() => {
    try {
      return localStorage.getItem('hcmai_options_collapsed') === 'true';
    } catch {
      return false;
    }
  });

  const handleSetGridSize = useCallback((size) => {
    setGridSize(size);
    try {
      localStorage.setItem('hcmai_grid_size', size);
    } catch {
      // ignore
    }
  }, []);

  const handleToggleOptions = useCallback((collapsed) => {
    setIsOptionsCollapsed(collapsed);
    try {
      localStorage.setItem('hcmai_options_collapsed', String(collapsed));
    } catch {
      // ignore
    }
  }, []);

  const [isChatCollapsed, setIsChatCollapsed] = useState(() => {
    try {
      return localStorage.getItem('hcmai_chat_collapsed') === 'true';
    } catch {
      return false;
    }
  });

  const handleToggleChat = useCallback((collapsed) => {
    setIsChatCollapsed(collapsed);
    try {
      localStorage.setItem('hcmai_chat_collapsed', String(collapsed));
    } catch {
      // ignore
    }
  }, []);

  const [chatWidth, setChatWidth] = useState(() => {
    try {
      const saved = localStorage.getItem('hcmai_chat_width');
      const parsed = saved ? parseInt(saved, 10) : DEFAULT_CHAT_WIDTH;
      return Number.isFinite(parsed) && parsed >= MIN_CHAT_WIDTH && parsed <= MAX_CHAT_WIDTH
        ? parsed
        : DEFAULT_CHAT_WIDTH;
    } catch {
      return DEFAULT_CHAT_WIDTH;
    }
  });

  const [isResizingChat, setIsResizingChat] = useState(false);
  const chatSidebarRef = useRef(null);
  const resizeCleanUpRef = useRef(null);

  useEffect(() => {
    return () => {
      if (resizeCleanUpRef.current) {
        resizeCleanUpRef.current();
      }
    };
  }, []);

  const handleResetChatWidth = useCallback(() => {
    setChatWidth(DEFAULT_CHAT_WIDTH);
    try {
      localStorage.setItem('hcmai_chat_width', String(DEFAULT_CHAT_WIDTH));
    } catch {
      // ignore
    }
  }, []);

  const handleStartChatResize = useCallback((e) => {
    e.preventDefault();
    setIsResizingChat(true);
    document.body.classList.add('is-resizing-chat');

    const startX = e.clientX;
    const rectWidth = chatSidebarRef.current ? chatSidebarRef.current.getBoundingClientRect().width : 0;
    const startWidth = rectWidth > 0 ? rectWidth : chatWidth;

    const onMouseMove = (moveEvent) => {
      const deltaX = startX - moveEvent.clientX;
      const proposedWidth = startWidth + deltaX;

      if (proposedWidth < CHAT_COLLAPSE_THRESHOLD) {
        handleToggleChat(true);
        return;
      }

      const maxAllowedWidth = Math.min(window.innerWidth * 0.8, MAX_CHAT_WIDTH);
      const clamped = Math.round(Math.max(MIN_CHAT_WIDTH, Math.min(maxAllowedWidth, proposedWidth)));
      setChatWidth(clamped);
    };

    const onMouseUp = (upEvent) => {
      setIsResizingChat(false);
      document.body.classList.remove('is-resizing-chat');
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
      resizeCleanUpRef.current = null;

      const finalDeltaX = startX - upEvent.clientX;
      const finalWidth = startWidth + finalDeltaX;
      if (finalWidth >= CHAT_COLLAPSE_THRESHOLD) {
        const maxAllowedWidth = Math.min(window.innerWidth * 0.8, MAX_CHAT_WIDTH);
        const clamped = Math.round(Math.max(MIN_CHAT_WIDTH, Math.min(maxAllowedWidth, finalWidth)));
        try {
          localStorage.setItem('hcmai_chat_width', String(clamped));
        } catch {
          // ignore
        }
      }
    };

    resizeCleanUpRef.current = () => {
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
      document.body.classList.remove('is-resizing-chat');
    };

    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseup', onMouseUp);
  }, [chatWidth, handleToggleChat]);

  const handleResizerKeyDown = useCallback((e) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setChatWidth((prev) => {
        const maxAllowed = Math.min(window.innerWidth * 0.8, MAX_CHAT_WIDTH);
        const next = Math.round(Math.min(maxAllowed, prev + 24));
        try { localStorage.setItem('hcmai_chat_width', String(next)); } catch {}
        return next;
      });
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setChatWidth((prev) => {
        const next = Math.round(Math.max(MIN_CHAT_WIDTH, prev - 24));
        try { localStorage.setItem('hcmai_chat_width', String(next)); } catch {}
        return next;
      });
    } else if (e.key === 'Enter' || e.key === 'Home') {
      e.preventDefault();
      handleResetChatWidth();
    }
  }, [handleResetChatWidth]);

  const setQueryTextareaRef = useCallback((node) => {
    if (queryInputRef) queryInputRef.current = node;
    localQueryInputRef.current = node;
  }, [queryInputRef]);

  const focusQueryInput = useCallback(() => {
    const el = queryInputRef?.current || localQueryInputRef.current || document.getElementById('event-query');
    if (el) {
      el.focus();
      el.select?.();
    }
  }, [queryInputRef]);

  const openCanonicalFrame = useCallback((frame) => {
    const trailContext = (
      resultType === 'retrieval'
      && liveEventTrailContextRef.current
      && frame?.result_id
    ) ? {
      snapshotId: liveEventTrailContextRef.current.snapshotId,
      resultId: frame.result_id,
      kisRevision: liveEventTrailContextRef.current.kisRevision,
      events: liveEventTrailContextRef.current.events,
      searchSessionId: liveEventTrailContextRef.current.searchSessionId,
    } : null;

    const eventText = frame?.eventText || frame?.event_text;
    onFrameClick?.({
      frame,
      ...(eventText ? { query: eventText } : {}),
      ...(trailContext ? { eventTrailContext: trailContext } : {}),
    });
  }, [onFrameClick, resultType]);

  const openKisFrame = useCallback((frame) => openCanonicalFrame(frame), [openCanonicalFrame]);

  const handleOpenSubmission = useCallback((payload) => {
    onOpenSubmission?.(payload);
  }, [onOpenSubmission]);

  const handleFeedbackTurn = useCallback(async (message) => {
    const activeSnapshotId = liveEventTrailContextRef.current?.snapshotId || feedbackSession.evidenceSnapshotId;
    if (!activeSnapshotId) {
      setError('No active search snapshot found. Please search first.');
      return;
    }

    let activeSessionId = feedbackSession.sessionId;
    let activeFeedbackRev = feedbackSession.feedbackRevision;

    // Open feedback session lazily on first turn
    if (!activeSessionId) {
      try {
        setIsSearching(true);
        const openResp = await openFeedbackSession({
          intent: kisSession.currentIntent,
          originalQuery: kisSession.currentIntent?.query_text || message,
          evidenceSnapshotId: activeSnapshotId,
          useDense,
          useBm25,
          topK,
          initialResults: frames,
        });
        activeSessionId = openResp.session_id;
        activeFeedbackRev = openResp.feedback_revision;
        setFeedbackSession((prev) => initFeedbackSession(prev, {
          sessionId: activeSessionId,
          feedbackRevision: activeFeedbackRev,
          state: openResp.state,
          originalQuery: kisSession.currentIntent?.query_text || message,
        }));
      } catch (openErr) {
        setIsSearching(false);
        setError(openErr?.message || 'Failed to open feedback session');
        return;
      }
    }

    const requestId = `req_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`;
    const selectedCtx = feedbackSession.selectedContext;

    setFeedbackSession((prev) => startFeedbackTurn(prev, {
      requestId,
      message,
      selectedContext: selectedCtx,
    }));
    setKisSession((prev) => setDraft(prev, ''));
    setIsSearching(true);
    setError(null);

    try {
      const turnResp = await sendFeedbackTurn(activeSessionId, {
        requestId,
        expectedFeedbackRevision: activeFeedbackRev,
        expectedKisRevision: kisSession.currentIntent?.revision ?? 1,
        expectedTrailRevision: eventTrail?.session?.trail_revision,
        message,
        selectedResultId: selectedCtx?.resultId,
        selectedEventId: selectedCtx?.eventId,
        selectedFrameId: selectedCtx?.frameId,
      });

      setFeedbackSession((prev) => applyFeedbackSuccess(prev, turnResp, { requestId }));

      if (turnResp.status === 'proposal' || turnResp.query_proposal) {
        const action = turnResp.query_proposal?.action || turnResp.query_proposal;
        if (action) {
          if (queryHypothesisState.sessionId) {
            try {
              const previewRes = await previewQueryHypothesis(
                queryHypothesisState.sessionId,
                queryHypothesisState.queryRevision,
                action
              );
              setQueryHypothesisState((prev) =>
                receivePreview(prev, { ...previewRes, pendingAction: action })
              );
            } catch (prevErr) {
              if (turnResp.intent) {
                setQueryHypothesisState((prev) =>
                  receivePreview(prev, {
                    base_revision: queryHypothesisState.queryRevision,
                    intent: turnResp.intent,
                    pendingAction: action,
                  })
                );
              }
            }
          } else if (turnResp.intent) {
            setQueryHypothesisState((prev) =>
              receivePreview(prev, {
                base_revision: queryHypothesisState.queryRevision,
                intent: turnResp.intent,
                pendingAction: action,
              })
            );
          }
        }
      } else if (turnResp.status === 'applied') {
        notifyEventTrailInvalidated();
        if (Array.isArray(turnResp.results)) {
          setFrames([...turnResp.results]);
          if (turnResp.latency) {
            setSearchLatencyMs(turnResp.latency);
          }
        }
        if (turnResp.evidence_snapshot_id) {
          if (!liveEventTrailContextRef.current) {
            liveEventTrailContextRef.current = {
              snapshotId: turnResp.evidence_snapshot_id,
              kisRevision: kisSession.currentIntent?.revision ?? 1,
              events: (kisSession.currentIntent?.events || []).map(({ id, text, images }) => ({
                id,
                text,
                images: images || [],
              })),
              searchSessionId: turnResp.evidence_snapshot_id,
            };
          } else {
            liveEventTrailContextRef.current.snapshotId = turnResp.evidence_snapshot_id;
          }
        }
        if (turnResp.trail && eventTrail?.syncSession) {
          eventTrail.syncSession(turnResp.trail);
        }
      }
    } catch (turnErr) {
      setFeedbackSession((prev) => applyFeedbackFailure(prev, turnErr, { requestId }));
      setError(turnErr?.message || 'Feedback turn failed');
    } finally {
      setIsSearching(false);
    }
  }, [
    feedbackSession,
    kisSession.currentIntent,
    useDense,
    useBm25,
    topK,
    frames,
    eventTrail,
    notifyEventTrailInvalidated,
    queryHypothesisState.sessionId,
    queryHypothesisState.queryRevision,
  ]);

  const handleUndoFeedback = useCallback(async () => {
    if (!feedbackSession.sessionId || !feedbackSession.canUndo || isSearching) return;

    const requestId = `undo_${Date.now()}`;
    setIsSearching(true);
    try {
      const undoResp = await undoFeedback(feedbackSession.sessionId, {
        requestId,
        expectedFeedbackRevision: feedbackSession.feedbackRevision,
      });

      setFeedbackSession((prev) => applyUndoSuccess(prev, undoResp));

      notifyEventTrailInvalidated();
      if (Array.isArray(undoResp.results)) {
        setFrames([...undoResp.results]);
        if (undoResp.latency) {
          setSearchLatencyMs(undoResp.latency);
        }
      }
      if (undoResp.evidence_snapshot_id) {
        if (liveEventTrailContextRef.current) {
          liveEventTrailContextRef.current.snapshotId = undoResp.evidence_snapshot_id;
        }
      }
    } catch (undoErr) {
      setFeedbackSession((prev) => applyFeedbackFailure(prev, undoErr, { requestId }));
      setError(undoErr?.message || 'Feedback undo failed');
    } finally {
      setIsSearching(false);
    }
  }, [feedbackSession.sessionId, feedbackSession.canUndo, feedbackSession.feedbackRevision, isSearching, notifyEventTrailInvalidated]);

  const handleSelectContext = useCallback((eventId) => {
    setFeedbackSession((prev) => {
      if (prev.selectedContext?.eventId === eventId) {
        return clearSelectedContext(prev);
      }
      return setSelectedContext(prev, { eventId });
    });
  }, []);

  const handleClearContext = useCallback(() => {
    setFeedbackSession((prev) => clearSelectedContext(prev));
  }, []);

  const handlePreviewQueryHypothesis = useCallback(async (action) => {
    if (!queryHypothesisState.sessionId) return;
    try {
      const previewRes = await previewQueryHypothesis(
        queryHypothesisState.sessionId,
        queryHypothesisState.queryRevision,
        action,
      );
      setQueryHypothesisState((prev) => receivePreview(prev, { ...previewRes, pendingAction: action }));
    } catch (err) {
      setError(err.message || 'Failed to preview query hypothesis action');
    }
  }, [queryHypothesisState.sessionId, queryHypothesisState.queryRevision]);

  const handleCancelPreviewQueryHypothesis = useCallback(() => {
    setQueryHypothesisState((prev) => clearPreview(prev));
  }, []);

  const handleCommitQueryHypothesis = useCallback(async (actionOrPreview) => {
    if (!queryHypothesisState.sessionId) return;
    const action = actionOrPreview?.pendingAction || actionOrPreview?.action || actionOrPreview;
    try {
      setIsSearching(true);
      const commitRes = await commitQueryHypothesis(
        queryHypothesisState.sessionId,
        queryHypothesisState.queryRevision,
        action,
      );
      setQueryHypothesisState((prev) => receiveCommit(prev, commitRes));
      const nextRevision = commitRes.query_revision ?? commitRes.intent?.revision ?? queryHypothesisState.queryRevision;
      onQueryRevisionChange?.(nextRevision);
      setKisSession((prev) => ({
        ...prev,
        revision: nextRevision ?? prev.revision,
        currentIntent: commitRes.intent ?? prev.currentIntent,
      }));
    } catch (err) {
      setError(err.message || 'Failed to commit query hypothesis');
    } finally {
      setIsSearching(false);
    }
  }, [onQueryRevisionChange, queryHypothesisState.sessionId, queryHypothesisState.queryRevision]);

  const handleUndoQueryHypothesis = useCallback(async () => {
    if (!queryHypothesisState.sessionId || !queryHypothesisState.canUndo) return;
    try {
      setIsSearching(true);
      const undoRes = await undoQueryHypothesis(
        queryHypothesisState.sessionId,
        queryHypothesisState.queryRevision,
      );
      setQueryHypothesisState((prev) => receiveCommit(prev, undoRes));
      const nextRevision = undoRes.query_revision ?? undoRes.intent?.revision ?? queryHypothesisState.queryRevision;
      onQueryRevisionChange?.(nextRevision);
      setKisSession((prev) => ({
        ...prev,
        revision: nextRevision ?? prev.revision,
        currentIntent: undoRes.intent ?? prev.currentIntent,
      }));
    } catch (err) {
      setError(err.message || 'Failed to undo query hypothesis');
    } finally {
      setIsSearching(false);
    }
  }, [onQueryRevisionChange, queryHypothesisState.sessionId, queryHypothesisState.queryRevision, queryHypothesisState.canUndo]);

  const handleAttachImage = useCallback(async (file, targetEventId) => {
    if (!file) return;
    try {
      const assetRef = await uploadKisImage({ imageFile: file });
      const eventId = targetEventId || 'E1';
      if (queryHypothesisState.sessionId) {
        await handleCommitQueryHypothesis({
          type: 'attach_image',
          event_id: eventId,
          image: assetRef,
        });
      } else {
        setKisSession((prev) => stageImage(prev, eventId, assetRef));
      }
      setError(null);
    } catch (err) {
      setError(err?.message || 'Failed to upload image asset');
    }
  }, [queryHypothesisState.sessionId, handleCommitQueryHypothesis]);

  const handleRemoveImage = useCallback(async (eventId, assetId) => {
    if (queryHypothesisState.sessionId) {
      await handleCommitQueryHypothesis({
        type: 'detach_image',
        event_id: eventId,
        asset_id: assetId,
      });
    } else {
      setKisSession((prev) => unstageImage(prev, eventId, assetId));
    }
  }, [queryHypothesisState.sessionId, handleCommitQueryHypothesis]);

  const submit = useCallback(async (event) => {
    event?.preventDefault?.();
    if (isSearching) return;

    const draftText = (kisSession.draft || '').trim();

    let prepared;
    let queryHypothesisSessionId = queryHypothesisState.sessionId || null;
    const hasStagedImages = Object.keys(kisSession.stagedImages || {}).length > 0;

    const capturedUserId = typeof userId === 'string' ? userId.trim() : '';
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;

    try {
      if (draftText && !queryHypothesisState.sessionId && !kisSession.currentIntent) {
        const preview = parseComposerDraft(draftText, null);
        if (preview.error) {
          setError(preview.error);
          return;
        }

        const imageRefs = Object.values(kisSession.stagedImages || {}).flat();
        const opened = await openQueryHypothesis({
          text: draftText,
          imageRefs,
          signal: controller.signal,
        });
        const openedRevision = opened?.query_revision ?? opened?.intent?.revision;
        if (!opened?.session_id || !Number.isInteger(openedRevision)) {
          throw new Error('Query Hypothesis open returned an invalid session');
        }

        setQueryHypothesisState((prev) => receiveOpenedHypothesis(prev, opened));
        queryHypothesisSessionId = opened.session_id;
        prepared = {
          nextState: {
            ...kisSession,
            isSearching: true,
            error: null,
            pendingOperation: { kind: 'search_only' },
          },
          requestPayload: {
            baseIntent: null,
            expectedRevision: openedRevision,
            operation: { kind: 'search_only' },
          },
        };
      } else if (queryHypothesisState.sessionId) {
        // When QH session is active, server-owned query hypotheses execute search_only
        // (or conversational feedback turn). Dead patch_events and global_rewrite paths are deleted.
        if (draftText) {
          const preview = parseComposerDraft(draftText, kisSession.currentIntent);
          if (preview.error) {
            setError(preview.error);
            return;
          }
          if (preview.kind === 'feedback' && kisSession.currentIntent) {
            return handleFeedbackTurn(draftText);
          }
        }
        queryHypothesisSessionId = queryHypothesisState.sessionId;
        prepared = {
          nextState: {
            ...kisSession,
            isSearching: true,
            error: null,
            pendingOperation: { kind: 'search_only' },
          },
          requestPayload: {
            baseIntent: null,
            expectedRevision: queryHypothesisState.queryRevision,
            operation: { kind: 'search_only' },
          },
        };
      } else if (draftText) {
        const preview = parseComposerDraft(draftText, kisSession.currentIntent);
        if (preview.error) {
          setError(preview.error);
          return;
        }
        if (preview.kind === 'feedback' && kisSession.currentIntent) {
          return handleFeedbackTurn(draftText);
        }
        prepared = prepareSemanticRequest(kisSession, preview);
      } else if (hasStagedImages) {
        const preview = kisSession.currentIntent
          ? { kind: 'patch_events', affectedEventIds: Object.keys(kisSession.stagedImages), error: null }
          : { kind: 'initial_resolve', affectedEventIds: [], error: null };
        prepared = prepareSemanticRequest(kisSession, preview);
      } else if (kisSession.currentIntent) {
        prepared = prepareSearchOnlyRequest(kisSession);
      } else {
        return;
      }
    } catch (prepareErr) {
      setError(prepareErr?.message || 'Invalid request');
      return;
    }

    const { nextState, requestPayload } = prepared;
    setKisSession(nextState);

    setIsSearching(true);
    setError(null);
    try {
      const response = await searchKis({
        queryHypothesisSessionId,
        baseIntent: requestPayload.baseIntent,
        expectedRevision: requestPayload.expectedRevision,
        operation: requestPayload.operation,
        topK,
        useDense,
        useBm25,
        signal: controller.signal,
        userId: capturedUserId,
      });
      if (controller.signal.aborted) return;
      setKisSession((prev) => commitSearchSuccess(prev, response));
      const nextRev = response.intent?.revision ?? requestPayload.expectedRevision ?? 1;
      setQueryHypothesisState((prev) => {
        return {
          ...prev,
          sessionId: response.query_hypothesis_session_id || prev.sessionId,
          intent: response.intent || prev.intent,
          queryRevision: nextRev,
          resultsQueryRevision: nextRev,
          preview: null,
          error: null,
        };
      });
      onQueryRevisionChange?.(nextRev);

      const eventTexts = Array.isArray(response.intent?.events)
        ? response.intent.events.map((e) => (typeof e === 'string' ? e : e.text))
        : [];
      const queryText = response.intent?.query_text || draftText || 'Multimodal search';

      setFeedbackSession({
        ...createInitialFeedbackSession(),
        status: 'applied',
        messages: [
          {
            id: 'msg_initial_query',
            role: 'user',
            text: queryText,
          },
          {
            id: 'msg_initial_response',
            role: 'assistant',
            text: `Analyzed query into ${eventTexts.length} event${eventTexts.length === 1 ? '' : 's'}. You can refine results, reject candidates, or add clues below.`,
            scope: 'all_videos',
            changedEventIds: (response.intent?.events || []).map((e) => e.id),
          },
        ],
        currentIntent: response.intent,
        evidenceSnapshotId: response.evidence_snapshot_id || null,
        results: response.results || [],
        canUndo: false,
      });

      const imageAdded = [];
      const imageRemoved = [];
      if (Array.isArray(requestPayload.operation?.patches)) {
        for (const patch of requestPayload.operation.patches) {
          if (patch.added_images?.length) {
            imageAdded.push(...patch.added_images);
          }
          if (patch.removed_image_ids?.length) {
            imageRemoved.push(...patch.removed_image_ids);
          }
        }
      }
      if (
        requestPayload.operation?.kind === 'initial_resolve'
        && Array.isArray(requestPayload.operation.events)
      ) {
        for (const ev of requestPayload.operation.events) {
          if (ev.images?.length) {
            imageAdded.push(...ev.images);
          }
        }
      }

      const snapshotId = response.evidence_snapshot_id || response.search_session_id;
      if (snapshotId) {
        liveEventTrailContextRef.current = {
          snapshotId,
          kisRevision: response.intent?.revision ?? 1,
          events: (response.intent?.events || []).map(({ id, text, images }) => ({
            id,
            text,
            images: images || [],
          })),
          searchSessionId: response.search_session_id || snapshotId,
        };
      } else {
        liveEventTrailContextRef.current = null;
      }
      notifyEventTrailInvalidated();

      setFrames(response.results || []);
      setKisEvents(eventTexts);
      setWarnings(response.warnings || []);
      setSearchLatencyMs(response.latency?.total_ms ?? null);
      setResultType('retrieval');
      onQueryChange?.(queryText);
    } catch (requestError) {
      if (requestError.name === 'AbortError') return;
      setKisSession((prev) => commitSearchFailure(prev, requestError));
      setError(requestError.message || 'Search failed');
    } finally {
      if (requestRef.current === controller) {
        requestRef.current = null;
        setIsSearching(false);
      }
    }
  }, [
    isSearching,
    kisSession,
    queryHypothesisState,
    notifyEventTrailInvalidated,
    onQueryChange,
    onQueryRevisionChange,
    topK,
    useBm25,
    useDense,
    userId,
    handleFeedbackTurn,
  ]);

  const handleSearchQueryHypothesis = useCallback(() => {
    submit();
  }, [submit]);

  // Step 7: Search-only rerun when only retrieval controls change
  useEffect(() => {
    const prev = prevControlsRef.current;
    const controlsChanged = prev.topK !== topK || prev.useDense !== useDense || prev.useBm25 !== useBm25;
    prevControlsRef.current = { topK, useDense, useBm25 };

    if (controlsChanged && kisSession.currentIntent && !kisSession.draft?.trim() && !isSearching) {
      setFeedbackSession(resetFeedbackSession());
      submit();
    }
  }, [topK, useDense, useBm25, kisSession.currentIntent, kisSession.draft, isSearching, submit]);

  const handleNewSearch = useCallback(() => {
    requestRef.current?.abort();
    requestRef.current = null;
    liveEventTrailContextRef.current = null;
    notifyEventTrailInvalidated();
    setIsSearching(false);
    setKisSession(resetKisSession());
    setQueryHypothesisState(createInitialQueryHypothesisState());
    onQueryRevisionChange?.(null);
    setFeedbackSession(resetFeedbackSession());
    setFrames([]);
    setKisEvents([]);
    setWarnings([]);
    setResultType(null);
    setError(null);
    setSearchLatencyMs(null);
    onQueryChange?.('');
  }, [notifyEventTrailInvalidated, onQueryChange, onQueryRevisionChange]);

  useEffect(() => {
    if (!isActive) return;

    const handleKeyDown = (event) => {
      // 1. Ctrl + Alt + B -> Toggle Options tab
      if (
        event.ctrlKey &&
        event.altKey &&
        !event.metaKey &&
        (event.key.toLowerCase() === 'b' || event.code === 'KeyB')
      ) {
        event.preventDefault();
        event.stopPropagation();
        handleToggleOptions(!isOptionsCollapsed);
        return;
      }

      // 2. Ctrl + B (without Alt) -> Toggle Chat panel
      if (
        event.ctrlKey &&
        !event.altKey &&
        !event.metaKey &&
        (event.key.toLowerCase() === 'b' || event.code === 'KeyB')
      ) {
        event.preventDefault();
        event.stopPropagation();
        handleToggleChat(!isChatCollapsed);
        return;
      }

      // 3. Ctrl + K -> Focus chat input (expand if collapsed)
      if (
        event.ctrlKey &&
        !event.altKey &&
        !event.metaKey &&
        (event.key.toLowerCase() === 'k' || event.code === 'KeyK')
      ) {
        event.preventDefault();
        event.stopPropagation();
        if (isChatCollapsed) {
          handleToggleChat(false);
        }
        setTimeout(() => {
          focusQueryInput();
        }, 0);
        return;
      }

      // 4. Ctrl + N -> New Search
      if (
        event.ctrlKey &&
        !event.altKey &&
        !event.metaKey &&
        (event.key.toLowerCase() === 'n' || event.code === 'KeyN')
      ) {
        event.preventDefault();
        event.stopPropagation();
        handleNewSearch();
        setTimeout(() => {
          focusQueryInput();
        }, 0);
        return;
      }

      // 5. 'n' alone when not in input/textarea -> New Search
      if (
        !event.ctrlKey &&
        !event.altKey &&
        !event.metaKey &&
        event.key.toLowerCase() === 'n' &&
        event.target.tagName !== 'INPUT' &&
        event.target.tagName !== 'TEXTAREA'
      ) {
        event.preventDefault();
        event.stopPropagation();
        handleNewSearch();
        return;
      }

    };

    window.addEventListener('keydown', handleKeyDown, true);
    return () => window.removeEventListener('keydown', handleKeyDown, true);
  }, [
    isActive,
    isChatCollapsed,
    isOptionsCollapsed,
    handleToggleChat,
    handleToggleOptions,
    handleNewSearch,
    focusQueryInput,
  ]);

  const getFrameClassName = useCallback(() => '', []);

  const renderResults = () => {
    const getFrameAnnotation = (frame) => {
      const snapshotId = liveEventTrailContextRef.current?.snapshotId;
      if (!frame?.result_id || !snapshotId) return 'unvisited';
      const key = `${snapshotId}:${frame.result_id}`;
      return eventTrailAnnotations?.[key] || 'unvisited';
    };

    return (
      <div className="frames-results-shell">
        {isResultsStale(queryHypothesisState) && (
          <div
            className="search-stale-banner"
            data-testid="stale-results-notice"
            role="alert"
          >
            <div className="search-stale-content">
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="search-stale-icon"
                aria-hidden="true"
              >
                <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                <line x1="12" y1="9" x2="12" y2="13" />
                <line x1="12" y1="17" x2="12.01" y2="17" />
              </svg>
              <span>Query hypothesis has changed since these results were retrieved.</span>
            </div>
            <button
              type="button"
              className="search-stale-update-btn"
              onClick={() => submit()}
              disabled={isSearching}
            >
              Update Results
            </button>
          </div>
        )}
        <FramesBox
          results={frames}
          isLoading={isSearching}
          error={error}
          latencyMs={searchLatencyMs}
          warnings={warnings}
          events={kisEvents}
          onFrameClick={openKisFrame}
          onOpenSubmission={handleOpenSubmission}
          isSubmissionOpening={isSubmissionOpening}
          getFrameClassName={getFrameClassName}
          getFrameAnnotation={getFrameAnnotation}
          gridSize={gridSize}
          eventTrail={eventTrail}
          eventTrailContext={liveEventTrailContextRef.current}
        />
      </div>
    );
  };

  return (
    <div className="adhoc-workspace search-workspace">
      <div className="adhoc-workspace-body">
        <aside className={`adhoc-sidebar ${isOptionsCollapsed ? 'collapsed' : ''}`}>
          {isOptionsCollapsed ? (
            <button
              type="button"
              className="adhoc-sidebar-expand-btn"
              onClick={() => handleToggleOptions(false)}
              title="Expand Options panel"
              aria-label="Expand Options panel"
            >
              <span className="sidebar-expand-icon">⚙</span>
              <span className="sidebar-expand-text">Options</span>
              <span className="sidebar-expand-arrow">
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="sidebar-arrow-icon"
                  aria-hidden="true"
                >
                  <polyline points="9 18 15 12 9 6" />
                </svg>
              </span>
            </button>
          ) : (
            <>
              <div className="adhoc-sidebar-header">
                <h3 className="adhoc-sidebar-title">Options</h3>
                <button
                  type="button"
                  className="adhoc-sidebar-collapse-btn"
                  onClick={() => handleToggleOptions(true)}
                  title="Collapse Options panel"
                  aria-label="Collapse Options panel"
                >
                  <svg
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    className="sidebar-arrow-icon"
                    aria-hidden="true"
                  >
                    <polyline points="15 18 9 12 15 6" />
                  </svg>
                </button>
              </div>
              <ToolBox
                topK={topK}
                setTopK={setTopK}
                useDense={useDense}
                setUseDense={setUseDense}
                useBm25={useBm25}
                setUseBm25={setUseBm25}
                gridSize={gridSize}
                setGridSize={handleSetGridSize}
                onOpenFrame={onFrameClick}
                evaluations={evaluations}
                selectedTask={selectedTask}
                setSelectedTask={setSelectedTask}
                connectedUserId={userId}
              />
            </>
          )}
        </aside>
        <div className="adhoc-results">
          {renderResults()}
        </div>
        {!isChatCollapsed && (
          <div
            className={`kis-chat-resizer ${isResizingChat ? 'is-active' : ''}`}
            onMouseDown={handleStartChatResize}
            onDoubleClick={handleResetChatWidth}
            onKeyDown={handleResizerKeyDown}
            role="separator"
            aria-orientation="vertical"
            tabIndex={0}
            aria-label="Resize chat panel"
            title="Kéo để thay đổi kích thước, nhấp đúp để đặt lại mặc định"
          />
        )}
        <aside
          ref={chatSidebarRef}
          className={`kis-chat-sidebar ${isChatCollapsed ? 'collapsed' : ''} ${isResizingChat ? 'is-resizing' : ''}`}
          style={!isChatCollapsed ? { width: `${chatWidth}px`, flexBasis: `${chatWidth}px` } : undefined}
          aria-label="KIS search"
        >
          {isChatCollapsed ? (
            <button
              type="button"
              className="kis-chat-expand-btn"
              onClick={() => handleToggleChat(false)}
              title="Expand KIS search panel"
              aria-label="Expand KIS search panel"
            >
              <span className="sidebar-expand-icon">🔍</span>
              <span className="sidebar-expand-text">Search</span>
              <span className="sidebar-expand-arrow">
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="sidebar-arrow-icon"
                  aria-hidden="true"
                >
                  <polyline points="15 18 9 12 15 6" />
                </svg>
              </span>
            </button>
          ) : (
            <KisPanel
              sessionState={{
                ...kisSession,
                isSearching: isSearching || kisSession.isSearching,
                error: error || kisSession.error,
              }}
              queryHypothesisState={queryHypothesisState}
              onPreviewQueryHypothesis={handlePreviewQueryHypothesis}
              onCommitQueryHypothesis={handleCommitQueryHypothesis}
              onCancelPreviewQueryHypothesis={handleCancelPreviewQueryHypothesis}
              onUndoQueryHypothesis={handleUndoQueryHypothesis}
              onSearchQueryHypothesis={handleSearchQueryHypothesis}
              feedbackSession={feedbackSession}
              onUndoFeedback={handleUndoFeedback}
              onSelectContext={handleSelectContext}
              onClearContext={handleClearContext}
              inputRef={setQueryTextareaRef}
              onDraftChange={(val) => {
                setKisSession((prev) => setDraft(prev, val));
              }}
              onSubmit={submit}
              onReset={handleNewSearch}
              onAttachImage={handleAttachImage}
              onRemoveImage={handleRemoveImage}
              disabled={isSearching}
              renderExtraActions={renderExtraActions}
              onCollapse={() => handleToggleChat(true)}
            />
          )}
        </aside>
      </div>
    </div>
  );
};

export default SearchWorkspace;
