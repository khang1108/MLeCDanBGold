/**
 * Query page orchestration for KIS: composer draft → local events
 * (`/hypothesis` or `E#:` blocks) → operator edits → `/search` → ranked paths.
 *
 * Owns the editable events state (`features/kis/events.js`), the last search's
 * snapshot and paths, and layout preferences. It never searches on its own:
 * the operator reviews the events first and runs Search explicitly.
 */
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { hypothesize } from '../../../api/hypothesis';
import { searchEvents } from '../../../api/retrieval';
import KisPanel from '../../kis/components/KisPanel';
import {
  createEventsState,
  fromHypothesis,
  fromManualDraft,
  applyEventAction,
  undoEvents,
  toSearchEvents,
  readImageFile,
} from '../../kis/events';
import { extractEventPatches } from '../../kis/parser';
import FramesBox from '../../frames/components/FramesBox';
import ToolBox, { DEFAULT_TOP_PATHS } from '../../search-controls/components/ToolBox';

export const parseRetrievalDescription = (description) => {
  const query = description.trim();
  return query ? { query } : null;
};

const DEFAULT_CHAT_WIDTH = 340;
const MIN_CHAT_WIDTH = 260;
const MAX_CHAT_WIDTH = 850;
const CHAT_COLLAPSE_THRESHOLD = 160;

const isAbort = (err) => err?.name === 'AbortError';

const SearchWorkspace = ({
  topK = DEFAULT_TOP_PATHS,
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
  isActive = true,
  selectedTask = null,
  setSelectedTask,
  evaluations = [],
}) => {
  const [eventsState, setEventsState] = useState(createEventsState);
  const [draft, setDraft] = useState('');
  const [queryText, setQueryText] = useState('');
  const [paths, setPaths] = useState([]);
  const [snapshotId, setSnapshotId] = useState(null);
  // Events exactly as sent to the last successful /search: drives staleness and trail context.
  const [searched, setSearched] = useState(null);
  const [isHypothesizing, setIsHypothesizing] = useState(false);
  const [isSearching, setIsSearching] = useState(false);
  const [hypothesisError, setHypothesisError] = useState(null);
  const [searchError, setSearchError] = useState(null);
  const [latencyMs, setLatencyMs] = useState(null);
  const requestRef = useRef(null);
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

  const startRequest = useCallback(() => {
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    return controller;
  }, []);

  const finishRequest = useCallback((controller) => {
    if (requestRef.current !== controller) return false;
    requestRef.current = null;
    return true;
  }, []);

  const currentSearchKey = useMemo(
    () => JSON.stringify(toSearchEvents(eventsState.events)),
    [eventsState.events],
  );
  const isStale = Boolean(searched) && searched.key !== currentSearchKey;

  const runSearch = useCallback(async () => {
    if (isSearching || eventsState.events.length === 0) return;
    const events = toSearchEvents(eventsState.events);
    const capturedUserId = typeof userId === 'string' ? userId.trim() : '';
    const controller = startRequest();
    setIsSearching(true);
    setSearchError(null);
    const startedAt = performance.now();
    try {
      const response = await searchEvents({
        events,
        topPaths: topK,
        userId: capturedUserId,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      const texts = events.map((e) => e.text);
      setPaths(response.paths);
      setSnapshotId(response.snapshot_id);
      setSearched({ key: JSON.stringify(events), texts });
      setLatencyMs(performance.now() - startedAt);
      onQueryChange?.(queryText || texts.join(' '));
    } catch (requestError) {
      if (isAbort(requestError)) return;
      setSearchError(requestError?.message || 'Search failed');
    } finally {
      if (finishRequest(controller)) setIsSearching(false);
    }
  }, [eventsState.events, finishRequest, isSearching, onQueryChange, queryText, startRequest, topK, userId]);

  // Composer submit: `E#:` blocks become events directly; free text goes to
  // /hypothesis, falling back to one whole-query event if that fails. An empty
  // draft with events present runs the search instead.
  const submitDraft = useCallback(async (event) => {
    event?.preventDefault?.();
    if (isHypothesizing || isSearching) return;
    const text = draft.trim();
    if (!text) {
      if (eventsState.events.length > 0) runSearch();
      return;
    }

    setQueryText(text);
    setHypothesisError(null);
    if (extractEventPatches(text).length > 0) {
      setEventsState(fromManualDraft(text));
      setDraft('');
      return;
    }

    const controller = startRequest();
    setIsHypothesizing(true);
    try {
      const result = await hypothesize({ query: text, signal: controller.signal });
      if (controller.signal.aborted) return;
      const next = fromHypothesis(result);
      setEventsState(next.events.length > 0 ? next : fromManualDraft(text));
      setDraft('');
    } catch (requestError) {
      if (isAbort(requestError)) return;
      setEventsState(fromManualDraft(text));
      setDraft('');
      setHypothesisError(requestError?.message || 'Query hypothesis failed');
    } finally {
      if (finishRequest(controller)) setIsHypothesizing(false);
    }
  }, [draft, eventsState.events.length, finishRequest, isHypothesizing, isSearching, runSearch, startRequest]);

  const handleEventAction = useCallback((action) => {
    setEventsState((state) => applyEventAction(state, action));
  }, []);

  const handleUndoEvents = useCallback(() => {
    setEventsState((state) => undoEvents(state));
  }, []);

  const handleAttachImage = useCallback(async (eventId, file) => {
    if (!file) return;
    try {
      const image = await readImageFile(file);
      setEventsState((state) => applyEventAction(state, { type: 'attach_image', event_id: eventId, image }));
    } catch (err) {
      setHypothesisError(err?.message || 'Could not read the image file');
    }
  }, []);

  const handleRemoveImage = useCallback((eventId, imageId) => {
    setEventsState((state) => applyEventAction(state, { type: 'detach_image', event_id: eventId, image_id: imageId }));
  }, []);

  const openCanonicalFrame = useCallback((path, eventIndex) => {
    const eventText = searched?.texts?.[eventIndex] ?? eventsState.events[eventIndex]?.text ?? null;
    onFrameClick?.({
      frame: {
        frame_id: path.frame_ids[eventIndex],
        video_id: path.video_id,
        timestamp_ms: path.timestamps_ms[eventIndex],
        eventText,
      },
      query: eventText || queryText,
      trailContext: {
        snapshotId,
        videoId: path.video_id,
        path: {
          video_id: path.video_id,
          score: path.score,
          frame_ids: path.frame_ids,
          timestamps_ms: path.timestamps_ms,
        },
        events: searched?.texts || [],
      },
    });
  }, [eventsState.events, onFrameClick, queryText, searched, snapshotId]);

  const handleNewSearch = useCallback(() => {
    requestRef.current?.abort();
    requestRef.current = null;
    setIsSearching(false);
    setIsHypothesizing(false);
    setEventsState(createEventsState());
    setDraft('');
    setQueryText('');
    setPaths([]);
    setSnapshotId(null);
    setSearched(null);
    setHypothesisError(null);
    setSearchError(null);
    setLatencyMs(null);
    onQueryChange?.('');
  }, [onQueryChange]);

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

  const renderResults = () => (
    <div className="frames-results-shell">
      {isStale && (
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
            <span>Events have changed since these results were retrieved.</span>
          </div>
          <button
            type="button"
            className="search-stale-update-btn"
            onClick={() => runSearch()}
            disabled={isSearching}
          >
            Update Results
          </button>
        </div>
      )}
      <FramesBox
        paths={paths}
        isLoading={isSearching}
        error={searchError}
        latencyMs={latencyMs}
        events={searched?.texts || []}
        onOpenFrame={openCanonicalFrame}
        onOpenSubmission={onOpenSubmission}
        isSubmissionOpening={isSubmissionOpening}
        gridSize={gridSize}
      />
    </div>
  );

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
              draft={draft}
              eventsState={eventsState}
              onDraftChange={setDraft}
              onSubmit={submitDraft}
              onAction={handleEventAction}
              onUndo={handleUndoEvents}
              onSearch={runSearch}
              onReset={handleNewSearch}
              onAttachImage={handleAttachImage}
              onRemoveImage={handleRemoveImage}
              isHypothesizing={isHypothesizing}
              isSearching={isSearching}
              error={hypothesisError}
              inputRef={setQueryTextareaRef}
              onFocusQueryInput={onFocusQueryInput}
              onBlurQueryInput={onBlurQueryInput}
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
