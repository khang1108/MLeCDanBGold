import React, { useRef, useEffect } from 'react';
import QueryComposer from './QueryComposer';
import QueryHypothesisEditor from './QueryHypothesisEditor';

/** Ignore a second attach of the same pasted image fired by nested handlers. */
const PASTE_DEBOUNCE_MS = 300;

/**
 * KIS side panel: the query composer and, once events exist, the Query
 * Hypothesis editor over the local events state. Holds no state of its own
 * beyond scroll position; `SearchWorkspace` owns events, draft and requests.
 */
const KisPanel = ({
  draft = '',
  eventsState = null,
  onDraftChange,
  onSubmit,
  onAction,
  onUndo,
  onSearch,
  onReset,
  onAttachImage,
  onRemoveImage,
  isHypothesizing = false,
  isSearching = false,
  error = null,
  disabled = false,
  inputRef,
  onFocusQueryInput,
  onBlurQueryInput,
  renderExtraActions,
  resetLabel = 'New Search',
  onCollapse,
}) => {
  const events = eventsState?.events || [];
  const isBusy = isHypothesizing || isSearching;
  const chatBodyRef = useRef(null);

  useEffect(() => {
    if (chatBodyRef.current) {
      chatBodyRef.current.scrollTop = chatBodyRef.current.scrollHeight;
    }
  }, [isBusy, events.length]);

  const lastPanelAttachTimeRef = useRef(0);

  const attachPasted = (event, file) => {
    event.preventDefault();
    event.stopPropagation();
    lastPanelAttachTimeRef.current = Date.now();
    onAttachImage?.(events[0].id, file);
  };

  // A paste outside the inputs can only target an unambiguous event.
  const handlePanelPaste = (event) => {
    if (event.defaultPrevented || event.target.tagName === 'TEXTAREA' || event.target.tagName === 'INPUT') {
      return;
    }
    if (events.length !== 1 || Date.now() - lastPanelAttachTimeRef.current < PASTE_DEBOUNCE_MS) {
      return;
    }
    const items = event.clipboardData?.items;
    if (items) {
      for (let i = 0; i < items.length; i += 1) {
        if (items[i].type.startsWith('image/')) {
          const file = items[i].getAsFile();
          if (file) {
            attachPasted(event, file);
            return;
          }
        }
      }
    }
    const files = event.clipboardData?.files;
    if (files && files.length > 0) {
      for (let i = 0; i < files.length; i += 1) {
        if (files[i].type.startsWith('image/')) {
          attachPasted(event, files[i]);
          return;
        }
      }
    }
  };

  return (
    <section
      className="kis-chat-panel"
      data-testid="kis-panel"
      aria-label="KIS search"
      onPaste={handlePanelPaste}
    >
      <div className="kis-chat-header">
        <div className="kis-chat-header-title">
          <span className="kis-chat-title-text" title="KIS Semantic Search">
            KIS Semantic Search
          </span>
        </div>
        <div className="kis-chat-header-actions">
          {onReset && (
            <button
              type="button"
              className="kis-chat-reset-btn"
              onClick={onReset}
              title="Start a new KIS search"
            >
              {resetLabel}
            </button>
          )}
          {onCollapse && (
            <button
              type="button"
              className="kis-chat-collapse-btn"
              onClick={onCollapse}
              title="Collapse KIS search panel"
              aria-label="Collapse KIS search panel"
            >
              ▸
            </button>
          )}
        </div>
      </div>

      <div className="kis-chat-body" ref={chatBodyRef}>
        {events.length === 0 && !isBusy && !error && (
          <div className="kis-chat-empty-state">
            <div className="kis-watermark-badge" data-testid="kis-watermark-badge">
              <img
                src="/hcmus_logo.png"
                alt="HCMUS - Ho Chi Minh University of Science"
                className="kis-watermark-logo"
              />
              <span className="kis-watermark-title">MLeCDanBGold · 2026</span>
            </div>

            <div className="kis-empty-prompt-guide">
              <p className="kis-empty-guide-title">Độ & Ba Gà Claude</p>
              <p className="kis-empty-guide-subtitle">
                Describe visual events across time, then review them before searching:
              </p>
              <div className="kis-quick-prompts">
                <button
                  type="button"
                  className="kis-quick-prompt-btn"
                  onClick={() => onDraftChange?.('Find a person wearing yellow jacket walking a dog')}
                >
                  <span className="prompt-text">Person in yellow jacket walking dog</span>
                </button>
                <button
                  type="button"
                  className="kis-quick-prompt-btn"
                  onClick={() => onDraftChange?.('Two cars collide at a crossroads')}
                >
                  <span className="prompt-text">Two cars collide at a crossroads</span>
                </button>
                <button
                  type="button"
                  className="kis-quick-prompt-btn"
                  onClick={() => onDraftChange?.('E1: Chef cuts vegetables\nE2: Chef cooks on pan')}
                >
                  <span className="prompt-text">Multi-event cooking sequence</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {events.length > 0 && (
          <div className="kis-conversation-stream">
            <QueryHypothesisEditor
              state={eventsState}
              onAction={onAction}
              onUndo={onUndo}
              onSearch={onSearch}
              isSearching={isSearching}
              onAttachImage={onAttachImage}
              onRemoveImage={onRemoveImage}
              disabled={isBusy || disabled}
            />
          </div>
        )}

        {isHypothesizing && <p className="kis-searching-msg">Analyzing query…</p>}
        {error && <div className="kis-session-error" role="alert">⚠️ {error}</div>}
      </div>

      <div className="kis-chat-footer">
        <QueryComposer
          draft={draft}
          onDraftChange={onDraftChange}
          onSubmit={onSubmit}
          onAttachImage={onAttachImage}
          events={events}
          isSearching={isSearching}
          isHypothesizing={isHypothesizing}
          disabled={disabled}
          inputRef={inputRef}
          onFocus={onFocusQueryInput}
          onBlur={onBlurQueryInput}
          renderExtraActions={renderExtraActions}
        />
      </div>
    </section>
  );
};

export default KisPanel;
