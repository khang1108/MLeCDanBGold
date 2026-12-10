import React, { useState, useRef } from 'react';

/** Ignore a second attach of the same image fired by both paste handlers. */
const ATTACH_DEBOUNCE_MS = 300;
const DRAFT_EVENT_HEADER_REGEX = /^E([1-9]\d*):/;

/**
 * Query composer. A non-empty draft is submitted (Enter or the button) to build
 * the event list: `E#:` blocks become events directly, free text goes to
 * `/hypothesis`. With an empty draft and events present, the same button runs
 * the search. Reference images attach to existing events only.
 */
const QueryComposer = ({
  draft = '',
  onDraftChange,
  onSubmit,
  onAttachImage,
  events = [],
  isSearching = false,
  isHypothesizing = false,
  disabled = false,
  inputRef,
  onFocus,
  onBlur,
  renderExtraActions,
  submitLabel = 'Analyze',
  searchLabel = 'Search',
  placeholder = 'Describe the scene, or write E1: … E2: …',
}) => {
  const [pendingImageFile, setPendingImageFile] = useState(null);
  const localTextareaRef = useRef(null);
  const textareaRef = inputRef || localTextareaRef;

  const isBusy = isSearching || isHypothesizing;
  const canAttach = events.length > 0 && !isBusy && !disabled;

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      if (!isBusy && !disabled) {
        onSubmit?.(event);
      }
    }
  };

  const resolveTargetEventId = () => {
    const headerMatch = draft.trim().match(DRAFT_EVENT_HEADER_REGEX);
    const scopedId = headerMatch ? `E${headerMatch[1]}` : null;
    if (scopedId && events.some((e) => e.id === scopedId)) {
      return scopedId;
    }
    if (events.length === 1) {
      return events[0].id;
    }
    return null;
  };

  const lastAttachTimeRef = useRef(0);

  const handleAttach = (file) => {
    if (!file || !canAttach) return;
    const now = Date.now();
    if (now - lastAttachTimeRef.current < ATTACH_DEBOUNCE_MS) {
      return;
    }
    lastAttachTimeRef.current = now;

    const targetId = resolveTargetEventId();
    if (targetId) {
      onAttachImage?.(targetId, file);
    } else {
      setPendingImageFile(file);
    }
  };

  const handleFileInputChange = (event) => {
    const files = event.target.files;
    if (files && files.length > 0) {
      handleAttach(files[0]);
    }
    event.target.value = '';
  };

  const handlePaste = (event) => {
    const items = event.clipboardData?.items;
    if (items) {
      for (let i = 0; i < items.length; i += 1) {
        if (items[i].type.startsWith('image/')) {
          const file = items[i].getAsFile();
          if (file) {
            event.preventDefault();
            event.stopPropagation();
            handleAttach(file);
            return;
          }
        }
      }
    }
    const files = event.clipboardData?.files;
    if (files && files.length > 0) {
      for (let i = 0; i < files.length; i += 1) {
        if (files[i].type.startsWith('image/')) {
          event.preventDefault();
          event.stopPropagation();
          handleAttach(files[i]);
          return;
        }
      }
    }
  };

  const handleSelectEventTarget = (eventId) => {
    if (pendingImageFile) {
      onAttachImage?.(eventId, pendingImageFile);
      setPendingImageFile(null);
    }
  };

  const hasDraft = draft.trim().length > 0;
  let effectiveSubmitLabel = hasDraft || events.length === 0 ? submitLabel : searchLabel;
  if (isHypothesizing) {
    effectiveSubmitLabel = 'Analyzing…';
  } else if (isSearching) {
    effectiveSubmitLabel = 'Searching…';
  }

  return (
    <div
      className="kis-query-composer"
      data-testid="kis-query-composer"
    >
      {pendingImageFile && (
        <div className="kis-attach-target-chooser" role="region" aria-label="Event target chooser">
          <span className="kis-chooser-label">Attach image to:</span>
          <div className="kis-chooser-buttons">
            {events.map((e) => (
              <button
                key={e.id}
                type="button"
                className="btn-sm kis-chooser-btn"
                onClick={() => handleSelectEventTarget(e.id)}
              >
                {e.id}
              </button>
            ))}
            <button
              type="button"
              className="btn-sm btn-secondary"
              onClick={() => setPendingImageFile(null)}
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      <div className="kis-composer-textarea-wrapper">
        <textarea
          ref={textareaRef}
          id="event-query"
          className="input-text kis-chat-textarea"
          rows={2}
          value={draft}
          onChange={(e) => onDraftChange?.(e.target.value)}
          placeholder={placeholder}
          onFocus={onFocus}
          onBlur={onBlur}
          disabled={isBusy || disabled}
          onKeyDown={handleKeyDown}
          onPaste={handlePaste}
        />
      </div>

      <div className="kis-composer-controls">
        <div className="kis-composer-left-actions">
          <label
            className="btn-secondary btn-sm kis-attach-label"
            htmlFor="kis-attach-file"
            title={events.length > 0 ? 'Attach a reference image to an event' : 'Create events before attaching images'}
          >
            <svg
              width="12"
              height="12"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="kis-btn-icon"
              aria-hidden="true"
            >
              <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
              <circle cx="8.5" cy="8.5" r="1.5" />
              <polyline points="21 15 16 10 5 21" />
            </svg>
            <span>Attach image</span>
            <input
              id="kis-attach-file"
              type="file"
              accept="image/*"
              aria-label="Attach image"
              style={{ display: 'none' }}
              onChange={handleFileInputChange}
              disabled={!canAttach}
            />
          </label>
        </div>

        <div className="kis-composer-right-actions">
          {renderExtraActions?.()}
          <button
            type="button"
            className="btn-primary kis-chat-send-btn"
            disabled={isBusy || disabled || (!hasDraft && !events.length)}
            onClick={onSubmit}
          >
            <svg
              width="12"
              height="12"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="kis-btn-icon"
              aria-hidden="true"
            >
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
            <span>{effectiveSubmitLabel}</span>
          </button>
        </div>
      </div>
    </div>
  );
};

export default QueryComposer;
