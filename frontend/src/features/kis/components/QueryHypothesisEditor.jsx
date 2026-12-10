import React, { useState } from 'react';
import { canUndo as canUndoEvents } from '../events';

const SPLIT_SIDES = ['left', 'right'];

/**
 * Compute valid interactive split boundaries in text (word boundaries or character boundaries).
 */
export const computeTextBoundaries = (text) => {
  if (!text || text.length <= 1) return { type: 'none', words: [], chars: [], boundaries: [] };

  const wordsWithOffsets = [];
  const regex = /\S+/g;
  let match;
  while ((match = regex.exec(text)) !== null) {
    wordsWithOffsets.push({
      word: match[0],
      start: match.index,
      end: match.index + match[0].length,
    });
  }

  if (wordsWithOffsets.length > 1) {
    const boundaries = [];
    for (let i = 0; i < wordsWithOffsets.length - 1; i += 1) {
      const currentWord = wordsWithOffsets[i];
      const nextWord = wordsWithOffsets[i + 1];
      boundaries.push({
        index: nextWord.start,
        prevWord: currentWord.word,
        nextWord: nextWord.word,
        label: `${currentWord.word} | ${nextWord.word}`,
      });
    }
    return {
      type: 'words',
      words: wordsWithOffsets,
      chars: [],
      boundaries,
    };
  }

  // Single word: character boundaries
  const chars = text.split('');
  const boundaries = [];
  for (let i = 1; i < chars.length; i += 1) {
    boundaries.push({
      index: i,
      prevWord: chars.slice(0, i).join(''),
      nextWord: chars.slice(i).join(''),
      label: `${chars[i - 1]} | ${chars[i]}`,
    });
  }
  return {
    type: 'chars',
    words: [],
    chars,
    boundaries,
  };
};

/**
 * Structured editor over the local events state (`features/kis/events.js`).
 * Edit, Split, Merge, Reorder, Add and image actions are emitted through
 * `onAction` exactly as `applyEventAction` accepts them; nothing runs a search
 * except the explicit Search button.
 */
const QueryHypothesisEditor = ({
  state,
  onAction,
  onUndo,
  onSearch,
  isSearching = false,
  onAttachImage,
  onRemoveImage,
  disabled = false,
}) => {
  const [editingEventId, setEditingEventId] = useState(null);
  const [editText, setEditText] = useState('');

  const [splittingEventId, setSplittingEventId] = useState(null);
  const [splitIndex, setSplitIndex] = useState('');
  const [splitImageAssignments, setSplitImageAssignments] = useState({});

  const [addingAtPosition, setAddingAtPosition] = useState(null);
  const [addText, setAddText] = useState('');

  const events = state?.events || [];
  if (events.length === 0) return null;
  const canUndo = canUndoEvents(state);
  const isWholeQueryFallback = state.grounded === false && events.length === 1;

  const handleStartEdit = (event) => {
    setEditingEventId(event.id);
    setEditText(event.text || '');
    setSplittingEventId(null);
    setAddingAtPosition(null);
  };

  const handleSaveEdit = (eventId) => {
    if (!editText.trim()) return;
    const action = {
      type: 'edit',
      event_id: eventId,
      text: editText.trim(),
    };
    onAction?.(action);
    setEditingEventId(null);
  };

  const handleStartSplit = (event) => {
    setSplittingEventId(event.id);
    const text = event.text || '';
    const boundaryInfo = computeTextBoundaries(text);
    let initialIndex = 1;
    if (boundaryInfo.boundaries.length > 0) {
      const midBoundary = boundaryInfo.boundaries[Math.floor(boundaryInfo.boundaries.length / 2)];
      initialIndex = midBoundary.index;
    } else {
      initialIndex = Math.max(1, Math.floor(text.length / 2));
    }
    setSplitIndex(String(initialIndex));
    setSplitImageAssignments({});
    setEditingEventId(null);
    setAddingAtPosition(null);
  };

  const handleConfirmSplit = (eventId) => {
    const idx = parseInt(splitIndex, 10);
    if (isNaN(idx) || idx <= 0) return;
    const event = events.find((candidate) => candidate.id === eventId);
    const imageAssignments = {};
    for (const image of event?.images || []) {
      if (splitImageAssignments[image.id]?.length) {
        imageAssignments[image.id] = splitImageAssignments[image.id];
      }
    }
    const action = {
      type: 'split',
      event_id: eventId,
      split_at: idx,
      image_assignments: imageAssignments,
    };
    onAction?.(action);
    setSplittingEventId(null);
    setSplitImageAssignments({});
  };

  const handleMerge = (leftEventId, rightEventId) => {
    const action = {
      type: 'merge',
      left_event_id: leftEventId,
      right_event_id: rightEventId,
    };
    onAction?.(action);
  };

  const handleMove = (currentIndex, direction) => {
    const targetIndex = currentIndex + direction;
    if (targetIndex < 0 || targetIndex >= events.length) return;
    const reordered = [...events];
    const [moved] = reordered.splice(currentIndex, 1);
    reordered.splice(targetIndex, 0, moved);
    const action = {
      type: 'reorder',
      event_ids: reordered.map((e) => e.id),
    };
    onAction?.(action);
  };

  const handleAdd = (position) => {
    if (!addText.trim()) return;
    const action = {
      type: 'add',
      position,
      text: addText.trim(),
    };
    onAction?.(action);
    setAddingAtPosition(null);
    setAddText('');
  };

  return (
    <section
      className="query-hypothesis-editor"
      data-testid="query-hypothesis-editor"
      aria-label="Query Hypothesis Editor"
    >
      <div className="query-hypothesis-header">
        <div className="query-hypothesis-title-row">
          <div className="title-with-badges">
            <h3>Query Hypothesis</h3>
          </div>
        </div>

        {isWholeQueryFallback && (
          <p className="query-canonical-text" data-testid="not-grounded-note">
            not grounded (whole query)
          </p>
        )}

        <div className="query-hypothesis-toolbar">
          <button
            type="button"
            className="btn btn-sm btn-outline-secondary query-undo-btn"
            onClick={onUndo}
            disabled={disabled || !canUndo}
            title="Revert last query hypothesis modification"
          >
            <span className="btn-icon">↺</span>
            <span>Undo</span>
          </button>

          <button
            type="button"
            className="btn btn-sm btn-outline-primary query-add-start-btn"
            onClick={() => setAddingAtPosition(0)}
            disabled={disabled}
          >
            <span className="btn-icon">+</span>
            <span>Add Event at Start</span>
          </button>

          {onSearch && (
            <button
              type="button"
              className="btn btn-sm btn-primary query-search-btn"
              onClick={onSearch}
              disabled={disabled || isSearching}
              title="Search the collection with these events"
            >
              {isSearching ? 'Searching…' : 'Search'}
            </button>
          )}
        </div>
      </div>

      {addingAtPosition !== null && (
        <div className="query-event-inline-form adding-form">
          <input
            type="text"
            className="form-control"
            placeholder="New event description..."
            value={addText}
            onChange={(e) => setAddText(e.target.value)}
            disabled={disabled}
            autoFocus
          />
          <div className="form-buttons">
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() => handleAdd(addingAtPosition)}
              disabled={disabled || !addText.trim()}
            >
              Add
            </button>
            <button
              type="button"
              className="btn btn-sm btn-secondary"
              onClick={() => {
                setAddingAtPosition(null);
                setAddText('');
              }}
              disabled={disabled}
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      <div className="query-hypothesis-events">
        {events.map((event, index) => {
          const isEditing = editingEventId === event.id;
          const isSplitting = splittingEventId === event.id;

          return (
            <div
              key={event.id}
              className="query-hypothesis-event-item"
              data-testid={`hypothesis-event-${event.id}`}
            >
              <div className="event-item-main">
                <div className="event-item-header">
                  <span className="event-id-tag">{event.id}</span>
                </div>

                {isEditing ? (
                  <div className="query-event-inline-form edit-form">
                    <input
                      type="text"
                      className="form-control"
                      value={editText}
                      onChange={(e) => setEditText(e.target.value)}
                      disabled={disabled}
                      autoFocus
                    />
                    <div className="form-buttons">
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        onClick={() => handleSaveEdit(event.id)}
                        disabled={disabled || !editText.trim()}
                      >
                        Apply Edit
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-secondary"
                        onClick={() => setEditingEventId(null)}
                        disabled={disabled}
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : isSplitting ? (
                  <div className="query-event-inline-form split-form">
                    <div className="split-text-preview" aria-live="polite">
                      <div className="split-preview-header">
                        <span className="split-preview-title">Split Preview</span>
                      </div>
                      <div className="split-preview-halves">
                        <div className="split-preview-child left-child">
                          <span className="split-child-badge">Event 1</span>
                          <span className="split-child-text">
                            {event.text.slice(0, parseInt(splitIndex, 10) || 0).trim() || '...'}
                          </span>
                        </div>
                        <div className="split-divider-symbol" aria-hidden="true">
                          ✂
                        </div>
                        <div className="split-preview-child right-child">
                          <span className="split-child-badge">Event 2</span>
                          <span className="split-child-text">
                            {event.text.slice(parseInt(splitIndex, 10) || 0).trim() || '...'}
                          </span>
                        </div>
                      </div>
                    </div>

                    <div className="split-boundary-selector">
                      <div className="split-selector-header">
                        <span className="split-boundary-instruction">
                          Click any boundary or word to set split point:
                        </span>
                      </div>
                      <div className="split-tokens-flow">
                        {(() => {
                          const boundaryInfo = computeTextBoundaries(event.text);
                          const currentSplit = parseInt(splitIndex, 10) || 0;

                          if (boundaryInfo.type === 'words') {
                            return boundaryInfo.words.map((w, wIdx) => {
                              const boundary = wIdx > 0 ? boundaryInfo.boundaries[wIdx - 1] : null;
                              const isBoundarySelected = boundary && boundary.index === currentSplit;
                              const isLeft = w.end <= currentSplit;

                              return (
                                <React.Fragment key={`word-${w.start}-${w.end}`}>
                                  {boundary && (
                                    <button
                                      type="button"
                                      className={`split-boundary-btn ${isBoundarySelected ? 'is-selected' : ''}`}
                                      onClick={() => setSplitIndex(String(boundary.index))}
                                      aria-label={`Split between "${boundary.prevWord}" and "${boundary.nextWord}"`}
                                      title={`Split between "${boundary.prevWord}" and "${boundary.nextWord}"`}
                                      disabled={disabled}
                                    >
                                      <span className="split-cut-icon">{isBoundarySelected ? '✂' : '|'}</span>
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    className={`split-word-token ${isLeft ? 'token-left' : 'token-right'}`}
                                    onClick={() => {
                                      const targetBoundary = boundaryInfo.boundaries.find((b) => b.index >= w.end)
                                        || boundaryInfo.boundaries[boundaryInfo.boundaries.length - 1];
                                      if (targetBoundary) {
                                        setSplitIndex(String(targetBoundary.index));
                                      }
                                    }}
                                    title={`Click to split after "${w.word}"`}
                                    disabled={disabled}
                                  >
                                    {w.word}
                                  </button>
                                </React.Fragment>
                              );
                            });
                          }

                          if (boundaryInfo.type === 'chars') {
                            return boundaryInfo.chars.map((char, cIdx) => {
                              const boundary = cIdx > 0 ? boundaryInfo.boundaries[cIdx - 1] : null;
                              const isBoundarySelected = boundary && boundary.index === currentSplit;
                              const isLeft = cIdx < currentSplit;

                              return (
                                <React.Fragment key={`char-${cIdx}`}>
                                  {boundary && (
                                    <button
                                      type="button"
                                      className={`split-boundary-btn char-boundary ${isBoundarySelected ? 'is-selected' : ''}`}
                                      onClick={() => setSplitIndex(String(boundary.index))}
                                      aria-label={`Split between '${boundary.prevWord.slice(-1)}' and '${boundary.nextWord[0]}'`}
                                      title="Split here"
                                      disabled={disabled}
                                    >
                                      <span className="split-cut-icon">{isBoundarySelected ? '✂' : '|'}</span>
                                    </button>
                                  )}
                                  <span className={`split-char-token ${isLeft ? 'token-left' : 'token-right'}`}>
                                    {char}
                                  </span>
                                </React.Fragment>
                              );
                            });
                          }

                          return null;
                        })()}
                      </div>
                    </div>
                    {(event.images || []).length > 0 && (
                      <fieldset className="split-image-assignments">
                        <legend>Assign each image to split children</legend>
                        {(event.images || []).map((image) => {
                          const imageId = image.id;
                          const assigned = splitImageAssignments[imageId] || [];
                          return (
                            <div key={imageId} className="split-image-assignment-row">
                              <img src={image.dataUrl} alt={`Reference ${imageId}`} className="query-event-image-thumb" />
                              {SPLIT_SIDES.map((side) => (
                                <label key={side}>
                                  <input
                                    type="checkbox"
                                    aria-label={`Assign ${imageId} to ${side} child`}
                                    checked={assigned.includes(side)}
                                    onChange={() => setSplitImageAssignments((previous) => {
                                      const current = previous[imageId] || [];
                                      const next = current.includes(side)
                                        ? current.filter((value) => value !== side)
                                        : [...current, side];
                                      return { ...previous, [imageId]: next };
                                    })}
                                    disabled={disabled}
                                  />
                                  {side}
                                </label>
                              ))}
                            </div>
                          );
                        })}
                      </fieldset>
                    )}
                    <div className="form-buttons">
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        onClick={() => handleConfirmSplit(event.id)}
                        disabled={
                          disabled ||
                          !splitIndex ||
                          parseInt(splitIndex, 10) <= 0 ||
                          parseInt(splitIndex, 10) >= event.text.length ||
                          (event.images || []).some((image) => !(splitImageAssignments[image.id] || []).length)
                        }
                      >
                        Apply Split
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-secondary"
                        onClick={() => setSplittingEventId(null)}
                        disabled={disabled}
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <p className="event-item-text">{event.text}</p>
                    {Array.isArray(event.images) && event.images.length > 0 && (
                      <div className="query-event-images" data-testid={`event-images-${event.id}`}>
                        {event.images.map((image) => {
                          const label = `Reference ${image.id}`;
                          return (
                            <div key={image.id} className="query-event-image-chip" data-testid={`event-image-${image.id}`}>
                              <img
                                src={image.dataUrl}
                                alt={label}
                                className="query-event-image-thumb"
                              />
                              <button
                                type="button"
                                className="query-event-remove-image-btn"
                                aria-label={`Remove image ${image.id}`}
                                title={`Remove image ${image.id}`}
                                onClick={() => onRemoveImage?.(event.id, image.id)}
                                disabled={disabled}
                              >
                                ×
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </>
                )}
              </div>

              {!isEditing && !isSplitting && (
                <div className="event-item-controls">
                  <div className="event-action-group">
                    <button
                      type="button"
                      className="btn btn-sm btn-outline-secondary event-ctrl-btn btn-edit"
                      onClick={() => handleStartEdit(event)}
                      disabled={disabled}
                      title="Edit event text"
                    >
                      <span className="btn-icon">✎</span>
                      <span>Edit</span>
                    </button>

                    <button
                      type="button"
                      className="btn btn-sm btn-outline-secondary event-ctrl-btn btn-attach-img"
                      onClick={() => {
                        const input = document.createElement('input');
                        input.type = 'file';
                        input.accept = 'image/*';
                        input.onchange = (e) => {
                          const file = e.target.files?.[0];
                          if (file) {
                            onAttachImage?.(event.id, file);
                          }
                        };
                        input.click();
                      }}
                      disabled={disabled}
                      title="Attach image to this event"
                      aria-label={`Attach image to ${event.id}`}
                    >
                      <span className="btn-icon">📷</span>
                      <span>Image</span>
                    </button>

                    <button
                      type="button"
                      className="btn btn-sm btn-outline-secondary event-ctrl-btn btn-split"
                      onClick={() => handleStartSplit(event)}
                      disabled={disabled || (event.text?.length || 0) <= 1}
                      title="Split this event into two sequential events"
                    >
                      <span className="btn-icon">✂</span>
                      <span>Split</span>
                    </button>

                    {index < events.length - 1 && (
                      <button
                        type="button"
                        className="btn btn-sm btn-outline-secondary event-ctrl-btn btn-merge"
                        onClick={() => handleMerge(event.id, events[index + 1].id)}
                        disabled={disabled}
                        title={`Merge with ${events[index + 1].id}`}
                      >
                        <span className="btn-icon">⧉</span>
                        <span>Merge with Next</span>
                      </button>
                    )}
                  </div>

                  <div className="reorder-buttons">
                    <button
                      type="button"
                      className="btn btn-sm btn-outline-secondary reorder-btn"
                      onClick={() => handleMove(index, -1)}
                      disabled={disabled || index === 0}
                      title="Move event earlier"
                      aria-label="Move event earlier"
                    >
                      ▲
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-outline-secondary reorder-btn"
                      onClick={() => handleMove(index, 1)}
                      disabled={disabled || index === events.length - 1}
                      title="Move event later"
                      aria-label="Move event later"
                    >
                      ▼
                    </button>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
};

export default QueryHypothesisEditor;
