/**
 * KIS submission dialog: one `video_id` and one editable `timestamp_ms`, the
 * current DRES task, and the outcome of the last `/submit`.
 */
import React, { useState } from 'react';
import { outcomeText } from '../hooks/useDirectSubmission';

const NON_NEGATIVE_INTEGER = /^\d+$/;

/** Parse the timestamp field; `null` when it is not a non-negative safe integer. */
export const parseTimestampMs = (text) => {
  const trimmed = String(text ?? '').trim();
  if (!NON_NEGATIVE_INTEGER.test(trimmed)) return null;
  const value = Number(trimmed);
  return Number.isSafeInteger(value) ? value : null;
};

/** Edit and send one KIS answer without retaining it after close. */
const SubmissionDialog = ({
  task = null,
  videoId = '',
  videoIdLocked = false,
  initialTimestampMs = null,
  outcome = null,
  errorMessage = '',
  isSubmitting = false,
  onSubmit,
  onClose,
}) => {
  const [videoText, setVideoText] = useState(videoId);
  const [timestampText, setTimestampText] = useState(
    initialTimestampMs === null ? '' : String(initialTimestampMs),
  );
  const timestampMs = parseTimestampMs(timestampText);
  const currentVideoId = videoIdLocked ? videoId : videoText.trim();
  const canSubmit = !isSubmitting && timestampMs !== null && currentVideoId.length > 0;
  const statusMessage = outcomeText(outcome);

  return (
    <div className="submission-dialog-backdrop" onClick={onClose}>
      <section
        aria-labelledby="submission-dialog-title"
        aria-modal="true"
        className="submission-dialog"
        onClick={(event) => event.stopPropagation()}
        role="dialog"
      >
        <header className="submission-dialog-header">
          <div>
            <p className="submission-dialog-eyebrow">{task?.taskType || 'DRES task'}</p>
            <h2 id="submission-dialog-title">Submit one answer</h2>
            <p className="submission-dialog-task">{task?.name ? `Task: ${task.name}` : 'No active task loaded'}</p>
          </div>
          <button
            aria-label="Close submission dialog"
            className="submission-dialog-close"
            onClick={onClose}
            type="button"
          >
            ×
          </button>
        </header>

        <form
          onSubmit={(event) => {
            event.preventDefault();
            if (canSubmit) onSubmit?.({ videoId: currentVideoId, timestampMs });
          }}
        >
          <label className="submission-dialog-label" htmlFor="submission-video-id">
            Video id
          </label>
          <input
            className="input-text"
            id="submission-video-id"
            onChange={(event) => setVideoText(event.target.value)}
            readOnly={videoIdLocked}
            value={videoIdLocked ? videoId : videoText}
          />
          <label className="submission-dialog-label" htmlFor="submission-timestamp-ms">
            timestamp_ms
          </label>
          <input
            autoFocus
            className="input-text"
            id="submission-timestamp-ms"
            inputMode="numeric"
            onChange={(event) => setTimestampText(event.target.value)}
            value={timestampText}
          />
          {timestampMs === null && (
            <p className="submission-dialog-hint">timestamp_ms must be a non-negative integer.</p>
          )}
          {errorMessage && <p className="submission-dialog-error" role="alert">{errorMessage}</p>}
          {statusMessage && (
            <p className={`submission-dialog-status ${outcome?.state || ''}`} role="status">
              {statusMessage}
            </p>
          )}
          <footer className="submission-dialog-actions">
            <button className="submission-dialog-cancel" onClick={onClose} type="button">
              Close
            </button>
            <button className="submission-dialog-submit" disabled={!canSubmit} type="submit">
              {isSubmitting ? 'Sending…' : 'Submit'}
            </button>
          </footer>
        </form>
      </section>
    </div>
  );
};

export default SubmissionDialog;
