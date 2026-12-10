/**
 * One KIS submission draft (`video_id` + `timestamp_ms`) held in React memory
 * and forwarded to `POST /submit` exactly once per operator click.
 *
 * Never retries: an `unknown` outcome or a network error is shown to the
 * operator, who checks DRES before submitting again. The task name the operator
 * saw is sent along so the backend refuses (409 `task_changed`) when DRES has
 * moved to another task in the meantime.
 */
import { useCallback, useRef, useState } from 'react';
import { submitAnswer } from '../../../api/dres';

const HTTP_CONFLICT = 409;
const TASK_CHANGED_CODE = 'task_changed';
const AUTH_REJECTED_REASON = 'auth_rejected';
export const TASK_CHANGED_MESSAGE = 'DRES moved to another task: refresh and check before submitting';
export const UNKNOWN_OUTCOME_HINT = 'Check DRES before resubmitting.';
const CONNECT_FIRST_MESSAGE = 'Connect a VBS participant before submitting an answer.';
const INVALID_OUTCOME_MESSAGE = 'The backend returned an invalid DRES submission outcome.';
const SUBMIT_FAILED_MESSAGE = 'Submission failed.';

/** Text the operator reads for one `/submit` outcome. */
export const outcomeText = (outcome) => {
  if (!outcome) return '';
  if (outcome.state === 'recorded') return `${outcome.message} Verdict: ${outcome.verdict}.`;
  if (outcome.state === 'unknown') return `${outcome.message} ${UNKNOWN_OUTCOME_HINT}`;
  return outcome.message;
};

const submitErrorMessage = (error) => (
  error?.status === HTTP_CONFLICT && error?.code === TASK_CHANGED_CODE
    ? TASK_CHANGED_MESSAGE
    : error?.message || SUBMIT_FAILED_MESSAGE
);

/** Open, submit and close the single-answer DRES dialog. */
export const useDirectSubmission = ({ userId, currentTask, onSessionRejected } = {}) => {
  const [dialog, setDialog] = useState(null);
  const [openError, setOpenError] = useState('');
  const submittingRef = useRef(false);
  const dialogSequenceRef = useRef(0);

  const open = useCallback(({ video_id: videoId, timestamp_ms: timestampMs } = {}) => {
    const participantId = typeof userId === 'string' ? userId.trim() : '';
    if (!participantId) {
      setOpenError(CONNECT_FIRST_MESSAGE);
      return;
    }
    if (submittingRef.current) return;

    setOpenError('');
    const hasVideo = typeof videoId === 'string' && videoId.length > 0;
    setDialog({
      id: ++dialogSequenceRef.current,
      userId: participantId,
      videoId: hasVideo ? videoId : '',
      videoIdLocked: hasVideo,
      timestampMs: Number.isSafeInteger(timestampMs) ? timestampMs : null,
      taskName: currentTask?.name || '',
      task: currentTask || null,
      outcome: null,
      error: '',
      submitting: false,
    });
  }, [userId, currentTask]);

  const close = useCallback(() => {
    setDialog(null);
  }, []);

  const submit = useCallback(async ({ videoId, timestampMs } = {}) => {
    if (!dialog || submittingRef.current) return;
    const dialogId = dialog.id;
    const update = (patch) => setDialog((current) => (
      current?.id === dialogId ? { ...current, ...patch } : current
    ));

    submittingRef.current = true;
    update({ error: '', outcome: null, submitting: true });
    try {
      const outcome = await submitAnswer({
        userId: dialog.userId,
        videoId: dialog.videoIdLocked ? dialog.videoId : videoId,
        timestampMs,
        taskName: dialog.taskName || undefined,
      });
      if (!outcome?.state) throw new Error(INVALID_OUTCOME_MESSAGE);
      update({ submitting: false, outcome });
      if (outcome.state === 'not_recorded' && outcome.reason === AUTH_REJECTED_REASON) {
        await onSessionRejected?.(dialog.userId);
      }
    } catch (error) {
      update({ submitting: false, outcome: null, error: submitErrorMessage(error) });
    } finally {
      submittingRef.current = false;
    }
  }, [dialog, onSessionRejected]);

  return {
    dialog,
    openError,
    open,
    submit,
    close,
  };
};

export default useDirectSubmission;
