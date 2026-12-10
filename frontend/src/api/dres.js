/** DRES operator sessions, current task and KIS submission (credentials stay on the server). */
import { requestJson } from './client';

const OUTCOME_STATES = new Set(['recorded', 'not_recorded', 'unknown']);

const normalizeUserId = (value) => {
  const userId = typeof value === 'string' ? value.trim() : '';
  if (!userId) throw new Error('A VBS User ID is required');
  return userId;
};

const sessionPath = (userId) => `/dres/session/${encodeURIComponent(normalizeUserId(userId))}`;

const sessionStatus = (payload) => {
  if (typeof payload?.user_id !== 'string' || typeof payload?.connected !== 'boolean') {
    throw new Error('DRES session server returned an invalid response');
  }
  return { user_id: payload.user_id, connected: payload.connected };
};

export const getDresSession = async (userId) => sessionStatus(await requestJson(sessionPath(userId)));
export const connectDres = async (userId) => sessionStatus(await requestJson(sessionPath(userId), { method: 'POST' }));
export const disconnectDres = async (userId) => sessionStatus(await requestJson(sessionPath(userId), { method: 'DELETE' }));

const task = (t) => ({
  name: String(t?.name ?? ''),
  taskGroup: String(t?.task_group ?? ''),
  taskType: String(t?.task_type ?? ''),
  duration: typeof t?.duration === 'number' ? t.duration : null,
});

export const listEvaluations = async (userId, { signal } = {}) => {
  const payload = await requestJson(`/dres/evaluations/${encodeURIComponent(normalizeUserId(userId))}`, { signal });
  if (!Array.isArray(payload)) throw new Error('DRES evaluation list returned an invalid response');
  return payload.map((e) => ({
    id: String(e?.id ?? ''),
    name: String(e?.name ?? ''),
    kind: String(e?.kind ?? ''),
    status: String(e?.status ?? ''),
    taskTemplates: Array.isArray(e?.task_templates) ? e.task_templates.map(task) : [],
  }));
};

export const getCurrentTask = async (userId, { signal } = {}) => {
  const payload = await requestJson(`/dres/task/${encodeURIComponent(normalizeUserId(userId))}`, { signal });
  if (typeof payload?.evaluation_id !== 'string' || typeof payload?.name !== 'string') {
    throw new Error('DRES task lookup returned an invalid response');
  }
  return { evaluationId: payload.evaluation_id, ...task(payload) };
};

export const submitAnswer = async ({ userId, videoId, timestampMs, taskName, signal } = {}) => {
  const user = normalizeUserId(userId);
  if (typeof videoId !== 'string' || !videoId.trim()) throw new Error('A video id is required');
  if (!Number.isSafeInteger(timestampMs) || timestampMs < 0) throw new Error('timestamp_ms must be a non-negative integer');
  const body = { user_id: user, video_id: videoId, timestamp_ms: timestampMs };
  if (typeof taskName === 'string' && taskName.trim()) body.task_name = taskName;
  const payload = await requestJson('/submit', { method: 'POST', body, signal });
  if (!OUTCOME_STATES.has(payload?.state) || typeof payload?.message !== 'string') {
    throw new Error('DRES returned an invalid submission outcome');
  }
  return payload;
};
