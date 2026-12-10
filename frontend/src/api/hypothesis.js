/** Query Hypothesis: LLM event decomposition with verbatim grounding (stateless). */
import { requestJson } from './client';

export const hypothesize = async ({ query, signal } = {}) => {
  const text = String(query ?? '').trim();
  if (!text) throw new Error('Query is empty');
  const payload = await requestJson('/hypothesis', { method: 'POST', body: { query: text }, signal });
  if (!Array.isArray(payload?.events) || typeof payload?.grounded !== 'boolean') {
    throw new Error('Hypothesis server returned an invalid response');
  }
  return payload;
};
