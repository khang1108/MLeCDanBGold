/**
 * Shared JSON transport to `shi serve`.
 *
 * Errors carry the backend envelope `{ error: { code, message } }` as
 * `error.code` / `error.message` plus the HTTP `error.status`; network and
 * malformed-response failures are distinct messages.
 */
const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000';
const DEPLOYMENT_HOST_SUFFIXES = ['iamphuckhang.dev', 'iamphuckhnag.dev'];
const DEPLOYMENT_API_BASE_URL = 'https://backend.iamphuckhang.dev';
const NO_CONTENT_STATUSES = new Set([204, 205]);

const resolveDefaultBaseUrl = () => {
  if (process.env.REACT_APP_API_BASE_URL) {
    return process.env.REACT_APP_API_BASE_URL;
  }
  if (typeof window !== 'undefined' && window.location?.hostname) {
    const host = window.location.hostname;
    if (DEPLOYMENT_HOST_SUFFIXES.some((suffix) => host.includes(suffix))) {
      return DEPLOYMENT_API_BASE_URL;
    }
  }
  return DEFAULT_API_BASE_URL;
};

export const API_BASE_URL = resolveDefaultBaseUrl().replace(/\/+$/, '');

const httpError = (message, status, cause) => {
  const error = new Error(message);
  error.status = status;
  if (cause) error.cause = cause;
  return error;
};

/** Send one JSON request and return the parsed body (`null` for 204/205). */
export const requestJson = async (path, {
  method = 'GET', body, signal, headers = {},
} = {}) => {
  const options = {
    method,
    headers: { 'Content-Type': 'application/json', ...headers },
  };
  if (body !== undefined) options.body = JSON.stringify(body);
  if (signal) options.signal = signal;

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, options);
  } catch (cause) {
    if (cause?.name === 'AbortError') throw cause;
    const error = new Error(`Could not reach the backend: ${cause?.message || 'network request failed'}`);
    error.cause = cause;
    throw error;
  }

  if (NO_CONTENT_STATUSES.has(response.status)) {
    if (!response.ok) throw httpError(`Request failed with HTTP ${response.status}`, response.status);
    return null;
  }

  let payload;
  try {
    payload = await response.json();
  } catch (cause) {
    const message = response.ok ? 'Backend returned invalid JSON' : `Backend returned invalid JSON for HTTP ${response.status}`;
    throw httpError(message, response.status, cause);
  }

  if (!response.ok) {
    const envelope = payload?.error;
    const message = typeof envelope?.message === 'string' && envelope.message
      ? envelope.message
      : `Request failed with HTTP ${response.status}`;
    const error = httpError(message, response.status);
    if (typeof envelope?.code === 'string' && envelope.code.trim()) error.code = envelope.code;
    throw error;
  }
  return payload;
};
