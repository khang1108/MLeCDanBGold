/** `GET /health`: `{ status, collection, videos, snapshots, dres }` from `shi serve`. */
import { requestJson } from './client';

export const getHealth = (signal) => requestJson('/health', { signal });
