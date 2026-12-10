# Plan 4b: Prune the frontend to KIS on the Rust API, then delete Python — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `frontend/` becomes a KIS-only operator UI that talks only to `shi serve`
(Plan 4a API). The remaining Python (`src/hcmai/`, `llm/`, `configs/`,
`pyproject.toml`, `pyrightconfig.json`) is deleted, and the README describes the
Rust system.

**Architecture:** This is a prune, not a rewrite (user decision). Existing components,
styles and keyboard UX are kept. Server-side sessions are replaced by client state
held in two new pure modules:
- `features/kis/events.js` holds the editable event list with local
  edit/split/merge/reorder/add and undo, replacing hypothesis sessions and revisions.
- `features/event-trail/trailState.js` holds the EventTrail constraints (anchors,
  exclusions, rejected frames) with an undo stack, replacing trail sessions.

Every trail change re-POSTs the full constraint set to `/trail/decode`. A non-`ok`
status is a refusal: the client keeps its last valid state (spec §5.4). New API
clients live in `src/api/{hypothesis,retrieval,trail,media,dres}.js`.

**Tech Stack:** React 19, create-react-app 5 (Jest + Testing Library), plain `fetch`.

**Spec:** `docs/specs/2026-12-rust-rewrite.md` (§2 server state, §5.3–5.5, §6 final contract, §11 step 4).
**Map of the current frontend:** see "Frontend map" at the end of this plan (produced by exploration on 2026-12-10).

## Global Constraints

- **Out of scope; delete, do not port:** AVS, metadata filter, feedback chat, QA/text answers, TRAKE, image search, API docs modal, vim mode, alignment accordion, `frame_idx`, `X-DRES-Log-Status`, server-side revisions (`expected_revision`, `kis_revision`, `trail_revision`, `task_scope_key`).
- **Backend contract** is spec §6 exactly: `/hypothesis`, `/search`, `/trail/decode`, `/frames/{video_id}/{timestamp_ms}`, `/videos/{id}/stream`, `/videos/{id}/frames`, `/dres/session|evaluations|task/{user_id}`, `/submit`, `/health`. There is no `/api/v1` prefix. Errors are `{ error: { code, message } }`.
- **Identity:** a frame is `frame_id = "{video_id}/{timestamp_ms}"`; `video_id` cannot contain `/`. Never derive identity from array positions. Event order is only the order of the events list.
- **No ghost numbers in JS:** meaningful literals are named `const`s at the top of the module (e.g. `MAX_UNDO_STEPS`, `DEFAULT_TOP_PATHS`).
- **Tests:** keep Jest and Testing Library. Mock with `jest.mock('<api module>')` in component tests and `global.fetch = jest.fn()` in API-module tests (the existing pattern). No msw. Deleted features take their tests with them. Tests of kept features are adapted, not deleted.
- **Every task ends green**, run from `frontend/`, one command at a time:
  - `CI=true systemd-run --user --scope -q -p MemoryMax=6G npx react-scripts test --watchAll=false`
  - `systemd-run --user --scope -q -p MemoryMax=6G npm run build`

  Inside the Codex sandbox, run them without `systemd-run`. Baseline before Task 1: **51 suites, 382 tests passing**.
- **During Tasks 1–6 the app is mid-migration:** each task keeps tests and build green, but the end-to-end UI only works against `shi serve` after Task 6.
- **Git:** executors never run git write commands. The orchestrator commits the listed paths with `git add` (new files) plus `git commit -- <paths>`, and `git rm` for deletions. Never stage `paper/`, `.gitignore`, `serving.sh` or `uv.lock` unless a step says so.
- Do not edit the Rust crate in this plan, except where Task 7 says to.

## File Structure (end state)

| Path | Responsibility |
|---|---|
| `src/api/client.js` | `API_BASE_URL`, `requestJson`, error envelope `{error:{code,message}}` |
| `src/api/hypothesis.js` | `hypothesize({query})` |
| `src/api/retrieval.js` | `searchEvents({events, topPaths, userId})` |
| `src/api/trail.js` | `decodeTrail({...})`, `TRAIL_STATUS_MESSAGES` |
| `src/api/media.js` | `frameUrl`, `frameUrlAt`, `streamUrl`, `listVideoFrames`, `nearestFrame` |
| `src/api/dres.js` | session, evaluations, current task, submit |
| `src/api/health.js` | `getHealth` |
| `src/features/kis/events.js` | editable events model and local undo (pure) |
| `src/features/event-trail/trailState.js` | trail constraints and undo (pure) |
| `src/features/event-trail/hooks/useEventTrail.js` | hook over `trailState` plus `decodeTrail` |
| kept components | `SearchWorkspace`, `KisPanel`, `QueryComposer`, `QueryHypothesisEditor`, `EventList`/`EventCard`, `FramesBox`/`FrameCard`/`FrameMetadata`, `ImageModal`, `VideoTimeline`, `EventTrailPanel`, `EventRail`, `EvidenceInspector`, `HypothesisAlternatives`, `HypothesisPathPreview`, `ToolBox`, `ManualVideoOpener`, `VbsSessionContext`, `VbsUserControl`, `SubmissionDialog`, `useDirectSubmission`, `AppHeader`, health |

---

### Task 1: Delete out-of-scope features (still against the Python backend)

**Files:**
- Delete:
  - `src/features/avs/` (whole dir)
  - `src/features/filter/`, `src/features/docs/`, `src/features/vim/`, `src/features/alignment/`
  - `src/api/avs.js`, `src/api/avs.test.js`, `src/api/filter.js`, `src/api/filter.test.js`, `src/api/search.js`, `src/api/search.test.js`
  - `src/App.avs.test.jsx`
  - `src/features/vbs/components/VbsQaSubmissionBox.jsx` and its test
  - `src/features/submission/hooks/useQaSubmission.js` and its test
  - `src/styles/avs.css`, `src/styles/filter.css`, `src/styles/docs.css`, `src/styles/vim.css`
- Modify:
  - `src/App.jsx`, `src/App.test.jsx`
  - `src/features/header/AppHeader.jsx` and its test
  - `src/features/search-controls/components/ToolBox.jsx` and its test
  - `src/features/search/components/SearchWorkspace.jsx` and its test
  - `src/features/submission/index.js`, `src/features/vbs/` index or exports if they re-export deleted items
  - `src/api/kis.js` (inline `normalizeSearchLatency`, which used to come from the deleted `search.js`)
  - `src/styles/index.css` (drop the deleted imports)
  - `src/styles/frame-interactions.css`, `src/styles/modal-inspector.css`, `src/styles/controls.css` (drop the alignment and `vbs-qa` rules)

**Interfaces:** none new. KIS behaviour against the Python backend is unchanged.

- [ ] **Step 1: Delete** the files listed above.
- [ ] **Step 2: `App.jsx`**:
  - Remove `workspaceOverride`, `avsSelectionInfo`, `isAvsTask`, `handleToggleWorkspace`, the fake "Local Workspace" task, the Ctrl+Shift+1/2 shortcuts (keep Ctrl+I), `isDocsOpen`, `ApiDocsModal` and `taskFamily`.
  - `SearchWorkspace` loses the props `workspaceMode`, `onToggleMode` and `onAvsSelectionChange`.
  - `ImageModal` loses `isAvsMode`, `isCandidateSelected` and `onToggleCandidateSelection`.
  - `onOpenSubmission` is `connectedUserId ? submission.open : undefined`.
- [ ] **Step 3: `AppHeader`** loses the KIS/AVS toggle and the API-docs button (props `onOpenDocs`, `isAvsTask`, `onToggleWorkspace`).
- [ ] **Step 4: `ToolBox`** loses the mode toggle, the dataset select and the VQA branch (`VbsQaSubmissionBox`). It keeps Top-K, grid size, Dense/BM25 (removed in Task 4), `VbsTaskSelector` (replaced in Task 6) and `ManualVideoOpener`.
- [ ] **Step 5: `SearchWorkspace.jsx`.** Use the line ranges in the Frontend map.
  - Delete:
    - every AVS block: state at 149-214, handlers at 494-569, the `submit` branch at 864-924, the render at 1353-1432
    - every filter block: state at 128-145, 388-469 and 1523-1648, plus the `FilterPagination` use and `parseObjectInput`
    - the Ctrl+Shift+1/2 and Ctrl+1..6 shortcuts
    - the `workspaceMode`/`onToggleMode` props
  - Keep feedback for now; Task 4 removes it.
- [ ] **Step 6: Tests.**
  - In `SearchWorkspace.test.jsx`, `App.test.jsx`, `ToolBox.test.jsx` and `AppHeader.test.jsx`, delete the test cases that exercise deleted features, and delete `jest.mock` lines for deleted modules.
  - Do not weaken the assertions of the tests that remain.
- [ ] **Step 7: Verify.**
  - `grep -rn "avs\|Avs\|filter/\|FilterPagination\|ApiDocs\|useVimMode\|AlignmentAccordion\|VbsQaSubmission\|useQaSubmission\|searchFramesByImage" src` must return nothing; only intentional words such as `filter(` in plain JS are allowed.
  - Tests are green. In the report, list how many suites and tests remain and how many were deleted with their features.
  - `npm run build` is green.
- [ ] **Step 8: Commit** (orchestrator):

```bash
git rm -r -q <deleted paths> && git commit -m "refactor(frontend): drop AVS, filter, QA, docs, vim, alignment, image search" -- frontend/src
```

---

### Task 2: New API client modules (added alongside, pure, tested)

**Files:**
- Modify: `src/api/client.js`, `src/api/client.test.js`
- Create: `src/api/hypothesis.js`, `src/api/retrieval.js`, `src/api/trail.js`, `src/api/media.js`, `src/api/dres.js`, each with a matching `*.test.js`

**Interfaces (produced, used by Tasks 3–6):**
- `requestJson(path, {method, body, signal, headers})`: unchanged signature. Errors set `error.message` from `payload.error.message` and `error.code` from `payload.error.code`. The old `{detail}` parsing is kept until Task 7.
- `hypothesize({query, signal}) → Promise<{events:[{text,start_char,end_char}], grounded}>`
- `searchEvents({events:[{text, referenceImages}], topPaths, userId, signal}) → Promise<{snapshot_id, paths:[{video_id, score, frame_ids, timestamps_ms}]}>`
- `decodeTrail({snapshotId, videoId, anchors, exclusions, rejectedFrames, focusEvent, signal}) → Promise<{status, path, alternatives}>`, and `TRAIL_STATUS_MESSAGES`
- `frameUrl(frameId)`, `frameUrlAt(videoId, timestampMs)`, `streamUrl(videoId)`, `listVideoFrames(videoId, {signal}) → Promise<[{frame_id, timestamp_ms, context}]>`, `nearestFrame(frames, timestampMs) → frame | null`
- `getDresSession(userId)`, `connectDres(userId)`, `disconnectDres(userId)` → `{user_id, connected}`
- `listEvaluations(userId) → [{id, name, kind, status, taskTemplates:[{name, taskGroup, taskType, duration}]}]`
- `getCurrentTask(userId) → {evaluationId, name, taskGroup, taskType, duration}`
- `submitAnswer({userId, videoId, timestampMs, taskName, signal}) → {state, verdict?, reason?, message}`

- [ ] **Step 1: Write the failing tests.** In each test file, set `beforeEach(() => { global.fetch = jest.fn(); })` and a helper:

```js
const respond = (status, body) => global.fetch.mockResolvedValueOnce({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: () => null },
  json: async () => body,
});
```

`client.test.js` (add):

```js
it('reads the Rust error envelope', async () => {
  respond(422, { error: { code: 'invalid_events', message: 'event 0 has neither text nor reference images' } });
  await expect(requestJson('/search', { method: 'POST', body: {} })).rejects.toMatchObject({
    status: 422, code: 'invalid_events', message: 'event 0 has neither text nor reference images',
  });
});
```

`hypothesis.test.js`:

```js
import { hypothesize } from './hypothesis';
it('posts the trimmed query', async () => {
  respond(200, { events: [{ text: 'a cat', start_char: 0, end_char: 5 }], grounded: true });
  const result = await hypothesize({ query: '  a cat  ' });
  expect(global.fetch.mock.calls[0][0]).toMatch(/\/hypothesis$/);
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({ query: 'a cat' });
  expect(result.grounded).toBe(true);
});
it('rejects blank queries without calling the server', async () => {
  await expect(hypothesize({ query: '  ' })).rejects.toThrow('Query is empty');
  expect(global.fetch).not.toHaveBeenCalled();
});
it('rejects malformed responses', async () => {
  respond(200, { events: 'nope' });
  await expect(hypothesize({ query: 'x' })).rejects.toThrow(/invalid response/);
});
```

`retrieval.test.js`:

```js
import { searchEvents } from './retrieval';
it('sends text, reference images, top_paths and user_id', async () => {
  respond(200, { snapshot_id: 'snap-1', paths: [] });
  await searchEvents({
    events: [{ text: ' red car ', referenceImages: [] }, { text: '', referenceImages: ['data:image/jpeg;base64,AAA'] }],
    topPaths: 7, userId: ' op-1 ',
  });
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({
    events: [{ text: 'red car' }, { reference_images: ['data:image/jpeg;base64,AAA'] }],
    top_paths: 7, user_id: 'op-1',
  });
});
it('omits optional fields', async () => {
  respond(200, { snapshot_id: 's', paths: [] });
  await searchEvents({ events: [{ text: 'x' }] });
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({ events: [{ text: 'x' }] });
});
it('needs at least one event', async () => {
  await expect(searchEvents({ events: [] })).rejects.toThrow('At least one event');
});
it('validates the response', async () => {
  respond(200, { paths: [] });
  await expect(searchEvents({ events: [{ text: 'x' }] })).rejects.toThrow(/invalid response/);
});
```

`trail.test.js`:

```js
import { decodeTrail, TRAIL_STATUS_MESSAGES } from './trail';
it('sends only non-empty constraint rows', async () => {
  respond(200, { status: 'ok', path: null, alternatives: [] });
  await decodeTrail({
    snapshotId: 's', videoId: 'v', anchors: [null, 'v/2000'],
    exclusions: [[], []], rejectedFrames: [['v/1000'], []], focusEvent: 0,
  });
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({
    snapshot_id: 's', video_id: 'v', anchors: [null, 'v/2000'], rejected_frames: [['v/1000'], []], focus_event: 0,
  });
});
it('rejects unknown statuses', async () => {
  respond(200, { status: 'exhausted', path: null, alternatives: [] });
  await expect(decodeTrail({ snapshotId: 's', videoId: 'v', anchors: [null] })).rejects.toThrow(/invalid response/);
});
it('has a message for every refusal', () => {
  ['contradictory_conditions', 'no_indexed_frames', 'no_valid_path'].forEach((s) => expect(TRAIL_STATUS_MESSAGES[s]).toBeTruthy());
});
```

`media.test.js`:

```js
import { frameUrl, frameUrlAt, streamUrl, listVideoFrames, nearestFrame } from './media';
import { API_BASE_URL } from './client';
it('builds frame and stream URLs from canonical ids', () => {
  expect(frameUrl('clip one/1500')).toBe(`${API_BASE_URL}/frames/clip%20one/1500`);
  expect(frameUrlAt('v', 0)).toBe(`${API_BASE_URL}/frames/v/0`);
  expect(streamUrl('clip one')).toMatch(/\/videos\/clip%20one\/stream$/);
  expect(frameUrl('')).toBeNull();
});
it('lists a video timeline', async () => {
  respond(200, [{ frame_id: 'v/0', timestamp_ms: 0, context: '' }]);
  const frames = await listVideoFrames('v');
  expect(global.fetch.mock.calls[0][0]).toMatch(/\/videos\/v\/frames$/);
  expect(frames).toHaveLength(1);
});
it('snaps to the nearest frame, earlier on ties', () => {
  const frames = [0, 1000, 2000].map((t) => ({ frame_id: `v/${t}`, timestamp_ms: t }));
  expect(nearestFrame(frames, 1400).frame_id).toBe('v/1000');
  expect(nearestFrame(frames, 1500).frame_id).toBe('v/1000');
  expect(nearestFrame(frames, 1501).frame_id).toBe('v/2000');
  expect(nearestFrame(frames, -5).frame_id).toBe('v/0');
  expect(nearestFrame(frames, 99999).frame_id).toBe('v/2000');
  expect(nearestFrame([], 10)).toBeNull();
});
```

`dres.test.js`:

```js
import { connectDres, getDresSession, disconnectDres, listEvaluations, getCurrentTask, submitAnswer } from './dres';
it('drives the session resource', async () => {
  respond(200, { user_id: 'op 1', connected: true });
  await connectDres(' op 1 ');
  expect(global.fetch.mock.calls[0][0]).toMatch(/\/dres\/session\/op%201$/);
  expect(global.fetch.mock.calls[0][1].method).toBe('POST');
  respond(200, { user_id: 'op 1', connected: false });
  await disconnectDres('op 1');
  expect(global.fetch.mock.calls[1][1].method).toBe('DELETE');
  respond(200, { user_id: 'op 1', connected: true });
  expect((await getDresSession('op 1')).connected).toBe(true);
});
it('maps evaluations and the current task to camelCase', async () => {
  respond(200, [{ id: 'e', name: 'VBS', kind: 'SYNC', status: 'ACTIVE',
    task_templates: [{ name: 'k1', task_group: 'KIS', task_type: 'KIS-V', duration: 300 }] }]);
  expect((await listEvaluations('op'))[0].taskTemplates[0]).toEqual({ name: 'k1', taskGroup: 'KIS', taskType: 'KIS-V', duration: 300 });
  respond(200, { evaluation_id: 'e', name: 'k1', task_group: 'KIS', task_type: 'KIS-V', duration: null });
  expect(await getCurrentTask('op')).toEqual({ evaluationId: 'e', name: 'k1', taskGroup: 'KIS', taskType: 'KIS-V', duration: null });
});
it('submits one KIS answer and validates the outcome', async () => {
  respond(200, { state: 'recorded', verdict: 'CORRECT', message: 'DRES recorded the answer' });
  const outcome = await submitAnswer({ userId: 'op', videoId: 'v', timestampMs: 1234, taskName: 'k1' });
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({ user_id: 'op', video_id: 'v', timestamp_ms: 1234, task_name: 'k1' });
  expect(outcome.state).toBe('recorded');
  await expect(submitAnswer({ userId: 'op', videoId: 'v', timestampMs: -1 })).rejects.toThrow(/timestamp/);
  respond(200, { state: 'RECORDED' });
  await expect(submitAnswer({ userId: 'op', videoId: 'v', timestampMs: 1 })).rejects.toThrow(/invalid/);
});
it('requires a user id', async () => {
  await expect(connectDres('  ')).rejects.toThrow('A VBS User ID is required');
});
```

- [ ] **Step 2: Run the tests.** Expected: the new suites fail (modules missing).

- [ ] **Step 3: Implement.**

`client.js`: in `errorMessage`, check `payload?.error?.message` first; in both request functions set `error.code` from `payload?.error?.code ?? payload?.detail?.code`.

`src/api/hypothesis.js`:

```js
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
```

`src/api/retrieval.js`:

```js
/** Multi-event search; the response's snapshot_id keys later /trail/decode calls. */
import { requestJson } from './client';

const wireEvent = (event) => {
  const out = {};
  const text = String(event?.text ?? '').trim();
  if (text) out.text = text;
  if (Array.isArray(event?.referenceImages) && event.referenceImages.length > 0) {
    out.reference_images = event.referenceImages;
  }
  return out;
};

export const searchEvents = async ({ events, topPaths, userId, signal } = {}) => {
  if (!Array.isArray(events) || events.length === 0) throw new Error('At least one event is required');
  const body = { events: events.map(wireEvent) };
  if (Number.isInteger(topPaths) && topPaths > 0) body.top_paths = topPaths;
  const user = String(userId ?? '').trim();
  if (user) body.user_id = user;
  const payload = await requestJson('/search', { method: 'POST', body, signal });
  if (typeof payload?.snapshot_id !== 'string' || !Array.isArray(payload?.paths)) {
    throw new Error('Search server returned an invalid response');
  }
  return payload;
};
```

`src/api/trail.js`:

```js
/** EventTrail re-decoding on an Evidence Snapshot; the request carries the full constraint set. */
import { requestJson } from './client';

export const TRAIL_STATUS_MESSAGES = {
  ok: '',
  contradictory_conditions: 'These constraints contradict each other or the event order.',
  no_indexed_frames: 'No keyframe is left inside the allowed time for some event.',
  no_valid_path: 'No chronological path satisfies these constraints.',
};

const hasRows = (rows) => Array.isArray(rows) && rows.some((row) => row.length > 0);

export const decodeTrail = async ({
  snapshotId, videoId, anchors, exclusions = [], rejectedFrames = [], focusEvent = null, signal,
} = {}) => {
  const body = { snapshot_id: snapshotId, video_id: videoId, anchors };
  if (hasRows(exclusions)) body.exclusions = exclusions;
  if (hasRows(rejectedFrames)) body.rejected_frames = rejectedFrames;
  if (Number.isInteger(focusEvent)) body.focus_event = focusEvent;
  const payload = await requestJson('/trail/decode', { method: 'POST', body, signal });
  if (!(payload?.status in TRAIL_STATUS_MESSAGES) || !Array.isArray(payload?.alternatives)) {
    throw new Error('Trail server returned an invalid response');
  }
  return payload;
};
```

`src/api/media.js`:

```js
/** Keyframe, video-stream and timeline URLs from canonical identity (frame_id = "video_id/timestamp_ms"). */
import { API_BASE_URL, requestJson } from './client';

const STREAM_BASE_URL = (process.env.REACT_APP_STREAM_API_BASE_URL || API_BASE_URL).replace(/\/+$/, '');
const ID_SEPARATOR = '/';

export const frameUrlAt = (videoId, timestampMs) => (
  `${API_BASE_URL}/frames/${encodeURIComponent(videoId)}/${timestampMs}`
);

export const frameUrl = (frameId) => {
  const split = typeof frameId === 'string' ? frameId.lastIndexOf(ID_SEPARATOR) : -1;
  if (split <= 0) return null;
  return frameUrlAt(frameId.slice(0, split), frameId.slice(split + 1));
};

export const streamUrl = (videoId) => `${STREAM_BASE_URL}/videos/${encodeURIComponent(videoId)}/stream`;

export const listVideoFrames = async (videoId, { signal } = {}) => {
  const payload = await requestJson(`/videos/${encodeURIComponent(videoId)}/frames`, { signal });
  if (!Array.isArray(payload)) throw new Error('Timeline server returned an invalid response');
  return payload;
};

/** Frame closest to `timestampMs` in a time-sorted list (earlier one on ties). */
export const nearestFrame = (frames, timestampMs) => {
  if (!Array.isArray(frames) || frames.length === 0) return null;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (frames[mid].timestamp_ms < timestampMs) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && timestampMs - frames[lo - 1].timestamp_ms <= frames[lo].timestamp_ms - timestampMs) {
    return frames[lo - 1];
  }
  return frames[lo];
};
```

`src/api/dres.js`:

```js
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
```

- [ ] **Step 4: Verify.** Tests and build are green.
- [ ] **Step 5: Commit:** `feat(frontend): API clients for the Rust backend (hypothesis, search, trail, media, dres)`.

---

### Task 3: Media slice: keyframes, stream, timeline, manual opener

**Files:**
- Delete: `src/api/keyframes.js`, `src/api/keyframes.test.js`, `src/api/frames.js`, `src/api/frames.test.js`
- Modify:
  - every importer of `keyframeUrl` (`FrameCard`, `ImageModal`, `VideoTimeline`, `EventRail`, `EvidenceInspector`, `HypothesisAlternatives`)
  - `src/features/frames/videoSource.js` and its test
  - `src/features/frames/components/VideoTimeline.jsx` and its test
  - `src/features/frames/components/ImageModal.jsx` and its test
  - `src/features/search-controls/components/ManualVideoOpener.jsx` and its test
  - every `frame_idx` use (`FramesBox` l.50,60,244; `EventRail` l.90,139; `EvidenceInspector` l.66; `HypothesisPathPreview` l.109; `HypothesisAlternatives` l.79,91)

**Interfaces:** consumes `frameUrl`, `frameUrlAt`, `streamUrl`, `listVideoFrames` and `nearestFrame` from Task 2.

- [ ] **Step 1:** Replace `keyframeUrl(frameId)` with `frameUrl(frameId)` everywhere. Where a component guards on a missing id, `frameUrl` returns `null`; render the existing placeholder.
- [ ] **Step 2: `videoSource.js`.** The stream URL is `streamUrl(videoId)`, with no "leaf" translation: in the Rust system `video_id` is the file stem, so ids are served as-is. Delete `displayVideoId`'s prefix stripping, and `normalizeSubmissionFps` if it has no non-test caller. Update the test to expect `/videos/{id}/stream` with no `/api/v1`.
- [ ] **Step 3: `VideoTimeline`.** The hover preview no longer synthesizes `{video}_raw1fps_{sec}` ids. It takes an optional `frames` prop (a timeline list) and shows `frameUrl(nearestFrame(frames, hoverMs)?.frame_id)`, or no preview when `frames` is empty. Adapt the test: pass `frames`, then assert the preview `src` ends with `/frames/v/1000`.
- [ ] **Step 4: `ImageModal`.**
  - On open, load `listVideoFrames(video_id)` once per video, in an effect with `AbortController`; on failure, set `frames = []` and log nothing to the user.
  - Pass `frames` to `VideoTimeline`.
  - Remove `resolveFrameAtTimestamp`. Wherever the modal turned a playback time into a frame (the "Use" handler, l.184-247), use `nearestFrame(frames, currentMs)`. If that returns `null`, disable the action and show the existing error text "No keyframe near this time".
  - Adapt `ImageModal.test.jsx`: mock `../../../api/media` (`listVideoFrames` resolving a 3-frame timeline). Replace every `api/frames` expectation with the snap behaviour.
- [ ] **Step 5: `ManualVideoOpener`.** Remove the resolve call. Validate `video_id` (non-blank) and `timestamp_ms` (non-negative integer), then call `onOpenFrame({ frame: { video_id, timestamp_ms, frame_id: \`${video_id}/${timestamp_ms}\` }, initialTimestampMs: timestamp_ms })`. The modal snaps when the operator uses the frame. Adapt the test accordingly.
- [ ] **Step 6: Remove `frame_idx`.** Delete every read or display of it; keys use `frame_id`. `grep -rn frame_idx src` must be empty.
- [ ] **Step 7: Verify.** Tests and build are green. `grep -rn "keyframeUrl\|resolveFrameAtTimestamp\|raw1fps\|/api/v1/keyframes" src` must be empty.
- [ ] **Step 8: Commit:** `refactor(frontend): keyframes, stream and timeline from canonical ids; drop frame_idx`.

---

### Task 4: Query and search slice: local event editing, `/hypothesis`, `/search`, paths grid

**Files:**
- Create: `src/features/kis/events.js`, `src/features/kis/events.test.js`
- Delete:
  - `src/features/kis/queryHypothesisSession.js` and its test
  - `src/features/kis/feedbackSession.js` and its test
  - `src/features/kis/components/FeedbackThread.jsx` and its test
  - `src/features/kis/components/QueryHypothesisPreview.jsx`, `src/features/kis/components/IntentSummary.jsx`
  - `src/features/kis/session.js` and its test (superseded by `events.js`)
  - `src/api/kis.js` and its test, `src/api/queryHypothesis.js`, `src/api/feedback.js` and its test
- Modify:
  - `src/features/kis/parser.js` and its test: keep only `extractEventPatches`, `E#:` parsing
  - `src/features/kis/components/QueryHypothesisEditor.jsx`, `KisPanel.jsx`, `QueryComposer.jsx`, `EventCard.jsx`, `EventList.jsx`, and their tests
  - `src/features/search/components/SearchWorkspace.jsx` and its test
  - `src/features/frames/components/FramesBox.jsx` and its test, `FrameCard.jsx` and its test
  - `src/features/search-controls/components/ToolBox.jsx` and its test (remove Dense/BM25; Top-K becomes "Top paths")
  - `src/App.jsx` and its test (selection context)

**Interfaces:**
- Consumes: `hypothesize`, `searchEvents` (Task 2), `frameUrl` (Task 3).
- Produces:
  - `events.js`: `createEventsState()`, `fromHypothesis(hypothesis)`, `fromManualDraft(text)`, `applyEventAction(state, action)`, `undoEvents(state)`, `canUndo(state)`, `toSearchEvents(events)`, `readImageFile(file) → Promise<{id, dataUrl}>`, `MAX_UNDO_STEPS`.
  - Selection passed to `onFrameClick` and then the modal: `{ frame: {frame_id, video_id, timestamp_ms, eventText}, query, trailContext: { snapshotId, videoId, path: {video_id, score, frame_ids, timestamps_ms}, events: [text] } }`. This replaces `eventTrailContext` (resultId, kisRevision, searchSessionId).

The event model is `{ id: 'E1', text, images: [{ id, dataUrl }] }`. Ids are local labels for UI keys and are never sent to the server; event order is the array order.

- [ ] **Step 1: Write `events.test.js`:**

```js
import {
  createEventsState, fromHypothesis, fromManualDraft, applyEventAction, undoEvents, canUndo, toSearchEvents, MAX_UNDO_STEPS,
} from './events';

const two = () => fromHypothesis({
  grounded: true,
  events: [{ text: 'a man opens a door', start_char: 0, end_char: 18 }, { text: 'a dog runs', start_char: 25, end_char: 35 }],
});
const texts = (s) => s.events.map((e) => e.text);

it('starts empty and loads a hypothesis', () => {
  expect(createEventsState().events).toEqual([]);
  const s = two();
  expect(s.events.map((e) => e.id)).toEqual(['E1', 'E2']);
  expect(s.grounded).toBe(true);
  expect(canUndo(s)).toBe(false);
});

it('parses manual E#: drafts, else one event', () => {
  expect(texts(fromManualDraft('E1: a cat\nE2: a dog'))).toEqual(['a cat', 'a dog']);
  expect(texts(fromManualDraft('just one scene'))).toEqual(['just one scene']);
  expect(fromManualDraft('just one scene').grounded).toBe(false);
});

it('edits, splits, merges, reorders and adds', () => {
  let s = applyEventAction(two(), { type: 'edit', event_id: 'E2', text: 'a dog sleeps' });
  expect(texts(s)).toEqual(['a man opens a door', 'a dog sleeps']);
  s = applyEventAction(s, { type: 'split', event_id: 'E1', split_at: 5, image_assignments: {} });
  expect(texts(s)).toEqual(['a man', 'opens a door', 'a dog sleeps']);
  s = applyEventAction(s, { type: 'merge', left_event_id: s.events[0].id, right_event_id: s.events[1].id });
  expect(texts(s)).toEqual(['a man opens a door', 'a dog sleeps']);
  s = applyEventAction(s, { type: 'reorder', event_ids: [s.events[1].id, s.events[0].id] });
  expect(texts(s)).toEqual(['a dog sleeps', 'a man opens a door']);
  s = applyEventAction(s, { type: 'add', position: 1, text: 'a car passes' });
  expect(texts(s)).toEqual(['a dog sleeps', 'a car passes', 'a man opens a door']);
  expect(new Set(s.events.map((e) => e.id)).size).toBe(3);
});

it('ignores invalid actions without recording history', () => {
  const s = two();
  [
    { type: 'edit', event_id: 'E9', text: 'x' },
    { type: 'edit', event_id: 'E1', text: '   ' },
    { type: 'split', event_id: 'E1', split_at: 0, image_assignments: {} },
    { type: 'merge', left_event_id: 'E2', right_event_id: 'E1' },
    { type: 'reorder', event_ids: ['E1'] },
    { type: 'add', position: 7, text: 'x' },
    { type: 'nope' },
  ].forEach((action) => expect(applyEventAction(s, action)).toBe(s));
});

it('moves images on split and keeps them on merge', () => {
  let s = applyEventAction(two(), { type: 'attach_image', event_id: 'E1', image: { id: 'img1', dataUrl: 'data:a' } });
  s = applyEventAction(s, { type: 'attach_image', event_id: 'E1', image: { id: 'img2', dataUrl: 'data:b' } });
  s = applyEventAction(s, { type: 'split', event_id: 'E1', split_at: 5, image_assignments: { img2: ['right'] } });
  expect(s.events[0].images.map((i) => i.id)).toEqual(['img1']);
  expect(s.events[1].images.map((i) => i.id)).toEqual(['img2']);
  s = applyEventAction(s, { type: 'merge', left_event_id: s.events[0].id, right_event_id: s.events[1].id });
  expect(s.events[0].images.map((i) => i.id)).toEqual(['img1', 'img2']);
  s = applyEventAction(s, { type: 'detach_image', event_id: s.events[0].id, image_id: 'img1' });
  expect(s.events[0].images.map((i) => i.id)).toEqual(['img2']);
});

it('undoes step by step with bounded history', () => {
  let s = applyEventAction(two(), { type: 'edit', event_id: 'E1', text: 'x' });
  s = applyEventAction(s, { type: 'edit', event_id: 'E1', text: 'y' });
  s = undoEvents(s);
  expect(texts(s)[0]).toBe('x');
  s = undoEvents(undoEvents(s));
  expect(texts(s)[0]).toBe('a man opens a door');
  for (let i = 0; i < MAX_UNDO_STEPS + 5; i += 1) s = applyEventAction(s, { type: 'edit', event_id: 'E1', text: `t${i}` });
  expect(s.history.length).toBe(MAX_UNDO_STEPS);
});

it('builds search events', () => {
  const s = applyEventAction(two(), { type: 'attach_image', event_id: 'E2', image: { id: 'i', dataUrl: 'data:x' } });
  expect(toSearchEvents(s.events)).toEqual([
    { text: 'a man opens a door', referenceImages: [] },
    { text: 'a dog runs', referenceImages: ['data:x'] },
  ]);
});
```

- [ ] **Step 2: Implement `src/features/kis/events.js`:**

```js
/**
 * Editable event list of a KIS query, held entirely in the browser (spec §5.5:
 * hypothesis edits, revisions and undo are frontend state). Pure functions;
 * every successful action pushes the previous events onto a bounded history.
 * Event ids ('E1', 'E2', …) are UI keys only; order is array order.
 */
import { extractEventPatches } from './parser';

export const MAX_UNDO_STEPS = 50;
const EVENT_ID_PREFIX = 'E';
const SIDE_LEFT = 'left';
const SIDE_RIGHT = 'right';

const withIds = (texts) => texts.map((text, index) => ({ id: `${EVENT_ID_PREFIX}${index + 1}`, text, images: [] }));

export const createEventsState = () => ({ events: [], grounded: false, history: [], nextId: 1 });

const fromTexts = (texts, grounded) => ({
  events: withIds(texts), grounded, history: [], nextId: texts.length + 1,
});

export const fromHypothesis = (hypothesis) => fromTexts(
  (hypothesis?.events || []).map((e) => String(e.text || '').trim()).filter(Boolean),
  Boolean(hypothesis?.grounded),
);

/** `E1: … E2: …` drafts become those events; anything else is one event. */
export const fromManualDraft = (text) => {
  const patches = extractEventPatches(text);
  const texts = patches.length > 0 ? patches.map((p) => p.instruction.trim()).filter(Boolean) : [String(text || '').trim()].filter(Boolean);
  return fromTexts(texts, false);
};

const indexOf = (events, id) => events.findIndex((e) => e.id === id);

const commit = (state, events, nextId = state.nextId) => ({
  ...state,
  events,
  nextId,
  history: [...state.history, state.events].slice(-MAX_UNDO_STEPS),
});

const splitImages = (images, assignments) => {
  const left = [];
  const right = [];
  images.forEach((image) => {
    const sides = assignments?.[image.id] || [];
    const toRight = sides.includes(SIDE_RIGHT);
    const toLeft = sides.includes(SIDE_LEFT) || !toRight;
    if (toLeft) left.push(image);
    if (toRight) right.push(image);
  });
  return [left, right];
};

/** Apply one editor action; invalid actions return `state` unchanged (same object). */
export const applyEventAction = (state, action) => {
  const { events } = state;
  switch (action?.type) {
    case 'edit': {
      const i = indexOf(events, action.event_id);
      const text = String(action.text || '').trim();
      if (i < 0 || !text) return state;
      return commit(state, events.map((e, k) => (k === i ? { ...e, text } : e)));
    }
    case 'split': {
      const i = indexOf(events, action.event_id);
      if (i < 0) return state;
      const at = Number(action.split_at);
      const left = events[i].text.slice(0, at).trim();
      const right = events[i].text.slice(at).trim();
      if (!Number.isInteger(at) || !left || !right) return state;
      const [leftImages, rightImages] = splitImages(events[i].images, action.image_assignments);
      const newId = `${EVENT_ID_PREFIX}${state.nextId}`;
      const next = [...events];
      next.splice(i, 1, { ...events[i], text: left, images: leftImages }, { id: newId, text: right, images: rightImages });
      return commit(state, next, state.nextId + 1);
    }
    case 'merge': {
      const i = indexOf(events, action.left_event_id);
      if (i < 0 || events[i + 1]?.id !== action.right_event_id) return state;
      const merged = { ...events[i], text: `${events[i].text} ${events[i + 1].text}`, images: [...events[i].images, ...events[i + 1].images] };
      const next = [...events];
      next.splice(i, 2, merged);
      return commit(state, next);
    }
    case 'reorder': {
      const ids = action.event_ids || [];
      if (ids.length !== events.length || new Set(ids).size !== ids.length) return state;
      const next = ids.map((id) => events.find((e) => e.id === id));
      if (next.some((e) => !e)) return state;
      return commit(state, next);
    }
    case 'add': {
      const text = String(action.text || '').trim();
      if (!text || !Number.isInteger(action.position) || action.position < 0 || action.position > events.length) return state;
      const next = [...events];
      next.splice(action.position, 0, { id: `${EVENT_ID_PREFIX}${state.nextId}`, text, images: [] });
      return commit(state, next, state.nextId + 1);
    }
    case 'attach_image': {
      const i = indexOf(events, action.event_id);
      if (i < 0 || !action.image?.id || !action.image?.dataUrl) return state;
      return commit(state, events.map((e, k) => (k === i ? { ...e, images: [...e.images, action.image] } : e)));
    }
    case 'detach_image': {
      const i = indexOf(events, action.event_id);
      if (i < 0 || !events[i].images.some((img) => img.id === action.image_id)) return state;
      return commit(state, events.map((e, k) => (k === i ? { ...e, images: e.images.filter((img) => img.id !== action.image_id) } : e)));
    }
    default:
      return state;
  }
};

export const canUndo = (state) => state.history.length > 0;

export const undoEvents = (state) => {
  if (!canUndo(state)) return state;
  return { ...state, events: state.history[state.history.length - 1], history: state.history.slice(0, -1) };
};

export const toSearchEvents = (events) => events.map((e) => ({ text: e.text, referenceImages: e.images.map((i) => i.dataUrl) }));

let imageCounter = 0;
/** Read an image file as a data URL for `reference_images`. */
export const readImageFile = (file) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => { imageCounter += 1; resolve({ id: `img-${Date.now()}-${imageCounter}`, dataUrl: String(reader.result) }); };
  reader.onerror = () => reject(new Error('Could not read the image file'));
  reader.readAsDataURL(file);
});
```

`extractEventPatches` returns `[{ event_id, instruction }]` in draft order (verified); `fromManualDraft` uses `instruction`.

- [ ] **Step 3: Components.**
  - **`QueryHypothesisEditor`**:
    - Props become `{ state, onAction, onUndo, onSearch, isSearching, onAttachImage(eventId, file), onRemoveImage(eventId, imageId), disabled }`.
    - Every former `onPreviewAction(action)` calls `onAction(action)` directly; the actions it already builds are exactly those `applyEventAction` accepts.
    - Delete the preview/commit/apply/cancel UI, the `QueryHypothesisPreview` usage, the revision badge and the stale banner.
    - Images render from `image.dataUrl`; split assignments key by `image.id`.
    - Show a small "not grounded (whole query)" note when `state.grounded === false` and there is exactly one event.
  - **`KisPanel`**: drop the feedback, IntentSummary, `queryHypothesisState`, preview/commit and context-selection props, as well as `mode`. Render the composer and, when events exist, the editor.
  - **`QueryComposer`**: drop the parser preview badge for `feedback`/`global_rewrite`. Enter submits the draft. Attaching an image before events exist is disabled.
  - **`EventCard`/`EventList`**: images from `dataUrl`; drop `kisImageAssetUrl`.
  - **`SearchWorkspace`** becomes the orchestrator:
    - `const [eventsState, setEventsState] = useState(createEventsState())`, plus `draft`, `paths`, `snapshotId`, `isHypothesizing`, `isSearching`, `error`, `latencyMs`.
    - **Composer submit:** if the draft contains `E#:` blocks, call `setEventsState(fromManualDraft(draft))`. Otherwise call `hypothesize({query: draft})`, then `setEventsState(fromHypothesis(result))`; on error, fall back to `fromManualDraft(draft)` and show the error.
    - It does **not** auto-search. The operator reviews the events first (spec §1 "the operator edits them before retrieval"). Keep the existing "Search" button and keyboard shortcut to run the search.
    - **Search:** call `searchEvents({ events: toSearchEvents(eventsState.events), topPaths: topK, userId })`, then set `paths` and `snapshotId`, and measure latency with `performance.now()` deltas.
    - **Editor actions:** `setEventsState((s) => applyEventAction(s, action))`, and `undoEvents` for undo. Images go through `readImageFile`, then `attach_image`. Results become stale after an edit; show the existing stale banner when the events differ from those of the last search (compare `toSearchEvents` JSON).
    - **Delete:** all feedback code (state, handlers at 571-760, render), query-hypothesis session code (762-826), `uploadKisImage`, `useDense`/`useBm25` plus their auto-rerun effect, and the `resultType` branches. Keep the layout prefs, chat sidebar resizing and the remaining shortcuts (Ctrl+Alt+B, Ctrl+B, Ctrl+K, Ctrl+N or `n`).
    - **`openCanonicalFrame(path, eventIndex)`** calls `onFrameClick` with the selection shape from Interfaces. `eventText` is `eventsState.events[eventIndex].text`, and `trailContext.events` are the event texts at search time.
  - **`FramesBox`** renders `paths`. Each row is keyed by `${video_id}:${rank}` and shows rank, `video_id`, score and one `FrameCard` per event (`E{i+1}`, `frame_ids[i]`, `timestamps_ms[i]`). Remove the "Explorer"/Undo/Exit buttons from the grid; Task 5 puts trail controls in the modal. Clicking a card calls `onOpenFrame(path, eventIndex)`.
  - **`ToolBox`**: "Top paths" (default `DEFAULT_TOP_PATHS = 20`, the current `topK` default), grid size, task selector and the manual opener.
  - **`App.jsx`**: store the new selection and pass `selection.trailContext` to `ImageModal` as `trailContext`. Leave the existing trail wiring compiling: Task 5 replaces it. If it cannot compile against the new context, wire `eventTrail={undefined}` and note it.
- [ ] **Step 4: Tests.**
  - Rewrite `QueryHypothesisEditor.test.jsx` and `KisPanel.test.jsx` around `onAction` and `onUndo`, with no preview/commit.
  - `SearchWorkspace.test.jsx` mocks `../../../api/hypothesis` and `../../../api/retrieval`. It must cover:
    1. composer submit calls `hypothesize` and renders the editable events without searching;
    2. Search sends `toSearchEvents` with `topPaths` and `userId`;
    3. a hypothesis failure falls back to one event and shows the error;
    4. an `E1:`/`E2:` draft skips `hypothesize`;
    5. an edit after a search shows the stale banner;
    6. clicking a card calls `onFrameClick` with `trailContext.snapshotId` and `path`.
  - Delete the test cases for removed behaviour (feedback, QH sessions, dense/BM25, revisions). Adapt `FramesBox.test.jsx`, `FrameCard.test.jsx` and `ToolBox.test.jsx` to the paths shape.
- [ ] **Step 5: Verify.**
  - Tests and build are green.
  - `grep -rn "searchKis\|queryHypothesis\|feedback\|expected_revision\|kisRevision\|result_id\|useDense\|useBm25" src` must be empty.
  - The words "feedback" inside CSS class names that are still used are acceptable; list any that remain.
- [ ] **Step 6: Commit:** `feat(frontend): local event editing, /hypothesis and /search; paths grid`.

---

### Task 5: EventTrail slice: client-held constraints over `/trail/decode`

**Files:**
- Create: `src/features/event-trail/trailState.js`, `src/features/event-trail/trailState.test.js`
- Rewrite: `src/features/event-trail/hooks/useEventTrail.js` and its test
- Delete: `src/features/event-trail/components/TrailWindowControls.jsx`, `src/api/eventTrail.js`, `src/api/eventTrail.test.js`
- Modify:
  - `EventTrailPanel.jsx` and its test
  - `HypothesisAlternatives.jsx` and its test
  - `HypothesisPathPreview.jsx`, `EventRail.jsx`, `EvidenceInspector.jsx`
  - `src/features/event-trail/index.js`
  - `src/features/frames/components/ImageModal.jsx` and its test
  - `src/App.jsx` and its test

**Interfaces:**
- Consumes: `decodeTrail` and `TRAIL_STATUS_MESSAGES` (Task 2), `nearestFrame` (Task 3), and `trailContext` from Task 4: `{snapshotId, videoId, path, events}`.
- Produces:
  - `trailState.js`:
    - `createTrailState(context)`, `emptyConstraints(eventCount)`
    - `withAnchor(c, i, frameId|null)`, `withRejectedFrame(c, i, frameId)`, `withExclusion(c, i, [s, e])`
    - `trailRequest(state, constraints, focusEvent)`, `accept(state, constraints, result)`, `undoStep(state)`
    - `anchoredEvents(state)`, `rejectedCounts(state)`, `MAX_TRAIL_UNDO`
  - `useEventTrail()` returns:
    - state: `{ context, result, refusal, pending, error, focusedEvent, alternatives, previewAlternative, canUndo, anchored, rejected }`
    - actions: `{ open(context), close(), keep(i), useFrame(i, frameId), useAlternative(i, alt), rejectFrame(i, frameId), rejectAlternative(i, alt), clearAnchor(i), focusEvent(i|null), setPreviewAlternative(alt|null), undo() }`

Semantics (spec §5.4):

| Operator action | New constraints |
|---|---|
| Keep event *i* | `anchors[i] = result.path.frame_ids[i]` |
| Use frame / alternative for *i* | `anchors[i] = frame_id` (alternative: `alt.frame_id`) |
| Reject current frame of *i* | `rejectedFrames[i].push(result.path.frame_ids[i])`; also clear `anchors[i]` if it was that frame |
| Reject alternative of *i* | `exclusions[i].push(alt.exclusion_window)` |
| Clear anchor *i* | `anchors[i] = null` |
| Undo | restore the previous accepted constraints, then re-decode |

Each action builds the next constraints and POSTs them, with `focus_event = focusedEvent`.
- If the response status is `ok`, the new constraints are accepted and pushed to history; `result` and `alternatives` are updated.
- Any other status is a **refusal**: the constraints are not accepted, `result` stays the last valid one, and `refusal = status` is shown with `TRAIL_STATUS_MESSAGES[status]`.
- `focusEvent(i)` re-decodes the current constraints with `focus_event = i`, without a history entry, to fetch alternatives.
- Responses from superseded requests are ignored (generation counter).
- A 404 `unknown_snapshot` sets `error` to "This search expired on the server; search again" and keeps the last result visible.

- [ ] **Step 1: Write `trailState.test.js`:**

```js
import {
  createTrailState, emptyConstraints, withAnchor, withRejectedFrame, withExclusion,
  trailRequest, accept, undoStep, anchoredEvents, rejectedCounts, MAX_TRAIL_UNDO,
} from './trailState';

const context = { snapshotId: 's', videoId: 'v', path: { video_id: 'v', score: 1, frame_ids: ['v/1000', 'v/3000'], timestamps_ms: [1000, 3000] }, events: ['a', 'b'] };
const ok = (frameIds) => ({ status: 'ok', path: { video_id: 'v', score: 1, frame_ids: frameIds, timestamps_ms: [] }, alternatives: [] });

it('starts from the search path with empty constraints', () => {
  const s = createTrailState(context);
  expect(s.constraints).toEqual(emptyConstraints(2));
  expect(s.result.path.frame_ids).toEqual(['v/1000', 'v/3000']);
  expect(s.history).toEqual([]);
});

it('builds constraint rows immutably', () => {
  const c0 = emptyConstraints(2);
  const c1 = withAnchor(c0, 1, 'v/2000');
  const c2 = withRejectedFrame(c1, 0, 'v/1000');
  const c3 = withExclusion(c2, 0, [500, 1500]);
  expect(c0).toEqual(emptyConstraints(2));
  expect(c3).toEqual({ anchors: [null, 'v/2000'], rejectedFrames: [['v/1000'], []], exclusions: [[[500, 1500]], []] });
  expect(withRejectedFrame(withAnchor(c0, 0, 'v/1000'), 0, 'v/1000').anchors[0]).toBeNull();
});

it('maps state to a decode request', () => {
  const s = createTrailState(context);
  expect(trailRequest(s, withAnchor(s.constraints, 0, 'v/1000'), 1)).toEqual({
    snapshotId: 's', videoId: 'v', anchors: ['v/1000', null], exclusions: [[], []], rejectedFrames: [[], []], focusEvent: 1,
  });
});

it('accepts ok results and keeps the last valid state on refusals', () => {
  const s0 = createTrailState(context);
  const c1 = withRejectedFrame(s0.constraints, 0, 'v/1000');
  const s1 = accept(s0, c1, ok(['v/2000', 'v/3000']));
  expect(s1.constraints).toEqual(c1);
  expect(s1.result.path.frame_ids).toEqual(['v/2000', 'v/3000']);
  expect(s1.refusal).toBeNull();
  expect(s1.history).toHaveLength(1);

  const refused = accept(s1, withExclusion(c1, 0, [0, 9999]), { status: 'no_indexed_frames', path: null, alternatives: [] });
  expect(refused.constraints).toEqual(c1);
  expect(refused.result.path.frame_ids).toEqual(['v/2000', 'v/3000']);
  expect(refused.refusal).toBe('no_indexed_frames');
  expect(refused.history).toHaveLength(1);
});

it('undoes to the previous accepted constraints', () => {
  const s0 = createTrailState(context);
  const s1 = accept(s0, withAnchor(s0.constraints, 1, 'v/3000'), ok(['v/1000', 'v/3000']));
  const { state, constraints } = undoStep(s1);
  expect(constraints).toEqual(emptyConstraints(2));
  expect(state.history).toHaveLength(0);
  expect(undoStep(s0)).toBeNull();
});

it('derives anchored and rejected counts', () => {
  const s0 = createTrailState(context);
  const c = withExclusion(withRejectedFrame(withAnchor(s0.constraints, 1, 'v/3000'), 0, 'v/1000'), 0, [1, 2]);
  const s1 = accept(s0, c, ok(['v/2000', 'v/3000']));
  expect([...anchoredEvents(s1)]).toEqual([1]);
  expect(rejectedCounts(s1)).toEqual([2, 0]);
});

it('bounds history', () => {
  let s = createTrailState(context);
  for (let i = 0; i < MAX_TRAIL_UNDO + 3; i += 1) s = accept(s, withAnchor(s.constraints, 0, `v/${i}`), ok(['v/1', 'v/2']));
  expect(s.history).toHaveLength(MAX_TRAIL_UNDO);
});
```

- [ ] **Step 2: Implement `src/features/event-trail/trailState.js`:**

```js
/**
 * EventTrail constraints held in the browser (spec §5.4: the server is
 * stateless; undo is the client dropping the last constraint). Pure functions.
 * Only constraints the server decoded with status "ok" are accepted; a refusal
 * keeps the last valid constraints and path.
 */
export const MAX_TRAIL_UNDO = 50;
const STATUS_OK = 'ok';

export const emptyConstraints = (eventCount) => ({
  anchors: Array(eventCount).fill(null),
  exclusions: Array.from({ length: eventCount }, () => []),
  rejectedFrames: Array.from({ length: eventCount }, () => []),
});

const replaceRow = (rows, i, row) => rows.map((r, k) => (k === i ? row : r));

export const withAnchor = (c, i, frameId) => ({ ...c, anchors: c.anchors.map((a, k) => (k === i ? frameId : a)) });

export const withRejectedFrame = (c, i, frameId) => ({
  ...c,
  anchors: c.anchors.map((a, k) => (k === i && a === frameId ? null : a)),
  rejectedFrames: replaceRow(c.rejectedFrames, i, [...c.rejectedFrames[i], frameId]),
});

export const withExclusion = (c, i, window) => ({ ...c, exclusions: replaceRow(c.exclusions, i, [...c.exclusions[i], window]) });

export const createTrailState = (context) => ({
  context,
  constraints: emptyConstraints(context.path.frame_ids.length),
  history: [],
  result: { status: STATUS_OK, path: context.path, alternatives: [] },
  refusal: null,
});

export const trailRequest = (state, constraints, focusEvent) => ({
  snapshotId: state.context.snapshotId,
  videoId: state.context.videoId,
  anchors: constraints.anchors,
  exclusions: constraints.exclusions,
  rejectedFrames: constraints.rejectedFrames,
  focusEvent: Number.isInteger(focusEvent) ? focusEvent : null,
});

/** Fold a decode result in. Same constraints = a focus refresh (no history entry). */
export const accept = (state, constraints, result) => {
  if (result.status !== STATUS_OK) return { ...state, refusal: result.status };
  const changed = constraints !== state.constraints;
  return {
    ...state,
    constraints,
    result,
    refusal: null,
    history: changed ? [...state.history, state.constraints].slice(-MAX_TRAIL_UNDO) : state.history,
  };
};

/** Previous accepted constraints to re-decode, or null when there is nothing to undo. */
export const undoStep = (state) => {
  if (state.history.length === 0) return null;
  const constraints = state.history[state.history.length - 1];
  return { state: { ...state, history: state.history.slice(0, -1), constraints, refusal: null }, constraints };
};

export const anchoredEvents = (state) => new Set(
  state.constraints.anchors.map((a, i) => (a ? i : -1)).filter((i) => i >= 0),
);

export const rejectedCounts = (state) => state.constraints.rejectedFrames.map(
  (row, i) => row.length + state.constraints.exclusions[i].length,
);
```

Note on undo: after `undoStep`, the hook must re-decode `constraints` and then apply the result **without** pushing history. To do that, set `state.constraints = constraints` before calling `accept`, so `changed === false`. `undoStep` already sets it.

- [ ] **Step 3: Rewrite `useEventTrail.js`** over `trailState`, keeping it small:
  - Hold `state` (`null` when closed), plus `pending`, `error`, `focusedEvent` and `previewAlternative`.
  - Keep a `generationRef` and `abortRef`.
  - `run(nextConstraints, focus)` aborts any in-flight request, then calls `decodeTrail(trailRequest(...))`. If the generation still matches, it calls `setState((s) => accept(s, nextConstraints, result))`; on `ok` it also stores `result.alternatives`.
  - `open(context)` sets `createTrailState(context)` and does not call the server until the first action.
  - Implement each action in the semantics table on top of `run`.
  - Write the hook test with `jest.mock('../../../api/trail')` and `renderHook`. Cover:
    1. `open`, then Keep, sends `anchors[i] = path.frame_ids[i]`;
    2. a refusal leaves `result` unchanged and sets `refusal`;
    3. `focusEvent` populates `alternatives` without a history entry;
    4. `undo` re-decodes the previous constraints;
    5. a stale response is ignored;
    6. `unknown_snapshot` sets the expiry message.
- [ ] **Step 4: Components.**
  - **`EventTrailPanel`**:
    - Show events from `context.events`, with the current frame and timestamp from `result.path`, an anchored marker from `anchored`, and rejected counts.
    - Per-event buttons Keep, Reject, Clear (when anchored) and Alternatives (calls `focusEvent`), plus global Undo (`canUndo`).
    - Show the refusal banner `TRAIL_STATUS_MESSAGES[refusal]` and the error banner.
    - Remove `trail_revision`, `kis_revision`, the stale banner, transition/diffs, window controls, `last_valid_path` and `submission_selection`.
  - **`HypothesisAlternatives`**: lists `alternatives` with `frameUrl(alt.frame_id)`, time and score, plus a "current" badge when `alt.is_current`. Buttons: Use (`useAlternative(i, alt)`), Reject (`rejectAlternative(i, alt)`), and hover to preview (`setPreviewAlternative`). Key by `alt.frame_id`.
  - **`HypothesisPathPreview`**: renders `previewAlternative.path` (`frame_ids` and `timestamps_ms`).
  - **`EventRail`, `EvidenceInspector`**: consume `result.path` (parallel arrays) and event index *i*; synthesize labels `E{i+1}`; drop the diff-based before/after.
  - **`ImageModal`**:
    - The `eventTrail` prop becomes `{ ...useEventTrail(), context }`. Opening the trail panel calls `open(trailContext)` when no trail is open for this `snapshotId`/`videoId`.
    - "Use this frame" for the focused event calls `nearestFrame(frames, currentMs)` (Task 3), then `useFrame(i, frame.frame_id)`.
    - Submit-from-trail uses `result.path.timestamps_ms[i]`.
    - Remove the window handlers.
  - **`App.jsx`**: one `useEventTrail()`. Close the trail when the modal closes or the selection's `snapshotId`/`videoId` changes. Remove `eventTrailAnnotations`, `eventTrailSelectionKey`, `activeQueryRevision` and the old `open` wrappers.
- [ ] **Step 5: Tests.** Adapt `EventTrailPanel.test.jsx`, `HypothesisAlternatives.test.jsx`, `ImageModal.test.jsx` and `App.test.jsx` to the new hook and shapes. `App.test.jsx` drives one full loop: search, open card, Reject E1, assert the `decodeTrail` request, then assert the new frame is shown.
- [ ] **Step 6: Verify.** Tests and build are green. `grep -rn "trail_revision\|session_id\|actOnEventTrail\|openEventTrail\|TrailWindow\|exhausted" src` must be empty.
- [ ] **Step 7: Commit:** `feat(frontend): EventTrail as client-held constraints over /trail/decode`.

---

### Task 6: DRES and health slice; final client cleanup

**Files:**
- Delete:
  - `src/api/vbs.js` and its test, `src/api/submissions.js` and its test
  - `src/features/submission/answerFormat.js`
  - `src/features/vbs/taskFamily.js` and its test
  - `src/features/vbs/components/VbsTaskSelector.jsx` and its test (replaced by a read-only current-task display)
- Modify:
  - `src/features/vbs/contexts/VbsSessionContext.jsx` and its test
  - `src/features/vbs/components/VbsUserControl.jsx` and its test
  - `src/features/submission/hooks/useDirectSubmission.js`, `SubmissionDialog.jsx`, `src/features/submission/index.js`
  - `ToolBox.jsx` and its test
  - `src/features/health/hooks/useHealthCheck.js` and its test, `HealthBadge.jsx`
  - `src/api/health.js` and its test
  - `src/api/client.js` and its test
  - `frontend/.env.example`

**Interfaces:** consumes `dres.js` from Task 2. The context value becomes `{ draftUserId, setDraftUserId, connectedUserId, connectionState, error, currentTask, refreshTask, connect, disconnect, invalidateSession }`.

- [ ] **Step 1: `VbsSessionContext`.**
  - `connect`: `connectDres(draft)`, then on success store `hcmai_user_id` and load `refreshTask()`.
  - Restore on mount with `getDresSession`.
  - `disconnect`: `disconnectDres`.
  - `refreshTask`: `getCurrentTask(connectedUserId)` gives `currentTask`; on error, `currentTask = null` with the error message (e.g. `no_active_task`).
  - Remove `evaluations`, `selectedTask`, `dresLogStatus` and the `DRES_LOG_STATUS_EVENT` listener.
- [ ] **Step 2: `VbsUserControl`**: drop the log-status badge.
- [ ] **Step 3: `ToolBox`**: replace `VbsTaskSelector` with a read-only line "Task: {name} ({taskGroup}/{taskType})" and a refresh button wired to `refreshTask`, or "No active task".
- [ ] **Step 4: `useDirectSubmission`.**
  - `open({video_id, timestamp_ms})` fills the dialog with those values and `currentTask`; it no longer looks up a task scope.
  - `submit` calls `submitAnswer({ userId, videoId, timestampMs, taskName: currentTask?.name })`.
  - Show the outcome by state: `recorded` shows the verdict; `not_recorded` shows the message, and `reason === 'auth_rejected'` calls `invalidateSession`; `unknown` shows the message plus "check DRES before resubmitting".
  - Map a 409 `task_changed` error to "DRES moved to another task: refresh and check before submitting".
- [ ] **Step 5: `SubmissionDialog`.**
  - Two fields: video id (read-only when it comes from a frame) and `timestamp_ms` (editable integer).
  - Shows the current task name.
  - Submit is disabled while submitting or when `timestamp_ms` is invalid.
- [ ] **Step 6: Health.**
  - `getHealth` reads `/health`. Healthy means `status === 'ok'`.
  - The badge shows `collection`, `videos` and whether DRES is configured; remove `ready`/`total_frames`.
- [ ] **Step 7: `client.js` cleanup.**
  - Remove the `{detail}` parsing, the `X-DRES-Log-Status` handling, `DRES_LOG_STATUS_EVENT`, `requestFormData` and `resolveApiUrl` (if no importer remains).
  - Keep `API_BASE_URL` resolution (env, then the deployment host rule, then `http://127.0.0.1:8000`).
  - Update `client.test.js` accordingly.
- [ ] **Step 8: `frontend/.env.example`.**

```
REACT_APP_API_BASE_URL=http://127.0.0.1:8000
# Optional: serve video streams from another origin (defaults to REACT_APP_API_BASE_URL)
REACT_APP_STREAM_API_BASE_URL=
WDS_SOCKET_PORT=0
```

- [ ] **Step 9: Tests.**
  - Adapt `VbsSessionContext.test.jsx` (mock `../../../api/dres`) and `VbsUserControl.test.jsx`.
  - Add a `useDirectSubmission` test covering: `recorded` with a verdict, `auth_rejected` invalidates the session, `unknown`, and 409 `task_changed`.
  - Adapt `useHealthCheck.test.js` and `api/health.test.js` to the new shape.
- [ ] **Step 10: Verify.**
  - Tests and build are green.
  - `grep -rn "/api/v1\|task_scope_key\|X-DRES-Log-Status\|detail\b" src` must be empty, apart from unrelated uses of the word "detail" in UI copy; list them.
  - `grep -rn "requestFormData\|getVbsEvaluations\|submitDresAnswer" src` must be empty.
- [ ] **Step 11: Commit:** `feat(frontend): DRES sessions, current task and KIS submit on /dres and /submit; new health`.

---

### Task 7: Delete the Python codebase; README; end-to-end check

**Files:**
- Delete (`git rm -r`): `src/hcmai/`, `llm/`, `configs/`, `pyproject.toml`, `pyrightconfig.json`. Also `serving.sh` and `uv.lock` **only if** `git ls-files` still lists them.
- Keep: `tests/fixtures/gen_plan{2,3}_fixtures.py` (historical generators of the golden fixtures; add a header line saying the Python reference was deleted at this commit, and give its hash).
- Modify:
  - `.env.example`: remove all `HCMAI_*`, `SOCKETAPP_*`, `DES_*` and `HCMAI_MINICHALLENGE_*` lines; keep the `shi` section.
  - `README.md`: rewrite with the `documenter` skill.
  - `AGENTS.md`: only if it still mentions Python run commands.
  - `docs/specs/2026-12-rust-rewrite.md` §11: mark step 4 done.
- Do not touch `.gitignore` (the user has local edits) or `paper/`.

- [ ] **Step 1: Check nothing outside Python imports Python.**

```bash
grep -rn "hcmai\|from llm\|import llm" --include=*.rs --include=*.js --include=*.jsx --include=*.toml --include=*.json --include=*.md . \
  | grep -v "node_modules\|frontend/build\|^./src/hcmai\|^./llm\|^./paper\|docs/superpowers\|docs/specs\|tests/fixtures"
```

Expected: no code references. Notes in `hcmai_user_id` (the localStorage key) are fine; leave the key unchanged so operators keep their saved id.

- [ ] **Step 2: Delete** the files with `git rm -r` (orchestrator) and edit `.env.example`.
- [ ] **Step 3: README.** Use the `documenter` skill. Cover:
  - what SHI is (KIS, multi-event, Query Hypothesis, EventTrail);
  - prerequisites (Rust, ffmpeg, Node, OpenAI-compatible model servers);
  - `shi.toml` and `.env`;
  - `shi ingest all --collection X --videos dir/`;
  - `shi serve --collection X`;
  - `cd frontend && npm install && npm start`;
  - tests: `cargo test` plus the frontend test command, and the ignored e2e tests with their env vars;
  - the repository layout from AGENTS.md §2.

  No Python, no AVS/TRAKE/VQA claims, no HCMAI dataset paths.
- [ ] **Step 4: Spec §11.** Step 4 is done (4a API + DRES, 4b frontend prune + Python deleted).
- [ ] **Step 5: Final verification**, one at a time:

```bash
systemd-run --user --scope -q -p MemoryMax=8G cargo test
systemd-run --user --scope -q -p MemoryMax=8G cargo clippy --all-targets -- -D warnings
cargo fmt --check
cd frontend && CI=true systemd-run --user --scope -q -p MemoryMax=6G npx react-scripts test --watchAll=false
cd frontend && systemd-run --user --scope -q -p MemoryMax=6G npm run build
```

- [ ] **Step 6: Manual smoke** (orchestrator, with the `run` skill or a browser):
  - `shi serve --collection empty --bind 127.0.0.1:8000` with `artifacts_root` in `/tmp`, and `npm start`.
  - The UI loads, the health badge shows the collection, and composer submit returns one fallback event (no LLM configured).
  - Search shows the server's error banner (no model servers), not a crash.
  - If a real ingested collection and model servers are available, run one full search → trail → submit (DRES optional) and record the result.
- [ ] **Step 7: Commit** (orchestrator): `chore: delete the Python codebase; README for the Rust system`.

---

## Frontend map (exploration summary, 2026-12-10)

Line numbers are from commit `a121bb2` and drift as tasks edit files; re-check before editing.

- **`App.jsx` (308):** `VbsSessionProvider` → `AppShell`.
  - Holds `useHealthCheck`, `useEventTrail` and `useDirectSubmission`.
  - Holds the AVS override (l.48-70), the trail annotations (l.72) and the shortcuts (l.108-147).
  - Renders `AppHeader`, `SearchWorkspace`, `ImageModal` (with the inline trail object, l.226-261), `SubmissionDialog` and `ApiDocsModal`.
- **`SearchWorkspace.jsx` (1812):**
  - Imports: 1-63
  - KIS state: 116-127
  - Filter state: 128-145
  - AVS state: 149-214
  - Layout prefs: 216-386
  - Filter: 388-469
  - `openCanonicalFrame`: 471-492
  - AVS handlers: 494-569
  - Feedback: 571-760
  - QH preview/commit/undo: 762-826
  - Images: 828-858
  - `submit`: 860-1152
  - Auto-rerun: 1159-1168
  - New search: 1170-1190
  - Shortcuts: 1192-1349
  - AVS render: 1353-1432
  - KIS results: 1442-1511
  - Filter form: 1523-1648
  - Options/ToolBox: 1650-1724
  - Chat/KisPanel: 1727-1808
- **`ImageModal.jsx` (772):**
  - Props: 15-27
  - Video state: 28-132
  - Trail events: 134-182
  - Trail handlers: 184-247
  - Direct submit: 249-281
  - Player keyboard: 283-442
  - Viewer: 444-631
  - Inspector and `EventTrailPanel`: 633-745
  - `EventRail`: 747-765
- **Dead code before Task 1:** `features/vim`, `features/alignment`, `api/search.js#searchFramesByImage`, `styles/vim.css` (not imported), `FilterWorkspace`/`FilterForm` (not mounted).
- **Testing pattern:** `jest.mock('<api module>')` in components; `global.fetch = jest.fn()` in API tests; `setupTests.js` loads jest-dom and stubs media and canvas.
- **Styles to delete:** `avs.css`, `filter.css`, `docs.css`, `vim.css`. To trim: alignment rules in `frame-interactions.css` and `modal-inspector.css`, and `vbs-qa` in `controls.css`.

## Self-review notes

- **Spec coverage:**
  - §2 server state: snapshots only; hypothesis edits and undo and trail history live in the frontend (Tasks 4, 5).
  - §5.4: refusals keep the last valid state; Reject on a frame or an alternative window (Task 5).
  - §5.5: stateless hypothesis plus local edits (Task 4).
  - §6: every route consumed (Tasks 2–6).
  - §11 step 4: deletions (Task 7).
- **Decisions to confirm in review:**
  1. No auto-search after the hypothesis: the operator reviews the events first.
  2. The task selector becomes a read-only current-task display, because `/submit` always targets DRES's current task.
  3. Video ids are served as-is (no "leaf" prefix stripping).
  4. The `hcmai_user_id` localStorage key is kept, so operators' saved ids survive.
- **Risk:** Tasks 4 and 5 are the largest (`SearchWorkspace`, `ImageModal`). If a task's diff grows unreviewable, the executor should stop after the pure module and its tests, and report.
