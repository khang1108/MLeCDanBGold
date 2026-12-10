# Spec: Rust rewrite of the SHI retrieval system

- Status: approved design (Q&A session, 2026-12-09)
- Replaces: `src/hcmai/`, `offline/`, `llm/`, `configs/`, `pyproject.toml`
- Keeps: `frontend/` (adapted to the new API), `paper/` (untouched)

---

## 1. Goal

Rebuild the system described in the SHI paper (`paper/sections/`) as one small,
readable Rust program, and delete the Python codebase as each part is replaced.

The current Python code (~38.8k lines) has drifted far beyond what a VBS
challenge-workshop system needs. Phase 1 reproduces **exactly what the paper
describes**. Phase 2 (later, separate specs) optimizes for winning, with
baselines and measurements.

### In scope (phase 1)

- Multi-event KIS (single-event KIS is the N=1 case of the same path).
- Pre-retrieval **Query Hypothesis**: LLM event decomposition with verbatim
  grounding and single-event fallback.
- Multimodal event scoring: SigLIP2 visual, BGE-M3 dense FrameContext and ASR,
  BM25 FrameContext and ASR, optional per-event reference images.
- Quantile calibration, text-routed reliability fusion into `S[v,e,f]`.
- Chronological DP decoder with gap penalty.
- In-memory **Evidence Snapshot** and post-retrieval **EventTrail**
  (Keep / Use / Reject, alternatives via `C_e(f) = P_e(f) + Q_e(f) - S[v,e,f]`).
- DRES submission and result logging.
- Offline ingestion starting from a plain `videos/` directory.

### Out of scope (deleted, not ported)

AVS, TRAKE, feedback, `kis/resolution`, `socketapp`, `translation`, OCR,
Objects, observability package, motion-graph decoder, ablation framework,
custom gRPC/model gateway (`llm/`), DRES admin endpoints, any HCMAI/BTC-specific
ingestion (`frame_idx`, BTC keyframes, BTC objects).

The concrete VBS dataset layout (V3C, MVK, GynSurg…) gets its own spec later.
For this spec the input is simply a directory of video files.

---

## 2. Architecture overview

```text
                    OFFLINE  (shi ingest …)
videos/ ──ffmpeg──► keyframes/*.jpg ──VLM──► raw/captions.jsonl
   │                                              │
   └──ffmpeg audio──► ASR endpoint ──► raw/asr.jsonl
                                                  │
              embeddings endpoint (SigLIP2, BGE-M3)
                                                  ▼
                                     lance/ tables: frames, asr
                                     (vectors + FTS + scalar indexes)

                    ONLINE  (shi serve)
query ─► /hypothesis (LLM, grounding) ─► events (frontend edits)
events ─► /search
           tier 1: per event × channel top-K (ANN / BM25) ─► candidate videos
           tier 2: exact S[v,e,f] over every frame of each candidate video
                   calibrate ─► fuse ─► DP decode ─► rank videos
           ─► Evidence Snapshot (RAM, LRU) + ranked paths
/trail/decode (snapshot, constraints) ─► re-decoded path + alternatives
/submit ─► DRES
```

### Decisions

| Area | Decision |
|---|---|
| Language / layout | One crate `shi`, one binary with subcommands. No workspace split. |
| HTTP server | `axum` + `tokio`. |
| Model inference | Never in Rust. Separately hosted models reached via **OpenAI-compatible** HTTP APIs: `/v1/chat/completions`, `/v1/embeddings`, `/v1/audio/transcriptions`. No provider abstraction; Anthropic Messages only added if ever needed. |
| Storage / search | **LanceDB embedded** (`lancedb = "=0.42.1"`, pinned exactly). Vectors, BM25 full-text search, scalar filters, and tier-2 vector reads all come from Lance. No Elasticsearch, no FAISS, no C++, no docker. |
| Raw artifacts | JSONL, append-only, resumable. Source of truth for expensive steps. |
| Server state | Only Evidence Snapshots in RAM (bounded LRU). Hypothesis revisions, undo, and trail history live in the frontend. |
| Configuration | `shi.toml` (+ secrets from env / `.env`). |
| Frontend | Keep `frontend/` (React). Adapt it to the new API; no backward compatibility with the 12 old routers. |

---

## 3. Canonical identity

| Field | Meaning |
|---|---|
| `video_id` | File stem of the source video. Travels with every piece of evidence. |
| `timestamp_ms` | Presentation time of the keyframe in the source video, taken from ffmpeg's reported PTS, **never** re-derived from keyframe order × interval. Together with `video_id` this is the DRES submission coordinate. |
| `frame_id` | Internal join key, deterministic: `"{video_id}/{timestamp_ms}"`. |
| `segment_id` | ASR segment key: `"{video_id}/{start_ms}-{end_ms}"`. |

Invariants: no component (scorer, fusion, model output, LLM) may create or
rewrite identity; array positions never become identity; Lance row order is
never relied upon; tier 2 always carries `frame_id` and `timestamp_ms` alongside
every score row.

`frame_idx` is removed.

---

## 4. Offline pipeline (`shi ingest`)

```text
shi ingest keyframes --collection <name> --videos <dir>
shi ingest asr       --collection <name>
shi ingest caption   --collection <name>
shi ingest embed     --collection <name>
shi ingest index     --collection <name>     # (re)build Lance indexes
shi ingest all       --collection <name> --videos <dir>
```

Every step is idempotent and resumable: it reads what already exists and skips
completed ids. Every step records its model, endpoint, prompt, and parameters in
`manifest.json`.

### 4.1 Artifact layout

```text
artifacts/<collection>/
  manifest.json                       # per-step model/endpoint/params/time
  keyframes/<video_id>/<timestamp_ms>.jpg
  raw/videos.jsonl                    # video_id, path, duration_ms
  raw/frames.jsonl                    # frame_id, video_id, timestamp_ms, image_path
  raw/captions.jsonl                  # frame_id, text   (FrameContext)
  raw/asr.jsonl                       # segment_id, video_id, start_ms, end_ms, text
  lance/                              # built by `embed` + `index`; rebuildable
    frames.lance
    asr.lance
```

`raw/` is the source of truth. Losing `lance/` costs embedding calls only, never
captioning or ASR GPU time.

### 4.2 Keyframes

- `ffmpeg` invoked as a subprocess (no FFI bindings).
- Uniform sampling every `DEFAULT_KEYFRAME_INTERVAL_MS` (1000 ms).
- `timestamp_ms` parsed from ffmpeg frame PTS output (e.g. `showinfo`), not
  computed from the output index.
- Videos processed in parallel, bounded by `DEFAULT_FFMPEG_JOBS`.
- Shot/scene-based extraction is a phase-2 experiment.

### 4.3 ASR

- `ffmpeg` extracts mono 16 kHz audio per video.
- POST to `/v1/audio/transcriptions` with `response_format=verbose_json` and use
  segment-level timestamps.
- No VAD, no diarization.
- ASR remains segment-native timeline evidence; a video with no speech produces
  zero segments and is recorded as *evaluated, empty* in the manifest (distinct
  from *not evaluated*).

### 4.4 FrameContext (caption)

- One `/v1/chat/completions` call per keyframe, image attached as a base64 data
  URI, prompt from config. Model: Qwen3-VL (configured endpoint).
- The returned description **is** FrameContext. No OCR/Object fusion step.
- Results appended to `raw/captions.jsonl` as they arrive.

### 4.5 Embeddings

- `/v1/embeddings` for text (BGE-M3, SigLIP2 text tower) and images (SigLIP2
  image tower, input as base64 data URI). One configured endpoint per model.
- Vectors L2-normalized in Rust regardless of server behavior.
- Written batch-by-batch directly into Lance (`table.add`). Resume by reading the
  `frame_id`s / `segment_id`s already present.
- Stored as `FixedSizeList<Float32>` in phase 1. Half precision (f16) is a
  measured phase-2 optimization. Vector dimensions are taken from the first
  embedding batch, never hard-coded (the current config uses SigLIP2 *base*,
  768-d).
- The FrameContext prompt is ported verbatim from
  `offline/enrichment/caption/adapter.py` (`_QWEN_VL_PROMPT`, `max_tokens=128`,
  `temperature=0.0`).

### 4.6 Lance tables

`frames`:

| Column | Type | Index |
|---|---|---|
| `frame_id` | string | scalar (BTREE) |
| `video_id` | string | scalar (BITMAP/BTREE) — tier-2 filter |
| `timestamp_ms` | int64 | — |
| `image_path` | string | — |
| `context` | string | FTS (BM25) |
| `vis` | vector[SigLIP2 dim, f32] | `IVF_HNSW_SQ` |
| `ctx_vec` | vector[BGE-M3 dim, f32] | `IVF_HNSW_SQ` |

`asr`:

| Column | Type | Index |
|---|---|---|
| `segment_id` | string | scalar |
| `video_id` | string | scalar |
| `start_ms`, `end_ms` | int64 | — |
| `text` | string | FTS (BM25) |
| `text_vec` | vector[BGE-M3 dim] | `IVF_HNSW_SQ` |

Index type and parameters (`num_partitions`, `nprobes`, `ef`, …) are
`DEFAULT_…` constants in `store/`, overridable by config. Below
`DEFAULT_ANN_MIN_ROWS` (100 000) rows no ANN index is built and Lance does an
exact scan (used for tests and debugging).

### 4.7 Concurrency and retries

Model-server steps run async with a `tokio::sync::Semaphore` bounded by
`DEFAULT_<STEP>_CONCURRENCY`; HTTP failures retry with exponential backoff up to
`DEFAULT_HTTP_MAX_ATTEMPTS`. Ingest is the only place that needs concurrency.

---

## 5. Online retrieval (`shi serve`)

### 5.1 Tier 1 — candidate videos

For each event `e` and each channel:

| Channel | Query | Lance call |
|---|---|---|
| visual | SigLIP2 text embedding of event text | ANN on `frames.vis` |
| context dense | BGE-M3 embedding of event text | ANN on `frames.ctx_vec` |
| context BM25 | event text | FTS on `frames.context` |
| ASR dense | BGE-M3 embedding of event text | ANN on `asr.text_vec` |
| ASR BM25 | event text | FTS on `asr.text` |
| reference image (optional) | SigLIP2 image embedding | ANN on `frames.vis` |

Take top `DEFAULT_TIER1_TOP_K` hits per (event, channel), map hits to
`video_id`, and merge videos into one candidate list using reciprocal rank
fusion (`DEFAULT_TIER1_RRF_K` = 60) over the per-(event, channel) video
rankings. Keep at most `DEFAULT_MAX_CANDIDATE_VIDEOS`.

Values (**PROPOSED**, chosen in Plan 2, to be measured in step 5):
`DEFAULT_TIER1_TOP_K` = 100, `DEFAULT_MAX_CANDIDATE_VIDEOS` = 50.

> **PROPOSED**: the Python system scored the full corpus; two-tier retrieval is
> new. Videos missed by tier 1 can only be recovered by revising the Query
> Hypothesis (consistent with the paper's EventTrail limitation). Tier-1 recall
> must be measured once `shi eval` exists.

### 5.2 Tier 2 — exact `S[v,e,f]`

For the candidate videos, read **all** frames (and ASR segments) with
`where video_id IN (...)` and compute, per component, a raw score matrix
`[event_count, frame_count]`:

- dense visual / context / reference-image: dot product of event vector with
  every frame vector of the candidate videos;
- BM25 context: FTS restricted to candidate videos; frames without a hit get the
  component's *no-match* value, not "not evaluated";
- ASR dense / BM25: segment scores projected to frames by temporal overlap,
  bounded by `DEFAULT_ASR_PROJECTION_MAX_GAP_MS` (5000 ms).

All candidate videos' frames are concatenated (sorted by `video_id`, then
`timestamp_ms`) into one column space before calibration, so quantiles and
reliability are computed over the whole candidate pool (**PROPOSED**: Python
used the full corpus as the pool).

Then, ported as-is from Python (see §7):

1. robust quantile calibration + contrast reliability per component and event;
2. text-routed reliability-weighted fusion into `S[v,e,f]` (OCR/title routes
   removed because those components no longer exist);
3. DP decode per video: one frame per event, chronological, maximizing
   `Σ_e S[v,e,f_e] − λ Σ_{e>1} (t_{f_e} − t_{f_{e−1}})`, `λ = 1e-5` per ms;
4. rank videos by decoded path score.

### 5.3 Evidence Snapshot

Created by `/search`, stored in `HashMap<SnapshotId, Snapshot>` with LRU
eviction (`DEFAULT_MAX_SNAPSHOTS` = 64). Contains, per candidate video: frame
ids, timestamps, the fused `S` matrix, per-component calibrated scores (for the
UI/debug), decoded path, and the parameters used. Lost on restart by design.

### 5.4 EventTrail

Stateless re-decode on a snapshot. Each `/trail/decode` request carries the full
constraint set:

- `anchors`: `{event_index → frame_id}` (Keep / Use);
- `exclusions`: `{event_index → [ [start_ms, end_ms], … ]}` (Reject);
- `focus_event`: optional event index to compute alternatives for.

The server re-runs the constrained DP, refuses constraint sets that violate
chronological order (returns an error, client keeps last valid state), and for
the focus event ranks frames by `C_e(f) = P_e(f) + Q_e(f) − S[v,e,f]`, keeps up to
`K_alt = 4` alternatives separated by at least `Δ_alt = 5000 ms`, each with an
adaptive exclusion window bounded by neighbours and `r_max = 8000 ms`.
Undo is the frontend dropping the last constraint and calling again.

Statuses: `ok`, `contradictory_conditions` (also returned when anchored events
`i < j` sit on frames `p_j − p_i < j − i`, or when an interval is malformed),
`no_indexed_frames`, `no_valid_path`; any status other than `ok` is a refusal.
Reject on a single frame excludes its rejection cell — from just after the
midpoint to the previous distinct timestamp to the midpoint with the next
(`trail::rejection_cell`); Reject on an alternative excludes its
`exclusion_window`.

### 5.5 Query Hypothesis

`/hypothesis` calls the LLM (`/v1/chat/completions`, JSON output) to propose an
ordered event list. Each event must be a verbatim fragment of the query; the
server verifies fragments against the source text and falls back to a single
event equal to the whole query when grounding fails. Stateless: edits (split,
merge, reorder, rewrite, reference images), previews, revisions and undo are
frontend state.

`grounded` is true only for verified LLM fragments; offsets are Unicode code
points. `[models.llm]` is optional — without it the whole-query fallback is
returned. Not ported: query-language detection and the scoped/global rewrite
prompts.

---

## 6. HTTP API

All JSON. Errors: `{ "error": { "code": "...", "message": "..." } }`.

Served by `shi serve --collection X` (axum; `[serve]` sets `bind`,
`cors_origins`, `max_body_bytes`). Final contract (plan 4a):

| Method & path | Request → response |
|---|---|
| `GET /health` | → `{ status, collection, videos, snapshots, dres }` |
| `POST /hypothesis` | `{ query }` → `{ events: [{ text, start_char, end_char }], grounded }` (offsets in code points) |
| `POST /search` | `{ events: [{ text?, reference_images?: [base64 or data URL] }], top_paths?, user_id? }` → `{ snapshot_id, paths: [{ video_id, score, frame_ids, timestamps_ms }] }` |
| `POST /trail/decode` | `{ snapshot_id, video_id, anchors: [frame_id or null], exclusions?: [[[start_ms, end_ms]]], rejected_frames?: [[frame_id]], focus_event? }` → `{ status, path or null, alternatives: [{ frame_id, timestamp_ms, exclusion_window, score, is_current, path }] }` |
| `GET /frames/{video_id}/{timestamp_ms}` | keyframe JPEG (the URL is `/frames/` + `frame_id`) |
| `GET/HEAD /videos/{video_id}/stream` | source video with HTTP Range / conditional requests |
| `GET /videos/{video_id}/frames` | `[{ frame_id, timestamp_ms, context }]`, the video's keyframe timeline |
| `GET/POST/DELETE /dres/session/{user_id}` | status / connect / disconnect → `{ user_id, connected }` |
| `GET /dres/evaluations/{user_id}` | evaluations visible to the operator |
| `GET /dres/task/{user_id}` | `{ evaluation_id, name, task_group, task_type, duration }` |
| `POST /submit` | `{ user_id, video_id, timestamp_ms, task_name? }` → `{ state: recorded \| not_recorded \| unknown, verdict?, reason?, message }` |

- Trail refusals are HTTP 200 with a non-`ok` `status` (§5.4); `rejected_frames`
  are expanded server-side to rejection cells and appended to `exclusions`.
- Error codes: `empty_query`, `invalid_events`, `invalid_image`,
  `event_count`, `unknown_frame`, `invalid_trail`, `invalid_answer`,
  `dres_rejected`, `unknown_video` (422); `unknown_snapshot`, `unknown_frame`,
  `unknown_video` (404); `not_connected`, `dres_unauthorized` (401);
  `unknown_user` (403); `task_changed` (409); `model_unavailable`,
  `dres_unavailable` (502); `dres_not_configured`, `no_active_task`,
  `evaluation_selection` (503); `search_failed`, `store_failed`, `dres_config` (500).

### DRES

Client for DRES API v2 (`src/dres.rs`), client-side operations only: `login`,
`client/evaluation/list`, `client/evaluation/currentTask/{id}`,
`submit/{evaluationId}` (KIS: `mediaItemName = video_id` minus
`media_id_prefix_to_strip`, `start = end = timestamp_ms`),
`log/result/{evaluationId}`. Behavioral reference: `src/hcmai/vbs/` (deleted in 4b).

- Several operators share one server: `SHI_DRES_USERS_JSON =
  {user_id: {username, password}}` in env; one cached session token per
  `user_id`. Non-secret settings in `[dres]` (`base_url`, `timeout_ms`,
  `evaluation_id` — else the single ACTIVE evaluation — `media_id_prefix_to_strip`).
- Passwords and session tokens never appear in errors, logs or responses.
- A submission is never retried; reads retry once after re-login on 401.
  `/submit` refuses with 409 when `task_name` differs from DRES's current task.
- `/search` with a connected `user_id` logs results in the background; each
  path is logged as its `[first, last]` event span (PROPOSED).
- Admin task control is not ported.

---

## 7. Algorithms: port as-is

Phase 1 changes the **code**, not the **algorithms**. Any algorithmic change is
phase 2 with a baseline and measurement.

| Rust module | Python reference (read before deleting) |
|---|---|
| `score/calibrate.rs` | `src/hcmai/retrieval/evidence/calibration.py` |
| `score/fuse.rs` | `src/hcmai/retrieval/evidence/fusion.py` (`EventModalityRouter`, `TemporalFusionScorer`, mode `adaptive_p0`), `hybrid.py` |
| `score/asr_projection.rs` | `src/hcmai/retrieval/evidence/asr_projected.py` |
| `decode/dp.rs` | `src/hcmai/temporal/dp.py` (static decoder only) |
| `trail/*.rs` | `src/hcmai/event_trail/decoding/decoder.py`, `event_trail/actions/transitions.py` |
| `hypothesis/grounding.rs` | `src/hcmai/kis/hypothesis/grounding.py` |
| `dres.rs` | `src/hcmai/vbs/client.py` |

Current Python defaults to carry over as named constants:

| Constant | Value | Source |
|---|---|---|
| `DEFAULT_LAMBDA_GAP_PER_MS` | `1e-5` | `AlignmentConfig.lambda_gap` |
| `DEFAULT_EVENT_POWER` | `1.0` | `AlignmentConfig.event_power` |
| `DEFAULT_CALIB_Q_LOW` / `Q_HIGH` | `0.05` / `1.0` | `RobustCalibrationConfig` |
| `DEFAULT_CALIB_TOP_FRACTION` | `0.01` | 〃 |
| `DEFAULT_CALIB_TOP_K_MAX` | `128` | 〃 |
| `DEFAULT_CALIB_EPS` | `1e-6` | 〃 |
| `DEFAULT_VISUAL_BOOST` / `SPEECH_BOOST` | `1.4` / `5.0` | `AdaptiveTemporalFusionConfig` |
| `DEFAULT_DENSE_WEIGHT` / `BM25_WEIGHT` | `0.5` / `0.5` | `HybridTemporalConfig` |
| `DEFAULT_ASR_PROJECTION_MAX_GAP_MS` | `5000` | `IndexConfig.asr_projection_max_gap_ms` |
| `DEFAULT_ALT_COUNT` (`K_alt`) | `4` | `EventTrailSettings.alternative_count` |
| `DEFAULT_ALT_MIN_SEPARATION_MS` (`Δ_alt`) | `5000` | `EventTrailSettings.mode_min_separation_ms` |
| `DEFAULT_ALT_MAX_RADIUS_MS` (`r_max`) | `8000` | `EventTrailSettings.mode_max_radius_ms` |
| `DEFAULT_MAX_SNAPSHOTS` | `64` | `EventTrailSettings.max_snapshots` |

`K_alt`/`Δ_alt`/`r_max` are configured in `[trail]` as
`alternatives`/`min_separation_ms`/`max_radius_ms`; `DEFAULT_MAX_SNAPSHOTS` in
`[snapshots] max_snapshots`. No snapshot TTL (Python's 900 s TTL is dropped).

The implementer re-reads `src/hcmai/common/config.py` for any further default
the ported code needs; nothing is invented.

---

## 8. Code layout

```text
Cargo.toml
shi.toml.example
src/
  main.rs            # clap CLI: ingest …, serve
  config.rs          # shi.toml + env → typed config; defaults from DEFAULT_* consts
  constants.rs       # structural constants shared across modules
  ids.rs             # VideoId, FrameId, SegmentId, timestamp helpers
  models/            # OpenAI-compatible clients: chat.rs, embed.rs, transcribe.rs
  ingest/            # keyframes.rs, asr.rs, caption.rs, embed.rs, manifest.rs
  store/             # the ONLY module that touches lancedb / arrow
  score/             # tier1.rs, tier2.rs, calibrate.rs, fuse.rs, asr_projection.rs
  decode/            # dp.rs
  trail/             # constraints.rs, alternatives.rs
  hypothesis/        # decompose.rs, grounding.rs
  snapshot.rs        # Evidence Snapshot + LRU
  dres.rs
  api/               # axum routers, thin: parse → call → shape
tests/               # integration + #[ignore] end-to-end smoke tests
```

`store/` exposes plain Rust structs (`FrameRow`, `AsrSegment`, `Hit`, …); no
Arrow `RecordBatch` leaks outside it, so a LanceDB API change touches one module.

---

## 9. Code rules

1. **No ghost numbers.** Every literal that carries meaning is a named constant:
   - tunable/experimental values → `pub const DEFAULT_…` at the top of the module
     that owns them, overridable from `shi.toml`;
   - structural values (embedding dims, timeouts, unit conversions, LRU caps) →
     `const` at the top of the file, or in `src/constants.rs` when shared
     (the equivalent of a C++ header).
   - Exception: `0`, `1`, `-1` used as indices, increments, or identities.
   - Enforced by review; clippy (`unreadable_literal`) helps but does not cover
     the rule fully.
2. **Rustdoc**: `//!` module doc on every non-trivial file (what it owns, what it
   does not, invariants); `///` on every public item; comments explain *why*.
3. **Config**: `shi.toml` for endpoints, paths, overrides; secrets (API keys,
   DRES password) only from environment / `.env`, never in toml.
4. **Errors**: `thiserror` for module error types, `anyhow` only in `main.rs`/CLI.
5. **Logging**: `tracing`.
6. **Evidence semantics kept**: specialist evidence stays separate in Lance and
   in the snapshot; *not evaluated* ≠ *no match* ≠ *matched*.
7. Everything else in AGENTS.md (simplicity, reuse before abstraction,
   experiment discipline, claim labels) still applies.

---

## 10. Testing

There are **no Python tests in the repository** (verified with `git ls-files`),
so nothing can be "ported". Instead, before deleting each Python module:

1. **Golden fixtures**: run the Python reference functions on small hand-made
   inputs (e.g. 2–3 events × 10–20 frames) and save inputs + outputs as JSON
   under `tests/fixtures/`. Hand-check at least one case per function.
   Covers calibration, fusion, ASR projection, DP decode, constrained re-decode,
   `C_e(f)`, Δ_alt filtering, exclusion windows, grounding.
2. **Unit tests** in Rust reproduce those fixtures (floating tolerance as a named
   constant).
3. **`store/` integration test** on a temporary ~20-row Lance table (exact scan).
4. **End-to-end smoke test** on 2–3 short videos against real model endpoints,
   marked `#[ignore]`, run manually when endpoints are available.

No HTTP-mocking framework.

---

## 11. Migration order (port and delete)

Each step ends in a working state; two implementations of the same thing never
coexist.

| Step | Build | Then delete |
|---|---|---|
| 0 | Rewrite `AGENTS.md` for the Rust system (drop HCMAI/BTC, `frame_idx`, OCR/Objects, Python venv/docstring rules; add rustdoc and no-ghost-number rules, new identity). Write `docs/specs/baseline.json` (see §12). Create the crate skeleton, `shi.toml.example`. | `.clangd`, `serving.sh` |
| 1 | `models/`, `ingest/`, `store/` — `shi ingest all` works on a small video folder. | `offline/`; `llm/` lost its offline-backed routes (OCR, caption, objects, transcripts) so it no longer imports `offline/` |
| 2 | `score/`, `decode/` — golden fixtures generated first, then ported. `shi search` runs the whole retrieval from the CLI. | — (`src/hcmai/retrieval/` and `src/hcmai/temporal/` move to step 4: `event_trail`, `kis`, orchestration and `llm/` import them, and step 3's fixtures need them) |
| 3 | `trail/`, `hypothesis/`, `snapshot.rs` — fixtures first. | — (`src/hcmai/event_trail/` and `src/hcmai/kis/` move to step 4: the Python `api/` and `orchestration/` import them until the Rust API replaces them) |
| 4 (done 2026-12-10) | 4a: `api/`, `dres.rs` (plan 4a). 4b: frontend pruned to the KIS flow on the new API (plan 4b); Python deleted. | `src/hcmai/event_trail/`, `src/hcmai/kis/`, `src/hcmai/retrieval/`, `src/hcmai/temporal/`, rest of `src/hcmai/`, `llm/`, `configs/`, `pyproject.toml`, `uv.lock`, `pyrightconfig.json` |
| 5 (done 2026-12-10) | `shi eval`: video recall@k and timestamp hit@k on a query set with ground truth (plan 5; metric definitions PROPOSED there). | — |

Phase 2 (optimization toward winning) starts only after step 5.

---

## 12. Baseline record

`docs/specs/baseline.json` (step 0) stores the existing numbers so the Rust
system has a reference. Currently known (paper, Table "kis-benchmark",
10 KIS queries, `configs/evaluation/ui_ablation_10_kis.json`, split `002`):

| Setting | Top-5 recall | Valid timestamp hits |
|---|---|---|
| Baseline | 7/10 | 6/10 |
| Query Hypothesis only | 9/10 | 8/10 |
| EventTrail only | 7/10 | 7/10 |
| Full SHI | 9/10 | 9/10 |

These were measured on HCMAI data with the Python system and interactive
operators; they are a reference point, not directly comparable to an automatic
`shi eval` run on VBS data.

---

## 13. Open items to verify during implementation

- LanceDB 0.42.1: exact vector index parameters, f16 vector + index support,
  `IN` filter performance on `video_id`, FTS restricted by prefilter.
- Tier-2 cost: frames × dim read per query for `DEFAULT_MAX_CANDIDATE_VIDEOS`
  candidates; measure and tune the cap.
- Whether the chosen embedding server accepts image data URIs on
  `/v1/embeddings` for SigLIP2.
- `EventModalityRouter` cue rules depend on removed OCR/title components; port
  the remaining routes unchanged, revisit only in phase 2 with measurement.
- `llm/` deletion assumes all models are served by off-the-shelf
  OpenAI-compatible servers (vLLM / Infinity / Whisper server).
