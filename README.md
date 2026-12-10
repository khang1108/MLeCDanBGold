# SHI

SHI is an interactive video retrieval system for Known-Item Search at the Video
Browser Showdown (VBS). An operator describes a moment as an ordered list of
events. SHI finds the video and timestamp where those events happen in that
order, and submits the answer to the DRES evaluation server.

The flow has three steps:

1. **Query Hypothesis.** An LLM splits the query into events. Each event is
   copied word for word from the query. The operator edits the events before
   searching.
2. **Search.** Search scores every frame against every event using visual,
   caption ("FrameContext") and speech (ASR) evidence. It then decodes the best
   chronological path per video.
3. **EventTrail.** The operator keeps, swaps or rejects the frame chosen for
   an event. The path is re-decoded instantly from the stored evidence of that
   search.

## Running it

You need:

- Rust (stable, 2021 edition; tested with rustc 1.100) and `ffmpeg` on `PATH`.
- Node.js (tested with v26) and npm for the UI.
- Model servers that speak OpenAI-compatible HTTP. SHI never runs models
  itself.
  - A VLM for FrameContext (`/v1/chat/completions`), e.g. vLLM with Qwen3-VL.
  - SigLIP2 and BGE-M3 on `/v1/embeddings`. SigLIP2 must accept base64 image
    data URIs.
  - A Whisper-compatible `/v1/audio/transcriptions` that returns `verbose_json`.
  - Optional: a chat LLM with `json_schema` output for Query Hypothesis.
    Without it, the whole query becomes one event.

Configure:

```bash
cp shi.toml.example shi.toml   # model endpoints, paths, optional [serve] and [dres]
cp .env.example .env           # secrets: model API keys, DRES operator logins
cp frontend/.env.example frontend/.env
```

Ingest a folder of videos into a collection. Every step can be resumed: re-run
it and it skips finished work.

```bash
cargo run --release -- ingest all --collection demo --videos /path/to/videos
```

This writes `artifacts/demo/` with the following parts:

- `raw/*.jsonl` holds keyframes, ASR, FrameContext and done-markers. It is the
  source of truth.
- `lance/` holds the LanceDB tables and indexes. It can be rebuilt from `raw/`.
- The keyframe images.

You can also run the steps one at a time: `ingest keyframes`, `asr`, `caption`,
`embed`, `index`.

Serve the API and start the UI:

```bash
cargo run --release -- serve --collection demo     # http://127.0.0.1:8000
cd frontend && npm install && npm start            # http://localhost:3000
```

You can try the search without the UI:

```bash
cargo run --release -- hypothesis --query "A man enters a kitchen, then opens the fridge."
cargo run --release -- search --collection demo --event "a man enters a kitchen" --event "he opens the fridge"
```

### DRES

To submit to DRES, add a `[dres]` section to `shi.toml`. Then set
`SHI_DRES_USERS_JSON` in `.env` to map each operator id to a DRES login. An
operator enters their id in the UI, and the server logs in for them. The UI
shows DRES's current task. Every submission is sent exactly once. If DRES does
not answer, the result is reported as *unknown* and is never retried
automatically.

### Measuring retrieval

`shi eval` runs every KIS case of a ground-truth query set through the same
search the server uses. The query set uses the `hcmai-query-test-set-v2`
format. Only each case's `video_id` and `time_windows_ms` are read.

```bash
cargo run --release -- eval --collection demo --test-set queries.json --events given
```

`--events` chooses what is searched:

- `given` searches the case's pre-split events, as an operator would edit
  them.
- `hypothesis` searches the LLM's split of the raw query.
- `whole` searches the raw query as one event, which is the baseline.

The command prints video recall and timestamp hits at k = 1, 5, 10 and 20. It
writes a full report to `artifacts/<collection>/eval/`. The report records the
git revision, the search config and each query's ranks. A query whose model
call fails is listed as failed and left out of the counts, rather than counted
as a miss.

The metric definitions are proposals, labeled PROPOSED in the report:

- **Video recall@k:** a ground-truth video is among the first k distinct videos
  in the results.
- **Timestamp hit@k:** one of the first k paths is on a ground-truth video, and
  at least one of that path's timestamps falls inside a ground-truth window.

## Running the tests

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cd frontend && CI=true npx react-scripts test --watchAll=false
```

A healthy run has every test passing and clippy printing no warnings. The
Rust tests cover:

- the algorithms, against golden fixtures in `tests/fixtures/` that were
  generated from the earlier Python reference;
- the store, on temporary Lance tables;
- the HTTP routes, in-process;
- keyframe extraction, on a generated test video. This test needs `ffmpeg`.

The end-to-end tests call real servers, so they are `#[ignore]`d:

```bash
SHI_E2E_CONFIG=shi.toml cargo test --test e2e_smoke -- --ignored --nocapture
# DRES login test additionally needs SHI_DRES_USERS_JSON and SHI_E2E_DRES_USER=<operator id>
```

Building the `lancedb` dependency uses a lot of memory. On a small machine, cap
cargo, e.g. `systemd-run --user --scope -p MemoryMax=8G cargo test`.

## How it's built

There is one Rust crate, `shi`, with a single binary (`src/main.rs`). It has
two halves that never run together:

- **offline ingest**, which writes artifacts;
- **online serving**, which only reads them.

```text
src/
  config.rs, constants.rs, ids.rs, paths.rs   config, shared constants, identity, artifact layout
  models/       OpenAI-compatible HTTP clients (chat, embeddings, transcriptions)
  ingest/       keyframes (ffmpeg), ASR, FrameContext, embeddings
  store/        the only module touching LanceDB / Arrow; exposes plain structs
  score/        tier 1 candidate videos, tier 2 exact event×frame matrix, calibration, fusion
  decode/       chronological dynamic-programming path decoding
  search.rs     end-to-end search; builds the Evidence Snapshot
  snapshot.rs   bounded in-memory store of snapshots, for EventTrail
  trail/        EventTrail constraints and alternatives
  hypothesis/   LLM decomposition and grounding of events in the query text
  dres.rs       DRES v2 client: sessions, current task, submission
  eval.rs       `shi eval`: recall and timestamp hits on a ground-truth query set
  api/          thin axum routes over the modules above
frontend/       React UI: query editor, results grid, video inspector, EventTrail, submission
docs/specs/     design spec (HTTP API contract in §6)
paper/          the SHI paper
```

Start reading at `search.rs` for retrieval and at `api/mod.rs` for the server.
`AGENTS.md` lists the coding rules.

## Decisions

- **No model inference in Rust.** Every model runs behind an OpenAI-compatible
  HTTP server, so models can be swapped by editing config. The Rust build
  stays free of GPU dependencies.
- **Embedded LanceDB, no extra services.** One store handles vectors, BM25
  full-text search and filters. There is no Elasticsearch, FAISS or Docker to
  run during a competition.
- **JSONL is the source of truth.** Expensive model outputs are appended to
  `raw/*.jsonl`, so a crash never loses finished work. Lance tables can always
  be rebuilt from them.
- **Identity is `video_id` + `timestamp_ms`.** The timestamp comes from the
  presentation time that ffmpeg reports (PTS). It is never computed from a
  frame's position. This pair is exactly what DRES expects.
- **Evidence stays separate.** Visual, FrameContext and ASR scores are kept per
  channel. The fused matrix is just one more view. A failed model call leaves
  an item *pending*, which is different from *evaluated with no match*.
- **The server keeps almost no state.** Its only state is the Evidence
  Snapshot of each recent search: a bounded LRU, held in RAM and lost on
  restart. Event edits, undo and trail history live in the browser.
  EventTrail re-decodes from the snapshot without touching the models or the
  store, which makes it fast.
- **DRES submissions are never retried.** A retry could double-submit and cost
  points. A timeout is reported as *unknown*, and the operator decides. If
  DRES has moved to another task, the submission is refused with
  `task_changed`.

### Known gaps

- `shi eval` has only been run on a toy collection with stand-in model
  servers. There is no Rust baseline on the real VBS collection yet.
  `docs/specs/baseline.json` still holds only the paper's numbers from the
  Python system.
- An operator's EventTrail steering is not simulated by `shi eval`.
- Search has not been measured on collections large enough to use the
  approximate vector index (above 100,000 rows). Below that size it scans
  exactly.
- The live LLM, live DRES and full-scale model-server paths have only the
  ignored smoke tests. They have not been verified in a real session.
