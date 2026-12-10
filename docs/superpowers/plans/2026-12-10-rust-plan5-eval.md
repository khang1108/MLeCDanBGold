# Plan 5: `shi eval`: automatic retrieval metrics on a ground-truth query set

**Goal:** spec §11 step 5. One command runs every KIS case of a query set through the
same `search()` the server uses and reports video recall@k and timestamp hit@k, so
phase-2 changes can be measured against a recorded baseline.

**Scope:** offline, sequential, read-only on the collection. No new dependencies.
No frontend changes. No changes to scoring, decoding or the API.

## Global Constraints

- AGENTS.md applies: no ghost numbers, `//!` and `///` docs, a `thiserror` enum for the
  module, `anyhow` only in `main.rs`, `tracing` for logs.
- Identity: ground truth is matched on `video_id` and `timestamp_ms` only. `frame_idxs`
  and `frame_windows` are never read (they are position-based identity).
- Distinguish *not evaluated* from *evaluated, no match*. A query whose model call fails
  is recorded with its error and excluded from the denominators, never counted as a miss.
- Metric definitions are **PROPOSED** (see Decisions); say so in rustdoc and the report.
- Memory: every cargo command is `systemd-run --user --scope -q -p MemoryMax=8G cargo …`,
  one at a time (executors without systemd-run run cargo plainly, one at a time).

## Input: the existing test-set format

`shi eval` reads the format the Python evaluation wrote (`hcmai-query-test-set-v2`),
so the query set behind the paper table (`artifacts/evaluation/query_002_windows.json`,
see `docs/specs/baseline.json`) runs unchanged:

```json
{
  "schema_version": "hcmai-query-test-set-v2",
  "split": "002",
  "source_sha256": "…",
  "cases": [
    {
      "query_id": "query-p2-1-kis",
      "kind": "kis",
      "raw_query": "A woman enters a kitchen, then she opens the fridge.",
      "events": ["A woman enters a kitchen", "then she opens the fridge"],
      "ground_truth": [{ "video_id": "V001", "time_windows_ms": [[12000, 19000]] }]
    }
  ]
}
```

Rules:

- `schema_version` must equal `hcmai-query-test-set-v2`.
- Only `kind == "kis"` cases are evaluated; other kinds are counted as skipped.
- Unknown fields are ignored (the format has more, e.g. `answer`, `frame_windows`).
- Every evaluated case needs a non-empty `ground_truth`. Every entry needs a non-empty
  `video_id` and a non-empty `time_windows_ms` of `[start, end]` with
  `0 <= start <= end`. An entry without `time_windows_ms` is an error: it cannot be
  matched without position-based identity.
- `query_id`s are unique.

## Event source (the ablation)

`--events` picks what is searched, mirroring the paper's settings:

| Value | Events searched |
|---|---|
| `given` (default) | the case's `events`, as an operator would have edited them |
| `hypothesis` | `hypothesize(raw_query)`; falls back to the whole query without `[models.llm]` |
| `whole` | `raw_query` as one event (the baseline control) |

## Metrics (PROPOSED)

The ranked list is `SearchResult.paths` (level-wise, best path per video first).

- **Video rank**: the 1-based position of the first ground-truth `video_id` among the
  *distinct* videos of the paths, in order. `video_recall@k` counts queries with
  video rank `<= k`.
- **Hit rank**: the 1-based position of the first path whose `video_id` is a
  ground-truth video *and* one of whose `timestamps_ms` lies inside one of that
  entry's windows, widened by `--tolerance-ms` on both sides. `timestamp_hit@k` counts
  queries with hit rank `<= k`. This approximates "a submission within the
  ground-truth interval" (paper §Evaluation) without an operator.
- `k` in `DEFAULT_EVAL_KS = [1, 5, 10, 20]`. The search asks for
  `max(config top_paths, max k)` paths so every `k` can be filled.

## Files

| File | Change |
|---|---|
| `src/eval.rs` | new: test-set types, loading and validation, event selection, scoring, summary, report, `run` |
| `src/lib.rs` | `pub mod eval;` |
| `src/main.rs` | `shi eval` subcommand |
| `tests/fixtures/eval/test_set.json` | small valid test set used by the tests |
| `README.md` | one short "Measuring retrieval" subsection |
| `docs/specs/2026-12-rust-rewrite.md` | §11 step 5 marked done; metric definitions noted |

---

### Task 1: `src/eval.rs` and `shi eval`

**Step 1: Types and constants** at the top of `src/eval.rs`:

```rust
pub const TEST_SET_SCHEMA: &str = "hcmai-query-test-set-v2";
pub const REPORT_SCHEMA: &str = "shi-eval-v1";
pub const KIS_KIND: &str = "kis";
pub const DEFAULT_EVAL_KS: &[usize] = &[1, 5, 10, 20];
pub const DEFAULT_EVAL_TOLERANCE_MS: i64 = 0;
/// Directory under the collection where reports go by default.
pub const EVAL_DIR: &str = "eval";
```

- Deserialize-only `TestSet { schema_version, split: Option<String>,
  source_sha256: Option<String>, cases: Vec<TestCase> }`.
- `TestCase { query_id, kind, raw_query, events: Vec<String>, ground_truth: Vec<GroundTruth> }`.
- `GroundTruth { video_id, #[serde(default)] time_windows_ms: Vec<[i64; 2]> }`.
- `EventSource { Given, Hypothesis, Whole }` with `FromStr` and `Display` (`given`,
  `hypothesis`, `whole`) so `main.rs` can parse it without clap types leaking into
  the library.
- `EvalError` (`thiserror`): `Io`, `Json`, `Schema { found }`,
  `InvalidCase { query_id, reason }`, `DuplicateQuery(String)`, `Store(StoreError)`.

**Step 2: `pub fn load_test_set(path: &Path) -> Result<TestSet, EvalError>`**, which
applies every rule in "Input". Validation covers KIS cases only; non-KIS cases are
kept so they can be counted as skipped.

**Step 3: Pure scoring.**

```rust
/// 1-based (video rank, hit rank) of `paths` against `truth`; None = not found.
pub fn score_paths(paths: &[SearchPath], truth: &[GroundTruth], tolerance_ms: i64)
    -> (Option<usize>, Option<usize>)
```

- Video rank counts each `video_id` once, at its first appearance.
- Hit rank is a path index (`+ 1`), not a video index.

**Step 4: Outcomes and summary.**

```rust
#[derive(Serialize)]
pub struct QueryOutcome {
    pub query_id: String,
    pub events: Vec<String>,          // what was actually searched
    pub video_rank: Option<usize>,
    pub hit_rank: Option<usize>,
    pub top_path: Option<SearchPath>, // for debugging misses
    pub error: Option<String>,        // Some = not evaluated
}

#[derive(Serialize)]
pub struct Summary {
    pub cases: usize,           // all cases in the file
    pub skipped_non_kis: usize,
    pub evaluated: usize,       // KIS cases with a search result
    pub failed: usize,          // KIS cases whose search or hypothesis failed
    pub video_recall: BTreeMap<String, usize>,   // "@1" -> count over evaluated
    pub timestamp_hits: BTreeMap<String, usize>,
}
pub fn summarize(outcomes: &[QueryOutcome], skipped_non_kis: usize, ks: &[usize]) -> Summary
```

`SearchPath` must derive `Serialize`; check it does and add the derive if missing.

**Step 5: `pub async fn run(...) -> Vec<QueryOutcome>`.** It takes the store, `ModelHttp`,
`&Config`, `&TestSet`, the `EventSource` and the tolerance.

- Run the KIS cases sequentially, in file order.
- Build the events per the source and call `search::search` with a clone of
  `config.search`, where `decode.top_paths` is raised to the largest `k`.
- A per-case error (model unavailable, hypothesis failure, empty events) becomes
  `error: Some(message)`, followed by a `tracing::warn!` and moving on to the next
  case. Never abort the run.
- Log one `tracing::info!` line per case: id, video rank and hit rank.

**Step 6: Report.**

```rust
#[derive(Serialize)]
pub struct EvalReport {
    pub schema: &'static str,          // REPORT_SCHEMA
    pub metric_status: &'static str,   // "PROPOSED"
    pub test_set: String,              // path as given
    pub split: Option<String>,
    pub source_sha256: Option<String>, // copied from the test set
    pub collection: String,
    pub event_source: String,
    pub tolerance_ms: i64,
    pub ks: Vec<usize>,
    pub revision: Option<String>,      // `git rev-parse --short HEAD`, "+dirty" if `git status --porcelain` is non-empty; None if git fails
    pub search_config: SearchConfig,
    pub summary: Summary,
    pub queries: Vec<QueryOutcome>,
}
```

Add `pub fn git_revision() -> Option<String>`. It is best-effort: it uses
`std::process::Command` and never fails the run.

**Step 7: CLI** in `src/main.rs`:

```text
shi eval --collection X --test-set FILE [--events given|hypothesis|whole]
         [--tolerance-ms N] [--out FILE]
```

- Default `--out`: `<collection_dir>/eval/<test-set stem>-<events>.json`. Create the
  directory if it is missing.
- Write the report as pretty JSON.
- Print a short table to stdout, for example:

  ```text
  evaluated 9/10 KIS (1 failed, 0 skipped)
  k   video_recall  timestamp_hits
  1   5/9           3/9
  5   8/9           6/9
  ```

  followed by the report path.

**Step 8: Tests**, as `#[cfg(test)]` in `src/eval.rs`, with hand-checkable fixtures and
no model servers.

- `load_test_set` on `tests/fixtures/eval/test_set.json` accepts the file and keeps one
  non-KIS case. Include a non-KIS case in the fixture.
- Each rejection, written inline with `tempfile`:
  - wrong schema;
  - a KIS case without `time_windows_ms`;
  - `start > end`;
  - an empty `video_id`;
  - empty `ground_truth`;
  - a duplicate `query_id`.
- `score_paths`:
  - The ground-truth video appears second among distinct videos but fourth among
    paths, so the video rank is 2.
  - A timestamp exactly on a window edge hits.
  - A timestamp 1 ms outside misses with tolerance 0 and hits with tolerance 1.
  - The right video at the wrong time gives `Some` video rank and `None` hit rank.
  - Two ground-truth entries: matching either counts.
- `summarize`: failed outcomes are excluded from the counts, `@k` keys come in `ks`
  order, and the counts are cumulative.
- `EventSource` round-trips through `FromStr` and `Display`.

**Step 9: Verify**, running each command on its own, in order:

```bash
systemd-run --user --scope -q -p MemoryMax=8G cargo test eval
systemd-run --user --scope -q -p MemoryMax=8G cargo test
systemd-run --user --scope -q -p MemoryMax=8G cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

### Task 2: Docs and a recorded smoke run (orchestrator)

- README: add a "Measuring retrieval" subsection with the command, the three
  `--events` values, the metric definitions labeled PROPOSED, and where reports go.
- Spec §11: mark step 5 as done. Point to this plan for the metric definitions.
- Smoke run: an end-to-end `shi eval` on a small ingested collection against
  stand-in model servers. The report is written and the counts are hand-checked.
  This checks the wiring only; it is not a quality measurement.
- The real baseline needs the VBS/V3C collection, real model servers and the
  ground-truth file. Record that run in `docs/specs/baseline.json` only when it is made.

## Decisions

- **Read the old format instead of inventing one.** The paper's query set already
  exists in it. Only position-free fields are read.
- **Automatic hit = some event timestamp of a top-k path inside the window.** An
  operator can submit any frame of the path, so the best automatic proxy is "a
  correct submission was on screen within the first k paths". The operator effect
  (Query Hypothesis edits, EventTrail) is approximated by `--events given` versus
  `hypothesis` versus `whole`. EventTrail itself needs an operator and is not simulated.
- **Failed queries are not misses.** This follows the evidence rules in AGENTS.md §4.
