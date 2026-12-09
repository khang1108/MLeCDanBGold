# Rust Plan 2 — Scoring and DP decoding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the Python retrieval-scoring and chronological-DP algorithms to Rust (`score/`, `decode/`) behind a two-tier search (`shi search`), with every algorithm checked against golden fixtures generated from the Python reference.

**Architecture:**
- **Tier 1** collects ANN/BM25 hits per (event, channel) from LanceDB and merges their video rankings with reciprocal rank fusion (RRF) into a list of candidate videos.
- **Tier 2** reads every frame and ASR segment of those candidates. It builds the raw component matrices (dense dot products, BM25, and ASR projected onto frames), then calibrates and fuses them into `S[e, f]`.
- **Decoding** splits `S` per video and runs the static DP decoder, which ranks paths. Calibration, fusion, ASR projection and DP are pure functions ported as-is; only `tier1`/`tier2`/`search` talk to `store/` and `models/`.

**Tech Stack:**
- Rust 2021, with the existing crate `shi`.
- `lancedb =0.42.1`, reached through `store/` only.
- `serde`/`serde_json`, `thiserror`, `tokio`, `clap`.
- One new dependency, `unicode-normalization = "0.1"`. It is already in `Cargo.lock` as a transitive dependency, so nothing new is downloaded or compiled.

**Spec:** `docs/specs/2026-12-rust-rewrite.md` (§5.1, §5.2, §7, §10, §11).

## Global Constraints

- **No ghost numbers.** Tunables are `pub const DEFAULT_…` at the top of the owning module and overridable from `shi.toml`. Structural values are `const` at the top of the file. Exception: `0`, `1`, `-1` used as indices, increments or identities.
- **Rustdoc:** `//!` on every file (what it owns, what it does not, invariants), and `///` on every public item. Comments explain *why*.
- **Errors:** a `thiserror` enum per module; `anyhow` only in `main.rs`.
- **`store/` is the only module touching LanceDB/Arrow.** `score/` uses `store::Store` methods and plain structs (`FrameRow`, `AsrRow`, `Hit`).
- **Port as-is.** Phase 1 changes code, not algorithms. Every port must reproduce the Python golden fixtures within `FIXTURE_TOLERANCE` (1e-5).
- **Identity:** `frame_id`, `video_id` and `timestamp_ms` come from `store` rows. A matrix column index is never an identity; it maps back through the frame list it was built from.
- **Missing evidence is not negative evidence.** ASR components carry a coverage mask. A BM25 miss is a real "no match" (score 0), not "not evaluated".
- **Memory (16 GB dev machine, OOM history):** wrap every cargo call as `systemd-run --user --scope -q -p MemoryMax=8G cargo …`. Run one cargo command at a time. `.cargo/config.toml` already sets `jobs = 1`; never `cargo clean`.
- **cargo test name filters:** cargo accepts only **one** test-name filter per invocation.
- **Clippy on ported numeric loops:** if `clippy::needless_range_loop` flags a loop that indexes several parallel arrays (event rows, numerators, masks), put `#[allow(clippy::needless_range_loop)]` on that function with the comment `// parallel arrays indexed by the same frame/event`. Do not restructure the loop: it mirrors the Python reference line by line.
- **Commits:** commit only the paths a task names, using `git commit -- <paths>`. The working tree contains unrelated staged `paper/` deletions that must never be committed. Every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Decisions taken in this plan (beyond the spec)

| Decision | Why |
|---|---|
| `src/hcmai/retrieval/` and `src/hcmai/temporal/` are **not** deleted in this plan; the deletion moves to step 4 (Task 1 updates spec §11) | `event_trail`, `kis`, orchestration and `llm/` still import them, and Plan 3 must run `event_trail` to generate its golden fixtures |
| `DEFAULT_TIER1_TOP_K = 100`, `DEFAULT_MAX_CANDIDATE_VIDEOS = 50` (**PROPOSED**) | The spec named these constants without values. 50 videos × ~500 frames ≈ 25k frames per tier-2 pass. Tier-1 recall is measured in step 5 |
| Calibration statistics are computed over the **concatenated frames of all candidate videos** (**PROPOSED**) | Python calibrated over the whole corpus. Tier 2 sees only candidates, and pooling all of them is the closest equivalent |
| `align_video_conditioned` and the `allowed` mask are ported now | They live in `temporal/dp.py`, and Plan 3's EventTrail uses them (`C_e(f)`) |
| Not ported: `cluster_delta` (default 0 = off), the `legacy` fusion mode, the `robust_calibration`/`confidence_gating`/`event_routing` switches (all default true; only the true path is ported), and the OCR/title components | Off-by-default or removed features (YAGNI) |
| An ASR segment with `end_ms <= start_ms` covers no frame | Python raised `ValueError`, which would abort a whole search over one bad Whisper segment |
| `bm25_caption` is renamed `bm25_context` | It indexes the FrameContext text |
| `DEFAULT_DENSE_WEIGHT`/`DEFAULT_BM25_WEIGHT` (0.5/0.5, spec §7) are not ported | `HybridTemporalConfig` uses them only in the `legacy` fusion mode; `adaptive_p0` weights components through `base_component_weights` instead (verified in `hybrid.py`) |

## File structure

| File | Responsibility |
|---|---|
| `tests/fixtures/gen_plan2_fixtures.py` | (exists, written and dry-run during planning) Python script that regenerates the golden fixtures |
| `tests/fixtures/plan2/*.json` | Golden fixtures: `calibrate`, `fuse`, `asr_projection`, `dp` |
| `src/test_util.rs` | `#[cfg(test)]` fixture loading and float comparison |
| `src/score/mod.rs` | `ComponentKind`, `Component`, `EventVectors`, `ScoreError`, module wiring |
| `src/score/matrix.rs` | Row-major `[rows, cols]` f32 `Matrix` |
| `src/score/calibrate.rs` | Robust quantile calibration plus reliability (port of `calibration.py`) |
| `src/score/fuse.rs` | Text-cue routing plus reliability-weighted fusion (port of `fusion.py`) |
| `src/score/asr_projection.rs` | ASR segment → frame interval projection (port of `asr_projected.py` + `projector.py`) |
| `src/score/tier1.rs` | Per-(event, channel) Lance searches → RRF candidate videos |
| `src/score/tier2.rs` | Candidate frames/segments → raw component matrices |
| `src/decode/mod.rs`, `src/decode/dp.rs` | Static DP: `align`, `align_conditioned`, `rank_paths` (port of `temporal/dp.py`) |
| `src/search.rs` | Orchestration: embed events → tier 1 → tier 2 → fuse → per-video DP |
| `src/config.rs` | Adds `[search]` |
| `src/main.rs` | Adds `shi search` |
| `tests/search.rs` | Integration test of the whole search on a tiny Lance table (no models) |
| `tests/e2e_smoke.rs` | Extended with a real-model `search` call (still `#[ignore]`) |

---

### Task 1: Golden fixtures and spec update

**Files:**
- Commit (already present, untracked): `tests/fixtures/gen_plan2_fixtures.py`
- Create (by running it): `tests/fixtures/plan2/calibrate.json`, `fuse.json`, `asr_projection.json`, `dp.json`
- Modify: `docs/specs/2026-12-rust-rewrite.md` (§5.1, §5.2, §11)

**Interfaces:**
- Produces: four JSON fixture files that later tasks load through `crate::test_util::load("<name>.json")`. Formats:
  - **`calibrate.json`**: `{"cases": [{"name", "raw": [[f32]], "support": "all"|"coverage"|"positive", "coverage": [bool]|null, "mode": "contrast"|"binary", "scores": [[f32]], "reliability": [f32]}]}`
  - **`fuse.json`**: `{"cases": [{"name", "profiles": [{"text": str|null, "has_images": bool}], "components": [{"name", "raw": [[f32]], "coverage": [bool]|null}], "multipliers": [{component_name: f32}], "fused": [[f32]]}]}`
  - **`asr_projection.json`**: `{"max_gap_ms", "frame_videos": [str], "frame_times": [i64], "segments": [{"video_id","start_ms","end_ms"}], "queries": [[f32]], "segment_vectors": [[f32]], "segment_scores": [[f32]], "covered": [[usize]], "coverage": [bool], "scores": [[f32]]}`
  - **`dp.json`**: `{"videos": {id: {"scores": [[f32]], "timestamps_ms": [i64]}}, "align": [{"name","video","paths","lambda_gap","event_power","min_separation_ms","allowed": [[bool]]|null, "expected": [{"positions": [usize], "score": f64}]}], "conditioned": [{"name","video","focus_event","max_paths","min_separation_ms","allowed", "expected": [{"positions","score","focus_position","focus_timestamp_ms"}]}], "rank": [{"name","max_rows","paths_per_video","path_min_separation_ms","expected": [{"video","positions","score"}]}]}`

- [ ] **Step 1: Generate the fixtures**

Run (from the repo root; this uses the system `python3`, which has numpy and pandas; `faiss` is stubbed by the script):

```bash
python3 tests/fixtures/gen_plan2_fixtures.py
```

Expected: `wrote fixtures to …/tests/fixtures/plan2`. One `RuntimeWarning: invalid value encountered in subtract` from `dp.py` is expected; the Python code masks that NaN to `-inf` right after.

- [ ] **Step 2: Hand-check the ASR projection fixture**

Run:

```bash
python3 -c "import json; a=json.load(open('tests/fixtures/plan2/asr_projection.json')); print(a['covered'])"
```

Expected: `[[2, 3], [3], [9], [], [11], []]`. Per segment:
- `vA [1500,3500)` covers 2000 and 3000.
- `vA [3000,3200)` covers 3000 (the start is inclusive).
- `vA [9500,9800)` has no frame inside; its midpoint 9650 is 650 ms from frame 9000, within the 5000 ms gap.
- `vB [7000,20000)` is 7500 ms from its nearest frame, beyond the gap, so it covers nothing.
- `vB [2500,3500)` ties at 1000 ms between 2000 and 4000; the earlier timestamp wins (global position 11).
- An unknown video covers nothing.

- [ ] **Step 3: Update spec §5.1 (tier-1 values)**

In `docs/specs/2026-12-rust-rewrite.md`, replace:

```text
rankings. Keep at most `DEFAULT_MAX_CANDIDATE_VIDEOS`.
```

with:

```text
rankings. Keep at most `DEFAULT_MAX_CANDIDATE_VIDEOS`.

Values (**PROPOSED**, chosen in Plan 2, to be measured in step 5):
`DEFAULT_TIER1_TOP_K` = 100, `DEFAULT_MAX_CANDIDATE_VIDEOS` = 50.
```

- [ ] **Step 4: Update spec §5.2 (calibration pool)**

Replace:

```text
Then, ported as-is from Python (see §7):
```

with:

```text
All candidate videos' frames are concatenated (sorted by `video_id`, then
`timestamp_ms`) into one column space before calibration, so quantiles and
reliability are computed over the whole candidate pool (**PROPOSED**: Python
used the full corpus as the pool).

Then, ported as-is from Python (see §7):
```

- [ ] **Step 5: Update spec §11 (deletion order)**

Replace the step 1, 2 and 4 rows of the migration table:

```text
| 1 | `models/`, `ingest/`, `store/` — `shi ingest all` works on a small video folder. | `offline/` (`llm/` is still imported by the Python server; it goes in step 4) |
| 2 | `score/`, `decode/` — golden fixtures generated first, then ported. `/search`-equivalent callable from a test/CLI. | `src/hcmai/retrieval/`, `src/hcmai/temporal/` |
```

with:

```text
| 1 | `models/`, `ingest/`, `store/` — `shi ingest all` works on a small video folder. | `offline/`; `llm/` lost its offline-backed routes (OCR, caption, objects, transcripts) so it no longer imports `offline/` |
| 2 | `score/`, `decode/` — golden fixtures generated first, then ported. `shi search` runs the whole retrieval from the CLI. | — (`src/hcmai/retrieval/` and `src/hcmai/temporal/` move to step 4: `event_trail`, `kis`, orchestration and `llm/` import them, and step 3's fixtures need them) |
```

and in the step 4 row replace `rest of \`src/hcmai/\`` with `` `src/hcmai/retrieval/`, `src/hcmai/temporal/`, rest of `src/hcmai/` ``.

- [ ] **Step 6: Commit**

```bash
git add tests/fixtures/gen_plan2_fixtures.py tests/fixtures/plan2 docs/specs/2026-12-rust-rewrite.md docs/superpowers/plans/2026-12-09-rust-plan2-score-decode.md
git commit -m "test: golden fixtures for scoring and DP from the Python reference

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- tests/fixtures/gen_plan2_fixtures.py tests/fixtures/plan2 docs/specs/2026-12-rust-rewrite.md docs/superpowers/plans/2026-12-09-rust-plan2-score-decode.md
```

---

### Task 2: `Matrix`, score module skeleton, test helpers, calibration

**Files:**
- Create: `src/score/mod.rs`, `src/score/matrix.rs`, `src/score/calibrate.rs`, `src/test_util.rs`
- Modify: `src/lib.rs`

**Interfaces:**
- Consumes: `tests/fixtures/plan2/calibrate.json` (Task 1).
- Produces:
  - `score::Matrix` with these methods:
    - `zeros(rows, cols)`, `filled(rows, cols, value)`, `from_rows(Vec<Vec<f32>>)`
    - `rows()`, `cols()`, `get(r, c)`
    - `row(r) -> &[f32]`, `row_mut(r) -> &mut [f32]`
    - `col_range(start, end) -> Matrix`
  - `score::ComponentKind` with variants `{VisualDense, ContextDense, AsrDense, Bm25Context, Bm25Asr, VisualImage}`, plus `ALL`, `name()`, `from_name()` and `is_bm25()`.
  - `score::Component { kind, raw: Matrix, coverage: Option<Vec<bool>> }`
  - `score::EventVectors { text: Option<String>, visual_text: Option<Vec<f32>>, text_vec: Option<Vec<f32>>, images: Vec<Vec<f32>> }`
  - `score::ScoreError`
  - From `score::calibrate`:
    - `CalibrationConfig`, `ReliabilityMode {Contrast, Binary}`, `Support<'a> {All, Coverage(&'a [bool]), Positive}`
    - `Calibrated { scores: Matrix, reliability: Vec<f32> }`
    - `calibrate(raw: &Matrix, support: Support, mode: ReliabilityMode, cfg: &CalibrationConfig) -> Calibrated`
    - `quantile(sorted: &[f64], q: f64) -> f64`
  - From `test_util` (cfg(test)): `FIXTURE_TOLERANCE`, `load`, `f32s`, `i64s`, `bools`, `matrix`, `flat_bools`, `assert_close`, `assert_close_f64`.

- [ ] **Step 1: Write `src/test_util.rs`**

```rust
//! Helpers for unit tests that replay golden fixtures generated from the
//! Python reference (`tests/fixtures/gen_plan2_fixtures.py`). Test-only.

use std::path::Path;

use serde_json::Value;

use crate::score::Matrix;

/// Absolute tolerance when comparing Rust results with Python float32 output.
pub const FIXTURE_TOLERANCE: f64 = 1e-5;

/// Fixture directory relative to the crate root.
const FIXTURE_DIR: &str = "tests/fixtures/plan2";

/// Parse one fixture file.
pub fn load(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURE_DIR)
        .join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read fixture {path:?}: {e}"));
    serde_json::from_str(&text).unwrap()
}

/// JSON number array → `Vec<f32>`.
pub fn f32s(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

/// JSON integer array → `Vec<i64>`.
pub fn i64s(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

/// JSON bool array → `Vec<bool>`.
pub fn bools(value: &Value) -> Vec<bool> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_bool().unwrap())
        .collect()
}

/// JSON 2-D bool array → row-major flat `Vec<bool>`.
pub fn flat_bools(value: &Value) -> Vec<bool> {
    value.as_array().unwrap().iter().flat_map(bools).collect()
}

/// JSON 2-D number array → `Matrix`.
pub fn matrix(value: &Value) -> Matrix {
    Matrix::from_rows(value.as_array().unwrap().iter().map(f32s).collect())
}

/// Element-wise comparison within `FIXTURE_TOLERANCE`.
pub fn assert_close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(*a) - f64::from(*e)).abs() <= FIXTURE_TOLERANCE,
            "{what}[{i}]: got {a}, expected {e}"
        );
    }
}

/// Scalar f64 comparison within `FIXTURE_TOLERANCE`.
pub fn assert_close_f64(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= FIXTURE_TOLERANCE,
        "{what}: got {actual}, expected {expected}"
    );
}
```

- [ ] **Step 2: Write `src/score/matrix.rs`**

```rust
//! Dense row-major `[rows, cols]` f32 matrix for event × frame scores.
//!
//! Rows are events, columns are frames in the order of the frame list the
//! matrix was built from; a column index is never an identity by itself.

/// Row-major f32 matrix.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    /// All-zero matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::filled(rows, cols, 0.0)
    }

    /// Matrix with every cell set to `value`.
    pub fn filled(rows: usize, cols: usize, value: f32) -> Self {
        Self {
            rows,
            cols,
            data: vec![value; rows * cols],
        }
    }

    /// Build from equal-length rows. Panics on ragged input (programming error).
    pub fn from_rows(rows: Vec<Vec<f32>>) -> Self {
        let cols = rows.first().map_or(0, Vec::len);
        assert!(
            rows.iter().all(|r| r.len() == cols),
            "Matrix::from_rows: ragged rows"
        );
        Self {
            rows: rows.len(),
            cols,
            data: rows.into_iter().flatten().collect(),
        }
    }

    /// Number of rows (events).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns (frames).
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// One cell.
    pub fn get(&self, row: usize, col: usize) -> f32 {
        self.data[row * self.cols + col]
    }

    /// One row as a slice.
    pub fn row(&self, row: usize) -> &[f32] {
        &self.data[row * self.cols..(row + 1) * self.cols]
    }

    /// One row as a mutable slice.
    pub fn row_mut(&mut self, row: usize) -> &mut [f32] {
        &mut self.data[row * self.cols..(row + 1) * self.cols]
    }

    /// Copy of columns `start..end` (used to split the candidate pool per video).
    pub fn col_range(&self, start: usize, end: usize) -> Matrix {
        let rows = (0..self.rows)
            .map(|r| self.row(r)[start..end].to_vec())
            .collect::<Vec<_>>();
        let mut out = Matrix::from_rows(rows);
        // A matrix with zero rows still keeps its column count.
        out.cols = end - start;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_and_column_ranges() {
        let m = Matrix::from_rows(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        assert_eq!((m.rows(), m.cols()), (2, 3));
        assert_eq!(m.get(1, 2), 6.0);
        assert_eq!(m.row(0), &[1.0, 2.0, 3.0]);
        let right = m.col_range(1, 3);
        assert_eq!(right.row(1), &[5.0, 6.0]);
        assert_eq!(right.cols(), 2);
    }
}
```

- [ ] **Step 3: Write `src/score/mod.rs`**

```rust
//! Retrieval scoring: tier-1 candidate videos, tier-2 raw component matrices,
//! robust calibration, and text-routed reliability fusion into `S[e, f]`.
//!
//! Calibration, fusion and ASR projection are pure functions ported as-is from
//! the Python reference; only `tier1`/`tier2` call `store`. Decoding lives in
//! `decode/`.

pub mod asr_projection;
pub mod calibrate;
pub mod fuse;
pub mod matrix;
pub mod tier1;
pub mod tier2;

pub use matrix::Matrix;

use crate::store::StoreError;

/// One evidence component of the fused score (names match the Python keys,
/// except `bm25_context`, formerly `bm25_caption`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ComponentKind {
    /// SigLIP2 text embedding · frame image embedding.
    VisualDense,
    /// BGE-M3 text embedding · FrameContext embedding.
    ContextDense,
    /// BGE-M3 text embedding · ASR segment embedding, projected to frames.
    AsrDense,
    /// BM25 over FrameContext text.
    Bm25Context,
    /// BM25 over ASR segment text, projected to frames.
    Bm25Asr,
    /// SigLIP2 reference-image embedding · frame image embedding (max over exemplars).
    VisualImage,
}

impl ComponentKind {
    /// Every component, in fusion order.
    pub const ALL: [ComponentKind; 6] = [
        ComponentKind::VisualDense,
        ComponentKind::ContextDense,
        ComponentKind::AsrDense,
        ComponentKind::Bm25Context,
        ComponentKind::Bm25Asr,
        ComponentKind::VisualImage,
    ];

    /// Stable snake_case name (fixtures, logs, API).
    pub fn name(self) -> &'static str {
        match self {
            ComponentKind::VisualDense => "visual_dense",
            ComponentKind::ContextDense => "context_dense",
            ComponentKind::AsrDense => "asr_dense",
            ComponentKind::Bm25Context => "bm25_context",
            ComponentKind::Bm25Asr => "bm25_asr",
            ComponentKind::VisualImage => "visual_image",
        }
    }

    /// Inverse of [`ComponentKind::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// Lexical components use positive-score support and binary reliability.
    pub fn is_bm25(self) -> bool {
        matches!(self, ComponentKind::Bm25Context | ComponentKind::Bm25Asr)
    }
}

/// Raw scores of one component over the candidate frames.
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    /// Which evidence this is.
    pub kind: ComponentKind,
    /// `[event_count, frame_count]` raw scores.
    pub raw: Matrix,
    /// Per-frame "evaluated" mask; `None` means every frame was evaluated.
    pub coverage: Option<Vec<bool>>,
}

/// One event query in embedded form — the input of tier 1 and tier 2.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EventVectors {
    /// Whitespace-normalized event text (BM25 query and fusion routing); `None` for image-only events.
    pub text: Option<String>,
    /// SigLIP2 text embedding of `text`.
    pub visual_text: Option<Vec<f32>>,
    /// BGE-M3 text embedding of `text`.
    pub text_vec: Option<Vec<f32>>,
    /// SigLIP2 embeddings of the event's reference images.
    pub images: Vec<Vec<f32>>,
}

/// Errors of the scoring pipeline.
#[derive(Debug, thiserror::Error)]
pub enum ScoreError {
    /// A LanceDB read or search failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// Inputs disagree in shape (event count, frame count, coverage length).
    #[error("shape mismatch: {0}")]
    Shape(String),
}
```

Tasks 3–7 create `asr_projection.rs`, `fuse.rs`, `tier1.rs` and `tier2.rs`. Until then, create those four files, each holding only its first `//!` line, so the crate compiles:
- `src/score/asr_projection.rs`: `//! ASR segment → frame projection (Task 4).`
- `src/score/fuse.rs`: `//! Reliability-weighted fusion (Task 3).`
- `src/score/tier1.rs`: `//! Tier-1 candidate videos (Task 6).`
- `src/score/tier2.rs`: `//! Tier-2 component matrices (Task 7).`

- [ ] **Step 4: Register modules in `src/lib.rs`**

Add after `pub mod paths;`:

```rust
pub mod score;
```

and at the end of the file:

```rust
#[cfg(test)]
mod test_util;
```

- [ ] **Step 5: Write the failing calibration tests**

Create `src/score/calibrate.rs` with only the test module:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_close, bools, f32s, load, matrix};

    #[test]
    fn quantile_matches_numpy_linear() {
        let sorted = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(quantile(&sorted, 0.25), 1.75);
        assert_eq!(quantile(&sorted, 0.5), 2.5);
        assert_eq!(quantile(&sorted, 1.0), 4.0);
    }

    #[test]
    fn calibrate_matches_python_reference() {
        let fixture = load("calibrate.json");
        for case in fixture["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let raw = matrix(&case["raw"]);
            let coverage = case["coverage"].as_array().map(|_| bools(&case["coverage"]));
            let support = match case["support"].as_str().unwrap() {
                "all" => Support::All,
                "positive" => Support::Positive,
                "coverage" => Support::Coverage(coverage.as_deref().unwrap()),
                other => panic!("unknown support {other}"),
            };
            let mode = match case["mode"].as_str().unwrap() {
                "contrast" => ReliabilityMode::Contrast,
                "binary" => ReliabilityMode::Binary,
                other => panic!("unknown mode {other}"),
            };

            let result = calibrate(&raw, support, mode, &CalibrationConfig::default());

            let expected = matrix(&case["scores"]);
            for e in 0..raw.rows() {
                assert_close(result.scores.row(e), expected.row(e), &format!("{name} row {e}"));
            }
            assert_close(
                &result.reliability,
                &f32s(&case["reliability"]),
                &format!("{name} reliability"),
            );
        }
    }
}
```

- [ ] **Step 6: Run the tests to verify they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib calibrate`
Expected: FAIL to compile (`cannot find function calibrate`, `Support`, …).

- [ ] **Step 7: Implement calibration above the test module**

Put this at the top of `src/score/calibrate.rs`, above the `#[cfg(test)]` module:

```rust
//! Robust quantile calibration and per-event reliability of one component.
//!
//! Port of `hcmai/retrieval/evidence/calibration.py` (`calibrate_component`).
//! Each event row is clipped to the `[q_low, q_high]` quantiles of its
//! supported frames and min-max scaled to `[0, 1]`. Reliability measures how
//! far the row's top values stand above its median (contrast mode) or whether
//! any lexical hit exists (binary mode). Unsupported frames stay 0.
//!
//! `q_high` defaults to 1.0 on purpose: retrieval ranks on the upper tail, and
//! clipping it would tie the very frames the ranking depends on.

use serde::{Deserialize, Serialize};

use super::Matrix;

/// Lower clipping quantile.
pub const DEFAULT_CALIB_Q_LOW: f64 = 0.05;
/// Upper clipping quantile (1.0 = no upper clipping, see module docs).
pub const DEFAULT_CALIB_Q_HIGH: f64 = 1.0;
/// Fraction of supported frames averaged as the "top" in contrast reliability.
pub const DEFAULT_CALIB_TOP_FRACTION: f64 = 0.01;
/// Cap on the number of top frames averaged.
pub const DEFAULT_CALIB_TOP_K_MAX: usize = 128;
/// Spans at or below this are treated as constant.
pub const DEFAULT_CALIB_EPS: f64 = 1e-6;

/// Quantile used as the row median.
const MEDIAN_QUANTILE: f64 = 0.5;
/// Lower quartile of the interquartile range.
const IQR_LOW_QUANTILE: f64 = 0.25;
/// Upper quartile of the interquartile range.
const IQR_HIGH_QUANTILE: f64 = 0.75;

/// Calibration hyperparameters (`[search.fusion.calibration]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CalibrationConfig {
    /// See [`DEFAULT_CALIB_Q_LOW`].
    pub q_low: f64,
    /// See [`DEFAULT_CALIB_Q_HIGH`].
    pub q_high: f64,
    /// See [`DEFAULT_CALIB_TOP_FRACTION`].
    pub top_fraction: f64,
    /// See [`DEFAULT_CALIB_TOP_K_MAX`].
    pub top_k_max: usize,
    /// See [`DEFAULT_CALIB_EPS`].
    pub eps: f64,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            q_low: DEFAULT_CALIB_Q_LOW,
            q_high: DEFAULT_CALIB_Q_HIGH,
            top_fraction: DEFAULT_CALIB_TOP_FRACTION,
            top_k_max: DEFAULT_CALIB_TOP_K_MAX,
            eps: DEFAULT_CALIB_EPS,
        }
    }
}

/// How reliability is derived from a calibrated row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReliabilityMode {
    /// Robust z-score of the top mean over the median (dense components).
    Contrast,
    /// 1 if any supported value is positive, else 0 (BM25 components).
    Binary,
}

/// Which cells of a row inform calibration statistics.
#[derive(Debug, Clone, Copy)]
pub enum Support<'a> {
    /// Every frame.
    All,
    /// Frames whose coverage flag is set (same mask for every event).
    Coverage(&'a [bool]),
    /// Cells with a raw score > 0 (lexical hits).
    Positive,
}

/// Calibrated scores and per-event reliability.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibrated {
    /// `[event_count, frame_count]` in `[0, 1]`.
    pub scores: Matrix,
    /// `[event_count]` in `[0, 1]`.
    pub reliability: Vec<f32>,
}

/// numpy's default ("linear") quantile of an ascending, non-empty slice.
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    let position = q * (sorted.len() - 1) as f64;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    sorted[low] + (sorted[high] - sorted[low]) * (position - low as f64)
}

/// Calibrate every event row of `raw`; see the module docs.
pub fn calibrate(
    raw: &Matrix,
    support: Support,
    mode: ReliabilityMode,
    cfg: &CalibrationConfig,
) -> Calibrated {
    let (events, frames) = (raw.rows(), raw.cols());
    let mut scores = Matrix::zeros(events, frames);
    let mut reliability = vec![0.0_f32; events];

    for e in 0..events {
        let row = raw.row(e);

        // A flat row carries no ranking information at all.
        if peak_to_peak(row) <= cfg.eps {
            continue;
        }

        let indices: Vec<usize> = (0..frames)
            .filter(|&f| is_supported(support, row, f))
            .collect();
        if indices.is_empty() {
            continue;
        }
        let values: Vec<f64> = indices.iter().map(|&f| f64::from(row[f])).collect();
        let out = scores.row_mut(e);

        if indices.len() == 1 {
            let positive = values[0] > 0.0;
            out[indices[0]] = if positive { 1.0 } else { 0.0 };
            reliability[e] = if mode == ReliabilityMode::Binary || positive {
                1.0
            } else {
                0.0
            };
            continue;
        }

        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);
        let low = quantile(&sorted, cfg.q_low);
        let high = quantile(&sorted, cfg.q_high);
        let span = high - low;
        let any_positive = values.iter().any(|&v| v > 0.0);

        if span > cfg.eps {
            for (&f, &v) in indices.iter().zip(&values) {
                out[f] = ((v.clamp(low, high) - low) / span) as f32;
            }
        } else if mode == ReliabilityMode::Binary && any_positive {
            // Equal-strength lexical hits are still exact evidence; their lack
            // of internal contrast must not erase every supported match.
            for &f in &indices {
                out[f] = 1.0;
            }
        }

        reliability[e] = match mode {
            ReliabilityMode::Binary => {
                if any_positive {
                    1.0
                } else {
                    0.0
                }
            }
            ReliabilityMode::Contrast if span <= cfg.eps => 0.0,
            ReliabilityMode::Contrast => contrast_reliability(&sorted, cfg),
        };
    }

    Calibrated {
        scores,
        reliability,
    }
}

fn is_supported(support: Support, row: &[f32], frame: usize) -> bool {
    match support {
        Support::All => true,
        Support::Coverage(mask) => mask[frame],
        Support::Positive => row[frame] > 0.0,
    }
}

fn peak_to_peak(row: &[f32]) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min = row.iter().copied().fold(f32::INFINITY, f32::min);
    f64::from(max - min)
}

/// `z / (1 + z)` with `z = max(top_mean − median, 0) / (IQR + eps)`.
fn contrast_reliability(sorted: &[f64], cfg: &CalibrationConfig) -> f32 {
    let count = sorted.len();
    let top_k = ((count as f64 * cfg.top_fraction).ceil() as usize)
        .max(1)
        .min(cfg.top_k_max);

    let median = quantile(sorted, MEDIAN_QUANTILE);
    let iqr = quantile(sorted, IQR_HIGH_QUANTILE) - quantile(sorted, IQR_LOW_QUANTILE);
    let top_mean = sorted[count - top_k..].iter().sum::<f64>() / top_k as f64;

    let robust_z = (top_mean - median).max(0.0) / (iqr + cfg.eps);
    (robust_z / (1.0 + robust_z)).clamp(0.0, 1.0) as f32
}
```

- [ ] **Step 8: Run the tests to verify they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib score`
Expected: PASS: `quantile_matches_numpy_linear`, `calibrate_matches_python_reference`, `rows_and_column_ranges`.

- [ ] **Step 9: Lint, format, commit**

Run each of the following, one at a time:
- `systemd-run --user --scope -q -p MemoryMax=8G cargo fmt`
- `systemd-run --user --scope -q -p MemoryMax=8G cargo clippy --all-targets -- -D warnings`

Expected: clippy reports no warnings.

```bash
git add src/lib.rs src/test_util.rs src/score
git commit -m "feat(score): matrix, component types and robust calibration (golden-tested)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- src/lib.rs src/test_util.rs src/score
```

---

### Task 3: Text-routed reliability fusion

**Files:**
- Modify: `Cargo.toml` (add `unicode-normalization = "0.1"` under `[dependencies]`, alphabetically after `tracing-subscriber`)
- Replace: `src/score/fuse.rs`

**Interfaces:**
- Consumes:
  - From `score::calibrate`: `calibrate`, `Calibrated`, `CalibrationConfig`, `ReliabilityMode`, `Support`.
  - From `score`: `Component`, `ComponentKind`, `Matrix`, `ScoreError`.
  - The fixture `tests/fixtures/plan2/fuse.json`.
- Produces (all in `score::fuse`):
  - `FusionConfig { calibration, weights: ComponentWeights, visual_boost: f32, speech_boost: f32 }`
  - `ComponentWeights` with one `f32` field per kind, and `get(kind)`.
  - `EventProfile { text: Option<String>, has_images: bool }`
  - `multipliers(&EventProfile, &FusionConfig) -> HashMap<ComponentKind, f32>`
  - `normalize_text(&str) -> String`
  - `Fused { scores: Matrix, calibrated: Vec<(ComponentKind, Calibrated)> }`
  - `fuse(&[EventProfile], &[Component], &FusionConfig) -> Result<Fused, ScoreError>`

- [ ] **Step 1: Add the dependency**

In `Cargo.toml` `[dependencies]` add:

```toml
unicode-normalization = "0.1"
```

Check that it resolves to the version already in `Cargo.lock`: run `grep -A1 'name = "unicode-normalization"' Cargo.lock` before and after the next build. The version must still be `0.1.26`.

- [ ] **Step 2: Write the failing tests**

Replace `src/score/fuse.rs` with the test module only:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_close, bools, load, matrix};

    fn fixture_components(case: &serde_json::Value) -> Vec<Component> {
        case["components"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| Component {
                kind: ComponentKind::from_name(c["name"].as_str().unwrap()).unwrap(),
                raw: matrix(&c["raw"]),
                coverage: c["coverage"].as_array().map(|_| bools(&c["coverage"])),
            })
            .collect()
    }

    fn fixture_profiles(case: &serde_json::Value) -> Vec<EventProfile> {
        case["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| EventProfile {
                text: p["text"].as_str().map(str::to_string),
                has_images: p["has_images"].as_bool().unwrap(),
            })
            .collect()
    }

    #[test]
    fn text_normalization_strips_punctuation_and_case() {
        assert_eq!(normalize_text("  Cô gái, TRẢ lời!  "), "cô gái trả lời");
    }

    #[test]
    fn multipliers_match_python_reference() {
        let fixture = load("fuse.json");
        let cfg = FusionConfig::default();
        for case in fixture["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            for (e, (profile, expected)) in fixture_profiles(case)
                .iter()
                .zip(case["multipliers"].as_array().unwrap())
                .enumerate()
            {
                let actual = multipliers(profile, &cfg);
                for (key, value) in expected.as_object().unwrap() {
                    let kind = ComponentKind::from_name(key).unwrap();
                    assert_close(
                        &[actual[&kind]],
                        &[value.as_f64().unwrap() as f32],
                        &format!("{name} event {e} {key}"),
                    );
                }
            }
        }
    }

    #[test]
    fn fuse_matches_python_reference() {
        let fixture = load("fuse.json");
        let cfg = FusionConfig::default();
        for case in fixture["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let fused = fuse(&fixture_profiles(case), &fixture_components(case), &cfg).unwrap();
            let expected = matrix(&case["fused"]);
            for e in 0..expected.rows() {
                assert_close(fused.scores.row(e), expected.row(e), &format!("{name} row {e}"));
            }
        }
    }

    #[test]
    fn mismatched_event_count_is_rejected() {
        let component = Component {
            kind: ComponentKind::VisualDense,
            raw: Matrix::zeros(2, 3),
            coverage: None,
        };
        let one_profile = [EventProfile {
            text: Some("a dog".into()),
            has_images: false,
        }];
        assert!(fuse(&one_profile, &[component], &FusionConfig::default()).is_err());
    }
}
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib fuse`
Expected: FAIL to compile (`FusionConfig`, `fuse`, … not found).

- [ ] **Step 4: Implement fusion above the test module**

```rust
//! Text-routed, reliability-weighted fusion of calibrated components into `S[e, f]`.
//!
//! Port of `hcmai/retrieval/evidence/fusion.py` (`EventModalityRouter`,
//! `TemporalFusionScorer.fuse_profiles`, mode `adaptive_p0`). Per event, each
//! component's base weight is boosted by text cues (speech → ASR, visual →
//! visual/context), multiplied by its calibrated reliability, and the weighted
//! mean is taken per frame over the components that cover that frame. Frames no
//! component covers fall back to calibrated visual evidence. OCR/title routes no
//! longer exist; the `robust_calibration`, `confidence_gating` and
//! `event_routing` switches (all on in Python) are not ported.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use super::calibrate::{calibrate, Calibrated, CalibrationConfig, ReliabilityMode, Support};
use super::{Component, ComponentKind, Matrix, ScoreError};

/// Base weight of `visual_dense`.
pub const DEFAULT_WEIGHT_VISUAL_DENSE: f32 = 0.35;
/// Base weight of `context_dense`.
pub const DEFAULT_WEIGHT_CONTEXT_DENSE: f32 = 0.35;
/// Base weight of `visual_image`.
pub const DEFAULT_WEIGHT_VISUAL_IMAGE: f32 = 0.35;
/// Base weight of `asr_dense`.
pub const DEFAULT_WEIGHT_ASR_DENSE: f32 = 0.08;
/// Base weight of `bm25_context`.
pub const DEFAULT_WEIGHT_BM25_CONTEXT: f32 = 0.10;
/// Base weight of `bm25_asr`.
pub const DEFAULT_WEIGHT_BM25_ASR: f32 = 0.06;
/// Multiplier on visual/context weights when the event text has a visual cue.
pub const DEFAULT_VISUAL_BOOST: f32 = 1.4;
/// Multiplier on ASR weights when the event text has a speech cue.
pub const DEFAULT_SPEECH_BOOST: f32 = 5.0;

/// Speech cues (Vietnamese and English), verbatim from the Python router.
pub const SPEECH_CUES: &[&str] = &[
    "nói", "hỏi", "trả lời", "đối thoại", "phỏng vấn", "cho biết", "giới thiệu",
    "says", "asks", "answers", "talks", "speaks", "interview", "announces",
];

/// Visual cues (Vietnamese and English), verbatim from the Python router.
pub const VISUAL_CUES: &[&str] = &[
    "mặc", "cầm", "đặt", "đứng", "ngồi", "chạy", "xe", "đĩa", "màu",
    "wearing", "holds", "places", "stands", "sits", "runs", "plate", "color",
];

/// Phrase separator: multi-word cues are matched as whole phrases.
const SPACE: char = ' ';

/// Base fusion weight per component (`[search.fusion.weights]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ComponentWeights {
    /// See [`DEFAULT_WEIGHT_VISUAL_DENSE`].
    pub visual_dense: f32,
    /// See [`DEFAULT_WEIGHT_CONTEXT_DENSE`].
    pub context_dense: f32,
    /// See [`DEFAULT_WEIGHT_VISUAL_IMAGE`].
    pub visual_image: f32,
    /// See [`DEFAULT_WEIGHT_ASR_DENSE`].
    pub asr_dense: f32,
    /// See [`DEFAULT_WEIGHT_BM25_CONTEXT`].
    pub bm25_context: f32,
    /// See [`DEFAULT_WEIGHT_BM25_ASR`].
    pub bm25_asr: f32,
}

impl Default for ComponentWeights {
    fn default() -> Self {
        Self {
            visual_dense: DEFAULT_WEIGHT_VISUAL_DENSE,
            context_dense: DEFAULT_WEIGHT_CONTEXT_DENSE,
            visual_image: DEFAULT_WEIGHT_VISUAL_IMAGE,
            asr_dense: DEFAULT_WEIGHT_ASR_DENSE,
            bm25_context: DEFAULT_WEIGHT_BM25_CONTEXT,
            bm25_asr: DEFAULT_WEIGHT_BM25_ASR,
        }
    }
}

impl ComponentWeights {
    /// Base weight of one component.
    pub fn get(&self, kind: ComponentKind) -> f32 {
        match kind {
            ComponentKind::VisualDense => self.visual_dense,
            ComponentKind::ContextDense => self.context_dense,
            ComponentKind::VisualImage => self.visual_image,
            ComponentKind::AsrDense => self.asr_dense,
            ComponentKind::Bm25Context => self.bm25_context,
            ComponentKind::Bm25Asr => self.bm25_asr,
        }
    }
}

/// Fusion parameters (`[search.fusion]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FusionConfig {
    /// Calibration hyperparameters.
    pub calibration: CalibrationConfig,
    /// Base component weights.
    pub weights: ComponentWeights,
    /// See [`DEFAULT_VISUAL_BOOST`].
    pub visual_boost: f32,
    /// See [`DEFAULT_SPEECH_BOOST`].
    pub speech_boost: f32,
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self {
            calibration: CalibrationConfig::default(),
            weights: ComponentWeights::default(),
            visual_boost: DEFAULT_VISUAL_BOOST,
            speech_boost: DEFAULT_SPEECH_BOOST,
        }
    }
}

/// What one event offers to fusion.
#[derive(Debug, Clone, PartialEq)]
pub struct EventProfile {
    /// Event text; `None` for image-only events (text components get weight 0).
    pub text: Option<String>,
    /// Whether the event has reference images (enables `visual_image`).
    pub has_images: bool,
}

/// NFKC, lowercase, punctuation → space, collapsed whitespace (Python `\w` semantics).
pub fn normalize_text(text: &str) -> String {
    let lowered = text.nfkc().collect::<String>().to_lowercase();
    let cleaned: String = lowered
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c.is_whitespace() {
                c
            } else {
                SPACE
            }
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn cue_matches(text: &str, tokens: &HashSet<&str>, cue: &str) -> bool {
    if cue.contains(SPACE) {
        format!(" {text} ").contains(&format!(" {cue} "))
    } else {
        tokens.contains(cue)
    }
}

/// Unnormalized per-component weights for one event (the Python router).
pub fn multipliers(profile: &EventProfile, cfg: &FusionConfig) -> HashMap<ComponentKind, f32> {
    let mut weights: HashMap<ComponentKind, f32> = ComponentKind::ALL
        .into_iter()
        .map(|kind| (kind, cfg.weights.get(kind)))
        .collect();
    if !profile.has_images {
        weights.insert(ComponentKind::VisualImage, 0.0);
    }

    let Some(text) = profile.text.as_deref() else {
        // Image-only event: only reference-image evidence can speak for it.
        for (kind, weight) in weights.iter_mut() {
            if *kind != ComponentKind::VisualImage {
                *weight = 0.0;
            }
        }
        return weights;
    };

    let cleaned = normalize_text(text);
    if cleaned.is_empty() {
        return weights;
    }
    let tokens: HashSet<&str> = cleaned.split(SPACE).collect();

    if SPEECH_CUES.iter().any(|cue| cue_matches(&cleaned, &tokens, cue)) {
        for kind in [ComponentKind::AsrDense, ComponentKind::Bm25Asr] {
            *weights.get_mut(&kind).expect("all kinds present") *= cfg.speech_boost;
        }
    }
    if VISUAL_CUES.iter().any(|cue| cue_matches(&cleaned, &tokens, cue)) {
        for kind in [ComponentKind::VisualDense, ComponentKind::ContextDense] {
            *weights.get_mut(&kind).expect("all kinds present") *= cfg.visual_boost;
        }
    }
    weights
}

/// Fused scores plus the calibrated components they came from (kept for debugging/UI).
#[derive(Debug, Clone, PartialEq)]
pub struct Fused {
    /// `[event_count, frame_count]` fused `S`.
    pub scores: Matrix,
    /// Calibrated components, in input order.
    pub calibrated: Vec<(ComponentKind, Calibrated)>,
}

/// Calibrate every component and fuse them per event; see the module docs.
pub fn fuse(
    profiles: &[EventProfile],
    components: &[Component],
    cfg: &FusionConfig,
) -> Result<Fused, ScoreError> {
    let first = components
        .first()
        .ok_or_else(|| ScoreError::Shape("no components to fuse".into()))?;
    let (events, frames) = (first.raw.rows(), first.raw.cols());
    validate_shapes(profiles.len(), events, frames, components)?;

    let calibrated: Vec<(ComponentKind, Calibrated)> = components
        .iter()
        .map(|c| (c.kind, calibrate_component(c, &cfg.calibration)))
        .collect();

    let mut fused = Matrix::zeros(events, frames);
    for (e, profile) in profiles.iter().enumerate() {
        let weights = multipliers(profile, cfg);
        let mut numerator = vec![0.0_f32; frames];
        let mut denominator = vec![0.0_f32; frames];

        for (component, (_, cal)) in components.iter().zip(&calibrated) {
            let base = weights[&component.kind];
            if base <= 0.0 {
                continue;
            }
            let weight = base * cal.reliability[e];
            if weight <= 0.0 {
                continue;
            }
            let scores = cal.scores.row(e);
            for f in 0..frames {
                // Uncovered frames were never evaluated: they must not pull the
                // weighted mean towards zero.
                let covered = component.coverage.as_ref().is_none_or(|c| c[f]);
                if covered {
                    numerator[f] += weight * scores[f];
                    denominator[f] += weight;
                }
            }
        }

        let fallback = fallback_row(e, profile, &calibrated);
        let out = fused.row_mut(e);
        for f in 0..frames {
            if denominator[f] > 0.0 {
                out[f] = numerator[f] / denominator[f];
            } else if let Some(row) = fallback {
                out[f] = row[f];
            }
        }
    }

    Ok(Fused {
        scores: fused,
        calibrated,
    })
}

fn validate_shapes(
    profile_count: usize,
    events: usize,
    frames: usize,
    components: &[Component],
) -> Result<(), ScoreError> {
    if profile_count != events {
        return Err(ScoreError::Shape(format!(
            "{profile_count} profiles for {events} event rows"
        )));
    }
    for c in components {
        if c.raw.rows() != events || c.raw.cols() != frames {
            return Err(ScoreError::Shape(format!(
                "{} is {}x{}, expected {events}x{frames}",
                c.kind.name(),
                c.raw.rows(),
                c.raw.cols()
            )));
        }
        if c.coverage.as_ref().is_some_and(|cov| cov.len() != frames) {
            return Err(ScoreError::Shape(format!(
                "{} coverage length differs from {frames} frames",
                c.kind.name()
            )));
        }
    }
    Ok(())
}

fn calibrate_component(component: &Component, cfg: &CalibrationConfig) -> Calibrated {
    let support = match &component.coverage {
        Some(coverage) => Support::Coverage(coverage),
        None if component.kind.is_bm25() => Support::Positive,
        None => Support::All,
    };
    let mode = if component.kind.is_bm25() {
        ReliabilityMode::Binary
    } else {
        ReliabilityMode::Contrast
    };
    calibrate(&component.raw, support, mode, cfg)
}

/// Python: `visual_dense` if the event has text, else `visual_image` if it has images.
fn fallback_row<'a>(
    event: usize,
    profile: &EventProfile,
    calibrated: &'a [(ComponentKind, Calibrated)],
) -> Option<&'a [f32]> {
    let find = |kind: ComponentKind| {
        calibrated
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, c)| c.scores.row(event))
    };
    match (find(ComponentKind::VisualDense), find(ComponentKind::VisualImage)) {
        (Some(row), _) if profile.text.is_some() => Some(row),
        (_, Some(row)) if profile.has_images => Some(row),
        _ => None,
    }
}
```

`Option::is_none_or` needs Rust ≥ 1.82; the toolchain is 1.100.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib fuse`
Expected: PASS (4 tests).

- [ ] **Step 6: Lint, format, commit**

Run `cargo fmt`, then `cargo clippy --all-targets -- -D warnings`, each wrapped and one at a time. Expected: clean.

```bash
git add Cargo.toml Cargo.lock src/score/fuse.rs
git commit -m "feat(score): text-routed reliability fusion (golden-tested)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- Cargo.toml Cargo.lock src/score/fuse.rs
```

---

### Task 4: ASR segment → frame projection

**Files:**
- Replace: `src/score/asr_projection.rs`

**Interfaces:**
- Consumes: `score::Matrix`, and the fixture `tests/fixtures/plan2/asr_projection.json`.
- Produces (all in `score::asr_projection`):
  - `DEFAULT_ASR_PROJECTION_MAX_GAP_MS: i64`
  - `Span<'a> { video_id: &'a str, start_ms: i64, end_ms: i64 }`
  - `covered_frames(frame_videos: &[String], frame_times: &[i64], spans: &[Span], max_gap_ms: i64) -> Vec<Vec<usize>>`
  - `coverage(covered: &[Vec<usize>], frame_count: usize) -> Vec<bool>`
  - `project(segment_scores: &Matrix, covered: &[Vec<usize>], frame_count: usize) -> Matrix`

- [ ] **Step 1: Write the failing tests**

Replace the file with the test module only:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_close, bools, i64s, load, matrix};

    #[test]
    fn projection_matches_python_reference() {
        let fx = load("asr_projection.json");
        let frame_videos: Vec<String> = fx["frame_videos"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let frame_times = i64s(&fx["frame_times"]);
        let segments = fx["segments"].as_array().unwrap();
        let spans: Vec<Span> = segments
            .iter()
            .map(|s| Span {
                video_id: s["video_id"].as_str().unwrap(),
                start_ms: s["start_ms"].as_i64().unwrap(),
                end_ms: s["end_ms"].as_i64().unwrap(),
            })
            .collect();

        let covered = covered_frames(
            &frame_videos,
            &frame_times,
            &spans,
            fx["max_gap_ms"].as_i64().unwrap(),
        );

        let expected_covered: Vec<Vec<usize>> = fx["covered"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| i64s(c).into_iter().map(|p| p as usize).collect())
            .collect();
        assert_eq!(covered, expected_covered);
        assert_eq!(coverage(&covered, frame_videos.len()), bools(&fx["coverage"]));

        let projected = project(&matrix(&fx["segment_scores"]), &covered, frame_videos.len());
        let expected = matrix(&fx["scores"]);
        for e in 0..expected.rows() {
            assert_close(projected.row(e), expected.row(e), &format!("event {e}"));
        }
    }

    #[test]
    fn empty_or_inverted_segment_covers_nothing() {
        let videos = vec!["v".to_string(); 2];
        let times = [0, 1_000];
        let spans = [Span {
            video_id: "v",
            start_ms: 500,
            end_ms: 500,
        }];
        assert_eq!(
            covered_frames(&videos, &times, &spans, DEFAULT_ASR_PROJECTION_MAX_GAP_MS),
            vec![Vec::<usize>::new()]
        );
    }
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib asr_projection`
Expected: FAIL to compile.

- [ ] **Step 3: Implement above the test module**

```rust
//! Projection of timestamped ASR segments onto candidate keyframes.
//!
//! Port of `SegmentProjectedASRIndex` (interval mode) and
//! `SegmentFrameProjector` from the Python reference. A segment `[start, end)`
//! covers every frame of its video inside the interval. If none is inside, it
//! covers the single frame nearest to its midpoint, but only when that frame is
//! within `max_gap_ms`. A frame's projected score is the maximum over the
//! segments covering it. Uncovered frames score 0 and are reported by the
//! coverage mask, so fusion treats them as "not evaluated" rather than "no
//! match". ASR stays timeline evidence: speech near a frame does not describe it.

use std::collections::HashMap;

use super::Matrix;

/// Furthest a segment midpoint may be from its fallback frame.
pub const DEFAULT_ASR_PROJECTION_MAX_GAP_MS: i64 = 5_000;

/// Floor-division divisor that turns `start + end` into the midpoint.
const MIDPOINT_DIVISOR: i64 = 2;

/// Time span of one ASR segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span<'a> {
    /// Video the segment belongs to.
    pub video_id: &'a str,
    /// Inclusive start.
    pub start_ms: i64,
    /// Exclusive end.
    pub end_ms: i64,
}

/// Frame positions (indices into `frame_videos`) covered by each span.
///
/// A span with `end_ms <= start_ms` or a negative start covers nothing (Python
/// raised here; one bad segment must not abort a search).
pub fn covered_frames(
    frame_videos: &[String],
    frame_times: &[i64],
    spans: &[Span],
    max_gap_ms: i64,
) -> Vec<Vec<usize>> {
    let mut by_video: HashMap<&str, Vec<usize>> = HashMap::new();
    for (position, video_id) in frame_videos.iter().enumerate() {
        by_video.entry(video_id.as_str()).or_default().push(position);
    }

    spans
        .iter()
        .map(|span| {
            if span.start_ms < 0 || span.end_ms <= span.start_ms {
                return Vec::new();
            }
            let Some(positions) = by_video.get(span.video_id) else {
                return Vec::new();
            };

            let inside: Vec<usize> = positions
                .iter()
                .copied()
                .filter(|&p| (span.start_ms..span.end_ms).contains(&frame_times[p]))
                .collect();
            if !inside.is_empty() {
                return inside;
            }
            nearest_to_midpoint(positions, frame_times, span, max_gap_ms)
                .into_iter()
                .collect()
        })
        .collect()
}

/// Nearest frame to the midpoint; ties go to the earlier timestamp, then the lower position.
fn nearest_to_midpoint(
    positions: &[usize],
    frame_times: &[i64],
    span: &Span,
    max_gap_ms: i64,
) -> Option<usize> {
    let midpoint = (span.start_ms + span.end_ms).div_euclid(MIDPOINT_DIVISOR);
    let best = positions
        .iter()
        .copied()
        .min_by_key(|&p| ((frame_times[p] - midpoint).abs(), frame_times[p], p))?;
    ((frame_times[best] - midpoint).abs() <= max_gap_ms).then_some(best)
}

/// Per-frame flag: covered by at least one segment.
pub fn coverage(covered: &[Vec<usize>], frame_count: usize) -> Vec<bool> {
    let mut mask = vec![false; frame_count];
    for &position in covered.iter().flatten() {
        mask[position] = true;
    }
    mask
}

/// Project `[event_count, segment_count]` scores to `[event_count, frame_count]`
/// by taking the max over covering segments; uncovered frames score 0.
pub fn project(segment_scores: &Matrix, covered: &[Vec<usize>], frame_count: usize) -> Matrix {
    let events = segment_scores.rows();
    let mut out = Matrix::filled(events, frame_count, f32::NEG_INFINITY);

    for (segment, positions) in covered.iter().enumerate() {
        for e in 0..events {
            let score = segment_scores.get(e, segment);
            let row = out.row_mut(e);
            for &p in positions {
                if score > row[p] {
                    row[p] = score;
                }
            }
        }
    }

    for e in 0..events {
        for cell in out.row_mut(e) {
            if *cell == f32::NEG_INFINITY {
                *cell = 0.0;
            }
        }
    }
    out
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib asr_projection`
Expected: PASS (2 tests).

- [ ] **Step 5: Lint, format, commit**

Run `cargo fmt` and `cargo clippy --all-targets -- -D warnings`, wrapped. Then:

```bash
git add src/score/asr_projection.rs
git commit -m "feat(score): ASR segment-to-frame interval projection (golden-tested)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- src/score/asr_projection.rs
```

---

### Task 5: Static DP decoder

**Files:**
- Create: `src/decode/mod.rs`, `src/decode/dp.rs`
- Modify: `src/lib.rs` (add `pub mod decode;` after `pub mod constants;`)

**Interfaces:**
- Consumes: `score::Matrix`, and the fixture `tests/fixtures/plan2/dp.json`.
- Produces (all in `decode::dp`):
  - `DecodeConfig { lambda_gap_per_ms: f64, event_power: f64, top_paths: usize, paths_per_video: usize, path_min_separation_ms: i64 }`
  - `DecodeError`
  - `Path { positions: Vec<usize>, score: f64 }`
  - `ConditionedPath { path: Path, focus_position: usize, focus_timestamp_ms: i64 }`
  - `VideoInput<'a> { scores: &'a Matrix, timestamps_ms: &'a [i64] }`
  - `RankedPath { video: usize, path: Path }`
  - `align(scores, timestamps_ms, allowed: Option<&[bool]>, cfg, paths: usize, min_separation_ms: i64) -> Result<Vec<Path>, DecodeError>`
  - `align_conditioned(scores, timestamps_ms, focus_event: usize, allowed, cfg, max_paths: usize, min_separation_ms: i64) -> Result<Vec<ConditionedPath>, DecodeError>`
  - `rank_paths(videos: &[VideoInput], cfg) -> Result<Vec<RankedPath>, DecodeError>`
  - `allowed` is a row-major `[event_count × frame_count]` mask; `false` forbids that event at that frame (EventTrail Reject/Keep in Plan 3).

- [ ] **Step 1: Write `src/decode/mod.rs`**

```rust
//! Chronological decoding of fused scores into ranked event paths.

pub mod dp;
```

and add `pub mod decode;` to `src/lib.rs` after `pub mod constants;`.

- [ ] **Step 2: Write the failing tests**

Create `src/decode/dp.rs` with the test module only:

```rust
#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::Value;

    use super::*;
    use crate::test_util::{assert_close_f64, flat_bools, i64s, load, matrix};

    struct Video {
        scores: Matrix,
        times: Vec<i64>,
    }

    fn videos(fixture: &Value) -> HashMap<String, Video> {
        fixture["videos"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(id, v)| {
                (
                    id.clone(),
                    Video {
                        scores: matrix(&v["scores"]),
                        times: i64s(&v["timestamps_ms"]),
                    },
                )
            })
            .collect()
    }

    fn config(lambda: f64, power: f64) -> DecodeConfig {
        DecodeConfig {
            lambda_gap_per_ms: lambda,
            event_power: power,
            ..DecodeConfig::default()
        }
    }

    fn check(actual: &Path, expected: &Value, what: &str) {
        let positions: Vec<usize> = i64s(&expected["positions"])
            .into_iter()
            .map(|p| p as usize)
            .collect();
        assert_eq!(actual.positions, positions, "{what} positions");
        assert_close_f64(actual.score, expected["score"].as_f64().unwrap(), what);
    }

    #[test]
    fn align_matches_python_reference() {
        let fixture = load("dp.json");
        let videos = videos(&fixture);
        for case in fixture["align"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let video = &videos[case["video"].as_str().unwrap()];
            let mask = case["allowed"].as_array().map(|_| flat_bools(&case["allowed"]));
            let cfg = config(
                case["lambda_gap"].as_f64().unwrap(),
                case["event_power"].as_f64().unwrap(),
            );

            let paths = align(
                &video.scores,
                &video.times,
                mask.as_deref(),
                &cfg,
                case["paths"].as_u64().unwrap() as usize,
                case["min_separation_ms"].as_i64().unwrap(),
            )
            .unwrap();

            let expected = case["expected"].as_array().unwrap();
            assert_eq!(paths.len(), expected.len(), "{name} path count");
            for (i, (path, exp)) in paths.iter().zip(expected).enumerate() {
                check(path, exp, &format!("{name} path {i}"));
            }
        }
    }

    #[test]
    fn conditioned_matches_python_reference() {
        let fixture = load("dp.json");
        let videos = videos(&fixture);
        for case in fixture["conditioned"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let video = &videos[case["video"].as_str().unwrap()];
            let mask = case["allowed"].as_array().map(|_| flat_bools(&case["allowed"]));

            let paths = align_conditioned(
                &video.scores,
                &video.times,
                case["focus_event"].as_u64().unwrap() as usize,
                mask.as_deref(),
                &config(DEFAULT_LAMBDA_GAP_PER_MS, DEFAULT_EVENT_POWER),
                case["max_paths"].as_u64().unwrap() as usize,
                case["min_separation_ms"].as_i64().unwrap(),
            )
            .unwrap();

            let expected = case["expected"].as_array().unwrap();
            assert_eq!(paths.len(), expected.len(), "{name} path count");
            for (i, (c, exp)) in paths.iter().zip(expected).enumerate() {
                check(&c.path, exp, &format!("{name} path {i}"));
                assert_eq!(c.focus_position as u64, exp["focus_position"].as_u64().unwrap());
                assert_eq!(c.focus_timestamp_ms, exp["focus_timestamp_ms"].as_i64().unwrap());
            }
        }
    }

    #[test]
    fn rank_matches_python_reference() {
        let fixture = load("dp.json");
        let videos = videos(&fixture);
        // Python passes the videos in this order.
        let order = ["v1", "v2", "v3", "v4"];
        let inputs: Vec<VideoInput> = order
            .iter()
            .map(|id| VideoInput {
                scores: &videos[*id].scores,
                timestamps_ms: &videos[*id].times,
            })
            .collect();

        for case in fixture["rank"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let cfg = DecodeConfig {
                top_paths: case["max_rows"].as_u64().unwrap() as usize,
                paths_per_video: case["paths_per_video"].as_u64().unwrap() as usize,
                path_min_separation_ms: case["path_min_separation_ms"].as_i64().unwrap(),
                ..DecodeConfig::default()
            };

            let ranked = rank_paths(&inputs, &cfg).unwrap();

            let expected = case["expected"].as_array().unwrap();
            assert_eq!(ranked.len(), expected.len(), "{name} row count");
            for (i, (row, exp)) in ranked.iter().zip(expected).enumerate() {
                assert_eq!(order[row.video], exp["video"].as_str().unwrap(), "{name} row {i}");
                check(&row.path, exp, &format!("{name} row {i}"));
            }
        }
    }

    #[test]
    fn ties_take_the_latest_predecessor() {
        // Event 0 scores frames 0 and 1 equally; with no gap penalty the
        // decoder must pick frame 1 as event 0 (numpy accumulate semantics).
        let scores = Matrix::from_rows(vec![vec![1.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]]);
        let paths = align(&scores, &[0, 1, 2], None, &config(0.0, 1.0), 1, 0).unwrap();
        assert_eq!(paths[0].positions, vec![1, 2]);
        assert_close_f64(paths[0].score, 2.0, "tie score");
    }

    #[test]
    fn focus_out_of_range_is_an_error() {
        let scores = Matrix::zeros(2, 3);
        let result = align_conditioned(&scores, &[0, 1, 2], 2, None, &DecodeConfig::default(), 1, 0);
        assert!(matches!(result, Err(DecodeError::FocusOutOfRange { .. })));
    }
}
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib dp`
Expected: FAIL to compile.

- [ ] **Step 4: Implement above the test module**

```rust
//! Static chronological DP: one frame per event, strictly increasing in time,
//! maximizing `Σ_e S[e, f_e] − λ Σ_{e>0} (t_{f_e} − t_{f_{e−1}})`.
//!
//! Port of `hcmai/temporal/dp.py`: `align_video`, `align_video_conditioned`
//! and `rank_paths`. The optional score-cluster diversification
//! (`cluster_delta`, default 0 = off) is not ported. Owns numbers only: no
//! identity, no I/O. Paths are column positions into the scores they were
//! decoded from; callers map positions back to `frame_id`/`timestamp_ms`.
//!
//! Tie rules follow numpy: a forward predecessor tie takes the **latest**
//! frame, a backward successor tie the **earliest**. Endpoints with equal
//! scores are taken in ascending position order (numpy's unstable argsort
//! left this unspecified).

use serde::{Deserialize, Serialize};

use crate::score::Matrix;

/// Time-gap penalty λ per millisecond between consecutive events.
pub const DEFAULT_LAMBDA_GAP_PER_MS: f64 = 1e-5;
/// Exponent applied to clipped scores (1.0 = scores used as-is).
pub const DEFAULT_EVENT_POWER: f64 = 1.0;
/// Ranked paths returned by a search.
pub const DEFAULT_TOP_PATHS: usize = 20;
/// Alternative paths one video may contribute.
pub const DEFAULT_PATHS_PER_VIDEO: usize = 1;
/// Minimum distance between the final events of two paths of one video.
pub const DEFAULT_PATH_MIN_SEPARATION_MS: i64 = 0;

/// `event_power` value that leaves scores untouched (no clipping, no power).
const IDENTITY_POWER: f64 = 1.0;

/// Decoder parameters (`[search.decode]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DecodeConfig {
    /// See [`DEFAULT_LAMBDA_GAP_PER_MS`].
    pub lambda_gap_per_ms: f64,
    /// See [`DEFAULT_EVENT_POWER`].
    pub event_power: f64,
    /// See [`DEFAULT_TOP_PATHS`].
    pub top_paths: usize,
    /// See [`DEFAULT_PATHS_PER_VIDEO`].
    pub paths_per_video: usize,
    /// See [`DEFAULT_PATH_MIN_SEPARATION_MS`].
    pub path_min_separation_ms: i64,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            lambda_gap_per_ms: DEFAULT_LAMBDA_GAP_PER_MS,
            event_power: DEFAULT_EVENT_POWER,
            top_paths: DEFAULT_TOP_PATHS,
            paths_per_video: DEFAULT_PATHS_PER_VIDEO,
            path_min_separation_ms: DEFAULT_PATH_MIN_SEPARATION_MS,
        }
    }
}

/// Invalid decoder input.
#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    /// The focused event index is not a row of the score matrix.
    #[error("focus event {focus} out of range for {events} events")]
    FocusOutOfRange {
        /// Requested event.
        focus: usize,
        /// Event count.
        events: usize,
    },
    /// The admissibility mask does not have one cell per score.
    #[error("allowed mask has {actual} cells, expected {expected}")]
    MaskShape {
        /// Mask length.
        actual: usize,
        /// `event_count × frame_count`.
        expected: usize,
    },
    /// One timestamp per frame column is required.
    #[error("{timestamps} timestamps for {frames} frames")]
    TimestampCount {
        /// Timestamps given.
        timestamps: usize,
        /// Frame columns.
        frames: usize,
    },
}

/// One chronological path: a column position per event.
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    /// Strictly increasing column positions, one per event.
    pub positions: Vec<usize>,
    /// Path score (sum of event scores minus the gap penalty).
    pub score: f64,
}

/// A best complete path constrained to pass through one focus frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ConditionedPath {
    /// The path.
    pub path: Path,
    /// Column position of the focused event.
    pub focus_position: usize,
    /// Timestamp of that column.
    pub focus_timestamp_ms: i64,
}

/// One video's scores for ranking.
#[derive(Debug, Clone, Copy)]
pub struct VideoInput<'a> {
    /// `[event_count, frame_count]` fused scores.
    pub scores: &'a Matrix,
    /// One timestamp per column, ascending.
    pub timestamps_ms: &'a [i64],
}

/// A ranked path and the index of its video in the input slice.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedPath {
    /// Index into the `videos` slice given to [`rank_paths`].
    pub video: usize,
    /// The path.
    pub path: Path,
}

/// Best `paths` chronological paths of one video, final events at least
/// `min_separation_ms` apart.
pub fn align(
    scores: &Matrix,
    timestamps_ms: &[i64],
    allowed: Option<&[bool]>,
    cfg: &DecodeConfig,
    paths: usize,
    min_separation_ms: i64,
) -> Result<Vec<Path>, DecodeError> {
    check_timestamps(scores, timestamps_ms)?;
    let Some(rows) = prepare(scores, allowed, cfg.event_power)? else {
        return Ok(Vec::new());
    };
    let events = rows.len();
    let weighted_time = weighted_time(timestamps_ms, cfg.lambda_gap_per_ms);

    let mut current = rows[0].clone();
    let mut back = vec![vec![0_usize; scores.cols()]; events];
    for e in 1..events {
        let (value, predecessor) = forward_step(&current, &rows[e], &weighted_time);
        current = value;
        back[e] = predecessor;
    }

    let mut results = Vec::new();
    let mut accepted: Vec<i64> = Vec::new();
    for endpoint in descending_order(&current) {
        if results.len() >= paths || !current[endpoint].is_finite() {
            break;
        }
        let timestamp = timestamps_ms[endpoint];
        if is_too_close(timestamp, &accepted, min_separation_ms) {
            continue;
        }
        accepted.push(timestamp);

        // Walk back one stored predecessor per earlier event.
        let mut positions = vec![endpoint];
        let mut position = endpoint;
        for e in (1..events).rev() {
            position = back[e][position];
            positions.push(position);
        }
        positions.reverse();
        results.push(Path {
            positions,
            score: current[endpoint],
        });
    }
    Ok(results)
}

/// Best complete paths whose `focus_event` lands on each candidate frame,
/// scored as `prefix + suffix − S[focus, f]` (EventTrail's `C_e(f)`).
pub fn align_conditioned(
    scores: &Matrix,
    timestamps_ms: &[i64],
    focus_event: usize,
    allowed: Option<&[bool]>,
    cfg: &DecodeConfig,
    max_paths: usize,
    min_separation_ms: i64,
) -> Result<Vec<ConditionedPath>, DecodeError> {
    let events = scores.rows();
    if focus_event >= events {
        return Err(DecodeError::FocusOutOfRange {
            focus: focus_event,
            events,
        });
    }
    check_timestamps(scores, timestamps_ms)?;
    let Some(rows) = prepare(scores, allowed, cfg.event_power)? else {
        return Ok(Vec::new());
    };
    let frames = scores.cols();
    let weighted_time = weighted_time(timestamps_ms, cfg.lambda_gap_per_ms);

    // Forward pass: best path ending at (e, t).
    let mut prefix = vec![vec![f64::NEG_INFINITY; frames]; events];
    let mut back = vec![vec![0_usize; frames]; events];
    prefix[0] = rows[0].clone();
    for e in 1..events {
        let (value, predecessor) = forward_step(&prefix[e - 1], &rows[e], &weighted_time);
        prefix[e] = value;
        back[e] = predecessor;
    }

    // Backward pass: best path starting at (e, t).
    let mut suffix = vec![vec![f64::NEG_INFINITY; frames]; events];
    let mut successor = vec![vec![0_usize; frames]; events];
    suffix[events - 1] = rows[events - 1].clone();
    for e in (0..events - 1).rev() {
        let (value, next) = backward_step(&suffix[e + 1], &rows[e], &weighted_time);
        suffix[e] = value;
        successor[e] = next;
    }

    let conditioned: Vec<f64> = (0..frames)
        .map(|t| {
            let (p, s, x) = (prefix[focus_event][t], suffix[focus_event][t], rows[focus_event][t]);
            if p.is_finite() && s.is_finite() && x.is_finite() {
                p + s - x
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    let mut results = Vec::new();
    let mut accepted: Vec<i64> = Vec::new();
    for focus in descending_order(&conditioned) {
        if results.len() >= max_paths || !conditioned[focus].is_finite() {
            break;
        }
        let timestamp = timestamps_ms[focus];
        if is_too_close(timestamp, &accepted, min_separation_ms) {
            continue;
        }
        accepted.push(timestamp);

        let mut left = Vec::new();
        let mut position = focus;
        for e in (1..=focus_event).rev() {
            position = back[e][position];
            left.push(position);
        }
        left.reverse();

        let mut right = Vec::new();
        let mut position = focus;
        for e in focus_event..events - 1 {
            position = successor[e][position];
            right.push(position);
        }

        let positions = left
            .into_iter()
            .chain(std::iter::once(focus))
            .chain(right)
            .collect();
        results.push(ConditionedPath {
            path: Path {
                positions,
                score: conditioned[focus],
            },
            focus_position: focus,
            focus_timestamp_ms: timestamp,
        });
    }
    Ok(results)
}

/// Rank paths across videos, each video's best path first (Python `rank_paths`).
pub fn rank_paths(videos: &[VideoInput], cfg: &DecodeConfig) -> Result<Vec<RankedPath>, DecodeError> {
    if videos.is_empty() || cfg.top_paths == 0 {
        return Ok(Vec::new());
    }

    // Ask each video for enough alternatives that level-wise ranking can fill
    // `top_paths` even when some videos have no valid path.
    let depth = cfg.paths_per_video.max(cfg.top_paths.div_ceil(videos.len()));
    let per_video: Vec<Vec<Path>> = videos
        .iter()
        .map(|v| align(v.scores, v.timestamps_ms, None, cfg, depth, cfg.path_min_separation_ms))
        .collect::<Result<_, _>>()?;

    if cfg.paths_per_video > 1 {
        // Global ranking lets one video surface a second, separated moment.
        let mut all: Vec<RankedPath> = per_video
            .into_iter()
            .enumerate()
            .flat_map(|(video, paths)| paths.into_iter().map(move |path| RankedPath { video, path }))
            .collect();
        all.sort_by(|a, b| b.path.score.total_cmp(&a.path.score));
        all.truncate(cfg.top_paths);
        return Ok(all);
    }

    // Level 0 holds every video's best path, level 1 the second best, and so on.
    // Sorting only inside a level keeps the result diverse across videos.
    let mut rows = Vec::new();
    for level in 0..depth {
        let mut level_rows: Vec<RankedPath> = per_video
            .iter()
            .enumerate()
            .filter_map(|(video, paths)| {
                paths.get(level).map(|path| RankedPath {
                    video,
                    path: path.clone(),
                })
            })
            .collect();
        level_rows.sort_by(|a, b| b.path.score.total_cmp(&a.path.score));
        rows.extend(level_rows);
        if rows.len() >= cfg.top_paths {
            break;
        }
    }
    rows.truncate(cfg.top_paths);
    Ok(rows)
}

fn check_timestamps(scores: &Matrix, timestamps_ms: &[i64]) -> Result<(), DecodeError> {
    if timestamps_ms.len() == scores.cols() {
        Ok(())
    } else {
        Err(DecodeError::TimestampCount {
            timestamps: timestamps_ms.len(),
            frames: scores.cols(),
        })
    }
}

/// f64 rows after power scaling and masking; `None` when fewer frames than events.
fn prepare(
    scores: &Matrix,
    allowed: Option<&[bool]>,
    event_power: f64,
) -> Result<Option<Vec<Vec<f64>>>, DecodeError> {
    let (events, frames) = (scores.rows(), scores.cols());
    if let Some(mask) = allowed {
        if mask.len() != events * frames {
            return Err(DecodeError::MaskShape {
                actual: mask.len(),
                expected: events * frames,
            });
        }
    }
    if frames < events {
        return Ok(None);
    }

    let mut rows: Vec<Vec<f64>> = (0..events)
        .map(|e| {
            scores
                .row(e)
                .iter()
                .map(|&v| {
                    let v = f64::from(v);
                    if event_power == IDENTITY_POWER {
                        v
                    } else {
                        v.max(0.0).powf(event_power)
                    }
                })
                .collect()
        })
        .collect();

    if let Some(mask) = allowed {
        for (e, row) in rows.iter_mut().enumerate() {
            for (f, cell) in row.iter_mut().enumerate() {
                if !mask[e * frames + f] {
                    *cell = f64::NEG_INFINITY;
                }
            }
        }
    }
    Ok(Some(rows))
}

fn weighted_time(timestamps_ms: &[i64], lambda_gap_per_ms: f64) -> Vec<f64> {
    timestamps_ms
        .iter()
        .map(|&t| lambda_gap_per_ms * t as f64)
        .collect()
}

/// `value[t] = current[t] − λt_t + max_{s<t}(previous[s] + λt_s)`, plus the
/// argmax (latest on ties). Splitting the penalty this way turns the O(n²)
/// predecessor search into a running maximum. `t = 0` is unreachable.
fn forward_step(previous: &[f64], current: &[f64], weighted_time: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let n = previous.len();
    let mut value = vec![f64::NEG_INFINITY; n];
    let mut back = vec![0_usize; n];
    let mut running = f64::NEG_INFINITY;
    let mut argmax = 0_usize;

    for t in 0..n {
        if t >= 1 {
            // `running`/`argmax` summarize predecessors 0..t−1 here.
            value[t] = current[t] - weighted_time[t] + running;
            back[t] = argmax;
        }
        let shifted = previous[t] + weighted_time[t];
        running = if t == 0 { shifted } else { running.max(shifted) };
        if shifted == running {
            argmax = t;
        }
    }
    (value, back)
}

/// `value[t] = current[t] + λt_t + max_{u>t}(next[u] − λt_u)`, plus the argmax
/// (earliest on ties), mirroring the Python right-to-left scan with `>=`.
fn backward_step(next: &[f64], current: &[f64], weighted_time: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let n = next.len();
    let mut value = vec![f64::NEG_INFINITY; n];
    let mut successor = vec![0_usize; n];
    let mut best = f64::NEG_INFINITY;
    let mut best_index = 0_usize;

    for t in (0..n).rev() {
        // `best`/`best_index` summarize successors t+1..n−1 here.
        let has_successor = t + 1 < n && best.is_finite();
        if has_successor {
            successor[t] = best_index;
            if current[t].is_finite() {
                value[t] = current[t] + weighted_time[t] + best;
            }
        }
        let shifted = next[t] - weighted_time[t];
        if shifted >= best {
            best = shifted;
            best_index = t;
        }
    }
    (value, successor)
}

/// Indices by descending value; equal values keep ascending index order.
fn descending_order(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    order
}

fn is_too_close(timestamp: i64, accepted: &[i64], min_separation_ms: i64) -> bool {
    accepted
        .iter()
        .any(|&taken| (timestamp - taken).abs() < min_separation_ms)
}
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib dp`
Expected: PASS (5 tests).

If a fixture case fails only by the **order of two paths with the same score**, check that the scores really are equal to within 1e-9. If they are, numpy's unstable argsort took the other order. In that case, add the comment `// tie: numpy argsort order` next to an assertion that accepts either order for that one case. Do not change `descending_order`, and report it.

- [ ] **Step 6: Lint, format, commit**

Run `cargo fmt` and `cargo clippy --all-targets -- -D warnings`, wrapped. Then:

```bash
git add src/lib.rs src/decode
git commit -m "feat(decode): static chronological DP, conditioned DP and path ranking (golden-tested)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- src/lib.rs src/decode
```

---

### Task 6: Tier 1 — candidate videos

**Files:**
- Replace: `src/score/tier1.rs`

**Interfaces:**
- Consumes:
  - From `store`: `Store::{search_vector, search_fts, count_rows}`, `StoreConfig`, `Hit { id, video_id, score }`, and `FRAMES_TABLE`, `ASR_TABLE`, `COL_VIS`, `COL_CTX_VEC`, `COL_CONTEXT`, `COL_TEXT`, `COL_TEXT_VEC`.
  - From `score`: `EventVectors`, `ScoreError`.
- Produces (all in `score::tier1`):
  - `Tier1Config { top_k: usize, rrf_k: f64, max_candidate_videos: usize }`
  - `video_ranking(&[Hit]) -> Vec<String>`
  - `rrf_merge(&[Vec<String>], rrf_k: f64, max_videos: usize) -> Vec<String>`
  - `async candidate_videos(&Store, &[EventVectors], &Tier1Config, &StoreConfig) -> Result<Vec<String>, ScoreError>`

- [ ] **Step 1: Write the failing tests**

Replace the file with the test module only:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn hit(id: &str, video: &str, score: f32) -> Hit {
        Hit {
            id: id.into(),
            video_id: video.into(),
            score,
        }
    }

    #[test]
    fn ranking_sorts_by_score_and_dedups_videos() {
        let hits = [hit("a/1", "a", 0.2), hit("b/1", "b", 0.9), hit("a/2", "a", 0.5)];
        assert_eq!(video_ranking(&hits), vec!["b", "a"]);
    }

    #[test]
    fn rrf_sums_reciprocal_ranks() {
        // b: 1/62 + 1/61 > a: 1/61 > c: 1/62.
        let rankings = vec![vec!["a".to_string(), "b".into()], vec!["b".into(), "c".into()]];
        assert_eq!(rrf_merge(&rankings, DEFAULT_TIER1_RRF_K, 2), vec!["b", "a"]);
        assert_eq!(rrf_merge(&rankings, DEFAULT_TIER1_RRF_K, 10), vec!["b", "a", "c"]);
    }

    #[test]
    fn rrf_ties_break_by_video_id() {
        let rankings = vec![vec!["z".to_string()], vec!["y".to_string()]];
        assert_eq!(rrf_merge(&rankings, DEFAULT_TIER1_RRF_K, 10), vec!["y", "z"]);
    }
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib tier1`
Expected: FAIL to compile.

- [ ] **Step 3: Implement above the test module**

```rust
//! Tier 1: pick candidate videos before exact scoring.
//!
//! For every event and channel (visual ANN, FrameContext ANN and BM25, ASR ANN
//! and BM25, reference-image ANN) take the top `top_k` hits, turn them into a
//! video ranking, and merge all rankings with reciprocal rank fusion.
//! **PROPOSED** (spec §5.1): Python scored the full corpus. A video missed here
//! can only be recovered by revising the Query Hypothesis.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::{EventVectors, ScoreError};
use crate::store::{
    Hit, Store, StoreConfig, ASR_TABLE, COL_CONTEXT, COL_CTX_VEC, COL_TEXT, COL_TEXT_VEC,
    COL_VIS, FRAMES_TABLE,
};

/// Hits taken per (event, channel). **PROPOSED**, measured in step 5.
pub const DEFAULT_TIER1_TOP_K: usize = 100;
/// RRF constant `k` in `1 / (k + rank)`.
pub const DEFAULT_TIER1_RRF_K: f64 = 60.0;
/// Videos passed to tier 2. **PROPOSED**, measured in step 5.
pub const DEFAULT_MAX_CANDIDATE_VIDEOS: usize = 50;

/// Tier-1 parameters (`[search.tier1]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Tier1Config {
    /// See [`DEFAULT_TIER1_TOP_K`].
    pub top_k: usize,
    /// See [`DEFAULT_TIER1_RRF_K`].
    pub rrf_k: f64,
    /// See [`DEFAULT_MAX_CANDIDATE_VIDEOS`].
    pub max_candidate_videos: usize,
}

impl Default for Tier1Config {
    fn default() -> Self {
        Self {
            top_k: DEFAULT_TIER1_TOP_K,
            rrf_k: DEFAULT_TIER1_RRF_K,
            max_candidate_videos: DEFAULT_MAX_CANDIDATE_VIDEOS,
        }
    }
}

/// Videos in order of their best hit (each video once).
pub fn video_ranking(hits: &[Hit]) -> Vec<String> {
    let mut sorted: Vec<&Hit> = hits.iter().collect();
    sorted.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut seen = HashSet::new();
    sorted
        .into_iter()
        .filter(|hit| seen.insert(hit.video_id.as_str()))
        .map(|hit| hit.video_id.clone())
        .collect()
}

/// Reciprocal rank fusion (1-based ranks); ties are broken by `video_id`.
pub fn rrf_merge(rankings: &[Vec<String>], rrf_k: f64, max_videos: usize) -> Vec<String> {
    let mut scores: HashMap<&str, f64> = HashMap::new();
    for ranking in rankings {
        for (index, video) in ranking.iter().enumerate() {
            let rank = (index + 1) as f64;
            *scores.entry(video.as_str()).or_default() += 1.0 / (rrf_k + rank);
        }
    }
    let mut merged: Vec<(&str, f64)> = scores.into_iter().collect();
    merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    merged
        .into_iter()
        .take(max_videos)
        .map(|(video, _)| video.to_string())
        .collect()
}

/// Candidate videos for `events`; ASR channels are skipped when the collection has no ASR.
pub async fn candidate_videos(
    store: &Store,
    events: &[EventVectors],
    cfg: &Tier1Config,
    store_cfg: &StoreConfig,
) -> Result<Vec<String>, ScoreError> {
    let has_asr = store.count_rows(ASR_TABLE).await? > 0;
    let mut rankings: Vec<Vec<String>> = Vec::new();

    for event in events {
        if let Some(vector) = &event.visual_text {
            let hits = store
                .search_vector(FRAMES_TABLE, COL_VIS, vector, cfg.top_k, None, store_cfg)
                .await?;
            rankings.push(video_ranking(&hits));
        }
        if let Some(vector) = &event.text_vec {
            let hits = store
                .search_vector(FRAMES_TABLE, COL_CTX_VEC, vector, cfg.top_k, None, store_cfg)
                .await?;
            rankings.push(video_ranking(&hits));
            if has_asr {
                let hits = store
                    .search_vector(ASR_TABLE, COL_TEXT_VEC, vector, cfg.top_k, None, store_cfg)
                    .await?;
                rankings.push(video_ranking(&hits));
            }
        }
        if let Some(text) = &event.text {
            let hits = store
                .search_fts(FRAMES_TABLE, COL_CONTEXT, text, cfg.top_k, None)
                .await?;
            rankings.push(video_ranking(&hits));
            if has_asr {
                let hits = store
                    .search_fts(ASR_TABLE, COL_TEXT, text, cfg.top_k, None)
                    .await?;
                rankings.push(video_ranking(&hits));
            }
        }
        for image in &event.images {
            let hits = store
                .search_vector(FRAMES_TABLE, COL_VIS, image, cfg.top_k, None, store_cfg)
                .await?;
            rankings.push(video_ranking(&hits));
        }
    }

    Ok(rrf_merge(&rankings, cfg.rrf_k, cfg.max_candidate_videos))
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib tier1`
Expected: PASS (3 tests).

- [ ] **Step 5: Lint, format, commit**

Run `cargo fmt` and `cargo clippy --all-targets -- -D warnings`, wrapped. Then:

```bash
git add src/score/tier1.rs
git commit -m "feat(score): tier-1 candidate videos via per-channel hits and RRF

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- src/score/tier1.rs
```

---

### Task 7: Tier 2 — raw component matrices

**Files:**
- Replace: `src/score/tier2.rs`

**Interfaces:**
- Consumes:
  - From `store`: `Store::search_fts`, `FrameRow`, `AsrRow`, `Hit`, `sql_in_list`, and `FRAMES_TABLE`, `ASR_TABLE`, `COL_CONTEXT`, `COL_TEXT`, `COL_VIDEO_ID`.
  - From `score::asr_projection`: `Span`, `covered_frames`, `coverage`, `project`.
  - From `score`: `Component`, `ComponentKind`, `EventVectors`, `Matrix`, `ScoreError`.
- Produces (all in `score::tier2`):
  - `sort_frames(&mut [FrameRow])`
  - `dense_scores(queries: &[Option<&[f32]>], vectors: &[&[f32]]) -> Matrix`
  - `image_scores(images: &[&[Vec<f32>]], vectors: &[&[f32]]) -> Matrix`
  - `hits_to_row(hits: &[Hit], index: &HashMap<&str, usize>, len: usize) -> Vec<f32>`
  - `async build_components(store, events: &[EventVectors], frames: &[FrameRow], asr: &[AsrRow], candidates: &[String], asr_max_gap_ms: i64) -> Result<Vec<Component>, ScoreError>`
- The `frames` passed in must already be sorted by `sort_frames`; their order defines the matrix columns. Component order is `VisualDense`, `ContextDense`, `AsrDense`*, `Bm25Context`, `Bm25Asr`*, `VisualImage`**:
  - `*` only when `asr` is non-empty.
  - `**` only when some event has images.

- [ ] **Step 1: Write the failing tests**

Replace the file with the test module only:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn frame(video: &str, ts: i64) -> FrameRow {
        FrameRow {
            frame_id: format!("{video}/{ts}"),
            video_id: video.into(),
            timestamp_ms: ts,
            image_path: String::new(),
            context: String::new(),
            vis: vec![],
            ctx_vec: vec![],
        }
    }

    #[test]
    fn frames_sort_by_video_then_time() {
        let mut frames = vec![frame("b", 0), frame("a", 2_000), frame("a", 1_000)];
        sort_frames(&mut frames);
        let ids: Vec<&str> = frames.iter().map(|f| f.frame_id.as_str()).collect();
        assert_eq!(ids, ["a/1000", "a/2000", "b/0"]);
    }

    #[test]
    fn dense_rows_without_query_stay_zero() {
        let frames: [&[f32]; 2] = [&[1.0, 0.0], &[0.6, 0.8]];
        let query: &[f32] = &[0.0, 1.0];
        let scores = dense_scores(&[Some(query), None], &frames);
        assert_eq!(scores.row(0), &[0.0, 0.8]);
        assert_eq!(scores.row(1), &[0.0, 0.0]);
    }

    #[test]
    fn image_scores_take_max_over_exemplars() {
        let frames: [&[f32]; 2] = [&[1.0, 0.0], &[0.0, 1.0]];
        let refs = [vec![vec![1.0_f32, 0.0], vec![0.0_f32, 1.0]], vec![]];
        let slices: Vec<&[Vec<f32>]> = refs.iter().map(Vec::as_slice).collect();
        let scores = image_scores(&slices, &frames);
        assert_eq!(scores.row(0), &[1.0, 1.0]);
        assert_eq!(scores.row(1), &[0.0, 0.0]);
    }

    #[test]
    fn bm25_misses_are_zero() {
        let index: HashMap<&str, usize> = [("a/0", 0), ("a/1", 1), ("a/2", 2)].into_iter().collect();
        let hits = [Hit {
            id: "a/2".into(),
            video_id: "a".into(),
            score: 3.5,
        }];
        assert_eq!(hits_to_row(&hits, &index, 3), vec![0.0, 0.0, 3.5]);
    }
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib tier2`
Expected: FAIL to compile.

- [ ] **Step 3: Implement above the test module**

```rust
//! Tier 2: exact raw component matrices over every frame of the candidate videos.
//!
//! - **Dense components** are dot products of unit vectors; `store` holds
//!   L2-normalized vectors and `models::embed` normalizes queries.
//! - **BM25 components** come from Lance FTS restricted to the candidates; a
//!   frame without a hit scores 0, which means "no match", not "not evaluated".
//! - **ASR components** are scored per segment and projected onto frames
//!   (`asr_projection`); dense ASR carries its coverage mask.
//!
//! The input frame order defines the matrix columns; this module never creates
//! or rewrites identity.

use std::collections::HashMap;

use super::asr_projection::{coverage, covered_frames, project, Span};
use super::{Component, ComponentKind, EventVectors, Matrix, ScoreError};
use crate::store::{
    sql_in_list, AsrRow, FrameRow, Hit, Store, ASR_TABLE, COL_CONTEXT, COL_TEXT, COL_VIDEO_ID,
    FRAMES_TABLE,
};

/// Canonical column order: by `video_id`, then `timestamp_ms`.
pub fn sort_frames(frames: &mut [FrameRow]) {
    frames.sort_by(|a, b| {
        a.video_id
            .cmp(&b.video_id)
            .then(a.timestamp_ms.cmp(&b.timestamp_ms))
    });
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `[events, items]` dot products; events without a query vector keep a zero row.
pub fn dense_scores(queries: &[Option<&[f32]>], vectors: &[&[f32]]) -> Matrix {
    let mut out = Matrix::zeros(queries.len(), vectors.len());
    for (e, query) in queries.iter().enumerate() {
        if let Some(query) = query {
            for (row_cell, vector) in out.row_mut(e).iter_mut().zip(vectors) {
                *row_cell = dot(query, vector);
            }
        }
    }
    out
}

/// `[events, frames]` max over each event's reference images; image-less events keep a zero row.
pub fn image_scores(images: &[&[Vec<f32>]], vectors: &[&[f32]]) -> Matrix {
    let mut out = Matrix::zeros(images.len(), vectors.len());
    for (e, exemplars) in images.iter().enumerate() {
        if exemplars.is_empty() {
            continue;
        }
        for (cell, vector) in out.row_mut(e).iter_mut().zip(vectors) {
            *cell = exemplars
                .iter()
                .map(|image| dot(image, vector))
                .fold(f32::NEG_INFINITY, f32::max);
        }
    }
    out
}

/// Scatter BM25 hits into a row indexed by id; ids without a hit score 0.
pub fn hits_to_row(hits: &[Hit], index: &HashMap<&str, usize>, len: usize) -> Vec<f32> {
    let mut row = vec![0.0; len];
    for hit in hits {
        if let Some(&position) = index.get(hit.id.as_str()) {
            row[position] = hit.score;
        }
    }
    row
}

/// Raw components for `events` over `frames` (already sorted, see module docs).
pub async fn build_components(
    store: &Store,
    events: &[EventVectors],
    frames: &[FrameRow],
    asr: &[AsrRow],
    candidates: &[String],
    asr_max_gap_ms: i64,
) -> Result<Vec<Component>, ScoreError> {
    let frame_count = frames.len();
    let filter = sql_in_list(COL_VIDEO_ID, candidates);
    let vis: Vec<&[f32]> = frames.iter().map(|f| f.vis.as_slice()).collect();
    let ctx: Vec<&[f32]> = frames.iter().map(|f| f.ctx_vec.as_slice()).collect();
    let visual_queries: Vec<Option<&[f32]>> =
        events.iter().map(|e| e.visual_text.as_deref()).collect();
    let text_queries: Vec<Option<&[f32]>> = events.iter().map(|e| e.text_vec.as_deref()).collect();

    let mut components = vec![
        Component {
            kind: ComponentKind::VisualDense,
            raw: dense_scores(&visual_queries, &vis),
            coverage: None,
        },
        Component {
            kind: ComponentKind::ContextDense,
            raw: dense_scores(&text_queries, &ctx),
            coverage: None,
        },
    ];

    // ASR projection is shared by the dense and BM25 ASR components.
    let frame_videos: Vec<String> = frames.iter().map(|f| f.video_id.clone()).collect();
    let frame_times: Vec<i64> = frames.iter().map(|f| f.timestamp_ms).collect();
    let spans: Vec<Span> = asr
        .iter()
        .map(|s| Span {
            video_id: &s.video_id,
            start_ms: s.start_ms,
            end_ms: s.end_ms,
        })
        .collect();
    let covered = covered_frames(&frame_videos, &frame_times, &spans, asr_max_gap_ms);

    if !asr.is_empty() {
        let segment_vectors: Vec<&[f32]> = asr.iter().map(|s| s.text_vec.as_slice()).collect();
        let segment_scores = dense_scores(&text_queries, &segment_vectors);
        components.push(Component {
            kind: ComponentKind::AsrDense,
            raw: project(&segment_scores, &covered, frame_count),
            coverage: Some(coverage(&covered, frame_count)),
        });
    }

    let frame_index: HashMap<&str, usize> = frames
        .iter()
        .enumerate()
        .map(|(i, f)| (f.frame_id.as_str(), i))
        .collect();
    let mut bm25_context = Matrix::zeros(events.len(), frame_count);
    for (e, event) in events.iter().enumerate() {
        if let Some(text) = &event.text {
            let hits = store
                .search_fts(FRAMES_TABLE, COL_CONTEXT, text, frame_count, Some(&filter))
                .await?;
            bm25_context
                .row_mut(e)
                .copy_from_slice(&hits_to_row(&hits, &frame_index, frame_count));
        }
    }
    components.push(Component {
        kind: ComponentKind::Bm25Context,
        raw: bm25_context,
        coverage: None,
    });

    if !asr.is_empty() {
        let segment_index: HashMap<&str, usize> = asr
            .iter()
            .enumerate()
            .map(|(i, s)| (s.segment_id.as_str(), i))
            .collect();
        let mut segment_scores = Matrix::zeros(events.len(), asr.len());
        for (e, event) in events.iter().enumerate() {
            if let Some(text) = &event.text {
                let hits = store
                    .search_fts(ASR_TABLE, COL_TEXT, text, asr.len(), Some(&filter))
                    .await?;
                segment_scores
                    .row_mut(e)
                    .copy_from_slice(&hits_to_row(&hits, &segment_index, asr.len()));
            }
        }
        // BM25 support is "score > 0", so no coverage mask (as in Python).
        components.push(Component {
            kind: ComponentKind::Bm25Asr,
            raw: project(&segment_scores, &covered, frame_count),
            coverage: None,
        });
    }

    if events.iter().any(|e| !e.images.is_empty()) {
        let images: Vec<&[Vec<f32>]> = events.iter().map(|e| e.images.as_slice()).collect();
        components.push(Component {
            kind: ComponentKind::VisualImage,
            raw: image_scores(&images, &vis),
            coverage: None,
        });
    }

    Ok(components)
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib tier2`
Expected: PASS (4 tests).

- [ ] **Step 5: Lint, format, commit**

Run `cargo fmt` and `cargo clippy --all-targets -- -D warnings`, wrapped. Then:

```bash
git add src/score/tier2.rs
git commit -m "feat(score): tier-2 exact component matrices over candidate frames

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- src/score/tier2.rs
```

---

### Task 8: Search orchestration, `[search]` config, integration test

**Files:**
- Create: `src/search.rs`, `tests/search.rs`
- Modify: `src/lib.rs` (add `pub mod search;` after `pub mod score;`), `src/config.rs` (add `search` field), `shi.toml.example`

**Interfaces:**
- Consumes:
  - From earlier tasks: `tier1::{candidate_videos, Tier1Config}`, `tier2::{build_components, sort_frames}`, `fuse::{fuse, EventProfile, Fused, FusionConfig}`, `asr_projection::DEFAULT_ASR_PROJECTION_MAX_GAP_MS`, `decode::dp::{rank_paths, DecodeConfig, DecodeError, VideoInput}`.
  - From `models`: `embed::{embed_texts, embed_images}`, `http::{ModelHttp, ModelError}`.
  - `config::ModelsConfig`.
- Produces (all in `search`):
  - `SearchConfig { tier1, fusion, decode, asr_projection_max_gap_ms: i64 }`
  - `EventQuery { text: Option<String>, images: Vec<Vec<u8>> }`
  - `VideoEvidence { video_id, frame_ids, timestamps_ms, fused: Matrix, calibrated: Vec<(ComponentKind, Matrix)> }`
  - `SearchPath { video_id, score: f64, frame_ids, timestamps_ms }`, which derives `Serialize`.
  - `SearchResult { candidates: Vec<String>, videos: Vec<VideoEvidence>, paths: Vec<SearchPath> }`
  - `SearchError`
  - `normalize_event_text(&str) -> Option<String>`
  - `async embed_events(&ModelHttp, &ModelsConfig, &[EventQuery]) -> Result<Vec<EventVectors>, SearchError>`
  - `async search_vectors(&Store, &[EventVectors], &SearchConfig, &StoreConfig) -> Result<SearchResult, SearchError>`
  - `async search(&Store, &ModelHttp, &ModelsConfig, &[EventQuery], &SearchConfig, &StoreConfig) -> Result<SearchResult, SearchError>`
  - From `config`: `Config.search: SearchConfig` (with `#[serde(default)]`).
  - Plan 3 builds the Evidence Snapshot from `SearchResult.videos`.

- [ ] **Step 1: Write the failing integration test `tests/search.rs`**

```rust
//! Whole-search integration test (tier 1 → tier 2 → fusion → DP) on a tiny
//! temporary Lance database with hand-made unit vectors; no model servers.

use shi::score::EventVectors;
use shi::search::{search_vectors, SearchConfig};
use shi::store::{FrameRow, Store, StoreConfig};

/// Tiny vector dimension for hand-checkable dot products.
const DIM: usize = 4;
/// Frames per synthetic video.
const FRAMES_PER_VIDEO: i64 = 10;
/// Keyframe spacing.
const STEP_MS: i64 = 1_000;
/// Axis of event 0 ("red bicycle") in the visual space.
const AXIS_BICYCLE: usize = 2;
/// Axis of event 1 ("blue car") in the visual space.
const AXIS_CAR: usize = 3;
/// Axis shared by every frame's context vector (uninformative on purpose).
const AXIS_CONTEXT: usize = 1;
/// Background visual axis.
const AXIS_BACKGROUND: usize = 0;

fn unit(axis: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[axis] = 1.0;
    v
}

/// v2 shows the bicycle at 2 s then the car at 6 s (correct order);
/// v1 shows the car at 1 s then the bicycle at 8 s (wrong order); v3 shows neither.
fn frames_of(video_id: &str) -> Vec<FrameRow> {
    (0..FRAMES_PER_VIDEO)
        .map(|i| {
            let ts = i * STEP_MS;
            let (axis, context) = match (video_id, ts) {
                ("v2", 2_000) | ("v1", 8_000) => (AXIS_BICYCLE, "a red bicycle on the street"),
                ("v2", 6_000) | ("v1", 1_000) => (AXIS_CAR, "a blue car parked outside"),
                _ => (AXIS_BACKGROUND, "a person walking"),
            };
            FrameRow {
                frame_id: format!("{video_id}/{ts}"),
                video_id: video_id.to_string(),
                timestamp_ms: ts,
                image_path: format!("keyframes/{video_id}/{ts}.jpg"),
                context: context.into(),
                vis: unit(axis),
                ctx_vec: unit(AXIS_CONTEXT),
            }
        })
        .collect()
}

fn event(text: &str, axis: usize) -> EventVectors {
    EventVectors {
        text: Some(text.into()),
        visual_text: Some(unit(axis)),
        text_vec: Some(unit(AXIS_CONTEXT)),
        images: Vec::new(),
    }
}

#[tokio::test]
async fn search_finds_events_in_chronological_order() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    let store_cfg = StoreConfig::default();
    for video in ["v1", "v2", "v3"] {
        store.add_frames(&frames_of(video)).await.unwrap();
    }
    store.build_indexes(&store_cfg).await.unwrap();

    let events = [event("red bicycle", AXIS_BICYCLE), event("blue car", AXIS_CAR)];
    let result = search_vectors(&store, &events, &SearchConfig::default(), &store_cfg)
        .await
        .unwrap();

    let best = &result.paths[0];
    assert_eq!(best.video_id, "v2");
    assert_eq!(best.timestamps_ms, vec![2_000, 6_000]);
    assert_eq!(best.frame_ids, vec!["v2/2000", "v2/6000"]);

    // Every candidate's evidence is kept for the snapshot, split per video.
    assert_eq!(result.videos.len(), result.candidates.len());
    let v2 = result.videos.iter().find(|v| v.video_id == "v2").unwrap();
    assert_eq!(v2.timestamps_ms.len(), FRAMES_PER_VIDEO as usize);
    assert_eq!(v2.fused.cols(), FRAMES_PER_VIDEO as usize);
    assert_eq!(v2.fused.rows(), events.len());
}

#[tokio::test]
async fn search_on_empty_collection_returns_no_paths() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    let events = [event("red bicycle", AXIS_BICYCLE)];
    let result = search_vectors(&store, &events, &SearchConfig::default(), &StoreConfig::default())
        .await;
    // An empty collection has no frames table: tier 1 must not panic. It either
    // errors cleanly or returns nothing.
    if let Ok(result) = result {
        assert!(result.paths.is_empty());
    }
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --test search`
Expected: FAIL to compile (`shi::search` not found).

- [ ] **Step 3: Write `src/search.rs`**

```rust
//! One multi-event search: embed events → tier-1 candidate videos → tier-2
//! component matrices over all candidate frames → calibration + fusion →
//! per-video chronological DP → ranked paths.
//!
//! Owns orchestration only. The algorithms live in `score/` and `decode/`.
//! Identity (`frame_id`, `timestamp_ms`) is copied from store rows into results
//! and never derived from positions.

use serde::{Deserialize, Serialize};

use crate::config::ModelsConfig;
use crate::decode::dp::{rank_paths, DecodeConfig, DecodeError, VideoInput};
use crate::models::embed::{embed_images, embed_texts};
use crate::models::http::{ModelError, ModelHttp};
use crate::score::asr_projection::DEFAULT_ASR_PROJECTION_MAX_GAP_MS;
use crate::score::fuse::{fuse, EventProfile, Fused, FusionConfig};
use crate::score::tier1::{candidate_videos, Tier1Config};
use crate::score::tier2::{build_components, sort_frames};
use crate::score::{ComponentKind, EventVectors, Matrix, ScoreError};
use crate::store::{FrameRow, Store, StoreConfig, StoreError};

/// Search parameters (`[search]` in `shi.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchConfig {
    /// Candidate-video selection.
    pub tier1: Tier1Config,
    /// Calibration and fusion.
    pub fusion: FusionConfig,
    /// DP decoding and path ranking.
    pub decode: DecodeConfig,
    /// See [`DEFAULT_ASR_PROJECTION_MAX_GAP_MS`].
    pub asr_projection_max_gap_ms: i64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            tier1: Tier1Config::default(),
            fusion: FusionConfig::default(),
            decode: DecodeConfig::default(),
            asr_projection_max_gap_ms: DEFAULT_ASR_PROJECTION_MAX_GAP_MS,
        }
    }
}

/// One event as the operator wrote it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EventQuery {
    /// Event description; `None` for an image-only event.
    pub text: Option<String>,
    /// JPEG bytes of reference images.
    pub images: Vec<Vec<u8>>,
}

/// Evidence of one candidate video (Plan 3 builds the Evidence Snapshot from this).
#[derive(Debug, Clone, PartialEq)]
pub struct VideoEvidence {
    /// The video.
    pub video_id: String,
    /// Frame ids in column order.
    pub frame_ids: Vec<String>,
    /// Timestamps in column order (ascending).
    pub timestamps_ms: Vec<i64>,
    /// `[event_count, frame_count]` fused `S`.
    pub fused: Matrix,
    /// Calibrated components, same shape (debug/UI).
    pub calibrated: Vec<(ComponentKind, Matrix)>,
}

/// One ranked path with its identity materialized.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SearchPath {
    /// The video.
    pub video_id: String,
    /// DP path score.
    pub score: f64,
    /// One frame id per event.
    pub frame_ids: Vec<String>,
    /// One timestamp per event (DRES submission coordinate with `video_id`).
    pub timestamps_ms: Vec<i64>,
}

/// Everything a search produced.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SearchResult {
    /// Tier-1 candidate videos, best first.
    pub candidates: Vec<String>,
    /// Evidence per candidate video that has frames, sorted by `video_id`.
    pub videos: Vec<VideoEvidence>,
    /// Ranked paths.
    pub paths: Vec<SearchPath>,
}

/// Search failures.
#[derive(Debug, thiserror::Error)]
pub enum SearchError {
    /// No events were given.
    #[error("a search needs at least one event")]
    NoEvents,
    /// An event has neither text nor images.
    #[error("event {0} has neither text nor reference images")]
    EmptyEvent(usize),
    /// An embedding call failed.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// Scoring failed.
    #[error(transparent)]
    Score(#[from] ScoreError),
    /// Reading the store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// Decoding failed.
    #[error(transparent)]
    Decode(#[from] DecodeError),
}

/// Collapse whitespace; empty text becomes `None` (Python `normalize_event_texts`).
pub fn normalize_event_text(text: &str) -> Option<String> {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!normalized.is_empty()).then_some(normalized)
}

/// Embed event texts (SigLIP2 + BGE-M3, one batch each) and reference images.
pub async fn embed_events(
    http: &ModelHttp,
    models: &ModelsConfig,
    events: &[EventQuery],
) -> Result<Vec<EventVectors>, SearchError> {
    if events.is_empty() {
        return Err(SearchError::NoEvents);
    }
    let texts: Vec<Option<String>> = events
        .iter()
        .map(|e| e.text.as_deref().and_then(normalize_event_text))
        .collect();
    for (index, (event, text)) in events.iter().zip(&texts).enumerate() {
        if text.is_none() && event.images.is_empty() {
            return Err(SearchError::EmptyEvent(index));
        }
    }

    let present: Vec<String> = texts.iter().flatten().cloned().collect();
    let (visual, text_vecs) = if present.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        (
            embed_texts(http, &models.visual_embed, &present).await?,
            embed_texts(http, &models.text_embed, &present).await?,
        )
    };
    let mut visual = visual.into_iter();
    let mut text_vecs = text_vecs.into_iter();

    let mut out = Vec::with_capacity(events.len());
    for (event, text) in events.iter().zip(texts) {
        let images = if event.images.is_empty() {
            Vec::new()
        } else {
            embed_images(http, &models.visual_embed, &event.images).await?
        };
        let (visual_text, text_vec) = match text {
            Some(_) => (visual.next(), text_vecs.next()),
            None => (None, None),
        };
        out.push(EventVectors {
            text,
            visual_text,
            text_vec,
            images,
        });
    }
    Ok(out)
}

/// Search with already-embedded events (the testable core of [`search`]).
pub async fn search_vectors(
    store: &Store,
    events: &[EventVectors],
    cfg: &SearchConfig,
    store_cfg: &StoreConfig,
) -> Result<SearchResult, SearchError> {
    if events.is_empty() {
        return Err(SearchError::NoEvents);
    }

    let candidates = candidate_videos(store, events, &cfg.tier1, store_cfg).await?;
    if candidates.is_empty() {
        return Ok(SearchResult::default());
    }

    let mut frames = store.read_video_frames(&candidates).await?;
    sort_frames(&mut frames);
    if frames.is_empty() {
        return Ok(SearchResult {
            candidates,
            ..SearchResult::default()
        });
    }
    let asr = store.read_video_asr(&candidates).await?;

    let components = build_components(
        store,
        events,
        &frames,
        &asr,
        &candidates,
        cfg.asr_projection_max_gap_ms,
    )
    .await?;
    let profiles: Vec<EventProfile> = events
        .iter()
        .map(|e| EventProfile {
            text: e.text.clone(),
            has_images: !e.images.is_empty(),
        })
        .collect();
    let fused = fuse(&profiles, &components, &cfg.fusion)?;

    let videos = split_videos(&frames, &fused);
    let inputs: Vec<VideoInput> = videos
        .iter()
        .map(|v| VideoInput {
            scores: &v.fused,
            timestamps_ms: &v.timestamps_ms,
        })
        .collect();
    let ranked = rank_paths(&inputs, &cfg.decode)?;

    let paths = ranked
        .into_iter()
        .map(|row| {
            let video = &videos[row.video];
            SearchPath {
                video_id: video.video_id.clone(),
                score: row.path.score,
                frame_ids: row
                    .path
                    .positions
                    .iter()
                    .map(|&p| video.frame_ids[p].clone())
                    .collect(),
                timestamps_ms: row
                    .path
                    .positions
                    .iter()
                    .map(|&p| video.timestamps_ms[p])
                    .collect(),
            }
        })
        .collect();

    Ok(SearchResult {
        candidates,
        videos,
        paths,
    })
}

/// Embed `events`, then run [`search_vectors`].
pub async fn search(
    store: &Store,
    http: &ModelHttp,
    models: &ModelsConfig,
    events: &[EventQuery],
    cfg: &SearchConfig,
    store_cfg: &StoreConfig,
) -> Result<SearchResult, SearchError> {
    let vectors = embed_events(http, models, events).await?;
    search_vectors(store, &vectors, cfg, store_cfg).await
}

/// Split the pooled columns back into contiguous per-video blocks.
fn split_videos(frames: &[FrameRow], fused: &Fused) -> Vec<VideoEvidence> {
    let mut videos = Vec::new();
    let mut start = 0;
    while start < frames.len() {
        let video_id = &frames[start].video_id;
        let end = frames[start..]
            .iter()
            .position(|f| &f.video_id != video_id)
            .map_or(frames.len(), |offset| start + offset);
        let block = &frames[start..end];

        videos.push(VideoEvidence {
            video_id: video_id.clone(),
            frame_ids: block.iter().map(|f| f.frame_id.clone()).collect(),
            timestamps_ms: block.iter().map(|f| f.timestamp_ms).collect(),
            fused: fused.scores.col_range(start, end),
            calibrated: fused
                .calibrated
                .iter()
                .map(|(kind, c)| (*kind, c.scores.col_range(start, end)))
                .collect(),
        });
        start = end;
    }
    videos
}
```

- [ ] **Step 4: Register the module and the config section**

In `src/lib.rs`, add `pub mod search;` after `pub mod score;`.

In `src/config.rs`, add this field to `Config` after `store`:

```rust
    /// Retrieval tunables (`[search]`), all optional.
    #[serde(default)]
    pub search: crate::search::SearchConfig,
```

and add this test to its test module:

```rust
    #[test]
    fn search_section_is_optional_and_overridable() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(config.search, crate::search::SearchConfig::default());

        let text = format!("{MINIMAL}\n[search.decode]\ntop_paths = 5\n");
        let config = Config::from_toml(&text).unwrap();
        assert_eq!(config.search.decode.top_paths, 5);
    }
```

If the compiler reports `Config` is not `PartialEq`, compare the fields instead: `config.search.decode.top_paths == crate::decode::dp::DEFAULT_TOP_PATHS`. Do not derive new traits on `Config`.

- [ ] **Step 5: Document the overrides in `shi.toml.example`**

Append:

```toml
#
# [search.tier1]
# top_k = 100                # hits per (event, channel)
# rrf_k = 60.0
# max_candidate_videos = 50
#
# [search.fusion]
# visual_boost = 1.4
# speech_boost = 5.0
#
# [search.fusion.weights]
# visual_dense = 0.35
# context_dense = 0.35
# visual_image = 0.35
# asr_dense = 0.08
# bm25_context = 0.10
# bm25_asr = 0.06
#
# [search.fusion.calibration]
# q_low = 0.05
# q_high = 1.0
# top_fraction = 0.01
# top_k_max = 128
# eps = 1e-6
#
# [search.decode]
# lambda_gap_per_ms = 1e-5
# event_power = 1.0
# top_paths = 20
# paths_per_video = 1
# path_min_separation_ms = 0
#
# [search]
# asr_projection_max_gap_ms = 5000
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --test search`
Expected: PASS (2 tests).

If `search_finds_events_in_chronological_order` fails because the FTS prefilter (`only_if` together with `full_text_search`) errors in LanceDB 0.42.1, fix it **inside `src/store/`**:
1. Make `search_fts` with a filter fetch `k` hits unfiltered.
2. Drop the hits whose `video_id` is not in the filter list.

Pass the list as a new `video_ids: Option<&[String]>` parameter instead of the SQL string, and update the call sites in `tier1.rs`/`tier2.rs`. Report the change.

Then run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib config`
Expected: PASS.

- [ ] **Step 7: Lint, format, commit**

Run `cargo fmt`, `cargo test` and `cargo clippy --all-targets -- -D warnings`, wrapped and one at a time. Expected: all green.

```bash
git add src/lib.rs src/search.rs src/config.rs shi.toml.example tests/search.rs
git commit -m "feat(search): two-tier multi-event search with [search] config

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- src/lib.rs src/search.rs src/config.rs shi.toml.example tests/search.rs
```

---

### Task 9: `shi search` CLI and real-model smoke test

**Files:**
- Modify: `src/main.rs`, `tests/e2e_smoke.rs`

**Interfaces:**
- Consumes: `search::{search, EventQuery, SearchResult}`, `Config.search`, `CollectionPaths::lance_dir`, `Store::open`, `ModelHttp::new`.
- Produces: `shi search --collection <name> --event "<text>" [--event "<text>" …] [--top N]`, which prints `SearchResult.paths` as pretty JSON.

- [ ] **Step 1: Add the subcommand**

In `src/main.rs`, add to `enum Command`:

```rust
    /// Run one multi-event search and print the ranked paths as JSON.
    Search {
        #[arg(long)]
        collection: String,
        /// One event description; repeat the flag, in chronological order.
        #[arg(long = "event", required = true)]
        events: Vec<String>,
        /// Paths to print (overrides `[search.decode].top_paths`).
        #[arg(long)]
        top: Option<usize>,
    },
```

dispatch it in `main` next to `Command::Ingest`:

```rust
        Command::Search {
            collection,
            events,
            top,
        } => run_search(&config, &collection, events, top).await?,
```

and add the function after `run_all`:

```rust
/// Text-only search from the command line (reference images come with the API in plan 4).
async fn run_search(
    config: &Config,
    collection: &str,
    events: Vec<String>,
    top: Option<usize>,
) -> anyhow::Result<()> {
    let paths = paths_for(config, collection);
    let store = Store::open(&paths.lance_dir()).await?;

    let mut search_cfg = config.search.clone();
    if let Some(top) = top {
        search_cfg.decode.top_paths = top;
    }
    let queries: Vec<EventQuery> = events
        .into_iter()
        .map(|text| EventQuery {
            text: Some(text),
            images: Vec::new(),
        })
        .collect();

    let result = search::search(
        &store,
        &ModelHttp::new(),
        &config.models,
        &queries,
        &search_cfg,
        &config.store,
    )
    .await?;
    println!("{}", serde_json::to_string_pretty(&result.paths)?);
    Ok(())
}
```

Add `use shi::search::{self, EventQuery};` to the imports, and update the `//!` header to say that `main.rs` also dispatches `search`.

- [ ] **Step 2: Check the CLI**

Run each, wrapped:
- `cargo build`
- `cargo run -- --help`, which must list `search`.
- `cargo run -- search --help`, which must show `--collection`, `--event` and `--top`.

- [ ] **Step 3: Extend the real-model smoke test**

In `tests/e2e_smoke.rs`, add `use shi::search::{search, EventQuery};` to the imports, and append to the end of `ingest_pipeline_end_to_end` (after the `println!`):

```rust
    let result = search(
        &store,
        &http,
        &config.models,
        &[EventQuery {
            text: Some("a colorful test pattern".into()),
            images: Vec::new(),
        }],
        &config.search,
        &config.store,
    )
    .await
    .unwrap();
    assert_eq!(result.paths[0].video_id, "clip");
    println!("search: {:#?}", result.paths);
```

- [ ] **Step 4: Verify everything**

Run each, wrapped and one at a time:
- `cargo fmt --check`
- `cargo test`: all suites must pass, and `e2e_smoke` must show as `1 ignored`.
- `cargo clippy --all-targets -- -D warnings`: clean.

If live model servers are available, also run `SHI_E2E_CONFIG=shi.toml cargo test --test e2e_smoke -- --ignored --nocapture`. Otherwise report it as skipped.

- [ ] **Step 5: Commit**

```bash
git add src/main.rs tests/e2e_smoke.rs
git commit -m "feat(cli): shi search prints ranked multi-event paths

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- src/main.rs tests/e2e_smoke.rs
```

---

## Self-review

**Spec coverage:**

| Spec | Task |
|---|---|
| §5.1 tier 1: channels, top-K, RRF k=60, max candidates | 6 (values recorded in the spec by Task 1) |
| §5.2 tier 2: dense dot products, BM25 restricted to candidates with no-match = 0, ASR projection ≤ 5000 ms | 4, 7 |
| §5.2 step 1: quantile calibration + contrast/binary reliability | 2 |
| §5.2 step 2: text-routed reliability fusion without OCR/title | 3 |
| §5.2 step 3: DP with λ = 1e-5/ms, one frame per event, chronological | 5 |
| §5.2 step 4: rank videos by path score | 5 (`rank_paths`), 8 |
| §7 constants table (λ, event_power, calibration, boosts, ASR gap) | 2, 3, 4, 5 (`DEFAULT_*`), 8 (`shi.toml.example`) |
| §7 `DEFAULT_DENSE_WEIGHT`/`BM25_WEIGHT` 0.5/0.5 | Not ported: these weights only feed the Python `legacy` fusion mode, and `adaptive_p0` (the ported mode) ignores them. Recorded in "Decisions" |
| §10 golden fixtures before porting | 1 (fixtures), consumed by 2–5 |
| §10 `store/` integration on tiny table | 8 (`tests/search.rs`) |
| §10 ignored real-model smoke test | 9 |
| §11 step 2 "callable from a test/CLI" | 8 (`search_vectors`), 9 (`shi search`) |
| §11 step 2 deletion | Moved to step 4, with the reason in "Decisions"; Task 1 edits the spec |
| §5.3 Evidence Snapshot | Plan 3 (`SearchResult.videos` carries every field it needs) |

**Placeholder scan:** none. Every code step contains complete code. The one conditional step is Task 8 Step 6 (FTS prefilter fallback), which states exactly what to change.

**Type consistency:**
- `Matrix`: `from_rows`, `zeros`, `filled`, `row`, `row_mut`, `get`, `col_range` are used consistently in Tasks 2–8.
- `Component { kind, raw, coverage }` (Task 2) is built in Task 7 and consumed in Task 3.
- `EventVectors { text, visual_text, text_vec, images }` (Task 2) is used in Tasks 6, 7, 8 and `tests/search.rs`.
- `Support::{All, Coverage, Positive}` and `ReliabilityMode` (Task 2) are used in Task 3.
- `covered_frames`, `coverage`, `project` and `Span` (Task 4) are used in Task 7.
- `align`, `align_conditioned`, `rank_paths`, `VideoInput`, `RankedPath { video, path }` and `DecodeConfig.top_paths` (Task 5) are used in Tasks 8 and 9.
- `Tier1Config`, `FusionConfig` and `DecodeConfig` all derive `PartialEq + Serialize + Deserialize + Default`, so `SearchConfig` can derive the same.
