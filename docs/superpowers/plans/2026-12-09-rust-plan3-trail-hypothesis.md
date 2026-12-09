# Rust Plan 3 — EventTrail, Evidence Snapshot and Query Hypothesis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port EventTrail's constrained re-decoding and alternatives, the in-memory Evidence Snapshot, and LLM Query Hypothesis decomposition with source grounding to Rust (`trail/`, `snapshot.rs`, `hypothesis/`). Every algorithm is checked against golden fixtures generated from the Python reference.

**Architecture:**
- **`trail/constraints.rs`** owns pure interval arithmetic: closed integer-ms intervals, merge, subtract, and the event×frame admissibility mask (port of `hcmai/temporal/constraints.py`).
- **`trail/mod.rs`** turns user constraints (Keep/Use anchors, Reject exclusions) into a mask over one snapshot video and re-runs `decode::dp::align` (port of `TemporalConstraintDecoder.decode` and `rejection_cell`).
- **`trail/alternatives.rs`** ranks alternative frames for one focus event with `decode::dp::align_conditioned` (`C_e(f)`) and gives each an adaptive exclusion window (port of `alternatives` and `derive_mode_intervals`).
- **`snapshot.rs`** keeps `SearchResult` evidence in a bounded LRU keyed by snapshot id.
- **`hypothesis/`** builds the OpenAI-compatible JSON-schema chat request and parses the fragments. It verifies each fragment left-to-right against the query and falls back to one whole-query event (port of `kis/resolution/initial.py`, `prompts.py` and `kis/hypothesis/grounding.py`).
- Everything except `hypothesis::hypothesize` is a pure function. The axum API that calls these arrives in Plan 4.

**Tech Stack:**
- Rust 2021, with the existing crate `shi`.
- `serde`/`serde_json`, `thiserror`, `tracing`, `tokio`, `clap`.
- **No new dependencies.**

**Spec:** `docs/specs/2026-12-rust-rewrite.md` (§5.3, §5.4, §5.5, §6, §7, §11).

## Global Constraints

- **No ghost numbers.** Tunables are `pub const DEFAULT_…` at the top of the owning module and overridable from `shi.toml`. Structural values are `const` at the top of the file. Exception: `0`, `1`, `-1` used as indices, increments or identities.
- **Rustdoc:** `//!` on every file (what it owns, what it does not, invariants), and `///` on every public item. Comments explain *why*.
- **Errors:** a `thiserror` enum per module; `anyhow` only in `main.rs`.
- **Port as-is.** Phase 1 changes code, not algorithms. Every port must reproduce the Python golden fixtures (`tests/fixtures/plan3/*.json`). Floats compare within `FIXTURE_TOLERANCE` (1e-5); integers and statuses compare exactly. The only intended deviation is listed in the Decisions table.
- **Identity:** a matrix column is never an identity. Frame ids and timestamps come from `VideoEvidence.frame_ids` / `timestamps_ms` at the same column.
- **Memory (16 GB dev machine, OOM history):**
  - Wrap every cargo call as `systemd-run --user --scope -q -p MemoryMax=8G cargo …`, and run one cargo command at a time.
  - `.cargo/config.toml` already sets `jobs = 1`. Never `cargo clean`.
  - Inside the Codex sandbox `systemd-run` is unavailable: run `cargo …` directly. Dependencies are already compiled.
- **cargo test name filters:** cargo accepts only **one** test-name filter per invocation.
- **Commits:** the orchestrator commits, not the executor. Commit only the paths a task names, using `git commit -- <paths>`. The working tree contains unrelated staged `paper/` deletions, plus `serving.sh` and `uv.lock` deletions, that must never be committed. Every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Decisions taken in this plan (beyond the spec)

| Decision | Why |
|---|---|
| `src/hcmai/event_trail/` and `src/hcmai/kis/` are **not** deleted in this plan; the deletion moves to step 4 (Task 7 updates spec §11) | `hcmai/api/routers/{event_trail,kis,query_hypothesis,feedback}.py`, `api/contracts/*` and `orchestration/{pipeline,workflows/kis}.py` import them. The Python app keeps running until the Rust API replaces it in step 4 |
| Anchors whose frame positions cannot hold the events between them (`p_j − p_i < j − i` for anchored events `i < j`) return `ContradictoryConditions` | Spec §5.4: "refuses constraint sets that violate chronological order". Python reached the same refusal later, as `no_valid_path` (fixture case `anchors_out_of_order`; its test asserts the new status explicitly) |
| The constraint `window` is always the whole video `[first_ts, last_ts]` | Spec §5.4 has no window constraint. Python's `SetWindow` action is not carried over, and with no window both behave identically |
| Malformed intervals (`start > end`, negative) in a request give `ContradictoryConditions`, not a request error | This is Python's behaviour (`ValueError` → `contradictory_conditions`). The client keeps its last valid state either way |
| No snapshot TTL; LRU capacity only (`DEFAULT_MAX_SNAPSHOTS = 64`) | Spec §5.3 specifies LRU only. Python also had a 900 s TTL; with 64 slots on one operator machine it adds nothing |
| `Hypothesis.grounded` is `true` only when the LLM's fragments were verified against the query | On fallback (LLM missing or failed, invalid JSON, or an unverified fragment) the result is one whole-query event with `grounded: false`, so the UI can tell the two apart |
| `[models.llm]` is optional. Without it, `/hypothesis` returns the whole-query fallback | Ingest-only and offline-eval setups need no chat model. Python's resolver already falls back on any inference error |
| Query-language detection (`infer_query_language`) and the scoped/global rewrite prompts are not ported | Language only drove the deleted EN→VI translation path. Spec §5.5 makes edits frontend state, so no rewrite prompts are needed |
| Grounding offsets are **Unicode code points** (`start_char`, `end_char`) | Same as Python `str` indices, so the Vietnamese fixtures match. Byte offsets would differ |

## File structure

| File | Responsibility |
|---|---|
| `tests/fixtures/gen_plan3_fixtures.py` | (exists, written and dry-run during planning) Python script that regenerates the golden fixtures |
| `tests/fixtures/plan3/{constraints,trail,grounding}.json` | Golden fixtures (exist, generated during planning) |
| `src/test_util.rs` | Gains `load_in(dir, name)` and `PLAN3_DIR` |
| `src/trail/constraints.rs` | `Interval`, `merge_intervals`, `remaining_intervals`, `build_mask`, `DomainStatus` |
| `src/trail/mod.rs` | `Constraints`, `TrailStatus`, `TrailOutcome`, `TrailError`, `decode`, `rejection_cell`, `run`, `TrailResult` |
| `src/trail/alternatives.rs` | `TrailConfig`, `Alternative`, `mode_intervals`, `alternatives` |
| `src/search.rs` | Gains `SearchPath::materialize` (shared by search and trail) |
| `src/snapshot.rs` | `Snapshot`, `SnapshotStore` (LRU), `SnapshotConfig` |
| `src/hypothesis/mod.rs` | Module wiring, `Hypothesis`, `HypothesisError` |
| `src/hypothesis/grounding.rs` | `GroundedEvent`, `normalize_whitespace`, `ground` |
| `src/hypothesis/decompose.rs` | `SYSTEM_PROMPT`, `HypothesisConfig`, `request_body`, `parse_fragments`, `from_fragments`, `whole_query`, `hypothesize` |
| `src/config.rs` | Adds `[models.llm]` (optional), `[trail]`, `[snapshots]`, `[hypothesis]` |
| `src/main.rs` | Adds `shi hypothesis --query …` |
| `shi.toml.example` | Documents `[models.llm]` |
| `tests/e2e_smoke.rs` | Adds an `#[ignore]` live-LLM hypothesis test |

---

### Task 1: Fixtures, test helper, interval arithmetic and the mask

**Files:**
- Commit (already present, untracked): `tests/fixtures/gen_plan3_fixtures.py` and `tests/fixtures/plan3/{constraints,trail,grounding}.json`
- Modify: `src/test_util.rs`, `src/lib.rs`
- Create: `src/trail/mod.rs` (skeleton only), `src/trail/constraints.rs`

**Interfaces:**
- Consumes `tests/fixtures/plan3/constraints.json`:
  `{"merge": [{"input": [[i64,i64]], "expected": [[i64,i64]]}], "mask": [{"name", "timestamps_ms": [i64], "window": [i64,i64], "confirmed": [[i64,i64]|null], "rejected": [[[i64,i64]]], "mask": [[bool]], "status": "ready"|"contradictory_conditions"|"no_indexed_frames"}]}`
- Produces `crate::trail::constraints::{Interval, DomainStatus, ConstraintError, Conditions, merge_intervals, remaining_intervals, build_mask}`.

- [ ] **Step 1: Check the fixtures are current**

Run: `python3 tests/fixtures/gen_plan3_fixtures.py && git status --short tests/fixtures/plan3`
Expected: `wrote fixtures to …/tests/fixtures/plan3`. Files may show as untracked (`??`), but must not change content on a re-run (the generator is seeded). A `RuntimeWarning: invalid value encountered in subtract` from `dp.py` is expected: Python computes `-inf − -inf` for masked frames and then discards them.

- [ ] **Step 2: Generalize the fixture loader**

In `src/test_util.rs`:
- Replace the `//!` header's first sentence with: `//! Helpers for unit tests that replay golden fixtures generated from the Python reference (`tests/fixtures/gen_plan*_fixtures.py`). Test-only.`
- Replace the `FIXTURE_DIR` constant and the `load` function with:

```rust
/// Fixture root relative to the crate root.
const FIXTURE_ROOT: &str = "tests/fixtures";
/// Plan 2 fixtures (scoring and DP).
const PLAN2_DIR: &str = "plan2";
/// Plan 3 fixtures (EventTrail and grounding).
pub const PLAN3_DIR: &str = "plan3";

/// Parse one Plan 2 fixture file.
pub fn load(name: &str) -> Value {
    load_in(PLAN2_DIR, name)
}

/// Parse fixture `name` from sub-directory `dir` of the fixture root.
pub fn load_in(dir: &str, name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURE_ROOT)
        .join(dir)
        .join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read fixture {path:?}: {e}"));
    serde_json::from_str(&text).unwrap()
}
```

- [ ] **Step 3: Write the failing tests**

Create `src/trail/mod.rs` with only:

```rust
//! EventTrail: constrained re-decoding of one snapshot video and alternatives
//! for a focused event.

pub mod constraints;
```

Add `pub mod trail;` to `src/lib.rs` (alphabetical, after `pub mod store;`).

Create `src/trail/constraints.rs` with the test module first, and empty `todo!()` bodies for the functions in Step 4 so the file compiles:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{bools, i64s, load_in, PLAN3_DIR};
    use serde_json::Value;

    const FIXTURE: &str = "constraints.json";

    fn interval(value: &Value) -> Interval {
        let pair = i64s(value);
        (pair[0], pair[1])
    }

    fn intervals(value: &Value) -> Vec<Interval> {
        value.as_array().unwrap().iter().map(interval).collect()
    }

    #[test]
    fn merge_matches_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        for case in fixture["merge"].as_array().unwrap() {
            let merged = merge_intervals(&intervals(&case["input"])).unwrap();
            assert_eq!(merged, intervals(&case["expected"]), "{case}");
        }
    }

    #[test]
    fn mask_matches_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        for case in fixture["mask"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let confirmed: Vec<Option<Interval>> = case["confirmed"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| (!c.is_null()).then(|| interval(c)))
                .collect();
            let rejected: Vec<Vec<Interval>> = case["rejected"]
                .as_array()
                .unwrap()
                .iter()
                .map(intervals)
                .collect();
            let conditions = Conditions {
                window: interval(&case["window"]),
                confirmed: &confirmed,
                rejected: &rejected,
            };
            let (mask, status) = build_mask(&i64s(&case["timestamps_ms"]), &conditions).unwrap();
            let expected: Vec<bool> = case["mask"].as_array().unwrap().iter().flat_map(bools).collect();
            assert_eq!(mask, expected, "{name}: mask");
            assert_eq!(
                serde_json::to_value(status).unwrap(),
                case["status"],
                "{name}: status"
            );
        }
    }

    #[test]
    fn subtracting_a_rejection_splits_the_domain() {
        let parts = remaining_intervals((0, 10), &[(3, 5)]).unwrap();
        assert_eq!(parts, vec![(0, 2), (6, 10)]);
    }

    #[test]
    fn malformed_intervals_are_errors() {
        assert!(merge_intervals(&[(5, 3)]).is_err());
        assert!(merge_intervals(&[(-1, 3)]).is_err());
        let conditions = Conditions {
            window: (0, 10),
            confirmed: &[None],
            rejected: &[],
        };
        assert!(matches!(
            build_mask(&[0], &conditions),
            Err(ConstraintError::RowCount { .. })
        ));
    }
}
```

- [ ] **Step 4: Run the tests and confirm they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib trail::constraints`
Expected: FAIL (panics at `todo!()`).

- [ ] **Step 5: Implement**

Put this above the test module in `src/trail/constraints.rs`:

```rust
//! Closed integer-millisecond interval arithmetic and the event×frame
//! admissibility mask used by EventTrail. Port of `hcmai/temporal/constraints.py`.
//!
//! Owns numbers only: no identity, no scores, no I/O. Intervals are closed
//! (`[start, end]`, both inclusive) with non-negative endpoints in order.
//! Masks are row-major `[event_count × frame_count]`, the layout
//! `decode::dp::align` takes as `allowed`.

use serde::Serialize;

/// Closed interval `[start_ms, end_ms]`.
pub type Interval = (i64, i64);

/// Whether a constraint set leaves every event at least one sampled frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainStatus {
    /// Every event has at least one admissible sampled frame.
    Ready,
    /// Some event's admissible time domain is empty. This outranks `NoIndexedFrames`.
    ContradictoryConditions,
    /// Some event's domain is non-empty, but contains no sampled timestamp.
    NoIndexedFrames,
}

/// Malformed constraint input.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum ConstraintError {
    /// Negative endpoint or `start > end`.
    #[error("interval [{0}, {1}] must have non-negative endpoints in order")]
    BadInterval(i64, i64),
    /// Confirmation and rejection rows differ in count.
    #[error("{confirmed} confirmation rows but {rejected} rejection rows")]
    RowCount {
        /// Confirmation rows.
        confirmed: usize,
        /// Rejection rows.
        rejected: usize,
    },
    /// A mask needs at least one event row.
    #[error("constraints need at least one event")]
    NoEvents,
}

/// A time window plus per-event confirmations and rejections (same row count).
#[derive(Debug, Clone, Copy)]
pub struct Conditions<'a> {
    /// Interval every event must fall in.
    pub window: Interval,
    /// Optional interval per event that the event must fall in.
    pub confirmed: &'a [Option<Interval>],
    /// Intervals per event that the event must avoid.
    pub rejected: &'a [Vec<Interval>],
}

fn validate((start_ms, end_ms): Interval) -> Result<(), ConstraintError> {
    if start_ms < 0 || start_ms > end_ms {
        return Err(ConstraintError::BadInterval(start_ms, end_ms));
    }
    Ok(())
}

/// Merge overlapping and integer-adjacent intervals (`[0,3]` + `[4,6]` → `[0,6]`), sorted.
pub fn merge_intervals(intervals: &[Interval]) -> Result<Vec<Interval>, ConstraintError> {
    for &interval in intervals {
        validate(interval)?;
    }
    let mut sorted = intervals.to_vec();
    sorted.sort_unstable();

    let mut merged: Vec<Interval> = Vec::with_capacity(sorted.len());
    for (start_ms, end_ms) in sorted {
        match merged.last_mut() {
            Some(last) if start_ms <= last.1 + 1 => last.1 = last.1.max(end_ms),
            _ => merged.push((start_ms, end_ms)),
        }
    }
    Ok(merged)
}

/// `domain` minus the union of `rejected`, as disjoint sorted intervals.
pub fn remaining_intervals(
    domain: Interval,
    rejected: &[Interval],
) -> Result<Vec<Interval>, ConstraintError> {
    validate(domain)?;
    let mut current = vec![domain];
    for (reject_start, reject_end) in merge_intervals(rejected)? {
        let mut next = Vec::with_capacity(current.len() + 1);
        for (start_ms, end_ms) in current {
            if reject_end < start_ms || reject_start > end_ms {
                next.push((start_ms, end_ms));
                continue;
            }
            if start_ms < reject_start {
                next.push((start_ms, reject_start - 1));
            }
            if reject_end < end_ms {
                next.push((reject_end + 1, end_ms));
            }
        }
        current = next;
    }
    Ok(current)
}

/// Row-major `[events × frames]` mask: frame `f` is admissible for event `e`
/// when its timestamp lies in `e`'s domain (window ∩ confirmation − rejections).
///
/// `timestamps_ms` must be ascending (snapshot columns are). When a row is
/// contradictory its mask row stays all-false.
pub fn build_mask(
    timestamps_ms: &[i64],
    conditions: &Conditions,
) -> Result<(Vec<bool>, DomainStatus), ConstraintError> {
    validate(conditions.window)?;
    let events = conditions.confirmed.len();
    if events == 0 {
        return Err(ConstraintError::NoEvents);
    }
    if conditions.rejected.len() != events {
        return Err(ConstraintError::RowCount {
            confirmed: events,
            rejected: conditions.rejected.len(),
        });
    }
    // Python validates every rejection row before looking at any domain.
    let merged = conditions
        .rejected
        .iter()
        .map(|row| merge_intervals(row))
        .collect::<Result<Vec<_>, _>>()?;

    let (window_start, window_end) = conditions.window;
    let mut domains: Vec<Vec<Interval>> = Vec::with_capacity(events);
    for (confirmation, rejected) in conditions.confirmed.iter().zip(&merged) {
        let domain = match *confirmation {
            Some(confirmed) => {
                validate(confirmed)?;
                (window_start.max(confirmed.0), window_end.min(confirmed.1))
            }
            None => conditions.window,
        };
        if domain.0 > domain.1 {
            domains.push(Vec::new());
        } else {
            domains.push(remaining_intervals(domain, rejected)?);
        }
    }

    let frames = timestamps_ms.len();
    let mut mask = vec![false; events * frames];
    let mut unindexed = false;
    for (event, parts) in domains.iter().enumerate() {
        if parts.is_empty() {
            continue;
        }
        let row = &mut mask[event * frames..(event + 1) * frames];
        for (cell, &t) in row.iter_mut().zip(timestamps_ms) {
            *cell = parts.iter().any(|&(start, end)| start <= t && t <= end);
        }
        if !row.contains(&true) {
            unindexed = true;
        }
    }

    let status = if domains.iter().any(Vec::is_empty) {
        DomainStatus::ContradictoryConditions
    } else if unindexed {
        DomainStatus::NoIndexedFrames
    } else {
        DomainStatus::Ready
    };
    Ok((mask, status))
}
```

- [ ] **Step 6: Run the tests and confirm they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib trail::constraints`
Expected: 4 passed.

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib score`
Expected: all pass (`load` still reads Plan 2 fixtures).

- [ ] **Step 7: Commit (orchestrator)**

```bash
P=(tests/fixtures/gen_plan3_fixtures.py tests/fixtures/plan3 src/test_util.rs src/lib.rs src/trail/mod.rs src/trail/constraints.rs)
git add -- $P && git commit -m "feat(trail): interval arithmetic and admissibility mask (golden-tested)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $P
```

---

### Task 2: Constrained decode and rejection cells

**Files:**
- Modify: `src/search.rs` (add `SearchPath::materialize`, use it in `search_vectors`), `src/trail/mod.rs`

**Interfaces:**
- Consumes `trail.json`:
  - `"video": {"video_id", "frame_ids": [str], "timestamps_ms": [i64], "scores": [[f32]]}`
  - `"settings": {"alternative_count", "mode_min_separation_ms", "mode_max_radius_ms", "lambda_gap_per_ms", "event_power"}`
  - `"decode": [{"name", "anchors": [str|null], "rejected": [[[i64,i64]]], "status": "ok"|"contradictory_conditions"|"no_indexed_frames"|"no_valid_path", "path": {"score", "frame_ids", "timestamps_ms"}|null}]`
  - `"rejection_cells": [{"name", "timestamps_ms": [i64], "frame_id", "expected": [i64,i64]}]` (in these videos `frame_id` is always `"{name}/{timestamp}"`)
- Produces:
  - `SearchPath::materialize(video: &VideoEvidence, path: &decode::dp::Path) -> SearchPath`
  - `trail::{Constraints, TrailStatus, TrailOutcome, TrailError, decode, rejection_cell}`
  - `pub(crate) trail::{Admissible, admissible, window}` for Task 3

- [ ] **Step 1: Extract `SearchPath::materialize`**

In `src/search.rs`, add below the `SearchPath` struct:

```rust
impl SearchPath {
    /// Map a DP path's column positions back to `video`'s frame ids and timestamps.
    pub fn materialize(video: &VideoEvidence, path: &crate::decode::dp::Path) -> Self {
        Self {
            video_id: video.video_id.clone(),
            score: path.score,
            frame_ids: path
                .positions
                .iter()
                .map(|&p| video.frame_ids[p].clone())
                .collect(),
            timestamps_ms: path
                .positions
                .iter()
                .map(|&p| video.timestamps_ms[p])
                .collect(),
        }
    }
}
```

In `search_vectors`, replace the `SearchPath { … }` literal inside `.map(|row| { … })` with:

```rust
        .map(|row| SearchPath::materialize(&videos[row.video], &row.path))
```

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --test search`
Expected: 2 passed (pure refactor).

- [ ] **Step 2: Write the failing tests**

Replace `src/trail/mod.rs` with the full module below, but leave `decode`, `rejection_cell` and `admissible` as `todo!()` bodies. Append this test module:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_close_f64, i64s, load_in, matrix, PLAN3_DIR};
    use serde_json::Value;

    const FIXTURE: &str = "trail.json";

    pub(crate) fn fixture_video(fixture: &Value) -> VideoEvidence {
        let v = &fixture["video"];
        VideoEvidence {
            video_id: v["video_id"].as_str().unwrap().into(),
            frame_ids: v["frame_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f.as_str().unwrap().to_string())
                .collect(),
            timestamps_ms: i64s(&v["timestamps_ms"]),
            fused: matrix(&v["scores"]),
            calibrated: Vec::new(),
        }
    }

    pub(crate) fn fixture_decode_config(fixture: &Value) -> DecodeConfig {
        DecodeConfig {
            lambda_gap_per_ms: fixture["settings"]["lambda_gap_per_ms"].as_f64().unwrap(),
            event_power: fixture["settings"]["event_power"].as_f64().unwrap(),
            ..DecodeConfig::default()
        }
    }

    pub(crate) fn fixture_constraints(case: &Value) -> Constraints {
        Constraints {
            anchors: case["anchors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| a.as_str().map(str::to_string))
                .collect(),
            exclusions: case["rejected"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|pair| {
                            let pair = i64s(pair);
                            (pair[0], pair[1])
                        })
                        .collect()
                })
                .collect(),
        }
    }

    pub(crate) fn assert_path(actual: &SearchPath, expected: &Value, what: &str) {
        assert_close_f64(actual.score, expected["score"].as_f64().unwrap(), what);
        let frame_ids: Vec<&str> = expected["frame_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f.as_str().unwrap())
            .collect();
        assert_eq!(actual.frame_ids, frame_ids, "{what}: frame_ids");
        assert_eq!(actual.timestamps_ms, i64s(&expected["timestamps_ms"]), "{what}: timestamps");
    }

    #[test]
    fn decode_matches_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let cfg = fixture_decode_config(&fixture);
        for case in fixture["decode"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let outcome = decode(&video, &fixture_constraints(case), &cfg).unwrap();
            // Deliberate deviation (plan Decisions table): Python reported
            // out-of-order anchors only after the DP found no path.
            let expected_status = if name == "anchors_out_of_order" {
                Value::from("contradictory_conditions")
            } else {
                case["status"].clone()
            };
            assert_eq!(serde_json::to_value(outcome.status).unwrap(), expected_status, "{name}");
            match (&outcome.path, case["path"].is_null()) {
                (Some(path), false) => assert_path(path, &case["path"], name),
                (None, true) => {}
                (actual, _) => panic!("{name}: path {actual:?} vs {}", case["path"]),
            }
        }
    }

    #[test]
    fn rejection_cells_match_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        for case in fixture["rejection_cells"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let timestamps = i64s(&case["timestamps_ms"]);
            let video = VideoEvidence {
                video_id: name.into(),
                frame_ids: timestamps.iter().map(|t| format!("{name}/{t}")).collect(),
                fused: crate::score::Matrix::zeros(1, timestamps.len()),
                timestamps_ms: timestamps,
                calibrated: Vec::new(),
            };
            let expected = i64s(&case["expected"]);
            let cell = rejection_cell(&video, case["frame_id"].as_str().unwrap()).unwrap();
            assert_eq!(cell, (expected[0], expected[1]), "{case}");
        }
    }

    #[test]
    fn anchors_without_room_between_them_are_contradictory() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        // Events 0 and 2 on adjacent frames leave no frame for event 1.
        let constraints = Constraints {
            anchors: vec![Some("v/4000".into()), None, Some("v/6000".into())],
            exclusions: vec![Vec::new(); 3],
        };
        let outcome = decode(&video, &constraints, &fixture_decode_config(&fixture)).unwrap();
        assert_eq!(outcome.status, TrailStatus::ContradictoryConditions);
    }

    #[test]
    fn unknown_anchor_and_wrong_row_count_are_errors() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let cfg = fixture_decode_config(&fixture);
        let unknown = Constraints {
            anchors: vec![Some("other/0".into()), None, None],
            exclusions: vec![Vec::new(); 3],
        };
        assert!(matches!(decode(&video, &unknown, &cfg), Err(TrailError::UnknownFrame { .. })));
        assert!(matches!(
            decode(&video, &Constraints::none(2), &cfg),
            Err(TrailError::EventCount { .. })
        ));
        assert!(matches!(rejection_cell(&video, "v/1"), Err(TrailError::UnknownFrame { .. })));
    }

    #[test]
    fn unconstrained_decode_equals_plain_align() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let cfg = fixture_decode_config(&fixture);
        let outcome = decode(&video, &Constraints::none(3), &cfg).unwrap();
        let plain = crate::decode::dp::align(&video.fused, &video.timestamps_ms, None, &cfg, 1, 0).unwrap();
        assert_eq!(outcome.path.unwrap(), SearchPath::materialize(&video, &plain[0]));
    }
}
```

`Matrix::zeros(rows, cols)` exists in `score::matrix` (Plan 2). If the signature differs, adapt the call; do not add a new constructor.

- [ ] **Step 3: Run the tests and confirm they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib trail::tests`
Expected: FAIL (panics at `todo!()`).

- [ ] **Step 4: Implement**

`src/trail/mod.rs` above the tests:

```rust
//! EventTrail: constrained re-decoding of one snapshot video, and alternatives
//! for a focused event. Port of `hcmai/event_trail/decoding/decoder.py`.
//!
//! Stateless: every call carries the full constraint set (spec §5.4), and undo
//! is the client dropping a constraint. Owns turning Keep/Use anchors and
//! Reject exclusions into a DP mask. It does not own scores (the snapshot
//! does) or the DP itself (`decode::dp`).
//!
//! Invariant: constraint rows are indexed by event, so `anchors.len()` and
//! `exclusions.len()` both equal the snapshot's event count.

pub mod alternatives;
pub mod constraints;

use serde::{Deserialize, Serialize};

use crate::decode::dp::{align, DecodeConfig, DecodeError};
use crate::search::{SearchPath, VideoEvidence};
use alternatives::{alternatives, Alternative, TrailConfig};
use constraints::{build_mask, Conditions, DomainStatus, Interval};

/// The decoder returns only the best path under constraints.
const SINGLE_PATH: usize = 1;
/// Integer midpoint divisor for rejection-cell boundaries.
const MIDPOINT_DIVISOR: i64 = 2;

/// Operator constraints on one video, one row per event.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Constraints {
    /// Keep / Use: the frame each event must land on.
    pub anchors: Vec<Option<String>>,
    /// Reject: closed millisecond intervals each event must avoid.
    pub exclusions: Vec<Vec<Interval>>,
}

impl Constraints {
    /// No constraints for `events` events.
    pub fn none(events: usize) -> Self {
        Self {
            anchors: vec![None; events],
            exclusions: vec![Vec::new(); events],
        }
    }
}

/// Result class of a constrained decode (Python `DecodeOutcome.status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TrailStatus {
    /// A path satisfies every constraint.
    Ok,
    /// The constraints contradict each other, or the chronological order.
    ContradictoryConditions,
    /// Some event's admissible time contains no sampled frame.
    NoIndexedFrames,
    /// Every event has admissible frames, but no chronological path joins them.
    NoValidPath,
}

/// Status plus the best path when there is one.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrailOutcome {
    /// See [`TrailStatus`].
    pub status: TrailStatus,
    /// Best path under the constraints (`Some` iff `status == Ok`).
    pub path: Option<SearchPath>,
}

/// Re-decode plus, when a focus event was given, its alternatives.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrailResult {
    /// See [`TrailStatus`].
    pub status: TrailStatus,
    /// Best path under the constraints.
    pub path: Option<SearchPath>,
    /// Alternatives for the focus event (empty without a focus or path).
    pub alternatives: Vec<Alternative>,
}

/// Requests that cannot be decoded at all (as opposed to a refusing status).
#[derive(Debug, thiserror::Error)]
pub enum TrailError {
    /// Constraint rows do not match the snapshot's event count.
    #[error("{anchors} anchor rows and {exclusions} exclusion rows for {events} events")]
    EventCount {
        /// Anchor rows given.
        anchors: usize,
        /// Exclusion rows given.
        exclusions: usize,
        /// Events in the snapshot.
        events: usize,
    },
    /// An anchor or rejected frame is not a column of this video.
    #[error("frame {frame_id} is not in video {video_id}")]
    UnknownFrame {
        /// Requested frame.
        frame_id: String,
        /// Video searched.
        video_id: String,
    },
    /// DP input error (e.g. focus event out of range).
    #[error(transparent)]
    Decode(#[from] DecodeError),
}

/// Mask for the DP, or the status explaining why there is none.
pub(crate) enum Admissible {
    /// Row-major `[events × frames]` admissibility.
    Mask(Vec<bool>),
    /// The constraints admit no path.
    Refused(TrailStatus),
}

/// The whole video `[first_ts, last_ts]`; `None` when it has no frames.
pub(crate) fn window(video: &VideoEvidence) -> Option<Interval> {
    Some((*video.timestamps_ms.first()?, *video.timestamps_ms.last()?))
}

fn frame_position(video: &VideoEvidence, frame_id: &str) -> Result<usize, TrailError> {
    video
        .frame_ids
        .iter()
        .position(|id| id == frame_id)
        .ok_or_else(|| TrailError::UnknownFrame {
            frame_id: frame_id.to_string(),
            video_id: video.video_id.clone(),
        })
}

/// Anchored events `i < j` need `p_j − p_i ≥ j − i`: one distinct, later frame per event between them.
fn anchors_fit(positions: &[Option<usize>]) -> bool {
    let anchored: Vec<(usize, usize)> = positions
        .iter()
        .enumerate()
        .filter_map(|(event, position)| position.map(|p| (event, p)))
        .collect();
    anchored
        .windows(2)
        .all(|pair| pair[1].1 >= pair[0].1 + (pair[1].0 - pair[0].0))
}

/// Constraints → DP mask (Python: `build_mask` plus the anchor `&=` step).
pub(crate) fn admissible(
    video: &VideoEvidence,
    constraints: &Constraints,
) -> Result<Admissible, TrailError> {
    let events = video.fused.rows();
    if constraints.anchors.len() != events || constraints.exclusions.len() != events {
        return Err(TrailError::EventCount {
            anchors: constraints.anchors.len(),
            exclusions: constraints.exclusions.len(),
            events,
        });
    }
    let Some(window) = window(video) else {
        return Ok(Admissible::Refused(TrailStatus::NoIndexedFrames));
    };

    let positions = constraints
        .anchors
        .iter()
        .map(|anchor| anchor.as_deref().map(|id| frame_position(video, id)).transpose())
        .collect::<Result<Vec<_>, _>>()?;
    if !anchors_fit(&positions) {
        return Ok(Admissible::Refused(TrailStatus::ContradictoryConditions));
    }

    let confirmed: Vec<Option<Interval>> = positions
        .iter()
        .map(|p| p.map(|p| (video.timestamps_ms[p], video.timestamps_ms[p])))
        .collect();
    let conditions = Conditions {
        window,
        confirmed: &confirmed,
        rejected: &constraints.exclusions,
    };
    let mut mask = match build_mask(&video.timestamps_ms, &conditions) {
        Ok((mask, DomainStatus::Ready)) => mask,
        Ok((_, DomainStatus::NoIndexedFrames)) => {
            return Ok(Admissible::Refused(TrailStatus::NoIndexedFrames))
        }
        // Python maps malformed intervals (ValueError) to a contradiction too.
        Ok((_, DomainStatus::ContradictoryConditions)) | Err(_) => {
            return Ok(Admissible::Refused(TrailStatus::ContradictoryConditions))
        }
    };

    // A timestamp interval admits every frame at that time; an anchor names one frame.
    let frames = video.timestamps_ms.len();
    for (row, position) in mask.chunks_mut(frames).zip(&positions) {
        if let Some(anchor) = *position {
            for (column, cell) in row.iter_mut().enumerate() {
                *cell &= column == anchor;
            }
        }
    }
    if mask.chunks(frames).any(|row| !row.contains(&true)) {
        return Ok(Admissible::Refused(TrailStatus::NoValidPath));
    }
    Ok(Admissible::Mask(mask))
}

/// Best path of `video` under `constraints` (Python `TemporalConstraintDecoder.decode`).
pub fn decode(
    video: &VideoEvidence,
    constraints: &Constraints,
    cfg: &DecodeConfig,
) -> Result<TrailOutcome, TrailError> {
    let mask = match admissible(video, constraints)? {
        Admissible::Mask(mask) => mask,
        Admissible::Refused(status) => return Ok(TrailOutcome { status, path: None }),
    };
    let paths = align(
        &video.fused,
        &video.timestamps_ms,
        Some(&mask),
        cfg,
        SINGLE_PATH,
        cfg.path_min_separation_ms,
    )?;
    Ok(match paths.first() {
        Some(path) => TrailOutcome {
            status: TrailStatus::Ok,
            path: Some(SearchPath::materialize(video, path)),
        },
        None => TrailOutcome {
            status: TrailStatus::NoValidPath,
            path: None,
        },
    })
}

/// Interval a Reject on `frame_id` excludes: from just after the midpoint to
/// the previous distinct timestamp, to the midpoint with the next one. The
/// first and last frames extend to the video's ends.
pub fn rejection_cell(video: &VideoEvidence, frame_id: &str) -> Result<Interval, TrailError> {
    let t = video.timestamps_ms[frame_position(video, frame_id)?];
    let mut unique = video.timestamps_ms.clone();
    unique.dedup();
    if unique.len() == 1 {
        return Ok((t, t));
    }

    let i = unique
        .binary_search(&t)
        .expect("a frame's timestamp is among the video's timestamps");
    let left = if i == 0 {
        unique[0]
    } else {
        (unique[i - 1] + t).div_euclid(MIDPOINT_DIVISOR) + 1
    };
    let right = if i == unique.len() - 1 {
        unique[i]
    } else {
        (t + unique[i + 1]).div_euclid(MIDPOINT_DIVISOR)
    };
    Ok((left, right))
}
```

`alternatives.rs` does not exist yet. For this task, create it containing only:

```rust
//! Alternatives for a focused EventTrail event (implemented in the next task).

use serde::{Deserialize, Serialize};

/// Placeholder; replaced in the next task.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrailConfig;

/// Placeholder; replaced in the next task.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Alternative;

/// Placeholder; replaced in the next task.
pub fn alternatives() {}
```

Do not add `run` yet. In this task the import line is `use alternatives::Alternative;`: `TrailResult` needs `Alternative`, while `alternatives` and `TrailConfig` would be unused imports and fail clippy. Task 3 restores the full line.

- [ ] **Step 5: Run the tests and confirm they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib trail`
Expected: 9 passed (4 constraints, 5 trail).

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo clippy --all-targets -- -D warnings`
Expected: clean.

- [ ] **Step 6: Commit (orchestrator)**

```bash
P=(src/search.rs src/trail/mod.rs src/trail/alternatives.rs)
git commit -m "feat(trail): constrained decode and rejection cells (golden-tested)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $P
```

(`src/trail/alternatives.rs` is new: `git add -- $P` first.)

---

### Task 3: Alternatives with adaptive exclusion windows, and `trail::run`

**Files:**
- Replace: `src/trail/alternatives.rs`
- Modify: `src/trail/mod.rs` (add `run`, restore the `use alternatives::…` line)

**Interfaces:**
- Consumes `trail.json`:
  - `"mode_intervals": [{"peaks": [i64], "max_radius_ms", "domain": [i64,i64]|null, "expected": [[i64,i64]]}]`
  - `"alternatives": [{"name", "anchors", "rejected", "focus_event", "current_timestamps_ms": [i64]|null, "expected": [{"frame_id", "timestamp_ms", "interval": [i64,i64], "score", "is_current", "path": {"score","frame_ids","timestamps_ms"}}]}]`
- Produces:
  - `trail::alternatives::{DEFAULT_ALT_COUNT, DEFAULT_ALT_MIN_SEPARATION_MS, DEFAULT_ALT_MAX_RADIUS_MS, TrailConfig, Alternative, mode_intervals, alternatives}`
  - `trail::run(video, constraints, decode_cfg, trail_cfg, focus_event: Option<usize>) -> Result<TrailResult, TrailError>`

- [ ] **Step 1: Write the failing tests**

`src/trail/alternatives.rs` test module (the implementation in Step 3 goes above it; stub the functions with `todo!()` first):

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_close_f64, i64s, load_in, PLAN3_DIR};
    use crate::trail::tests::{assert_path, fixture_constraints, fixture_decode_config, fixture_video};
    use crate::trail::{run, Constraints, TrailStatus};
    use serde_json::Value;

    const FIXTURE: &str = "trail.json";

    fn pair(value: &Value) -> Interval {
        let p = i64s(value);
        (p[0], p[1])
    }

    fn fixture_trail_config(fixture: &Value) -> TrailConfig {
        let s = &fixture["settings"];
        TrailConfig {
            alternatives: s["alternative_count"].as_u64().unwrap() as usize,
            min_separation_ms: s["mode_min_separation_ms"].as_i64().unwrap(),
            max_radius_ms: s["mode_max_radius_ms"].as_i64().unwrap(),
        }
    }

    #[test]
    fn defaults_match_python_settings() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        assert_eq!(TrailConfig::default(), fixture_trail_config(&fixture));
    }

    #[test]
    fn mode_intervals_match_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        for case in fixture["mode_intervals"].as_array().unwrap() {
            let domain = (!case["domain"].is_null()).then(|| pair(&case["domain"]));
            let actual = mode_intervals(
                &i64s(&case["peaks"]),
                case["max_radius_ms"].as_i64().unwrap(),
                domain,
            );
            let expected: Vec<Interval> = case["expected"].as_array().unwrap().iter().map(pair).collect();
            assert_eq!(actual, expected, "{case}");
        }
    }

    #[test]
    fn alternatives_match_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let decode_cfg = fixture_decode_config(&fixture);
        let trail_cfg = fixture_trail_config(&fixture);
        for case in fixture["alternatives"].as_array().unwrap() {
            let what = format!("{}/focus {}", case["name"], case["focus_event"]);
            let current = (!case["current_timestamps_ms"].is_null())
                .then(|| i64s(&case["current_timestamps_ms"]));
            let actual = alternatives(
                &video,
                &fixture_constraints(case),
                &decode_cfg,
                &trail_cfg,
                case["focus_event"].as_u64().unwrap() as usize,
                current.as_deref(),
            )
            .unwrap();
            let expected = case["expected"].as_array().unwrap();
            assert_eq!(actual.len(), expected.len(), "{what}: count");
            for (alt, exp) in actual.iter().zip(expected) {
                assert_eq!(alt.frame_id, exp["frame_id"].as_str().unwrap(), "{what}");
                assert_eq!(alt.timestamp_ms, exp["timestamp_ms"].as_i64().unwrap(), "{what}");
                assert_eq!(alt.exclusion_window, pair(&exp["interval"]), "{what}");
                assert_eq!(alt.is_current, exp["is_current"].as_bool().unwrap(), "{what}");
                assert_close_f64(alt.score, exp["score"].as_f64().unwrap(), &what);
                assert_path(&alt.path, &exp["path"], &what);
            }
        }
    }

    #[test]
    fn focus_out_of_range_is_an_error() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let result = alternatives(
            &video,
            &Constraints::none(3),
            &fixture_decode_config(&fixture),
            &TrailConfig::default(),
            3,
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn run_returns_path_and_marks_current_alternative() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let cfg = fixture_decode_config(&fixture);
        let result = run(&video, &Constraints::none(3), &cfg, &TrailConfig::default(), Some(1)).unwrap();
        assert_eq!(result.status, TrailStatus::Ok);
        let path = result.path.unwrap();
        let current = result.alternatives.iter().find(|a| a.is_current).unwrap();
        assert_eq!(current.timestamp_ms, path.timestamps_ms[1]);

        let without_focus = run(&video, &Constraints::none(3), &cfg, &TrailConfig::default(), None).unwrap();
        assert!(without_focus.alternatives.is_empty());
    }
}
```

In `src/trail/mod.rs`, change `mod tests` to `pub(crate) mod tests` so the helpers above are visible. The helpers are already `pub(crate)`.

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib trail::alternatives`
Expected: FAIL (`todo!()`).

- [ ] **Step 3: Implement**

`src/trail/alternatives.rs` above the tests:

```rust
//! Alternatives for one focused EventTrail event. Port of
//! `TemporalConstraintDecoder.alternatives` and `derive_mode_intervals`.
//!
//! Each frame `f` of the focus event is scored by the best complete path through it,
//! `C_e(f) = P_e(f) + Q_e(f) − S[e, f]` (`decode::dp::align_conditioned`).
//! The top `alternatives` frames at least `min_separation_ms` apart become
//! modes, and each mode gets a non-overlapping exclusion window. Rejecting a
//! mode means excluding its window. Owns no state.

use serde::{Deserialize, Serialize};

use super::constraints::Interval;
use super::{admissible, window, Admissible, Constraints, TrailError};
use crate::decode::dp::{align_conditioned, DecodeConfig, DecodeError};
use crate::search::{SearchPath, VideoEvidence};

/// Alternatives returned for a focus event (`K_alt`).
pub const DEFAULT_ALT_COUNT: usize = 4;
/// Minimum distance between two alternatives of one event (`Δ_alt`).
pub const DEFAULT_ALT_MIN_SEPARATION_MS: i64 = 5_000;
/// Largest half-width of an alternative's exclusion window (`r_max`).
pub const DEFAULT_ALT_MAX_RADIUS_MS: i64 = 8_000;

/// Integer midpoint divisor shared by radius and boundary computations.
const MIDPOINT_DIVISOR: i64 = 2;

/// EventTrail tunables (`[trail]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrailConfig {
    /// See [`DEFAULT_ALT_COUNT`].
    pub alternatives: usize,
    /// See [`DEFAULT_ALT_MIN_SEPARATION_MS`].
    pub min_separation_ms: i64,
    /// See [`DEFAULT_ALT_MAX_RADIUS_MS`].
    pub max_radius_ms: i64,
}

impl Default for TrailConfig {
    fn default() -> Self {
        Self {
            alternatives: DEFAULT_ALT_COUNT,
            min_separation_ms: DEFAULT_ALT_MIN_SEPARATION_MS,
            max_radius_ms: DEFAULT_ALT_MAX_RADIUS_MS,
        }
    }
}

/// One alternative frame for the focus event, with the full path through it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Alternative {
    /// The focus event's frame in this alternative.
    pub frame_id: String,
    /// Its timestamp.
    pub timestamp_ms: i64,
    /// Interval a Reject of this alternative excludes.
    pub exclusion_window: Interval,
    /// `C_e(f)`: score of the best complete path through this frame.
    pub score: f64,
    /// True for the alternative matching the currently decoded path.
    pub is_current: bool,
    /// That best complete path.
    pub path: SearchPath,
}

/// Non-overlapping closed windows around `peaks`, returned in input order.
///
/// Radius `r = min(max_radius_ms, nearest other peak distance / 2)`. A window
/// stops at the integer midpoint to its chronological neighbours (the later
/// window starts one millisecond after it) and is clipped to `domain`.
pub fn mode_intervals(peaks: &[i64], max_radius_ms: i64, domain: Option<Interval>) -> Vec<Interval> {
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by_key(|&i| (peaks[i], i));

    let mut windows = vec![(0, 0); peaks.len()];
    for (rank, &index) in order.iter().enumerate() {
        let t = peaks[index];
        let nearest_half = order
            .iter()
            .filter(|&&other| other != index)
            .map(|&other| (t - peaks[other]).abs() / MIDPOINT_DIVISOR)
            .min();
        let radius = nearest_half.map_or(max_radius_ms, |half| half.min(max_radius_ms));

        let mut left = t - radius;
        let mut right = t + radius;
        if rank > 0 {
            let previous = peaks[order[rank - 1]];
            left = left.max((previous + t).div_euclid(MIDPOINT_DIVISOR) + 1);
        }
        if rank + 1 < order.len() {
            let following = peaks[order[rank + 1]];
            right = right.min((t + following).div_euclid(MIDPOINT_DIVISOR));
        }
        if let Some((low, high)) = domain {
            left = left.max(low);
            right = right.min(high);
        }
        windows[index] = (left, right);
    }
    windows
}

/// Up to `trail_cfg.alternatives` modes for `focus_event` under `constraints`.
///
/// Empty when the constraints admit no path. `current_timestamps_ms` (the
/// decoded path, one timestamp per event) marks the alternative it matches:
/// first by exact timestamp, otherwise by containing window.
pub fn alternatives(
    video: &VideoEvidence,
    constraints: &Constraints,
    decode_cfg: &DecodeConfig,
    trail_cfg: &TrailConfig,
    focus_event: usize,
    current_timestamps_ms: Option<&[i64]>,
) -> Result<Vec<Alternative>, TrailError> {
    let events = video.fused.rows();
    if focus_event >= events {
        return Err(DecodeError::FocusOutOfRange {
            focus: focus_event,
            events,
        }
        .into());
    }
    let mask = match admissible(video, constraints)? {
        Admissible::Mask(mask) => mask,
        Admissible::Refused(_) => return Ok(Vec::new()),
    };

    let conditioned = align_conditioned(
        &video.fused,
        &video.timestamps_ms,
        focus_event,
        Some(&mask),
        decode_cfg,
        trail_cfg.alternatives,
        trail_cfg.min_separation_ms,
    )?;
    let peaks: Vec<i64> = conditioned.iter().map(|c| c.focus_timestamp_ms).collect();
    let windows = mode_intervals(&peaks, trail_cfg.max_radius_ms, window(video));

    let mut alternatives: Vec<Alternative> = conditioned
        .iter()
        .zip(windows)
        .map(|(c, exclusion_window)| Alternative {
            frame_id: video.frame_ids[c.focus_position].clone(),
            timestamp_ms: c.focus_timestamp_ms,
            exclusion_window,
            score: c.path.score,
            is_current: false,
            path: SearchPath::materialize(video, &c.path),
        })
        .collect();

    if let Some(&current) = current_timestamps_ms.and_then(|ts| ts.get(focus_event)) {
        let matched = alternatives
            .iter()
            .position(|a| a.timestamp_ms == current)
            .or_else(|| {
                alternatives.iter().position(|a| {
                    a.exclusion_window.0 <= current && current <= a.exclusion_window.1
                })
            });
        if let Some(index) = matched {
            alternatives[index].is_current = true;
        }
    }
    Ok(alternatives)
}
```

In `src/trail/mod.rs`, change the import back to `use alternatives::{alternatives, Alternative, TrailConfig};` and add after `decode`:

```rust
/// One `/trail/decode` step: the constrained path, plus alternatives for
/// `focus_event` (marked against that path) when a focus is given.
pub fn run(
    video: &VideoEvidence,
    constraints: &Constraints,
    decode_cfg: &DecodeConfig,
    trail_cfg: &TrailConfig,
    focus_event: Option<usize>,
) -> Result<TrailResult, TrailError> {
    let outcome = decode(video, constraints, decode_cfg)?;
    let alternatives = match focus_event {
        Some(focus) => alternatives(
            video,
            constraints,
            decode_cfg,
            trail_cfg,
            focus,
            outcome.path.as_ref().map(|p| p.timestamps_ms.as_slice()),
        )?,
        None => Vec::new(),
    };
    Ok(TrailResult {
        status: outcome.status,
        path: outcome.path,
        alternatives,
    })
}
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib trail`
Expected: 14 passed.

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo clippy --all-targets -- -D warnings`
Expected: clean.

- [ ] **Step 5: Commit (orchestrator)**

```bash
P=(src/trail/mod.rs src/trail/alternatives.rs)
git commit -m "feat(trail): conditioned alternatives with adaptive exclusion windows (golden-tested)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $P
```

---

### Task 4: Evidence Snapshot LRU and `[trail]` / `[snapshots]` config

**Files:**
- Create: `src/snapshot.rs`
- Modify: `src/lib.rs`, `src/config.rs`

**Interfaces:**
- Consumes `search::{SearchResult, SearchPath, VideoEvidence}` (Plan 2; `SearchResult.videos` is sorted by `video_id`), and `decode::dp::DecodeConfig`.
- Produces:
  - `snapshot::{DEFAULT_MAX_SNAPSHOTS, SnapshotConfig, Snapshot, SnapshotStore}`
  - `Snapshot::new(result: SearchResult, decode: DecodeConfig) -> Snapshot`
  - `Snapshot::video(&self, video_id: &str) -> Option<&VideoEvidence>`
  - `SnapshotStore::new(capacity) -> Self`
  - `SnapshotStore::insert(&mut self, Snapshot) -> String`
  - `SnapshotStore::get(&mut self, id) -> Option<Arc<Snapshot>>`
  - `SnapshotStore::len()`, `SnapshotStore::is_empty()`
  - `Config.trail: TrailConfig`, `Config.snapshots: SnapshotConfig`

- [ ] **Step 1: Write the failing tests**

`src/snapshot.rs` test module:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::Matrix;

    fn evidence(video_id: &str) -> VideoEvidence {
        VideoEvidence {
            video_id: video_id.into(),
            frame_ids: vec![format!("{video_id}/0")],
            timestamps_ms: vec![0],
            fused: Matrix::zeros(1, 1),
            calibrated: Vec::new(),
        }
    }

    fn snapshot(videos: &[&str]) -> Snapshot {
        let result = SearchResult {
            candidates: videos.iter().map(|v| v.to_string()).collect(),
            videos: videos.iter().map(|v| evidence(v)).collect(),
            paths: Vec::new(),
        };
        Snapshot::new(result, DecodeConfig::default())
    }

    #[test]
    fn finds_videos_by_id() {
        let s = snapshot(&["a", "b", "c"]);
        assert_eq!(s.video("b").unwrap().video_id, "b");
        assert!(s.video("z").is_none());
    }

    #[test]
    fn ids_are_unique_and_retrievable() {
        let mut store = SnapshotStore::new(DEFAULT_MAX_SNAPSHOTS);
        let first = store.insert(snapshot(&["a"]));
        let second = store.insert(snapshot(&["b"]));
        assert_ne!(first, second);
        assert_eq!(store.get(&first).unwrap().videos[0].video_id, "a");
        assert_eq!(store.len(), 2);
        assert!(store.get("missing").is_none());
    }

    #[test]
    fn evicts_least_recently_used() {
        const CAPACITY: usize = 2;
        let mut store = SnapshotStore::new(CAPACITY);
        let a = store.insert(snapshot(&["a"]));
        let b = store.insert(snapshot(&["b"]));
        store.get(&a); // a is now more recent than b
        let c = store.insert(snapshot(&["c"]));
        assert_eq!(store.len(), CAPACITY);
        assert!(store.get(&b).is_none());
        assert!(store.get(&a).is_some());
        assert!(store.get(&c).is_some());
    }

    #[test]
    fn zero_capacity_still_keeps_the_latest() {
        let mut store = SnapshotStore::new(0);
        let id = store.insert(snapshot(&["a"]));
        assert!(store.get(&id).is_some());
    }
}
```

In `src/config.rs` tests, add:

```rust
    #[test]
    fn trail_snapshot_and_hypothesis_sections_default_and_override() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(config.trail, crate::trail::alternatives::TrailConfig::default());
        assert_eq!(config.snapshots.max_snapshots, crate::snapshot::DEFAULT_MAX_SNAPSHOTS);

        let text = format!("{MINIMAL}\n[trail]\nalternatives = 6\n[snapshots]\nmax_snapshots = 8\n");
        let config = Config::from_toml(&text).unwrap();
        assert_eq!(config.trail.alternatives, 6);
        assert_eq!(config.trail.max_radius_ms, crate::trail::alternatives::DEFAULT_ALT_MAX_RADIUS_MS);
        assert_eq!(config.snapshots.max_snapshots, 8);
    }
```

(Task 6 extends this test with `[hypothesis]`; the name already anticipates it.)

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib snapshot`
Expected: FAIL (does not compile until Step 3 adds the items).

- [ ] **Step 3: Implement**

`src/snapshot.rs` above the tests:

```rust
//! Evidence Snapshot: the per-video evidence of one `/search`, kept in RAM so
//! EventTrail can re-decode without touching LanceDB or the models (spec §5.3).
//!
//! Owns the bounded LRU of snapshots. Does not own decoding (`trail`) or the
//! evidence's construction (`search`). Snapshots are immutable once stored and
//! shared as `Arc`, so a request never holds the store's lock while decoding.
//! Lost on restart by design.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::decode::dp::DecodeConfig;
use crate::search::{SearchPath, SearchResult, VideoEvidence};

/// Snapshots kept before the least recently used is evicted.
pub const DEFAULT_MAX_SNAPSHOTS: usize = 64;

/// Prefix of every snapshot id.
const SNAPSHOT_ID_PREFIX: &str = "snap";

/// Snapshot tunables (`[snapshots]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SnapshotConfig {
    /// See [`DEFAULT_MAX_SNAPSHOTS`].
    pub max_snapshots: usize,
}

impl Default for SnapshotConfig {
    fn default() -> Self {
        Self {
            max_snapshots: DEFAULT_MAX_SNAPSHOTS,
        }
    }
}

/// Evidence of one search: per-video matrices, the ranked paths, and the decoder parameters used.
#[derive(Debug, Clone)]
pub struct Snapshot {
    /// Candidate videos' evidence, sorted by `video_id`.
    pub videos: Vec<VideoEvidence>,
    /// Ranked paths the search returned.
    pub paths: Vec<SearchPath>,
    /// Decoder parameters, reused by every re-decode of this snapshot.
    pub decode: DecodeConfig,
}

impl Snapshot {
    /// Keep a search's evidence and the decoder parameters it used.
    pub fn new(result: SearchResult, decode: DecodeConfig) -> Self {
        Self {
            videos: result.videos,
            paths: result.paths,
            decode,
        }
    }

    /// Evidence of one candidate video.
    pub fn video(&self, video_id: &str) -> Option<&VideoEvidence> {
        self.videos
            .binary_search_by(|v| v.video_id.as_str().cmp(video_id))
            .ok()
            .map(|i| &self.videos[i])
    }
}

/// Bounded LRU of snapshots keyed by id.
#[derive(Debug)]
pub struct SnapshotStore {
    capacity: usize,
    /// Distinguishes ids across server restarts, so a stale client id misses instead of hitting a new snapshot.
    epoch: u128,
    next: u64,
    entries: HashMap<String, Arc<Snapshot>>,
    /// Ids from least to most recently used.
    recency: VecDeque<String>,
}

impl SnapshotStore {
    /// Empty store holding at most `capacity` snapshots (at least one).
    pub fn new(capacity: usize) -> Self {
        let epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default();
        Self {
            capacity: capacity.max(1),
            epoch,
            next: 0,
            entries: HashMap::new(),
            recency: VecDeque::new(),
        }
    }

    /// Store `snapshot`, evicting the least recently used one when full; returns its id.
    pub fn insert(&mut self, snapshot: Snapshot) -> String {
        self.next += 1;
        let id = format!("{SNAPSHOT_ID_PREFIX}-{:x}-{}", self.epoch, self.next);
        while self.entries.len() >= self.capacity {
            let Some(oldest) = self.recency.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
        self.entries.insert(id.clone(), Arc::new(snapshot));
        self.recency.push_back(id.clone());
        id
    }

    /// The snapshot `id`, marking it most recently used.
    pub fn get(&mut self, id: &str) -> Option<Arc<Snapshot>> {
        let snapshot = self.entries.get(id)?.clone();
        if let Some(position) = self.recency.iter().position(|entry| entry == id) {
            let entry = self.recency.remove(position).expect("position is in range");
            self.recency.push_back(entry);
        }
        Some(snapshot)
    }

    /// Snapshots currently stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when nothing is stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
```

`src/lib.rs`: add `pub mod snapshot;` (alphabetical, after `pub mod search;`).

`src/config.rs`: add to `Config` after `search`:

```rust
    /// EventTrail tunables (`[trail]`), all optional.
    #[serde(default)]
    pub trail: crate::trail::alternatives::TrailConfig,
    /// Evidence Snapshot tunables (`[snapshots]`), all optional.
    #[serde(default)]
    pub snapshots: crate::snapshot::SnapshotConfig,
```

If `VideoEvidence`/`SearchResult` lack `Debug`, they already derive it (Plan 2). `Snapshot` derives `Debug, Clone` and needs both.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib snapshot`
Expected: 4 passed.

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib config`
Expected: all pass.

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo clippy --all-targets -- -D warnings`
Expected: clean.

- [ ] **Step 5: Commit (orchestrator)**

```bash
P=(src/snapshot.rs src/lib.rs src/config.rs)
git add -- $P && git commit -m "feat(snapshot): bounded LRU Evidence Snapshot store; [trail] and [snapshots] config

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $P
```

---

### Task 5: Source grounding

**Files:**
- Create: `src/hypothesis/mod.rs` (skeleton), `src/hypothesis/grounding.rs`
- Modify: `src/lib.rs`

**Interfaces:**
- Consumes `grounding.json`: `{"cases": [{"query", "fragments": [str], "expected": [{"text", "start_char", "end_char"}]|null}]}` (`null` = Python raised `ValueError`).
- Produces `hypothesis::grounding::{GroundedEvent, GroundingError, normalize_whitespace, ground}`.

- [ ] **Step 1: Write the failing tests**

`src/hypothesis/mod.rs`:

```rust
//! Query Hypothesis: LLM decomposition of a query into ordered, verbatim
//! events, verified against the source text (spec §5.5).

pub mod grounding;
```

Add `pub mod hypothesis;` to `src/lib.rs` (alphabetical, after `pub mod decode;`).

`src/hypothesis/grounding.rs` tests (stub the functions with `todo!()` first):

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{load_in, PLAN3_DIR};

    const FIXTURE: &str = "grounding.json";

    #[test]
    fn grounding_matches_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        for case in fixture["cases"].as_array().unwrap() {
            let query = case["query"].as_str().unwrap();
            let fragments: Vec<String> = case["fragments"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f.as_str().unwrap().to_string())
                .collect();
            let actual = ground(query, &fragments);
            if case["expected"].is_null() {
                assert!(actual.is_err(), "{case}");
                continue;
            }
            let actual = actual.unwrap();
            let expected = case["expected"].as_array().unwrap();
            assert_eq!(actual.len(), expected.len(), "{case}");
            for (a, e) in actual.iter().zip(expected) {
                assert_eq!(a.text, e["text"].as_str().unwrap());
                assert_eq!(a.start_char as u64, e["start_char"].as_u64().unwrap(), "{case}");
                assert_eq!(a.end_char as u64, e["end_char"].as_u64().unwrap(), "{case}");
            }
        }
    }

    #[test]
    fn whitespace_is_collapsed() {
        assert_eq!(normalize_whitespace("  a \t red\n car "), "a red car");
    }
}
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib hypothesis::grounding`
Expected: FAIL (`todo!()`).

- [ ] **Step 3: Implement**

```rust
//! Verifies that LLM-proposed event fragments are verbatim, ordered pieces of
//! the operator's query. Port of `align_source_fragments` in
//! `hcmai/kis/hypothesis/grounding.py`.
//!
//! Owns only string alignment. Offsets are Unicode code points, the same as
//! Python `str` indices, so the UI can highlight spans in the original query.

use serde::Serialize;

/// One event text with its span in the query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GroundedEvent {
    /// The fragment, whitespace-normalized.
    pub text: String,
    /// First code point of the fragment in the query.
    pub start_char: usize,
    /// One past its last code point.
    pub end_char: usize,
}

/// A fragment that is not a verbatim, in-order piece of the query.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("fragment is not grounded in the query: {0:?}")]
pub struct GroundingError(pub String);

/// Collapse every whitespace run to one space and trim both ends.
pub fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Find each fragment in `query` left to right, each search starting where
/// the previous match ended. The fragments must keep the query's order and
/// may not overlap.
pub fn ground(query: &str, fragments: &[String]) -> Result<Vec<GroundedEvent>, GroundingError> {
    let mut cursor = 0;
    let mut events = Vec::with_capacity(fragments.len());
    for raw in fragments {
        let fragment = normalize_whitespace(raw);
        let start = query[cursor..]
            .find(&fragment)
            .map(|offset| cursor + offset)
            .ok_or_else(|| GroundingError(fragment.clone()))?;
        let end = start + fragment.len();
        events.push(GroundedEvent {
            start_char: query[..start].chars().count(),
            end_char: query[..end].chars().count(),
            text: fragment,
        });
        cursor = end;
    }
    Ok(events)
}
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib hypothesis::grounding`
Expected: 2 passed.

- [ ] **Step 5: Commit (orchestrator)**

```bash
P=(src/hypothesis/mod.rs src/hypothesis/grounding.rs src/lib.rs)
git add -- $P && git commit -m "feat(hypothesis): verbatim fragment grounding (golden-tested)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $P
```

---

### Task 6: LLM decomposition, `[models.llm]` / `[hypothesis]` config, `shi hypothesis`

**Files:**
- Create: `src/hypothesis/decompose.rs`
- Modify: `src/hypothesis/mod.rs`, `src/config.rs`, `src/main.rs`, `shi.toml.example`, `tests/e2e_smoke.rs`

**Interfaces:**
- Consumes:
  - `models::chat::{CHAT_PATH, parse_chat_text}`
  - `models::http::{ModelHttp, ModelError}` (`post_json(endpoint, path, &Value) -> Result<Value, ModelError>`)
  - `config::Endpoint`
  - `grounding::{ground, normalize_whitespace, GroundedEvent}`
- Produces:
  - `hypothesis::{Hypothesis, HypothesisError}`
  - `hypothesis::decompose::{DEFAULT_HYPOTHESIS_MAX_TOKENS, MAX_HYPOTHESIS_EVENTS, MAX_EVENT_CHARS, SYSTEM_PROMPT, HypothesisConfig, user_message, response_schema, request_body, parse_fragments, whole_query, from_fragments, hypothesize}`
  - `ModelsConfig.llm: Option<Endpoint>`, `Config.hypothesis: HypothesisConfig`

- [ ] **Step 1: Write the failing tests**

`src/hypothesis/mod.rs` becomes:

```rust
//! Query Hypothesis: LLM decomposition of a query into ordered, verbatim
//! events, verified against the source text (spec §5.5).
//!
//! Stateless: edits, previews, revisions and undo are frontend state. A
//! failed or missing LLM never fails the request. It yields one
//! whole-query event with `grounded: false`.

pub mod decompose;
pub mod grounding;

use serde::Serialize;

pub use decompose::{hypothesize, HypothesisConfig};
pub use grounding::GroundedEvent;

/// Ordered events proposed for a query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Hypothesis {
    /// Events in chronological order.
    pub events: Vec<GroundedEvent>,
    /// True when the events are LLM fragments verified against the query;
    /// false for the whole-query fallback.
    pub grounded: bool,
}

/// Requests that cannot produce any hypothesis.
#[derive(Debug, thiserror::Error)]
pub enum HypothesisError {
    /// The query is empty after whitespace normalization.
    #[error("query is empty")]
    EmptyQuery,
}
```

`src/hypothesis/decompose.rs` tests (stub the functions first):

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chat_response(content: &str) -> Value {
        json!({"choices": [{"message": {"content": content}}]})
    }

    #[test]
    fn request_matches_python_payload() {
        let cfg = HypothesisConfig::default();
        let body = request_body("qwen", "a cat then a dog", &cfg);
        assert_eq!(body["model"], "qwen");
        assert_eq!(body["temperature"], 0.0);
        assert_eq!(body["max_tokens"], DEFAULT_HYPOTHESIS_MAX_TOKENS);
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], SYSTEM_PROMPT);
        assert_eq!(
            body["messages"][1]["content"],
            "Return the chronological retrievable moments for this input. \
             A single clue may contain multiple events.\n\nClue 1: a cat then a dog"
        );
        assert_eq!(body["response_format"]["type"], "json_schema");
        assert_eq!(body["response_format"]["json_schema"]["name"], "KISInitialResolution");
        let events = &body["response_format"]["json_schema"]["schema"]["properties"]["events"];
        assert_eq!(events["maxItems"], MAX_HYPOTHESIS_EVENTS);
        assert!(body.get("chat_template_kwargs").is_none());

        let thinking_off = HypothesisConfig {
            enable_thinking: Some(false),
            ..HypothesisConfig::default()
        };
        let body = request_body("qwen", "q", &thinking_off);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn parses_source_text_and_text_alias() {
        let response = chat_response(r#"{"events": [{"source_text": " a cat "}, {"text": "a dog"}]}"#);
        assert_eq!(parse_fragments(&response).unwrap(), vec!["a cat", "a dog"]);
    }

    #[test]
    fn rejects_invalid_outputs() {
        let too_long = "x".repeat(MAX_EVENT_CHARS + 1);
        let too_many: Vec<Value> = (0..=MAX_HYPOTHESIS_EVENTS)
            .map(|_| json!({"source_text": "a"}))
            .collect();
        for content in [
            "not json".to_string(),
            r#"{"events": []}"#.to_string(),
            r#"{"events": [{"source_text": "   "}]}"#.to_string(),
            r#"{"events": [{"other": "a"}]}"#.to_string(),
            json!({"events": [{"source_text": too_long}]}).to_string(),
            json!({ "events": too_many }).to_string(),
        ] {
            assert!(parse_fragments(&chat_response(&content)).is_none(), "{content}");
        }
        assert!(parse_fragments(&json!({"choices": []})).is_none());
    }

    #[test]
    fn grounded_fragments_become_events() {
        let h = from_fragments("a cat then a dog", Some(vec!["a cat".into(), "a dog".into()]));
        assert!(h.grounded);
        assert_eq!(h.events.len(), 2);
        assert_eq!((h.events[1].start_char, h.events[1].end_char), (11, 16));
    }

    #[test]
    fn ungrounded_or_missing_fragments_fall_back_to_the_whole_query() {
        let query = "Người đàn ông bước vào phòng";
        for fragments in [None, Some(vec!["a horse".to_string()])] {
            let h = from_fragments(query, fragments);
            assert!(!h.grounded);
            assert_eq!(h.events.len(), 1);
            assert_eq!(h.events[0].text, query);
            assert_eq!(h.events[0].start_char, 0);
            assert_eq!(h.events[0].end_char, query.chars().count());
        }
    }

    #[tokio::test]
    async fn without_an_llm_the_query_is_one_event() {
        let http = crate::models::http::ModelHttp::new();
        let h = hypothesize(&http, None, "  a cat   then a dog ", &HypothesisConfig::default())
            .await
            .unwrap();
        assert!(!h.grounded);
        assert_eq!(h.events[0].text, "a cat then a dog");
        assert!(matches!(
            hypothesize(&http, None, "  ", &HypothesisConfig::default()).await,
            Err(HypothesisError::EmptyQuery)
        ));
    }
}
```

In `src/config.rs`, extend `trail_snapshot_and_hypothesis_sections_default_and_override` (from Task 4) with:

```rust
        assert!(config.models.llm.is_none());
        let text = format!(
            "{MINIMAL}\n[models.llm]\nbase_url = \"http://gpu:8002/v1\"\nmodel = \"Qwen/Qwen3-8B\"\n\
             [hypothesis]\nenable_thinking = false\n"
        );
        let config = Config::from_toml(&text).unwrap();
        assert_eq!(config.models.llm.unwrap().model, "Qwen/Qwen3-8B");
        assert_eq!(config.hypothesis.enable_thinking, Some(false));
        assert_eq!(
            config.hypothesis.max_tokens,
            crate::hypothesis::decompose::DEFAULT_HYPOTHESIS_MAX_TOKENS
        );
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib hypothesis`
Expected: FAIL.

- [ ] **Step 3: Implement**

`src/hypothesis/decompose.rs` above the tests. Copy `SYSTEM_PROMPT` **byte-for-byte** from `KIS_INITIAL_RESOLVER_SYSTEM_PROMPT` in `src/hcmai/kis/resolution/prompts.py`, keeping its trailing newline. Verify it after Step 4 (Step 5 below):

```rust
//! LLM decomposition of a query into chronologically ordered, verbatim event
//! fragments. Port of `KISIntentResolver._resolve` and
//! `build_kis_initial_messages` (`hcmai/kis/resolution/`).
//!
//! Request building and response parsing are pure functions. `hypothesize` is
//! the only I/O. Any model or validation failure degrades to the whole-query
//! event instead of failing the request.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::grounding::{ground, normalize_whitespace, GroundedEvent};
use super::{Hypothesis, HypothesisError};
use crate::config::Endpoint;
use crate::models::chat::{parse_chat_text, CHAT_PATH};
use crate::models::http::ModelHttp;

/// Completion budget; fragments are short (Python `DEFAULT_INITIAL_RESOLVER_MAX_TOKENS`).
pub const DEFAULT_HYPOTHESIS_MAX_TOKENS: u32 = 256;
/// Most events one query may yield (Python `DEFAULT_MAX_TEMPORAL_EVENT_COUNT`).
pub const MAX_HYPOTHESIS_EVENTS: usize = 32;
/// Longest fragment accepted, in code points (Python `InitialEventText`).
pub const MAX_EVENT_CHARS: usize = 240;

/// Greedy decoding: the same query must give the same events.
const HYPOTHESIS_TEMPERATURE: f64 = 0.0;
/// JSON-schema name sent to the server (Python's response model name).
const SCHEMA_NAME: &str = "KISInitialResolution";
/// Instruction preceding the clue list in the user message.
const USER_INSTRUCTION: &str = "Return the chronological retrievable moments for this input. \
A single clue may contain multiple events.";

/// System prompt, verbatim from `KIS_INITIAL_RESOLVER_SYSTEM_PROMPT`.
pub const SYSTEM_PROMPT: &str = r#"You segment a video-search description into chronologically ordered retrievable moments.

Rules:
- One event is one distinct retrievable visual moment.
- Copy every returned event directly from the user's source text; do not translate or paraphrase.
- Sequential views or actions are separate events, even when one continuous camera shot or pan connects them.
- Create the smallest chronological units that could reasonably occur at different timestamps.
- Keep attributes that are simultaneous in one visual moment together.
- A continuous camera movement may contain multiple events when it reveals distinct retrievable moments.
- Preserve uncertainty and do not invent details.
- Do not explain reasoning, summarize the whole query, or invent details.
- Return only source fragments in chronological order.

Examples:
Input: The camera starts on a framed certificate, then pans right to a craftsperson engraving a metal plate with an unusual tool.
Events:
1. a framed certificate
2. a craftsperson engraving a metal plate with an unusual tool

Input: Người đàn ông bước vào phòng, sau đó lấy chiếc cốc, rồi ngồi xuống bàn.
Events:
1. Người đàn ông bước vào phòng
2. sau đó lấy chiếc cốc
3. rồi ngồi xuống bàn

Input: Cận cảnh một chiếc cốc đỏ trên bàn gỗ.
Events:
1. Cận cảnh một chiếc cốc đỏ trên bàn gỗ.

Input: Máy quay cho thấy hải sản, chuyển sang các nguyên liệu nhiều màu sắc, cuối cùng là toàn cảnh tất cả nguyên liệu.
Events:
1. Máy quay cho thấy hải sản
2. chuyển sang các nguyên liệu nhiều màu sắc
3. cuối cùng là toàn cảnh tất cả nguyên liệu
"#;

/// Hypothesis tunables (`[hypothesis]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HypothesisConfig {
    /// See [`DEFAULT_HYPOTHESIS_MAX_TOKENS`].
    pub max_tokens: u32,
    /// Sent as `chat_template_kwargs.enable_thinking` when set. Qwen3 thinking
    /// can use the whole token budget before emitting JSON.
    pub enable_thinking: Option<bool>,
}

impl Default for HypothesisConfig {
    fn default() -> Self {
        Self {
            max_tokens: DEFAULT_HYPOTHESIS_MAX_TOKENS,
            enable_thinking: None,
        }
    }
}

/// User message for one query (Python numbers clues; the API sends one).
pub fn user_message(query: &str) -> String {
    format!("{USER_INSTRUCTION}\n\nClue 1: {query}")
}

/// JSON schema of the expected output (Python `KISInitialResolution.model_json_schema()`).
pub fn response_schema() -> Value {
    json!({
        "$defs": {
            "KISInitialResolutionEvent": {
                "additionalProperties": false,
                "description": "One concise retrievable visual moment returned by the initial resolver.",
                "properties": {
                    "source_text": {
                        "description": "Verbatim source-language fragment for one retrievable chronological moment.",
                        "maxLength": MAX_EVENT_CHARS,
                        "minLength": 1,
                        "title": "Source Text",
                        "type": "string"
                    }
                },
                "required": ["source_text"],
                "title": "KISInitialResolutionEvent",
                "type": "object"
            }
        },
        "additionalProperties": false,
        "description": "Event-only output contract for initial natural-language KIS resolution.",
        "properties": {
            "events": {
                "description": "Chronologically ordered distinct retrievable visual moments.",
                "items": {"$ref": "#/$defs/KISInitialResolutionEvent"},
                "maxItems": MAX_HYPOTHESIS_EVENTS,
                "minItems": 1,
                "title": "Events",
                "type": "array"
            }
        },
        "required": ["events"],
        "title": SCHEMA_NAME,
        "type": "object"
    })
}

/// OpenAI-compatible chat request with a strict JSON-schema response format.
pub fn request_body(model: &str, query: &str, cfg: &HypothesisConfig) -> Value {
    let mut body = json!({
        "model": model,
        "temperature": HYPOTHESIS_TEMPERATURE,
        "max_tokens": cfg.max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message(query)}
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": SCHEMA_NAME, "schema": response_schema()}
        }
    });
    if let Some(enable) = cfg.enable_thinking {
        body["chat_template_kwargs"] = json!({ "enable_thinking": enable });
    }
    body
}

/// Fragments from a chat response, or `None` if the output violates the schema.
///
/// Each event needs a string `source_text` (or `text`, which Python also
/// accepted), 1..=`MAX_EVENT_CHARS` code points after trimming. There must be
/// 1..=`MAX_HYPOTHESIS_EVENTS` events.
pub fn parse_fragments(response: &Value) -> Option<Vec<String>> {
    let content = parse_chat_text(response)?;
    let parsed: Value = serde_json::from_str(&content).ok()?;
    let events = parsed.get("events")?.as_array()?;
    if events.is_empty() || events.len() > MAX_HYPOTHESIS_EVENTS {
        return None;
    }
    events
        .iter()
        .map(|event| {
            let text = event
                .get("source_text")
                .or_else(|| event.get("text"))?
                .as_str()?
                .trim();
            let chars = text.chars().count();
            (chars > 0 && chars <= MAX_EVENT_CHARS).then(|| text.to_string())
        })
        .collect()
}

/// The fallback: the whole (normalized) query as one ungrounded event.
pub fn whole_query(query: &str) -> Hypothesis {
    Hypothesis {
        events: vec![GroundedEvent {
            text: query.to_string(),
            start_char: 0,
            end_char: query.chars().count(),
        }],
        grounded: false,
    }
}

/// Ground `fragments` in `query` (already normalized), or fall back.
pub fn from_fragments(query: &str, fragments: Option<Vec<String>>) -> Hypothesis {
    let Some(fragments) = fragments else {
        return whole_query(query);
    };
    match ground(query, &fragments) {
        Ok(events) => Hypothesis {
            events,
            grounded: true,
        },
        Err(error) => {
            tracing::warn!(%error, "hypothesis fragment not grounded; using the whole query");
            whole_query(query)
        }
    }
}

/// Decompose `query` with the LLM at `endpoint`; whole-query fallback when the
/// endpoint is absent or anything fails.
pub async fn hypothesize(
    http: &ModelHttp,
    endpoint: Option<&Endpoint>,
    query: &str,
    cfg: &HypothesisConfig,
) -> Result<Hypothesis, HypothesisError> {
    let query = normalize_whitespace(query);
    if query.is_empty() {
        return Err(HypothesisError::EmptyQuery);
    }
    let Some(endpoint) = endpoint else {
        return Ok(whole_query(&query));
    };

    let body = request_body(&endpoint.model, &query, cfg);
    let fragments = match http.post_json(endpoint, CHAT_PATH, &body).await {
        Ok(response) => {
            let fragments = parse_fragments(&response);
            if fragments.is_none() {
                tracing::warn!("hypothesis LLM output violates the schema; using the whole query");
            }
            fragments
        }
        Err(error) => {
            tracing::warn!(%error, "hypothesis LLM call failed; using the whole query");
            None
        }
    };
    Ok(from_fragments(&query, fragments))
}
```

`src/config.rs`:
- Add to `ModelsConfig` after `transcribe`:

```rust
    /// Chat LLM for Query Hypothesis decomposition. Optional: without it,
    /// `/hypothesis` returns the whole query as one event.
    #[serde(default)]
    pub llm: Option<Endpoint>,
```

- Add to `Config` after `snapshots`:

```rust
    /// Query Hypothesis tunables (`[hypothesis]`), all optional.
    #[serde(default)]
    pub hypothesis: crate::hypothesis::HypothesisConfig,
```

- Update the `ModelsConfig` doc to say "used by ingestion and serving".

`shi.toml.example`: after the `[models.transcribe]` block add:

```toml
# [models.llm]             # optional chat LLM for Query Hypothesis (OpenAI-compatible,
# base_url = "http://localhost:8002/v1"   # must support response_format json_schema)
# model = "Qwen/Qwen3-8B"

# [hypothesis]
# enable_thinking = false  # Qwen3: skip thinking so the JSON fits max_tokens
```

`src/main.rs`:
- Add `use shi::hypothesis::hypothesize;`.
- Add the variant to `Command` before `Config`:

```rust
    /// Decompose a query into ordered events with the LLM and print them as JSON.
    Hypothesis {
        #[arg(long)]
        query: String,
    },
```

- Add the match arm `Command::Hypothesis { query } => run_hypothesis(&config, &query).await?,`.
- Add:

```rust
/// Query Hypothesis from the command line (whole-query fallback without `[models.llm]`).
async fn run_hypothesis(config: &Config, query: &str) -> anyhow::Result<()> {
    let http = ModelHttp::new();
    let hypothesis = hypothesize(&http, config.models.llm.as_ref(), query, &config.hypothesis).await?;
    println!("{}", serde_json::to_string_pretty(&hypothesis)?);
    Ok(())
}
```

- Update the `//!` header: "dispatches to offline ingestion, search and query hypothesis".

`tests/e2e_smoke.rs`: append

```rust
#[tokio::test]
#[ignore]
async fn hypothesis_against_live_llm() {
    let config_path =
        std::env::var(CONFIG_ENV).expect("set SHI_E2E_CONFIG to a shi.toml with live endpoints");
    let config = Config::load(std::path::Path::new(&config_path)).unwrap();
    let endpoint = config.models.llm.as_ref().expect("[models.llm] is required for this test");
    let query = "A man walks into a kitchen, then he opens the fridge.";
    let hypothesis = shi::hypothesis::hypothesize(&ModelHttp::new(), Some(endpoint), query, &config.hypothesis)
        .await
        .unwrap();
    println!("{hypothesis:#?}");
    assert!(!hypothesis.events.is_empty());
    for event in &hypothesis.events {
        let span: String = query
            .chars()
            .skip(event.start_char)
            .take(event.end_char - event.start_char)
            .collect();
        assert_eq!(span, event.text, "offsets must point at the event text");
    }
}
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib hypothesis`
Expected: 8 passed (2 grounding + 6 decompose).

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib config`
Expected: all pass.

- [ ] **Step 5: Verify the prompt and schema are byte-identical to Python**

Run:

```bash
python3 - <<'EOF'
import json, re, sys, types
sys.path.insert(0, "src"); sys.modules.setdefault("faiss", types.ModuleType("faiss"))
from hcmai.kis.resolution.prompts import KIS_INITIAL_RESOLVER_SYSTEM_PROMPT as P
from hcmai.kis.models import KISInitialResolution
src = open("src/hypothesis/decompose.rs", encoding="utf-8").read()
rust = re.search(r'pub const SYSTEM_PROMPT: &str = r#"(.*?)"#;', src, re.S).group(1)
print("prompt identical:", rust == P)
print(json.dumps(KISInitialResolution.model_json_schema(), sort_keys=True))
EOF
```

Expected: `prompt identical: True`. Then compare the printed schema with `response_schema()`: add a throwaway test that prints `serde_json::to_string(&response_schema())`, or compare by eye. They must be equal as JSON values (key order may differ). Do not commit a throwaway test.

- [ ] **Step 6: Build the CLI and check the fallback path**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo build`

Then: `./target/debug/shi --config shi.toml.example hypothesis --query "a cat  then a dog"`

Expected: JSON `{"events": [{"text": "a cat then a dog", "start_char": 0, "end_char": 16}], "grounded": false}`. `shi.toml.example` has `[models.llm]` commented out. If `shi.toml.example` cannot be loaded as-is (for example, a required section is missing), use a temp file containing the `MINIMAL` config from `config.rs` tests.

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo clippy --all-targets -- -D warnings`
Expected: clean.

- [ ] **Step 7: Commit (orchestrator)**

```bash
P=(src/hypothesis/mod.rs src/hypothesis/decompose.rs src/config.rs src/main.rs shi.toml.example tests/e2e_smoke.rs)
git add -- $P && git commit -m "feat(hypothesis): LLM event decomposition with grounding fallback; shi hypothesis

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $P
```

---

### Task 7: Spec update and full verification

**Files:**
- Modify: `docs/specs/2026-12-rust-rewrite.md`

- [ ] **Step 1: Update the spec**

1. **§11 table:**
   - Row 3's "Python deleted" cell becomes: `— (src/hcmai/event_trail/ and src/hcmai/kis/ move to step 4: the Python api/ and orchestration/ import them until the Rust API replaces them)`.
   - Row 4's cell gains `src/hcmai/event_trail/, src/hcmai/kis/` at the front of its list.
2. **§5.4**, append:
   > Statuses: `ok`, `contradictory_conditions` (also returned when anchored events `i < j` sit on frames `p_j − p_i < j − i`, or when an interval is malformed), `no_indexed_frames`, `no_valid_path`. Any status other than `ok` is a refusal. Reject on a single frame excludes its rejection cell: from just after the midpoint to the previous distinct timestamp, to the midpoint with the next (`trail::rejection_cell`). Reject on an alternative excludes its `exclusion_window`.
3. **§5.5**, append:
   > `grounded` is true only for verified LLM fragments. Offsets are Unicode code points. `[models.llm]` is optional; without it the fallback is returned. Not ported: query-language detection and the scoped/global rewrite prompts.
4. **§7**, under the EventTrail constants rows, note: `DEFAULT_MAX_SNAPSHOTS` lives in `[snapshots] max_snapshots`; the `K_alt`/`Δ_alt`/`r_max` constants live in `[trail]` as `alternatives`/`min_separation_ms`/`max_radius_ms`. No TTL (Python's 900 s snapshot TTL is dropped).

- [ ] **Step 2: Full verification**

Run each command separately:

```bash
systemd-run --user --scope -q -p MemoryMax=8G cargo fmt --check
systemd-run --user --scope -q -p MemoryMax=8G cargo test
systemd-run --user --scope -q -p MemoryMax=8G cargo clippy --all-targets -- -D warnings
```

Expected: fmt clean; all tests pass (the `#[ignore]` e2e tests are reported as ignored); clippy clean. If `cargo fmt --check` fails, run `cargo fmt`, then re-check that only files touched by this plan changed (`git status --short`).

- [ ] **Step 3: Commit (orchestrator)**

```bash
P=(docs/specs/2026-12-rust-rewrite.md)
git commit -m "docs(spec): plan 3 decisions — trail statuses, hypothesis fallback, deferred Python deletion

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $P
```

Add any files `cargo fmt` changed to `P` (only paths from this plan).

---

## Self-review

**Spec coverage:**
- §5.3 Snapshot (LRU 64; per-video frame ids, timestamps, fused S, calibrated components, paths and decoder params) → Task 4. `VideoEvidence` already carries the calibrated components.
- §5.4: stateless decode with anchors and exclusions → Task 2. Chronological refusal → Task 2 (`anchors_fit`). `C_e(f)` alternatives with K_alt, Δ_alt, r_max and adaptive windows → Task 3. Undo is client-side (nothing to build).
- §5.5: JSON-schema chat call, verbatim grounding, whole-query fallback → Tasks 5–6.
- §6: `/hypothesis` and `/trail/decode` shapes. `Hypothesis` and `TrailResult` serialize to what the handlers need. Field names are finalized in Plan 4, per the spec.
- §7 constants → Tasks 3, 4, 6.
- §11 deletion → deferred with a reason (Task 7).

**Fixture coverage:**
- Mask: 8 cases covering all three statuses, merge adjacency, and confirmed-outside-window.
- Merge: 4 cases.
- Rejection cells: 12 cells including duplicate timestamps and a single distinct timestamp.
- Mode windows: 5 cases covering input-order preservation, midpoint splits and domain clipping.
- Decode: 6 constraint sets.
- Alternatives: 18 cases (6 sets × 3 focus events), with `is_current` matching.
- Grounding: 6 cases (Vietnamese offsets, repeated fragments, whitespace, order violation, missing fragment).

**Type consistency:**
- `Interval = (i64, i64)` throughout.
- Masks are row-major `Vec<bool>`, matching `dp::align`'s `allowed`.
- `SearchPath` is reused for trail paths (no new path type).
- `TrailConfig` is in `trail::alternatives` and re-used by `Config.trail`.
- `HypothesisConfig` is re-exported from `hypothesis`.

**Known risks:**
- Some served LLMs ignore `response_format: json_schema`. Parsing then fails and the user sees `grounded: false`, which is safe but visible. The `#[ignore]` live test surfaces it.
- `admissible` scans `frame_ids` linearly per anchor. With ≤ 32 events × ~500 frames this is negligible; optimize only if measured.
