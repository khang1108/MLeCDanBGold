# SHI Agentic Coding Guide

Repository-level orientation and guardrails for agents working on **SHI**, the
interactive multi-event video retrieval system built for the **Video Browser
Showdown (VBS)**. Not a sprint plan; specs live in `docs/specs/`, plans in
`docs/superpowers/plans/`.

When this file conflicts with the user's latest explicit instruction or an
official VBS/DRES rule, the newer authoritative instruction wins.

## Skills & Workflows

Agents must follow the runbooks in `.agents/skills/` when a task matches:
planning (`brainstorming`, `writing-plans`), review (`review`,
`requesting-code-review`), debugging (`systematic-debugging`), docs
(`documenter`), execution (`executing-plans`, `verification-before-completion`).

## 1. What the system does

Phase 1 implements exactly what the SHI paper (`paper/sections/`) describes:

- **Multi-event KIS** (single-event KIS is N=1): find the video and moment
  matching an ordered list of events and submit `video_id` + `timestamp_ms`.
- **Query Hypothesis**: an LLM decomposes the query into verbatim-grounded
  events; the operator edits them before retrieval.
- **Retrieval**: SigLIP2 visual, BGE-M3 dense FrameContext and ASR, BM25
  FrameContext and ASR, optional reference images → calibrated, fused
  event–frame matrix `S[v,e,f]` → chronological DP decoding.
- **EventTrail**: Keep / Use / Reject constraints re-decoded on an in-memory
  Evidence Snapshot.
- **DRES** submission.

Phase 2 (optimizing to win) changes algorithms only with baselines and
measurements.

```text
videos/ → shi ingest → raw JSONL + LanceDB
query → /hypothesis → events → /search (tier 1 candidates → tier 2 exact S → DP)
      → snapshot → /trail/decode → /submit → DRES
```

## 2. Repository structure

```text
src/
  main.rs       CLI (shi ingest …, shi serve)
  config.rs     shi.toml → typed config
  constants.rs  shared structural constants ("header file")
  ids.rs        canonical identity helpers
  paths.rs      artifact layout of a collection
  models/       OpenAI-compatible HTTP clients (chat, embeddings, transcriptions)
  ingest/       offline: keyframes, ASR, FrameContext, embeddings
  store/        the ONLY module touching LanceDB / Arrow
  score/        tier-1 candidates, tier-2 S[v,e,f], calibration, fusion
  decode/       chronological DP
  trail/        EventTrail constraints and alternatives
  hypothesis/   LLM decomposition + grounding
  api/          axum routers (thin)
frontend/       React UI
artifacts/      generated data (git-ignored)
```

Ownership rules:
- `store/` exposes plain Rust structs; no Arrow/LanceDB type leaves it.
- `models/` only speaks HTTP; no model runs inside the Rust process.
- `api/` parses, calls, shapes — no scoring, decoding or model calls inline.
- Ingest (offline) never runs during serving; serving never regenerates artifacts.

## 3. Canonical identity

| Field | Meaning |
|---|---|
| `video_id` | file stem of the source video; travels with all evidence |
| `timestamp_ms` | source presentation time from ffmpeg-reported PTS; with `video_id` it is the DRES submission coordinate |
| `frame_id` | `"{video_id}/{timestamp_ms}"`, internal join key |
| `segment_id` | `"{video_id}/{start_ms}-{end_ms}"`, ASR segment key |

Never: derive identity from array/row position or keyframe order; let a model,
LLM, reranker or fusion step create or rewrite identity; merge frames without an
explicit rule.

## 4. Evidence rules

- Specialist evidence (visual, FrameContext, ASR) stays separate in storage and
  in snapshots; fused `S` is an additional view.
- Distinguish **not evaluated** / **evaluated, no match** / **matched**. A failed
  model call leaves an item pending; a video without audio is evaluated-empty.
- ASR is timestamped timeline evidence; speech near a frame does not describe it.
- `raw/*.jsonl` is the source of truth; `lance/` is rebuildable.

## 5. Engineering philosophy

Hackathon/applied-research code, not an enterprise product:
correct → understandable → debuggable → easy to experiment → measurable → fast enough.

Avoid: traits with one implementation, provider abstractions, plugin
frameworks, speculative extensibility, extra services (no Elasticsearch/docker
unless measured necessary), premature caching, concurrency outside ingest.
Optimize only after measuring the failing stage.

## 6. Code rules

1. **No ghost numbers.** Every literal that carries meaning is a named constant:
   tunables are `pub const DEFAULT_…` at the top of the owning module and
   overridable from `shi.toml`; structural values are `const` at the top of the
   file or in `src/constants.rs` when shared. Exception: `0`, `1`, `-1` as
   indices, increments or identities.
2. **Rustdoc.** `//!` on every non-trivial file (what it owns, what it does not,
   invariants); `///` on every public item. Comments explain *why*, never
   restate the code.
3. **Errors**: `thiserror` enums per module; `anyhow` only in `main.rs`.
4. **Logging**: `tracing`.
5. **Config**: `shi.toml` for endpoints/paths/overrides; secrets only from env / `.env`.
6. **Dependencies**: `lancedb` pinned exactly; use `lancedb::arrow::*`
   re-exports, never separate `arrow-*` crates.
7. Blank lines between logical stages; focused files; no clever dense code.

## 7. Reuse before new types

Search for an existing struct before adding one. No `Candidate`/`CandidateV2`
families. A new type needs an immediate consumer and clear ownership.

## 8. Research and experiments

For non-trivial algorithmic decisions (retrieval, fusion, temporal alignment,
model choice) consult primary sources first (peer-reviewed papers, official
implementations). Papers give hypotheses, not proof:
paper → hypothesis → baseline → change → metric → result → decision.

Label claims: **SOURCE** (code/tests/measured), **PAPER**, **PROPOSED**,
**VERIFIED**, **REJECTED**. Never claim an improvement without a recorded
metric. Record dataset, model checkpoints, config, revision and hardware for
important runs. Use ablations.

Potentially publishable ideas must be surfaced to the user (idea, related work,
what may be new, validation, ablations), not silently implemented.

## 9. Testing

- Algorithms (calibration, fusion, DP, EventTrail, grounding): small hand-checkable
  fixtures, including golden fixtures generated from the Python reference
  before it was deleted.
- `store/`: integration tests on a tiny temporary Lance table.
- End-to-end smoke tests against real model servers are `#[ignore]`.
- No HTTP-mocking frameworks; test request building and response parsing as pure functions.

Run focused tests first (`cargo test <name>`), then `cargo test` and
`cargo clippy --all-targets -- -D warnings`.

## 10. Source-of-truth priority

1. user's latest explicit instruction; 2. official VBS/DRES rules;
3. code, tests, config, artifact formats; 4. specs in `docs/specs/`;
5. this file; 6. plans; 7. papers; 8. hypotheses.

## 11. Reporting after a substantial change

Files inspected/changed, behavior before/after, design decisions, research
consulted, tests and results, metrics, compatibility impact, limitations,
assumptions to validate, research opportunities.
