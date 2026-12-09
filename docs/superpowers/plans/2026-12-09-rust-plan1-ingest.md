# Rust Rewrite — Plan 1: Crate Skeleton, Model Clients, Ingest, LanceDB Store

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `shi ingest all --collection <c> --videos <dir>` turns a folder of videos into keyframes, raw JSONL evidence (FrameContext captions, ASR segments) and indexed LanceDB tables. Then `offline/` is deleted.

**Architecture:** There is one Rust crate `shi`, with a library (`src/lib.rs`) and a thin binary (`src/main.rs`). All model inference happens on separately hosted OpenAI-compatible servers, which `src/models/` calls over HTTP. `src/ingest/` writes append-only JSONL under `artifacts/<collection>/raw/` (the source of truth) and writes embeddings straight into LanceDB through `src/store/`, which is the only module that touches LanceDB or Arrow.

**Tech Stack:** Rust stable, tokio, clap 4, reqwest 0.12 (rustls), serde/serde_json/toml, thiserror, anyhow (binary only), tracing, `lancedb = "=0.42.1"`, ffmpeg/ffprobe CLI, tempfile.

**Spec:** `docs/specs/2026-12-rust-rewrite.md` (§2–§4, §8–§11, step 0 + step 1 of §11)

**Plan series:** This is plan 1 of 5, covering spec steps 0–1. Each later plan is written when its step starts, because it begins by generating golden fixtures from the Python reference code:
- Plan 2: `score/` + `decode/`
- Plan 3: `trail/` + `hypothesis/` + snapshot
- Plan 4: `api/` + `dres` + frontend
- Plan 5: `shi eval`

## Global Constraints

- One crate `shi`, one binary, subcommands. No workspace split.
- No model inference in Rust. Only OpenAI-compatible HTTP endpoints: `/v1/chat/completions`, `/v1/embeddings`, `/v1/audio/transcriptions`. No provider abstraction.
- `lancedb = "=0.42.1"`, pinned exactly. Use the Arrow re-exports `lancedb::arrow::arrow_array` and `lancedb::arrow::arrow_schema`. Never add a separate `arrow-*` dependency (a version mismatch produces distinct types).
- No Arrow or LanceDB type may appear outside `src/store/`.
- **No ghost numbers:** any literal that carries meaning must be a named constant.
  - Tunables are `pub const DEFAULT_…` at the top of the owning module and can be overridden from `shi.toml`.
  - Structural values are `const` at the top of the file, or in `src/constants.rs` if shared.
  - Allowed exceptions: `0`, `1`, `-1` used as indices, increments or identities.
- Rustdoc: every non-trivial file starts with a `//!` doc saying what it owns, what it does not own, and its invariants. Every public item has `///`. Comments explain *why*.
- Errors: `thiserror` enums in modules; `anyhow` only in `src/main.rs`.
- Logging uses `tracing`.
- Identity:
  - `frame_id = "{video_id}/{timestamp_ms}"`, `segment_id = "{video_id}/{start_ms}-{end_ms}"`, `video_id` = file stem.
  - `timestamp_ms` comes from the PTS that ffmpeg reports, never from keyframe order × interval.
  - Identity is never taken from array or row position.
- Evidence semantics:
  - A frame without a caption is *not evaluated* and is never embedded with an empty context.
  - A video without audio is *evaluated, empty* (an `asr_done` record with `item_count: 0`).
  - A failed model call leaves the item pending, i.e. *not evaluated*.
- Vectors are L2-normalized in Rust and stored as `FixedSizeList<Float32>`. Their dimension comes from the data, never from a constant.
- Secrets come only from environment variables or `.env`, never from `shi.toml`.
- Commits: add explicit paths only. The working tree contains unrelated uncommitted paper changes, which must not be committed. End every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## File Structure

| File | Responsibility |
|---|---|
| `Cargo.toml` | crate manifest, pinned deps |
| `shi.toml.example` | documented example config (copied to the git-ignored `shi.toml`) |
| `src/lib.rs` | module tree |
| `src/main.rs` | clap CLI, config loading, dispatch |
| `src/constants.rs` | shared structural constants (directory and file names, ms/s) |
| `src/config.rs` | `Config`, `Endpoint`, `ModelsConfig`, TOML loading |
| `src/paths.rs` | `CollectionPaths`: where each artifact of a collection lives |
| `src/ids.rs` | `frame_id`, `segment_id`, `video_id_from_path`, ms/s conversion |
| `src/models/mod.rs` | `jpeg_data_uri` |
| `src/models/http.rs` | `ModelHttp`, `ModelError`, retry/backoff, bearer auth |
| `src/models/chat.rs` | caption request body, response parsing, `caption()` |
| `src/models/embed.rs` | embeddings body/parsing, `l2_normalize`, `embed_texts`, `embed_images` |
| `src/models/transcribe.rs` | `verbose_json` parsing, `transcribe_wav()` |
| `src/ingest/mod.rs` | `IngestConfig` + all ingest `DEFAULT_*`, `IngestError`, `blocking()`, `io_err()` |
| `src/ingest/jsonl.rs` | `read_jsonl`, `JsonlWriter` (append, repairs a truncated tail) |
| `src/ingest/records.rs` | `VideoRecord`, `FrameRecord`, `CaptionRecord`, `AsrRecord`, `DoneRecord`, `dedup_last_by_key` |
| `src/ingest/manifest.rs` | `record_step` into `manifest.json` |
| `src/ingest/media.rs` | ffmpeg/ffprobe subprocess helpers |
| `src/ingest/keyframes.rs` | uniform keyframe sampling step |
| `src/ingest/asr.rs` | audio chunking and transcription step |
| `src/ingest/caption.rs` | FrameContext captioning step |
| `src/ingest/embed.rs` | embedding step that writes to the store |
| `src/store/mod.rs` | `Store`, `StoreConfig`, `StoreError`, row structs, `Hit`, search and read APIs |
| `src/store/arrow_io.rs` | row structs ↔ Arrow `RecordBatch` (private) |
| `tests/common/mod.rs` | `make_test_video` helper (ffmpeg `testsrc`) |
| `tests/keyframes.rs`, `tests/store.rs`, `tests/e2e_smoke.rs` | integration tests |

---

### Task 1: Toolchain, crate skeleton, config, paths, ids

**Files:**
- Create: `Cargo.toml`, `src/lib.rs`, `src/main.rs`, `src/constants.rs`, `src/config.rs`, `src/paths.rs`, `src/ids.rs`, `shi.toml.example`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `shi::config::{Config, Endpoint, ModelsConfig, ConfigError, DEFAULT_CONFIG_PATH, DEFAULT_ARTIFACTS_ROOT}`
  - `Config::load(&Path) -> Result<Config, ConfigError>`
  - `Config::from_toml(&str) -> Result<Config, ConfigError>`
  - `Config::collection_dir(&self, &str) -> PathBuf`
  - `Endpoint { base_url: String, model: String, api_key_env: Option<String> }`
  - `Endpoint::url(&self, path: &str) -> String`
  - `Endpoint::api_key(&self) -> Option<String>`
  - `ModelsConfig { caption, visual_embed, text_embed, transcribe: Endpoint }`
  - `shi::paths::CollectionPaths { root: PathBuf }` with `new(PathBuf)`, `raw(&str) -> PathBuf`, `keyframes_dir()`, `lance_dir()`, `manifest()`, `create_dirs() -> std::io::Result<()>`
  - `shi::ids::{frame_id(&str, i64) -> String, segment_id(&str, i64, i64) -> String, video_id_from_path(&Path) -> Option<String>, seconds_to_ms(f64) -> i64, ms_to_seconds(i64) -> f64}`
  - `shi::constants::*` (names listed in Step 4)

- [ ] **Step 1: Install the Rust toolchain and create a branch**

```bash
sudo pacman -S --needed rustup
rustup default stable
cargo --version && rustc --version
cd /home/phuckhang/MyWorkspace/mmm2027-vbs
git switch -c rust-rewrite
```
Expected: cargo/rustc print versions (≥ 1.85), and you are on branch `rust-rewrite`.
`protoc` (needed by lance's build scripts) is already installed at `/usr/bin/protoc`. If a later build fails with a missing `protoc` or `cmake`, run `sudo pacman -S --needed protobuf cmake`.

- [ ] **Step 2: Write `Cargo.toml`**

```toml
[package]
name = "shi"
version = "0.1.0"
edition = "2021"
description = "SHI: interactive multi-event video retrieval for VBS"

[dependencies]
anyhow = "1"
base64 = "0.22"
clap = { version = "4", features = ["derive"] }
dotenvy = "0.15"
futures = "0.3"
lancedb = "=0.42.1"
reqwest = { version = "0.12", default-features = false, features = ["json", "multipart", "rustls-tls"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tempfile = "3"
thiserror = "2"
tokio = { version = "1", features = ["full"] }
toml = "0.8"
tracing = "0.1"
tracing-subscriber = { version = "0.3", features = ["env-filter"] }
```

- [ ] **Step 3: Extend `.gitignore`**

Append:
```gitignore

# Rust build output and local config
/target/
/shi.toml
```

- [ ] **Step 4: Write `src/constants.rs`**

```rust
//! Structural constants shared by several modules — the crate's "header file".
//!
//! Only values that are fixed by the artifact layout or by unit definitions live
//! here. Tunable experiment parameters live as `DEFAULT_*` constants at the top
//! of the module that owns them and are overridable from `shi.toml`.

/// Milliseconds per second; ffmpeg and ASR servers report seconds, identity uses ms.
pub const MS_PER_SECOND: f64 = 1000.0;

/// Sub-directory of a collection holding append-only JSONL artifacts (source of truth).
pub const RAW_DIR: &str = "raw";
/// Sub-directory of a collection holding keyframe JPEGs as `<video_id>/<timestamp_ms>.jpg`.
pub const KEYFRAMES_DIR: &str = "keyframes";
/// Sub-directory of a collection holding the rebuildable LanceDB database.
pub const LANCE_DIR: &str = "lance";
/// Per-collection record of which model/params produced each step.
pub const MANIFEST_FILE: &str = "manifest.json";

/// One `VideoRecord` per ingested video.
pub const VIDEOS_FILE: &str = "videos.jsonl";
/// One `FrameRecord` per keyframe.
pub const FRAMES_FILE: &str = "frames.jsonl";
/// One `CaptionRecord` (FrameContext) per captioned keyframe.
pub const CAPTIONS_FILE: &str = "captions.jsonl";
/// One `AsrRecord` per transcript segment.
pub const ASR_FILE: &str = "asr.jsonl";
/// One `DoneRecord` per video whose keyframes are fully extracted.
pub const KEYFRAMES_DONE_FILE: &str = "keyframes_done.jsonl";
/// One `DoneRecord` per video whose ASR was evaluated (possibly with zero segments).
pub const ASR_DONE_FILE: &str = "asr_done.jsonl";

/// Keyframe image file extension.
pub const JPEG_EXTENSION: &str = "jpg";
/// File extensions (lower-case) treated as videos when scanning an input directory.
pub const VIDEO_EXTENSIONS: &[&str] = &["mp4", "mkv", "webm", "avi", "mov"];
```

- [ ] **Step 5: Write `src/ids.rs` with its tests**

```rust
//! Canonical identity helpers.
//!
//! `frame_id` and `segment_id` are deterministic strings derived from `video_id`
//! and source timestamps, so they can be recomputed anywhere without lookup
//! tables. Invariant: identity is never derived from array position or keyframe
//! order; `timestamp_ms` always comes from the source media's reported time.

use std::path::Path;

use crate::constants::MS_PER_SECOND;

/// Separator between `video_id` and the time part; `/` cannot occur in a file stem.
const ID_SEPARATOR: char = '/';
/// Separator between start and end of a segment time range.
const RANGE_SEPARATOR: char = '-';

/// Build the internal frame key `"{video_id}/{timestamp_ms}"`.
pub fn frame_id(video_id: &str, timestamp_ms: i64) -> String {
    format!("{video_id}{ID_SEPARATOR}{timestamp_ms}")
}

/// Build the ASR segment key `"{video_id}/{start_ms}-{end_ms}"`.
pub fn segment_id(video_id: &str, start_ms: i64, end_ms: i64) -> String {
    format!("{video_id}{ID_SEPARATOR}{start_ms}{RANGE_SEPARATOR}{end_ms}")
}

/// `video_id` is the file stem of the source video (`/data/abc.mp4` → `abc`).
///
/// Returns `None` for paths without a UTF-8 stem; such files are rejected by ingest.
pub fn video_id_from_path(path: &Path) -> Option<String> {
    path.file_stem()?.to_str().map(str::to_string)
}

/// Convert seconds (as reported by ffmpeg / ASR servers) to integer milliseconds, rounding.
pub fn seconds_to_ms(seconds: f64) -> i64 {
    (seconds * MS_PER_SECOND).round() as i64
}

/// Convert integer milliseconds to seconds for ffmpeg arguments.
pub fn ms_to_seconds(ms: i64) -> f64 {
    ms as f64 / MS_PER_SECOND
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_and_segment_ids_are_deterministic() {
        assert_eq!(frame_id("v001", 12_340), "v001/12340");
        assert_eq!(segment_id("v001", 1_000, 2_500), "v001/1000-2500");
    }

    #[test]
    fn video_id_is_file_stem() {
        assert_eq!(video_id_from_path(Path::new("/data/abc.mp4")).as_deref(), Some("abc"));
    }

    #[test]
    fn seconds_round_trip_to_ms() {
        assert_eq!(seconds_to_ms(1.2344), 1_234);
        assert_eq!(seconds_to_ms(1.2346), 1_235);
        assert_eq!(ms_to_seconds(1_500), 1.5);
    }
}
```

- [ ] **Step 6: Write `src/paths.rs`**

```rust
//! Filesystem layout of one collection under `artifacts/<collection>/`.
//!
//! Every module asks `CollectionPaths` for locations instead of joining strings,
//! so the layout in spec §4.1 is defined in exactly one place.

use std::path::PathBuf;

use crate::constants::{KEYFRAMES_DIR, LANCE_DIR, MANIFEST_FILE, RAW_DIR};

/// Locations of all artifacts belonging to one collection.
#[derive(Debug, Clone)]
pub struct CollectionPaths {
    /// `artifacts/<collection>`; keyframe `image_path`s are relative to this.
    pub root: PathBuf,
}

impl CollectionPaths {
    /// Wrap a collection root directory (not created until `create_dirs`).
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// Path of a raw JSONL artifact, e.g. `raw("frames.jsonl")`.
    pub fn raw(&self, file: &str) -> PathBuf {
        self.root.join(RAW_DIR).join(file)
    }

    /// Directory containing `<video_id>/<timestamp_ms>.jpg`.
    pub fn keyframes_dir(&self) -> PathBuf {
        self.root.join(KEYFRAMES_DIR)
    }

    /// Directory of the LanceDB database (rebuildable from `raw/`).
    pub fn lance_dir(&self) -> PathBuf {
        self.root.join(LANCE_DIR)
    }

    /// Path of `manifest.json`.
    pub fn manifest(&self) -> PathBuf {
        self.root.join(MANIFEST_FILE)
    }

    /// Create the root, `raw/`, `keyframes/` and `lance/` directories if missing.
    pub fn create_dirs(&self) -> std::io::Result<()> {
        for dir in [self.root.join(RAW_DIR), self.keyframes_dir(), self.lance_dir()] {
            std::fs::create_dir_all(dir)?;
        }
        Ok(())
    }
}
```

- [ ] **Step 7: Write the failing config test (`src/config.rs` test module first)**

Create `src/config.rs` containing only this test module for now:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = r#"
[models.caption]
base_url = "http://gpu:8000/v1/"
model = "Qwen/Qwen3-VL-8B-Instruct"

[models.visual_embed]
base_url = "http://gpu:7997/v1"
model = "google/siglip2-base-patch16-224"

[models.text_embed]
base_url = "http://gpu:7997/v1"
model = "BAAI/bge-m3"

[models.transcribe]
base_url = "http://gpu:8001/v1"
model = "openai/whisper-large-v3"
api_key_env = "SHI_ASR_KEY"
"#;

    #[test]
    fn minimal_config_uses_defaults() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(config.artifacts_root, PathBuf::from(DEFAULT_ARTIFACTS_ROOT));
        assert_eq!(config.collection_dir("v3c"), PathBuf::from("artifacts/v3c"));
        assert_eq!(config.models.transcribe.api_key_env.as_deref(), Some("SHI_ASR_KEY"));
        assert_eq!(config.models.caption.api_key_env, None);
    }

    #[test]
    fn endpoint_url_joins_without_double_slash() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(
            config.models.caption.url("/chat/completions"),
            "http://gpu:8000/v1/chat/completions"
        );
    }
}
```

Write `src/lib.rs`:
```rust
//! SHI: interactive multi-event video retrieval for the Video Browser Showdown.
//!
//! Offline, `ingest` turns a folder of videos into raw JSONL evidence and LanceDB
//! tables. Model inference always happens on separately hosted OpenAI-compatible
//! servers reached through `models`; `store` is the only module touching LanceDB.

pub mod config;
pub mod constants;
pub mod ids;
pub mod paths;
```

Write `src/main.rs`:
```rust
fn main() {}
```

- [ ] **Step 8: Run the test to verify it fails**

Run: `cargo test --lib config`
Expected: compile error, `cannot find type Config in this scope`. (The first build downloads and compiles lancedb, which can take 10+ minutes.)

- [ ] **Step 9: Implement `src/config.rs` above the test module**

```rust
//! Typed configuration loaded from `shi.toml`.
//!
//! Every field not present in the file falls back to a `DEFAULT_*` constant
//! owned by the module that uses it. Secrets are never stored here: an endpoint
//! names the environment variable holding its API key (`api_key_env`).

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// Config file read when `--config` is not given.
pub const DEFAULT_CONFIG_PATH: &str = "shi.toml";
/// Root directory containing one sub-directory per collection.
pub const DEFAULT_ARTIFACTS_ROOT: &str = "artifacts";

/// Errors raised while loading configuration.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The file could not be read.
    #[error("cannot read config {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// The file is not valid TOML for `Config`.
    #[error("invalid config: {0}")]
    Parse(#[from] toml::de::Error),
}

/// One OpenAI-compatible model endpoint.
#[derive(Debug, Clone, Deserialize)]
pub struct Endpoint {
    /// Base URL including the API prefix, e.g. `http://gpu:8000/v1`.
    pub base_url: String,
    /// Model name sent in the request body.
    pub model: String,
    /// Name of the environment variable holding the bearer token; `None` = no auth.
    #[serde(default)]
    pub api_key_env: Option<String>,
}

impl Endpoint {
    /// Join `base_url` and an API path such as `chat/completions` with exactly one `/`.
    pub fn url(&self, path: &str) -> String {
        format!(
            "{}/{}",
            self.base_url.trim_end_matches('/'),
            path.trim_start_matches('/')
        )
    }

    /// Resolve the API key from the environment at call time (never cached in config).
    pub fn api_key(&self) -> Option<String> {
        self.api_key_env
            .as_ref()
            .and_then(|name| std::env::var(name).ok())
    }
}

/// Endpoints of the separately hosted models used by ingestion.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelsConfig {
    /// VLM producing FrameContext descriptions (Qwen3-VL).
    pub caption: Endpoint,
    /// Image/text embedding model for the visual channel (SigLIP2).
    pub visual_embed: Endpoint,
    /// Text embedding model for FrameContext and ASR (BGE-M3).
    pub text_embed: Endpoint,
    /// Speech-to-text model returning segment timestamps (Whisper-compatible).
    pub transcribe: Endpoint,
}

/// Whole-program configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    /// Directory holding one sub-directory per collection.
    #[serde(default = "default_artifacts_root")]
    pub artifacts_root: PathBuf,
    /// Model endpoints.
    pub models: ModelsConfig,
}

fn default_artifacts_root() -> PathBuf {
    PathBuf::from(DEFAULT_ARTIFACTS_ROOT)
}

impl Config {
    /// Read and parse a TOML config file.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml(&text)
    }

    /// Parse config from a TOML string (used by `load` and tests).
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        Ok(toml::from_str(text)?)
    }

    /// Directory of one collection: `<artifacts_root>/<collection>`.
    pub fn collection_dir(&self, collection: &str) -> PathBuf {
        self.artifacts_root.join(collection)
    }
}
```

- [ ] **Step 10: Run tests to verify they pass**

Run: `cargo test --lib`
Expected: PASS, 5 tests (`ids` ×3, `config` ×2).

- [ ] **Step 11: Replace `src/main.rs` with the CLI skeleton**

```rust
//! `shi` command-line entry point: parses arguments, loads `shi.toml`, and
//! dispatches to subcommands. All logic lives in the library crate.

use std::path::PathBuf;

use anyhow::Context;
use clap::{Parser, Subcommand};
use shi::config::{Config, DEFAULT_CONFIG_PATH};

/// Log filter used when `RUST_LOG` is not set.
const DEFAULT_LOG_FILTER: &str = "info";

#[derive(Parser)]
#[command(name = "shi", about = "SHI interactive video retrieval")]
struct Cli {
    /// Path to the TOML configuration file.
    #[arg(long, default_value = DEFAULT_CONFIG_PATH)]
    config: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the parsed configuration (debugging aid).
    Config,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(DEFAULT_LOG_FILTER)),
        )
        .init();

    let cli = Cli::parse();
    let config = Config::load(&cli.config)
        .with_context(|| format!("loading {}", cli.config.display()))?;

    match cli.command {
        Command::Config => println!("{config:#?}"),
    }
    Ok(())
}
```

- [ ] **Step 12: Write `shi.toml.example`**

```toml
# Copy to shi.toml (git-ignored) and edit. Secrets go in .env, never here.
artifacts_root = "artifacts"

# All models are hosted separately behind OpenAI-compatible APIs.
# base_url includes the /v1 prefix. api_key_env names an env var (optional).

[models.caption]          # VLM for FrameContext, e.g. vLLM serving Qwen3-VL
base_url = "http://localhost:8000/v1"
model = "Qwen/Qwen3-VL-8B-Instruct"

[models.visual_embed]     # SigLIP2; must accept base64 image data URIs on /v1/embeddings
base_url = "http://localhost:7997/v1"
model = "google/siglip2-base-patch16-224"

[models.text_embed]       # BGE-M3 dense
base_url = "http://localhost:7997/v1"
model = "BAAI/bge-m3"

[models.transcribe]       # Whisper-compatible /v1/audio/transcriptions with verbose_json
base_url = "http://localhost:8001/v1"
model = "openai/whisper-large-v3"
# api_key_env = "SHI_TRANSCRIBE_API_KEY"
```

- [ ] **Step 13: Verify the binary end to end**

Run: `cp shi.toml.example shi.toml && cargo run -- config`
Expected: prints a `Config { artifacts_root: "artifacts", models: ModelsConfig { … } }` debug dump.

Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 14: Commit**

```bash
git add Cargo.toml Cargo.lock .gitignore shi.toml.example src/lib.rs src/main.rs src/constants.rs src/config.rs src/paths.rs src/ids.rs
git commit -m "feat(rust): crate skeleton with config, paths and identity helpers

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Rewrite AGENTS.md for the Rust system, record baseline, drop C++ leftovers

**Files:**
- Modify: `AGENTS.md` (full rewrite)
- Create: `docs/specs/baseline.json`
- Delete: `.clangd`

**Interfaces:**
- Consumes: spec §1–§12.
- Produces: the repository rules that every later task follows.

- [ ] **Step 1: Replace `AGENTS.md` with the following content**

````markdown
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
````

- [ ] **Step 2: Write `docs/specs/baseline.json` (copy the query set before `configs/` is deleted)**

```bash
python3 - <<'EOF'
import json
src = json.load(open("configs/evaluation/ui_ablation_10_kis.json"))
baseline = {
    "source": "paper/sections/evaluation.tex, table 'kis-benchmark'",
    "system": "Python SHI before the Rust rewrite; HCMAI data; interactive operators",
    "query_set": {k: src[k] for k in ("split", "task", "selection", "test_set", "source_sha256", "query_ids")},
    "query_count": 10,
    "metrics": {
        "top5_video_recall": "queries whose target video is in the top 5",
        "valid_timestamp_hits": "queries with a valid submitted timestamp",
    },
    "results": {
        "baseline": {"top5_video_recall": 7, "valid_timestamp_hits": 6},
        "query_hypothesis_only": {"top5_video_recall": 9, "valid_timestamp_hits": 8},
        "event_trail_only": {"top5_video_recall": 7, "valid_timestamp_hits": 7},
        "full_shi": {"top5_video_recall": 9, "valid_timestamp_hits": 9},
    },
    "comparability": "Reference point only: interactive runs on HCMAI data, not directly comparable to automatic `shi eval` on VBS data.",
}
json.dump(baseline, open("docs/specs/baseline.json", "w"), indent=2, ensure_ascii=False)
EOF
python3 -m json.tool docs/specs/baseline.json | head -20
```
Expected: valid JSON whose `query_set.query_ids` contains 10 ids.

- [ ] **Step 3: Delete the C++ tooling leftover**

```bash
git rm .clangd
```

- [ ] **Step 4: Commit**

```bash
git add AGENTS.md docs/specs/baseline.json docs/specs/2026-12-rust-rewrite.md
git commit -m "docs: rewrite AGENTS.md for the Rust SHI system, record baseline

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: OpenAI-compatible model clients

**Files:**
- Create: `src/models/mod.rs`, `src/models/http.rs`, `src/models/chat.rs`, `src/models/embed.rs`, `src/models/transcribe.rs`
- Modify: `src/lib.rs` (add `pub mod models;`)

**Interfaces:**
- Consumes: `shi::config::Endpoint` (with `url`, `api_key`, `model`), `shi::ids::seconds_to_ms`.
- Produces:
  - `models::jpeg_data_uri(&[u8]) -> String`
  - `models::http::{ModelHttp, ModelError, is_retryable}`
  - `ModelHttp::new() -> ModelHttp` (Clone)
  - `ModelHttp::post_json(&self, &Endpoint, path: &str, body: &serde_json::Value) -> Result<Value, ModelError>`
  - `ModelHttp::post_multipart(&self, &Endpoint, path: &str, make_form: impl Fn() -> reqwest::multipart::Form) -> Result<Value, ModelError>`
  - `models::chat::{CHAT_PATH, caption_body(model, prompt, jpeg, max_tokens) -> Value, parse_chat_text(&Value) -> Option<String>, caption(&ModelHttp, &Endpoint, prompt: &str, jpeg: &[u8], max_tokens: u32) -> Result<String, ModelError>}`
  - `models::embed::{EMBEDDINGS_PATH, embed_body(model, &[String]) -> Value, parse_embeddings(&Value, expected: usize) -> Result<Vec<Vec<f32>>, String>, l2_normalize(&mut [f32]), embed_texts(&ModelHttp, &Endpoint, &[String]) -> Result<Vec<Vec<f32>>, ModelError>, embed_images(&ModelHttp, &Endpoint, &[Vec<u8>]) -> Result<Vec<Vec<f32>>, ModelError>}`
  - `models::transcribe::{TRANSCRIPTIONS_PATH, TranscriptSegment { start_ms: i64, end_ms: i64, text: String }, parse_verbose_segments(&Value) -> Result<Vec<TranscriptSegment>, String>, transcribe_wav(&ModelHttp, &Endpoint, Vec<u8>) -> Result<Vec<TranscriptSegment>, ModelError>}`

- [ ] **Step 1: Write the failing tests**

Create `src/models/mod.rs`:
```rust
//! Clients for separately hosted models behind OpenAI-compatible HTTP APIs.
//!
//! No model runs inside the Rust process. Request bodies and response parsing
//! are pure functions so they can be unit-tested without a server.

use base64::prelude::{Engine as _, BASE64_STANDARD};

pub mod chat;
pub mod embed;
pub mod http;
pub mod transcribe;

/// Encode JPEG bytes as a `data:` URI, the image format accepted by
/// OpenAI-compatible chat (`image_url`) and by vLLM/Infinity embeddings.
pub fn jpeg_data_uri(jpeg: &[u8]) -> String {
    format!("data:image/jpeg;base64,{}", BASE64_STANDARD.encode(jpeg))
}

#[cfg(test)]
mod tests {
    #[test]
    fn data_uri_is_base64_jpeg() {
        assert_eq!(super::jpeg_data_uri(b"abc"), "data:image/jpeg;base64,YWJj");
    }
}
```

Create `src/models/http.rs` with only its tests:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn status(code: u16) -> ModelError {
        ModelError::Status { url: "u".into(), status: code, body: String::new() }
    }

    #[test]
    fn retries_rate_limit_and_server_errors_only() {
        assert!(is_retryable(&status(429)));
        assert!(is_retryable(&status(503)));
        assert!(!is_retryable(&status(400)));
        assert!(!is_retryable(&ModelError::Shape { url: "u".into(), detail: "x".into() }));
    }
}
```

Create `src/models/chat.rs` with only its tests:
```rust
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn caption_body_puts_image_before_prompt() {
        let body = caption_body("qwen", "describe", b"abc", 128);
        assert_eq!(body["model"], "qwen");
        assert_eq!(body["max_tokens"], 128);
        assert_eq!(body["temperature"], 0.0);
        let content = &body["messages"][0]["content"];
        assert_eq!(content[0]["type"], "image_url");
        assert_eq!(content[0]["image_url"]["url"], "data:image/jpeg;base64,YWJj");
        assert_eq!(content[1]["text"], "describe");
    }

    #[test]
    fn parses_first_choice_trimmed() {
        let resp = json!({"choices": [{"message": {"content": "  A man runs.\n"}}]});
        assert_eq!(parse_chat_text(&resp).as_deref(), Some("A man runs."));
        assert_eq!(parse_chat_text(&json!({"choices": []})), None);
    }
}
```

Create `src/models/embed.rs` with only its tests:
```rust
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_embeddings_in_index_order() {
        let resp = json!({"data": [
            {"index": 1, "embedding": [0.0, 2.0]},
            {"index": 0, "embedding": [1.0, 0.0]}
        ]});
        let vecs = parse_embeddings(&resp, 2).unwrap();
        assert_eq!(vecs, vec![vec![1.0, 0.0], vec![0.0, 2.0]]);
    }

    #[test]
    fn rejects_wrong_count() {
        let resp = json!({"data": [{"index": 0, "embedding": [1.0]}]});
        assert!(parse_embeddings(&resp, 2).is_err());
    }

    #[test]
    fn l2_normalize_makes_unit_length_and_keeps_zero() {
        let mut v = vec![3.0, 4.0];
        l2_normalize(&mut v);
        assert_eq!(v, vec![0.6, 0.8]);
        let mut z = vec![0.0, 0.0];
        l2_normalize(&mut z);
        assert_eq!(z, vec![0.0, 0.0]);
    }

    #[test]
    fn embed_body_lists_inputs() {
        let body = embed_body("bge", &["a".to_string(), "b".to_string()]);
        assert_eq!(body, json!({"model": "bge", "input": ["a", "b"]}));
    }
}
```

Create `src/models/transcribe.rs` with only its tests:
```rust
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_segments_to_ms() {
        let resp = json!({"text": "hi there", "segments": [
            {"start": 0.0, "end": 1.25, "text": " hi"},
            {"start": 1.25, "end": 2.5, "text": " there "}
        ]});
        let segs = parse_verbose_segments(&resp).unwrap();
        assert_eq!(segs, vec![
            TranscriptSegment { start_ms: 0, end_ms: 1_250, text: "hi".into() },
            TranscriptSegment { start_ms: 1_250, end_ms: 2_500, text: "there".into() },
        ]);
    }

    #[test]
    fn missing_segments_with_empty_text_is_no_speech() {
        assert_eq!(parse_verbose_segments(&json!({"text": ""})).unwrap(), vec![]);
        assert!(parse_verbose_segments(&json!({"text": "speech"})).is_err());
    }
}
```

Add `pub mod models;` to `src/lib.rs`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib models`
Expected: compile errors (`ModelError`, `caption_body`, `parse_embeddings`, `TranscriptSegment` not found).

- [ ] **Step 3: Implement `src/models/http.rs` (above its tests)**

```rust
//! Shared HTTP plumbing for OpenAI-compatible model servers: one reqwest client,
//! bearer auth, timeouts, and retry with exponential backoff.
//!
//! Retries cover transport errors, HTTP 429 and 5xx — the transient failures of a
//! busy GPU server. Client errors (4xx) and malformed responses fail immediately.

use std::time::Duration;

use reqwest::{multipart::Form, RequestBuilder, StatusCode};
use serde_json::Value;

use crate::config::Endpoint;

/// Whole-request timeout; long because a VLM caption or ASR chunk can be slow.
const HTTP_TIMEOUT_SECS: u64 = 300;
/// Total attempts per request, including the first.
const HTTP_MAX_ATTEMPTS: u32 = 3;
/// First backoff delay; doubled after each failed attempt.
const BACKOFF_INITIAL_MS: u64 = 500;
/// Upper bound for a single backoff delay.
const BACKOFF_MAX_MS: u64 = 8_000;
/// Error bodies are truncated so a huge HTML error page does not flood logs.
const MAX_ERROR_BODY_CHARS: usize = 500;

/// Failure talking to a model server.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// Network/TLS/timeout failure or undecodable body.
    #[error("request to {url} failed: {source}")]
    Transport {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    /// Server answered with a non-success status.
    #[error("{url} returned HTTP {status}: {body}")]
    Status { url: String, status: u16, body: String },
    /// Server answered 2xx but the JSON did not have the expected shape.
    #[error("unexpected response from {url}: {detail}")]
    Shape { url: String, detail: String },
}

/// Whether a failed request is worth retrying (transient server/network issue).
pub fn is_retryable(error: &ModelError) -> bool {
    match error {
        ModelError::Transport { .. } => true,
        ModelError::Status { status, .. } => StatusCode::from_u16(*status)
            .map(|s| s == StatusCode::TOO_MANY_REQUESTS || s.is_server_error())
            .unwrap_or(false),
        ModelError::Shape { .. } => false,
    }
}

/// Cheaply clonable HTTP client shared by all model calls.
#[derive(Clone)]
pub struct ModelHttp {
    client: reqwest::Client,
}

impl Default for ModelHttp {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelHttp {
    /// Build the shared client with the global timeout.
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS))
            .build()
            .expect("reqwest client with rustls must build");
        Self { client }
    }

    /// POST a JSON body to `endpoint.url(path)` and return the JSON response.
    pub async fn post_json(&self, endpoint: &Endpoint, path: &str, body: &Value) -> Result<Value, ModelError> {
        let url = endpoint.url(path);
        self.send_with_retry(&url, || self.authed(endpoint, self.client.post(&url).json(body)))
            .await
    }

    /// POST a multipart form; `make_form` is called once per attempt because a
    /// `Form` is consumed by sending it.
    pub async fn post_multipart(
        &self,
        endpoint: &Endpoint,
        path: &str,
        make_form: impl Fn() -> Form,
    ) -> Result<Value, ModelError> {
        let url = endpoint.url(path);
        self.send_with_retry(&url, || {
            self.authed(endpoint, self.client.post(&url).multipart(make_form()))
        })
        .await
    }

    fn authed(&self, endpoint: &Endpoint, request: RequestBuilder) -> RequestBuilder {
        match endpoint.api_key() {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    async fn send_with_retry(&self, url: &str, make: impl Fn() -> RequestBuilder) -> Result<Value, ModelError> {
        let mut delay_ms = BACKOFF_INITIAL_MS;
        let mut attempt = 1;
        loop {
            match send_once(url, make()).await {
                Ok(value) => return Ok(value),
                Err(error) if attempt < HTTP_MAX_ATTEMPTS && is_retryable(&error) => {
                    tracing::warn!(%url, attempt, %error, "model request failed; retrying");
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    delay_ms = (delay_ms * 2).min(BACKOFF_MAX_MS);
                    attempt += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }
}

async fn send_once(url: &str, request: RequestBuilder) -> Result<Value, ModelError> {
    let response = request.send().await.map_err(|source| ModelError::Transport {
        url: url.to_string(),
        source,
    })?;

    let status = response.status();
    if !status.is_success() {
        let body: String = response
            .text()
            .await
            .unwrap_or_default()
            .chars()
            .take(MAX_ERROR_BODY_CHARS)
            .collect();
        return Err(ModelError::Status { url: url.to_string(), status: status.as_u16(), body });
    }

    response.json::<Value>().await.map_err(|source| ModelError::Transport {
        url: url.to_string(),
        source,
    })
}
```
(`delay_ms * 2` is doubling, the exponential backoff rule itself, so the literal is the algorithm and not a tunable.)

- [ ] **Step 4: Implement `src/models/chat.rs` (above its tests)**

```rust
//! Chat-completions client used for FrameContext captioning.
//!
//! The request mirrors the Python captioner it replaces (image first, then the
//! prompt, deterministic decoding) so FrameContext stays comparable.

use serde_json::{json, Value};

use super::http::{ModelError, ModelHttp};
use super::jpeg_data_uri;
use crate::config::Endpoint;

/// OpenAI-compatible chat completions path (relative to `base_url`).
pub const CHAT_PATH: &str = "chat/completions";
/// Greedy decoding so re-running captioning is reproducible.
const CAPTION_TEMPERATURE: f64 = 0.0;

/// Build a single-turn request: one JPEG plus the caption prompt.
pub fn caption_body(model: &str, prompt: &str, jpeg: &[u8], max_tokens: u32) -> Value {
    json!({
        "model": model,
        "max_tokens": max_tokens,
        "temperature": CAPTION_TEMPERATURE,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": jpeg_data_uri(jpeg)}},
                {"type": "text", "text": prompt}
            ]
        }]
    })
}

/// Extract `choices[0].message.content`, trimmed; `None` if absent.
pub fn parse_chat_text(response: &Value) -> Option<String> {
    response["choices"][0]["message"]["content"]
        .as_str()
        .map(|text| text.trim().to_string())
}

/// Caption one JPEG with the configured VLM.
pub async fn caption(
    http: &ModelHttp,
    endpoint: &Endpoint,
    prompt: &str,
    jpeg: &[u8],
    max_tokens: u32,
) -> Result<String, ModelError> {
    let body = caption_body(&endpoint.model, prompt, jpeg, max_tokens);
    let response = http.post_json(endpoint, CHAT_PATH, &body).await?;
    parse_chat_text(&response).ok_or_else(|| ModelError::Shape {
        url: endpoint.url(CHAT_PATH),
        detail: "missing choices[0].message.content".into(),
    })
}
```

- [ ] **Step 5: Implement `src/models/embed.rs` (above its tests)**

```rust
//! Embeddings client for text (BGE-M3, SigLIP2 text tower) and images (SigLIP2
//! image tower via base64 data URIs).
//!
//! Vectors are always L2-normalized here, regardless of server behavior, so
//! cosine similarity equals the dot product everywhere downstream.

use serde_json::{json, Value};

use super::http::{ModelError, ModelHttp};
use super::jpeg_data_uri;
use crate::config::Endpoint;

/// OpenAI-compatible embeddings path (relative to `base_url`).
pub const EMBEDDINGS_PATH: &str = "embeddings";
/// Norms below this are treated as zero vectors and left unchanged.
const NORM_EPSILON: f32 = 1e-12;

/// Build an embeddings request for a batch of inputs (texts or data URIs).
pub fn embed_body(model: &str, inputs: &[String]) -> Value {
    json!({"model": model, "input": inputs})
}

/// Parse `data[*].embedding`, ordered by `data[*].index`; requires exactly `expected` items.
pub fn parse_embeddings(response: &Value, expected: usize) -> Result<Vec<Vec<f32>>, String> {
    let data = response["data"].as_array().ok_or_else(|| "missing data array".to_string())?;
    if data.len() != expected {
        return Err(format!("expected {expected} embeddings, got {}", data.len()));
    }

    let mut ordered: Vec<Option<Vec<f32>>> = vec![None; expected];
    for item in data {
        let index = item["index"].as_u64().ok_or_else(|| "missing index".to_string())? as usize;
        if index >= expected {
            return Err(format!("index {index} out of range"));
        }
        let values = item["embedding"]
            .as_array()
            .ok_or_else(|| format!("missing embedding at index {index}"))?
            .iter()
            .map(|x| x.as_f64().map(|f| f as f32).ok_or_else(|| "non-numeric embedding value".to_string()))
            .collect::<Result<Vec<f32>, String>>()?;
        ordered[index] = Some(values);
    }

    ordered
        .into_iter()
        .enumerate()
        .map(|(i, v)| v.ok_or_else(|| format!("missing embedding for index {i}")))
        .collect()
}

/// Scale a vector to unit L2 norm in place; zero vectors are left as-is.
pub fn l2_normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > NORM_EPSILON {
        for x in vector.iter_mut() {
            *x /= norm;
        }
    }
}

/// Embed texts; returns one normalized vector per input, in input order.
pub async fn embed_texts(http: &ModelHttp, endpoint: &Endpoint, texts: &[String]) -> Result<Vec<Vec<f32>>, ModelError> {
    embed_inputs(http, endpoint, texts).await
}

/// Embed JPEG images (sent as data URIs); one normalized vector per image.
pub async fn embed_images(http: &ModelHttp, endpoint: &Endpoint, jpegs: &[Vec<u8>]) -> Result<Vec<Vec<f32>>, ModelError> {
    let inputs: Vec<String> = jpegs.iter().map(|jpeg| jpeg_data_uri(jpeg)).collect();
    embed_inputs(http, endpoint, &inputs).await
}

async fn embed_inputs(http: &ModelHttp, endpoint: &Endpoint, inputs: &[String]) -> Result<Vec<Vec<f32>>, ModelError> {
    let response = http.post_json(endpoint, EMBEDDINGS_PATH, &embed_body(&endpoint.model, inputs)).await?;
    let mut vectors = parse_embeddings(&response, inputs.len()).map_err(|detail| ModelError::Shape {
        url: endpoint.url(EMBEDDINGS_PATH),
        detail,
    })?;
    for vector in &mut vectors {
        l2_normalize(vector);
    }
    Ok(vectors)
}
```

- [ ] **Step 6: Implement `src/models/transcribe.rs` (above its tests)**

```rust
//! Speech-to-text client for `/v1/audio/transcriptions` with segment timestamps.
//!
//! ASR is timeline evidence: we keep the server's segment boundaries as-is and
//! convert seconds to ms. No VAD or diarization happens here.

use reqwest::multipart::{Form, Part};
use serde_json::Value;

use super::http::{ModelError, ModelHttp};
use crate::config::Endpoint;
use crate::ids::seconds_to_ms;

/// OpenAI-compatible transcription path (relative to `base_url`).
pub const TRANSCRIPTIONS_PATH: &str = "audio/transcriptions";
/// Response format that includes per-segment start/end times.
const RESPONSE_FORMAT: &str = "verbose_json";
/// Ask for segment-level (not word-level) timestamps.
const TIMESTAMP_GRANULARITY: &str = "segment";
/// File name and MIME type sent for the uploaded audio chunk.
const AUDIO_FILE_NAME: &str = "chunk.wav";
const WAV_MIME: &str = "audio/wav";

/// One transcript segment in source-relative milliseconds (before chunk offset).
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptSegment {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

/// Parse `segments[*].{start,end,text}` from a `verbose_json` response.
///
/// A response without `segments` is accepted only when its `text` is empty
/// (some servers omit segments for silence); otherwise it is a shape error.
pub fn parse_verbose_segments(response: &Value) -> Result<Vec<TranscriptSegment>, String> {
    let Some(segments) = response["segments"].as_array() else {
        let text = response["text"].as_str().unwrap_or_default();
        return if text.trim().is_empty() {
            Ok(Vec::new())
        } else {
            Err("response has text but no segments; is response_format=verbose_json supported?".into())
        };
    };

    segments
        .iter()
        .map(|segment| {
            let start = segment["start"].as_f64().ok_or_else(|| "segment without start".to_string())?;
            let end = segment["end"].as_f64().ok_or_else(|| "segment without end".to_string())?;
            let text = segment["text"].as_str().ok_or_else(|| "segment without text".to_string())?;
            Ok(TranscriptSegment {
                start_ms: seconds_to_ms(start),
                end_ms: seconds_to_ms(end),
                text: text.trim().to_string(),
            })
        })
        .collect()
}

/// Upload one WAV chunk and return its segments (times relative to the chunk).
pub async fn transcribe_wav(http: &ModelHttp, endpoint: &Endpoint, wav: Vec<u8>) -> Result<Vec<TranscriptSegment>, ModelError> {
    let response = http
        .post_multipart(endpoint, TRANSCRIPTIONS_PATH, || {
            let file = Part::bytes(wav.clone())
                .file_name(AUDIO_FILE_NAME)
                .mime_str(WAV_MIME)
                .expect("static MIME type is valid");
            Form::new()
                .text("model", endpoint.model.clone())
                .text("response_format", RESPONSE_FORMAT)
                .text("timestamp_granularities[]", TIMESTAMP_GRANULARITY)
                .part("file", file)
        })
        .await?;

    parse_verbose_segments(&response).map_err(|detail| ModelError::Shape {
        url: endpoint.url(TRANSCRIPTIONS_PATH),
        detail,
    })
}
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `cargo test --lib models`
Expected: PASS (10 tests).
Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 8: Commit**

```bash
git add src/lib.rs src/models/
git commit -m "feat(models): OpenAI-compatible chat, embeddings and transcription clients

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Ingest foundation — config, errors, JSONL, records, manifest

**Files:**
- Create: `src/ingest/mod.rs`, `src/ingest/jsonl.rs`, `src/ingest/records.rs`, `src/ingest/manifest.rs`
- Modify: `src/lib.rs` (add `pub mod ingest;`), `src/config.rs` (add the `ingest` field and a test)

**Interfaces:**
- Consumes: `shi::models::http::ModelError`, `shi::config::Config`.
- Produces:
  - `ingest::IngestConfig { keyframe_interval_ms: u64, ffmpeg_jobs: usize, transcribe_concurrency: usize, asr_chunk_ms: u64, caption_concurrency: usize, caption_max_tokens: u32, caption_prompt: String, embed_concurrency: usize, embed_batch_size: usize }` (Default + serde default)
  - `ingest::{IngestError, Result<T>, io_err(&Path) -> impl FnOnce(std::io::Error) -> IngestError, blocking(f) -> Result<T>}`
  - `IngestError` variants: `Io { path, source }`, `Json { path, line, source }`, `Tool { path, detail }`, `Task(String)`, `Input(String)`, `Model(#[from] ModelError)`
  - `ingest::jsonl::{read_jsonl::<T>(&Path) -> Result<Vec<T>>, JsonlWriter::open_append(&Path) -> Result<JsonlWriter>, JsonlWriter::append<T: Serialize>(&mut self, &T) -> Result<()>, JsonlWriter::flush(&mut self) -> Result<()>}`
  - `ingest::records::{VideoRecord { video_id, path: PathBuf, duration_ms: i64 }, FrameRecord { frame_id, video_id, timestamp_ms: i64, image_path: String }, CaptionRecord { frame_id, text }, AsrRecord { segment_id, video_id, start_ms: i64, end_ms: i64, text }, DoneRecord { video_id, item_count: usize }, dedup_last_by_key}`
  - `ingest::manifest::{record_step(&Path, step: &str, params: serde_json::Value) -> Result<()>, Manifest, StepRecord}`
  - `Config.ingest: IngestConfig`

- [ ] **Step 1: Write the failing tests**

`src/ingest/jsonl.rs` (tests only for now):
```rust
#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Row {
        a: i64,
    }

    #[test]
    fn missing_file_reads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        let rows: Vec<Row> = read_jsonl(&dir.path().join("none.jsonl")).unwrap();
        assert!(rows.is_empty());
    }

    #[test]
    fn append_then_read_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub/rows.jsonl");
        let mut writer = JsonlWriter::open_append(&path).unwrap();
        writer.append(&Row { a: 1 }).unwrap();
        writer.append(&Row { a: 2 }).unwrap();
        writer.flush().unwrap();
        assert_eq!(read_jsonl::<Row>(&path).unwrap(), vec![Row { a: 1 }, Row { a: 2 }]);
    }

    #[test]
    fn open_append_drops_a_truncated_last_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rows.jsonl");
        std::fs::write(&path, "{\"a\":1}\n{\"a\":").unwrap();
        let mut writer = JsonlWriter::open_append(&path).unwrap();
        writer.append(&Row { a: 2 }).unwrap();
        writer.flush().unwrap();
        assert_eq!(read_jsonl::<Row>(&path).unwrap(), vec![Row { a: 1 }, Row { a: 2 }]);
    }
}
```

`src/ingest/records.rs` (tests only for now):
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_keeps_last_occurrence_per_key() {
        let rows = vec![("a", 1), ("b", 2), ("a", 3)];
        let out = dedup_last_by_key(rows, |r| r.0.to_string());
        assert_eq!(out, vec![("a", 3), ("b", 2)]);
    }
}
```

`src/ingest/manifest.rs` (tests only for now):
```rust
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn records_accumulate_per_step() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest.json");
        record_step(&path, "keyframes", json!({"interval_ms": 1000})).unwrap();
        record_step(&path, "asr", json!({"model": "whisper"})).unwrap();
        let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(manifest.steps["keyframes"].params, json!({"interval_ms": 1000}));
        assert_eq!(manifest.steps["asr"].params, json!({"model": "whisper"}));
    }
}
```

`src/ingest/mod.rs`:
```rust
pub mod jsonl;
pub mod manifest;
pub mod records;
```

Add `pub mod ingest;` to `src/lib.rs`. Add this test to the `tests` module in `src/config.rs`:
```rust
    #[test]
    fn ingest_section_is_optional_and_overridable() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(config.ingest.keyframe_interval_ms, crate::ingest::DEFAULT_KEYFRAME_INTERVAL_MS);

        let text = format!("{MINIMAL}\n[ingest]\nkeyframe_interval_ms = 2000\n");
        let config = Config::from_toml(&text).unwrap();
        assert_eq!(config.ingest.keyframe_interval_ms, 2000);
        assert_eq!(config.ingest.caption_prompt, crate::ingest::DEFAULT_CAPTION_PROMPT);
    }
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib ingest config`
Expected: compile errors (`read_jsonl`, `dedup_last_by_key`, `record_step`, `IngestConfig` not found).

- [ ] **Step 3: Implement `src/ingest/mod.rs`**

```rust
//! Offline ingestion: turn a folder of videos into raw JSONL evidence and LanceDB tables.
//!
//! Every step is idempotent and resumable: it reads what already exists and
//! skips completed ids. `raw/*.jsonl` is the source of truth; `lance/` can be
//! rebuilt from it. Ingest never runs during serving.
//!
//! All ingest tunables live here as `DEFAULT_*` and are overridable via `[ingest]`
//! in `shi.toml`.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::models::http::ModelError;

pub mod jsonl;
pub mod manifest;
pub mod records;

/// Uniform keyframe sampling interval (spec §4.2).
pub const DEFAULT_KEYFRAME_INTERVAL_MS: u64 = 1_000;
/// Parallel ffmpeg processes during keyframe extraction.
pub const DEFAULT_FFMPEG_JOBS: usize = 4;
/// Concurrent videos being transcribed.
pub const DEFAULT_TRANSCRIBE_CONCURRENCY: usize = 4;
/// Audio is uploaded in chunks of this length: 10 min of 16 kHz mono WAV ≈ 19 MB,
/// under the common 25 MB upload limit of OpenAI-compatible ASR servers.
pub const DEFAULT_ASR_CHUNK_MS: u64 = 600_000;
/// Concurrent caption requests to the VLM server.
pub const DEFAULT_CAPTION_CONCURRENCY: usize = 16;
/// Max generated tokens per caption (ported from the Python captioner).
pub const DEFAULT_CAPTION_MAX_TOKENS: u32 = 128;
/// Concurrent embedding batches in flight.
pub const DEFAULT_EMBED_CONCURRENCY: usize = 4;
/// Inputs per embeddings request.
pub const DEFAULT_EMBED_BATCH_SIZE: usize = 32;
/// FrameContext prompt, ported verbatim from `offline/enrichment/caption/adapter.py`.
pub const DEFAULT_CAPTION_PROMPT: &str = concat!(
    "Describe the visible contents of this video frame for visual retrieval.\n\n",
    "Write exactly one concise, factual sentence describing the most important ",
    "visual information. Prioritize the main scene or setting; the main people ",
    "or subjects and their visible actions; important objects, products, or ",
    "visual elements; and short, clearly readable on-screen text when relevant.\n\n",
    "Use only information directly visible in the frame. Do not infer identities, ",
    "locations, time, intentions, causes, emotions, occupations, roles, or events ",
    "outside the frame. Do not guess unclear details.\n\n",
    "Use specific visual nouns and verbs rather than vague descriptions. Mention ",
    "only details useful for distinguishing or retrieving this frame. MANDATORY ",
    "text rule: do not transcribe on-screen text. You may mention one short, ",
    "clearly readable channel or logo label of at most three words when useful, ",
    "but never repeat words from a headline, subtitle, banner, slide, ticker, ",
    "product label, or sentence-length overlay, even when the text is clear. ",
    "For those overlays, use a generic description such as ‘a news headline’ or ",
    "‘an educational slide’, or omit the text. If text is partially visible, ",
    "blurry, or uncertain, omit it rather than guessing.\n\n",
    "Output only the caption, with no labels, explanations, bullet points, or ",
    "additional text. Silently check that the result is one grammatical sentence ",
    "with a finished ending. Keep it concise and normally below roughly 100 words; ",
    "this is a soft ceiling, not a reason to cut off a sentence."
);

/// Tunables for all ingest steps; every field defaults to its `DEFAULT_*` constant.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct IngestConfig {
    pub keyframe_interval_ms: u64,
    pub ffmpeg_jobs: usize,
    pub transcribe_concurrency: usize,
    pub asr_chunk_ms: u64,
    pub caption_concurrency: usize,
    pub caption_max_tokens: u32,
    pub caption_prompt: String,
    pub embed_concurrency: usize,
    pub embed_batch_size: usize,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            keyframe_interval_ms: DEFAULT_KEYFRAME_INTERVAL_MS,
            ffmpeg_jobs: DEFAULT_FFMPEG_JOBS,
            transcribe_concurrency: DEFAULT_TRANSCRIBE_CONCURRENCY,
            asr_chunk_ms: DEFAULT_ASR_CHUNK_MS,
            caption_concurrency: DEFAULT_CAPTION_CONCURRENCY,
            caption_max_tokens: DEFAULT_CAPTION_MAX_TOKENS,
            caption_prompt: DEFAULT_CAPTION_PROMPT.to_string(),
            embed_concurrency: DEFAULT_EMBED_CONCURRENCY,
            embed_batch_size: DEFAULT_EMBED_BATCH_SIZE,
        }
    }
}

/// Errors raised by ingest steps.
#[derive(Debug, thiserror::Error)]
pub enum IngestError {
    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("bad JSON in {path} line {line}: {source}")]
    Json {
        path: PathBuf,
        line: usize,
        #[source]
        source: serde_json::Error,
    },
    /// ffmpeg/ffprobe failed or printed something unparseable.
    #[error("media tool failed for {path}: {detail}")]
    Tool { path: PathBuf, detail: String },
    /// A blocking task panicked or was cancelled.
    #[error("background task failed: {0}")]
    Task(String),
    /// Invalid input data (e.g. two videos with the same `video_id`).
    #[error("invalid input: {0}")]
    Input(String),
    #[error(transparent)]
    Model(#[from] ModelError),
}

/// Result type of ingest steps.
pub type Result<T> = std::result::Result<T, IngestError>;

/// Build a `map_err` adapter that attaches `path` to an I/O error.
pub fn io_err(path: &Path) -> impl FnOnce(std::io::Error) -> IngestError {
    let path = path.to_path_buf();
    move |source| IngestError::Io { path, source }
}

/// Run blocking work (ffmpeg, file scans) on tokio's blocking pool.
pub async fn blocking<T, F>(work: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T> + Send + 'static,
{
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| IngestError::Task(error.to_string()))?
}
```

- [ ] **Step 4: Implement `src/ingest/jsonl.rs` (above its tests)**

```rust
//! Append-only JSONL files: the raw, human-inspectable source of truth.
//!
//! A crash can leave a half-written last line. Readers would fail on it and an
//! appender would glue the next record onto it, so `open_append` truncates the
//! file back to its last complete line before appending.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{de::DeserializeOwned, Serialize};

use super::{io_err, IngestError, Result};

const NEWLINE: u8 = b'\n';

/// Read every non-empty line of `path` as `T`; a missing file is an empty list.
pub fn read_jsonl<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let reader = BufReader::new(File::open(path).map_err(io_err(path))?);

    let mut rows = Vec::new();
    for (index, line) in reader.lines().enumerate() {
        let line = line.map_err(io_err(path))?;
        if line.trim().is_empty() {
            continue;
        }
        let row = serde_json::from_str(&line).map_err(|source| IngestError::Json {
            path: path.to_path_buf(),
            line: index + 1,
            source,
        })?;
        rows.push(row);
    }
    Ok(rows)
}

/// Buffered appender for one JSONL file. Call `flush` at durable checkpoints.
pub struct JsonlWriter {
    path: PathBuf,
    writer: BufWriter<File>,
}

impl JsonlWriter {
    /// Open `path` for appending, creating parent dirs and repairing a truncated tail.
    pub fn open_append(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(io_err(parent))?;
        }
        repair_truncated_tail(path)?;
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(io_err(path))?;
        Ok(Self { path: path.to_path_buf(), writer: BufWriter::new(file) })
    }

    /// Serialize one record as a single line.
    pub fn append<T: Serialize>(&mut self, record: &T) -> Result<()> {
        serde_json::to_writer(&mut self.writer, record).map_err(|source| IngestError::Json {
            path: self.path.clone(),
            line: 0,
            source,
        })?;
        self.writer.write_all(&[NEWLINE]).map_err(io_err(&self.path))
    }

    /// Flush buffered lines to the OS.
    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush().map_err(io_err(&self.path))
    }
}

/// If the file does not end with a newline, cut it back to the last full line.
fn repair_truncated_tail(path: &Path) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let mut file = OpenOptions::new().read(true).write(true).open(path).map_err(io_err(path))?;
    let len = file.metadata().map_err(io_err(path))?.len();
    if len == 0 {
        return Ok(());
    }

    let mut last = [0u8; 1];
    file.seek(SeekFrom::End(-1)).map_err(io_err(path))?;
    file.read_exact(&mut last).map_err(io_err(path))?;
    if last[0] == NEWLINE {
        return Ok(());
    }

    // Rare crash path only: reading the whole file is acceptable here.
    let data = std::fs::read(path).map_err(io_err(path))?;
    let keep = data.iter().rposition(|b| *b == NEWLINE).map(|pos| pos + 1).unwrap_or(0);
    tracing::warn!(path = %path.display(), dropped_bytes = data.len() - keep, "dropping truncated JSONL tail");
    file.set_len(keep as u64).map_err(io_err(path))
}
```

- [ ] **Step 5: Implement `src/ingest/records.rs` (above its tests)**

```rust
//! Row types of the raw JSONL artifacts (spec §4.1).
//!
//! These are the on-disk contract between ingest steps; every record carries
//! canonical identity (`video_id` and `frame_id`/`segment_id`) explicitly.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// One ingested source video (`raw/videos.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoRecord {
    pub video_id: String,
    /// Absolute or working-directory-relative path of the source file.
    pub path: PathBuf,
    pub duration_ms: i64,
}

/// One keyframe (`raw/frames.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameRecord {
    pub frame_id: String,
    pub video_id: String,
    /// Source PTS in ms as reported by ffmpeg.
    pub timestamp_ms: i64,
    /// JPEG path relative to the collection root.
    pub image_path: String,
}

/// FrameContext description of one keyframe (`raw/captions.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptionRecord {
    pub frame_id: String,
    pub text: String,
}

/// One ASR segment (`raw/asr.jsonl`), times relative to the whole video.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsrRecord {
    pub segment_id: String,
    pub video_id: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

/// Marks a video as fully processed by a step; `item_count` may be 0
/// ("evaluated, empty"), which is different from having no record ("not evaluated").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoneRecord {
    pub video_id: String,
    pub item_count: usize,
}

/// Keep the last occurrence of each key (a re-run after a crash may append
/// duplicates); output is ordered by key.
pub fn dedup_last_by_key<T, K: Ord>(items: Vec<T>, key: impl Fn(&T) -> K) -> Vec<T> {
    let mut by_key = BTreeMap::new();
    for item in items {
        by_key.insert(key(&item), item);
    }
    by_key.into_values().collect()
}
```

- [ ] **Step 6: Implement `src/ingest/manifest.rs` (above its tests)**

```rust
//! `manifest.json`: which model, endpoint and parameters produced each ingest step.
//!
//! Replaces the Python lineage/versioning system with one small JSON file that
//! is rewritten atomically (write temp file, then rename).

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{io_err, IngestError, Result};

/// Suffix of the temporary file used for atomic rewrite.
const TMP_SUFFIX: &str = "tmp";

/// Whole manifest: one record per step name.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Manifest {
    pub steps: BTreeMap<String, StepRecord>,
}

/// Parameters of the latest completed run of a step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    /// Models, endpoints and tunables used (free-form JSON).
    pub params: Value,
    pub finished_at_unix: u64,
}

/// Insert/replace the record of `step` in the manifest at `path`.
pub fn record_step(path: &Path, step: &str, params: Value) -> Result<()> {
    let mut manifest: Manifest = if path.exists() {
        let text = std::fs::read_to_string(path).map_err(io_err(path))?;
        serde_json::from_str(&text).map_err(|source| IngestError::Json {
            path: path.to_path_buf(),
            line: 0,
            source,
        })?
    } else {
        Manifest::default()
    };

    let finished_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default();
    manifest.steps.insert(step.to_string(), StepRecord { params, finished_at_unix });

    let tmp = path.with_extension(TMP_SUFFIX);
    let text = serde_json::to_string_pretty(&manifest).map_err(|source| IngestError::Json {
        path: path.to_path_buf(),
        line: 0,
        source,
    })?;
    std::fs::write(&tmp, text).map_err(io_err(&tmp))?;
    std::fs::rename(&tmp, path).map_err(io_err(path))
}
```

- [ ] **Step 7: Add the `ingest` field to `Config`**

In `src/config.rs`, add the field to `Config` after `models`:
```rust
    /// Ingest tunables (`[ingest]`), all optional.
    #[serde(default)]
    pub ingest: crate::ingest::IngestConfig,
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `cargo test --lib ingest config`
Expected: PASS (jsonl ×3, records ×1, manifest ×1, config ×3).
Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 9: Commit**

```bash
git add src/lib.rs src/config.rs src/ingest/
git commit -m "feat(ingest): config, errors, resumable JSONL, raw records and manifest

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Keyframe extraction step

**Files:**
- Create: `src/ingest/media.rs`, `src/ingest/keyframes.rs`, `tests/common/mod.rs`, `tests/keyframes.rs`
- Modify: `src/ingest/mod.rs` (add `pub mod keyframes; pub mod media;`)

**Interfaces:**
- Consumes: `IngestError`, `io_err`, `blocking`, `JsonlWriter`, `read_jsonl`, `VideoRecord`, `FrameRecord`, `DoneRecord`, `record_step`, `CollectionPaths`, `Config`, `ids::{frame_id, video_id_from_path, seconds_to_ms, ms_to_seconds}`, the `constants` file names.
- Produces:
  - `ingest::media::{run_tool(&mut Command, &Path) -> Result<Output>, probe_duration_ms(&Path) -> Result<i64>}`
  - `ingest::keyframes::{discover_videos(&Path) -> Result<Vec<(String, PathBuf)>>, select_filter(interval_ms: u64) -> String, parse_showinfo_timestamps(&str) -> Vec<i64>, extract_keyframes(video: &Path, out_dir: &Path, interval_ms: u64) -> Result<Vec<i64>>, relative_image_path(video_id: &str, timestamp_ms: i64) -> String, run(&Config, &CollectionPaths, videos_dir: &Path) -> Result<()>}`
  - Test helper: `tests/common/mod.rs::make_test_video(path: &Path, seconds: u32, with_audio: bool)`

- [ ] **Step 1: Write the failing unit tests**

Create `src/ingest/keyframes.rs` with only its tests:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    const SHOWINFO_SAMPLE: &str = "\
[Parsed_showinfo_1 @ 0x55d0] config in time_base: 1/12800, frame_rate: 25/1
[Parsed_showinfo_1 @ 0x55d0] n:   0 pts:      0 pts_time:0       duration:    512 fmt:yuv420p
[Parsed_showinfo_1 @ 0x55d0]   color_range:unknown color_space:unknown
[Parsed_showinfo_1 @ 0x55d0] n:   1 pts:  12800 pts_time:1       duration:    512 fmt:yuv420p
[Parsed_showinfo_1 @ 0x55d0] n:   2 pts:  25856 pts_time:2.02    duration:    512 fmt:yuv420p
";

    #[test]
    fn parses_pts_time_lines_only() {
        assert_eq!(parse_showinfo_timestamps(SHOWINFO_SAMPLE), vec![0, 1_000, 2_020]);
    }

    #[test]
    fn select_filter_uses_interval_in_seconds() {
        assert_eq!(
            select_filter(1_500),
            "select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,1.5)',showinfo"
        );
    }

    #[test]
    fn image_path_is_relative_to_collection() {
        assert_eq!(relative_image_path("v1", 2_000), "keyframes/v1/2000.jpg");
    }
}
```

Create `tests/common/mod.rs`:
```rust
//! Shared helpers for integration tests: synthetic media generated with ffmpeg.

use std::path::Path;
use std::process::Command;

/// Frame rate of the synthetic test video.
const TEST_FPS: &str = "25";
/// Small frame size keeps tests fast.
const TEST_SIZE: &str = "64x48";
/// Tone frequency of the optional audio track.
const TEST_TONE_HZ: &str = "440";

/// Write an H.264 `testsrc` clip of `seconds` length, optionally with a sine tone.
pub fn make_test_video(path: &Path, seconds: u32, with_audio: bool) {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "lavfi", "-i"])
        .arg(format!("testsrc=duration={seconds}:size={TEST_SIZE}:rate={TEST_FPS}"));
    if with_audio {
        cmd.args(["-f", "lavfi", "-i"])
            .arg(format!("sine=frequency={TEST_TONE_HZ}:duration={seconds}"));
    }
    cmd.args(["-pix_fmt", "yuv420p"]).arg(path);
    let status = cmd.status().expect("ffmpeg must be installed for integration tests");
    assert!(status.success(), "ffmpeg failed to create test video");
}
```

Create `tests/keyframes.rs`:
```rust
//! Integration test: real ffmpeg extraction on a synthetic clip.

mod common;

use shi::ingest::keyframes::extract_keyframes;

/// Length of the synthetic clip.
const CLIP_SECONDS: u32 = 3;
/// One keyframe per second.
const INTERVAL_MS: u64 = 1_000;

#[test]
fn extracts_one_frame_per_interval_with_source_timestamps() {
    let dir = tempfile::tempdir().unwrap();
    let video = dir.path().join("clip.mp4");
    common::make_test_video(&video, CLIP_SECONDS, false);

    let out_dir = dir.path().join("keyframes/clip");
    let stamps = extract_keyframes(&video, &out_dir, INTERVAL_MS).unwrap();

    assert_eq!(stamps, vec![0, 1_000, 2_000]);
    for ts in &stamps {
        assert!(out_dir.join(format!("{ts}.jpg")).exists());
    }
    assert!(!out_dir.join(".tmp").exists());
}
```

Add `pub mod keyframes; pub mod media;` to `src/ingest/mod.rs`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test keyframes`
Expected: compile errors (`parse_showinfo_timestamps`, `extract_keyframes` not found).

- [ ] **Step 3: Implement `src/ingest/media.rs`**

```rust
//! ffmpeg / ffprobe subprocess helpers shared by keyframe and audio extraction.
//!
//! We shell out instead of using FFI bindings: simpler builds, and every
//! command can be copied into a terminal for debugging.

use std::path::Path;
use std::process::{Command, Output};

use super::{IngestError, Result};
use crate::ids::seconds_to_ms;

/// ffprobe binary name (resolved from PATH).
pub const FFPROBE: &str = "ffprobe";
/// ffmpeg binary name (resolved from PATH).
pub const FFMPEG: &str = "ffmpeg";
/// Only the tail of stderr is kept in errors; ffmpeg logs are long.
const STDERR_TAIL_CHARS: usize = 2_000;

/// Run a prepared command; non-zero exit becomes `IngestError::Tool` with stderr tail.
pub fn run_tool(command: &mut Command, media: &Path) -> Result<Output> {
    let output = command.output().map_err(|error| IngestError::Tool {
        path: media.to_path_buf(),
        detail: format!("cannot start {:?}: {error}", command.get_program()),
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: String = stderr
            .chars()
            .rev()
            .take(STDERR_TAIL_CHARS)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        return Err(IngestError::Tool {
            path: media.to_path_buf(),
            detail: format!("{:?} exited with {}: {tail}", command.get_program(), output.status),
        });
    }
    Ok(output)
}

/// Container duration in ms, from `ffprobe format=duration`.
pub fn probe_duration_ms(video: &Path) -> Result<i64> {
    let output = run_tool(
        Command::new(FFPROBE)
            .args(["-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1"])
            .arg(video),
        video,
    )?;
    let text = String::from_utf8_lossy(&output.stdout);
    let seconds: f64 = text.trim().parse().map_err(|_| IngestError::Tool {
        path: video.to_path_buf(),
        detail: format!("unparseable duration {:?}", text.trim()),
    })?;
    Ok(seconds_to_ms(seconds))
}
```

- [ ] **Step 4: Implement `src/ingest/keyframes.rs` (above its tests)**

```rust
//! Uniform keyframe sampling with ffmpeg (spec §4.2).
//!
//! The `select` filter keeps the first source frame at least `interval` after the
//! previously kept one, and `showinfo` prints each kept frame's real `pts_time`.
//! `timestamp_ms` therefore comes from source PTS, never from output index ×
//! interval — it is the DRES submission coordinate.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use futures::{stream, StreamExt};
use serde_json::json;

use super::jsonl::{read_jsonl, JsonlWriter};
use super::manifest::record_step;
use super::media::{probe_duration_ms, run_tool, FFMPEG};
use super::records::{DoneRecord, FrameRecord, VideoRecord};
use super::{blocking, io_err, IngestError, Result};
use crate::config::Config;
use crate::constants::{
    FRAMES_FILE, JPEG_EXTENSION, KEYFRAMES_DIR, KEYFRAMES_DONE_FILE, MS_PER_SECOND, VIDEOS_FILE,
    VIDEO_EXTENSIONS,
};
use crate::ids::{frame_id, seconds_to_ms, video_id_from_path};
use crate::paths::CollectionPaths;

/// ffmpeg JPEG quality scale (2 = high quality, small loss).
const JPEG_QSCALE: &str = "2";
/// Marker preceding the presentation time in `showinfo` lines.
const PTS_TIME_MARKER: &str = "pts_time:";
/// Marker identifying `showinfo` log lines.
const SHOWINFO_MARKER: &str = "Parsed_showinfo";
/// Scratch sub-directory for ffmpeg's sequentially numbered output.
const TMP_DIR: &str = ".tmp";
/// Sequential output pattern ffmpeg writes before files are renamed to timestamps.
const SEQUENTIAL_PATTERN: &str = "%08d.jpg";
/// Manifest step name.
const STEP: &str = "keyframes";

/// List `(video_id, path)` for video files directly inside `dir`, sorted by path.
///
/// Fails if two files share a `video_id` (e.g. `a.mp4` and `a.mkv`), since
/// identity must be unique.
pub fn discover_videos(dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(io_err(dir))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| VIDEO_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
                .unwrap_or(false)
        })
        .collect();
    paths.sort();

    let mut seen: HashMap<String, PathBuf> = HashMap::new();
    let mut videos = Vec::with_capacity(paths.len());
    for path in paths {
        let video_id = video_id_from_path(&path)
            .ok_or_else(|| IngestError::Input(format!("non-UTF-8 file name: {}", path.display())))?;
        if let Some(previous) = seen.insert(video_id.clone(), path.clone()) {
            return Err(IngestError::Input(format!(
                "duplicate video_id {video_id}: {} and {}",
                previous.display(),
                path.display()
            )));
        }
        videos.push((video_id, path));
    }
    Ok(videos)
}

/// ffmpeg filter graph keeping one source frame per `interval_ms` and logging its PTS.
pub fn select_filter(interval_ms: u64) -> String {
    let seconds = interval_ms as f64 / MS_PER_SECOND;
    format!("select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,{seconds})',showinfo")
}

/// Extract `pts_time` (→ ms) from every `showinfo` frame line, in output order.
pub fn parse_showinfo_timestamps(stderr: &str) -> Vec<i64> {
    stderr
        .lines()
        .filter(|line| line.contains(SHOWINFO_MARKER))
        .filter_map(|line| {
            let rest = &line[line.find(PTS_TIME_MARKER)? + PTS_TIME_MARKER.len()..];
            let value = rest.split_whitespace().next()?;
            value.parse::<f64>().ok().map(seconds_to_ms)
        })
        .collect()
}

/// Keyframe path relative to the collection root: `keyframes/<video_id>/<ts>.jpg`.
pub fn relative_image_path(video_id: &str, timestamp_ms: i64) -> String {
    format!("{KEYFRAMES_DIR}/{video_id}/{timestamp_ms}.{JPEG_EXTENSION}")
}

/// Extract keyframes of one video into `out_dir/<timestamp_ms>.jpg`; returns timestamps.
pub fn extract_keyframes(video: &Path, out_dir: &Path, interval_ms: u64) -> Result<Vec<i64>> {
    let tmp = out_dir.join(TMP_DIR);
    if tmp.exists() {
        std::fs::remove_dir_all(&tmp).map_err(io_err(&tmp))?;
    }
    std::fs::create_dir_all(&tmp).map_err(io_err(&tmp))?;

    let output = run_tool(
        Command::new(FFMPEG)
            .args(["-hide_banner", "-nostdin", "-y", "-i"])
            .arg(video)
            .args(["-vf", &select_filter(interval_ms), "-fps_mode", "vfr", "-q:v", JPEG_QSCALE])
            .arg(tmp.join(SEQUENTIAL_PATTERN)),
        video,
    )?;
    let stamps = parse_showinfo_timestamps(&String::from_utf8_lossy(&output.stderr));

    let mut files: Vec<PathBuf> = std::fs::read_dir(&tmp)
        .map_err(io_err(&tmp))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .collect();
    files.sort();
    if files.len() != stamps.len() {
        return Err(IngestError::Tool {
            path: video.to_path_buf(),
            detail: format!("{} images but {} showinfo timestamps", files.len(), stamps.len()),
        });
    }

    // Rounding to ms could in theory map two frames to one timestamp; keep the first.
    let mut kept = Vec::with_capacity(stamps.len());
    let mut seen = HashSet::new();
    for (file, ts) in files.iter().zip(&stamps) {
        if seen.insert(*ts) {
            let target = out_dir.join(format!("{ts}.{JPEG_EXTENSION}"));
            std::fs::rename(file, &target).map_err(io_err(&target))?;
            kept.push(*ts);
        }
    }
    std::fs::remove_dir_all(&tmp).map_err(io_err(&tmp))?;
    Ok(kept)
}

/// Probe and extract one video, returning its records (blocking; run via `blocking`).
fn process_video(video_id: &str, path: &Path, out_dir: &Path, interval_ms: u64) -> Result<(VideoRecord, Vec<FrameRecord>)> {
    let duration_ms = probe_duration_ms(path)?;
    let stamps = extract_keyframes(path, out_dir, interval_ms)?;
    let frames = stamps
        .into_iter()
        .map(|ts| FrameRecord {
            frame_id: frame_id(video_id, ts),
            video_id: video_id.to_string(),
            timestamp_ms: ts,
            image_path: relative_image_path(video_id, ts),
        })
        .collect();
    let video = VideoRecord { video_id: video_id.to_string(), path: path.to_path_buf(), duration_ms };
    Ok((video, frames))
}

/// Keyframe step: extract every not-yet-done video in `videos_dir`.
///
/// A video's frames are appended only after its extraction fully succeeded, and
/// the `keyframes_done` record is written last, so a crash leaves it pending.
pub async fn run(config: &Config, paths: &CollectionPaths, videos_dir: &Path) -> Result<()> {
    paths.create_dirs().map_err(io_err(&paths.root))?;
    let videos = discover_videos(videos_dir)?;
    let done: HashSet<String> = read_jsonl::<DoneRecord>(&paths.raw(KEYFRAMES_DONE_FILE))?
        .into_iter()
        .map(|d| d.video_id)
        .collect();
    let pending: Vec<(String, PathBuf)> = videos.into_iter().filter(|(id, _)| !done.contains(id)).collect();
    tracing::info!(pending = pending.len(), done = done.len(), "keyframe extraction");

    let interval_ms = config.ingest.keyframe_interval_ms;
    let mut videos_out = JsonlWriter::open_append(&paths.raw(VIDEOS_FILE))?;
    let mut frames_out = JsonlWriter::open_append(&paths.raw(FRAMES_FILE))?;
    let mut done_out = JsonlWriter::open_append(&paths.raw(KEYFRAMES_DONE_FILE))?;

    let mut results = stream::iter(pending)
        .map(|(video_id, path)| {
            let out_dir = paths.keyframes_dir().join(&video_id);
            async move {
                let id = video_id.clone();
                (id, blocking(move || process_video(&video_id, &path, &out_dir, interval_ms)).await)
            }
        })
        .buffer_unordered(config.ingest.ffmpeg_jobs);

    while let Some((video_id, result)) = results.next().await {
        match result {
            Ok((video, frames)) => {
                for frame in &frames {
                    frames_out.append(frame)?;
                }
                frames_out.flush()?;
                videos_out.append(&video)?;
                videos_out.flush()?;
                done_out.append(&DoneRecord { video_id, item_count: frames.len() })?;
                done_out.flush()?;
            }
            Err(error) => tracing::error!(%video_id, %error, "keyframe extraction failed; video stays pending"),
        }
    }

    record_step(&paths.manifest(), STEP, json!({ "interval_ms": interval_ms }))
}
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cargo test keyframes`
Expected: PASS (3 unit tests + 1 integration test).
If the integration test returns `[0, 1000, 2000]` with extra frames, or the ffmpeg version rejects `-fps_mode`, check `ffmpeg -version` (needs ≥ 5.1). Do not change the timestamp source.

Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 6: Commit**

```bash
git add src/ingest/mod.rs src/ingest/media.rs src/ingest/keyframes.rs tests/common/mod.rs tests/keyframes.rs
git commit -m "feat(ingest): uniform keyframe extraction with source PTS timestamps

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: ASR step

**Files:**
- Create: `src/ingest/asr.rs`
- Modify: `src/ingest/media.rs` (add `has_audio_stream`, `extract_wav_chunk`), `src/ingest/mod.rs` (add `pub mod asr;`)

**Interfaces:**
- Consumes: `ModelHttp`, `models::transcribe::{transcribe_wav, TranscriptSegment}`, `VideoRecord`, `AsrRecord`, `DoneRecord`, `dedup_last_by_key`, `read_jsonl`, `JsonlWriter`, `record_step`, `blocking`, `io_err`, `ids::{segment_id, ms_to_seconds}`, `media::{run_tool, FFMPEG, FFPROBE}`.
- Produces:
  - `media::{has_audio_stream(&Path) -> Result<bool>, extract_wav_chunk(video: &Path, start_ms: i64, length_ms: i64, out: &Path) -> Result<()>}`
  - `asr::{chunk_starts(duration_ms: i64, chunk_ms: i64) -> Vec<i64>, to_asr_records(video_id: &str, chunk_start_ms: i64, &[TranscriptSegment]) -> Vec<AsrRecord>, run(&Config, &CollectionPaths, &ModelHttp) -> Result<()>}`

- [ ] **Step 1: Write the failing tests**

Create `src/ingest/asr.rs` with only its tests:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cover_duration() {
        assert_eq!(chunk_starts(25_000, 10_000), vec![0, 10_000, 20_000]);
        assert_eq!(chunk_starts(20_000, 10_000), vec![0, 10_000]);
        assert_eq!(chunk_starts(0, 10_000), Vec::<i64>::new());
    }

    #[test]
    fn records_are_offset_by_chunk_start_and_skip_empty_text() {
        let segs = vec![
            TranscriptSegment { start_ms: 0, end_ms: 1_500, text: "hello".into() },
            TranscriptSegment { start_ms: 1_500, end_ms: 2_000, text: "".into() },
        ];
        let records = to_asr_records("v1", 600_000, &segs);
        assert_eq!(records, vec![AsrRecord {
            segment_id: "v1/600000-601500".into(),
            video_id: "v1".into(),
            start_ms: 600_000,
            end_ms: 601_500,
            text: "hello".into(),
        }]);
    }
}
```

Append this test module to `src/ingest/media.rs`:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_audio_presence_on_generated_clips() {
        let dir = tempfile::tempdir().unwrap();
        for (name, with_audio) in [("silent.mp4", false), ("tone.mp4", true)] {
            let path = dir.path().join(name);
            let mut cmd = Command::new(FFMPEG);
            cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "lavfi", "-i", "testsrc=duration=1:size=64x48:rate=25"]);
            if with_audio {
                cmd.args(["-f", "lavfi", "-i", "sine=frequency=440:duration=1"]);
            }
            cmd.args(["-pix_fmt", "yuv420p"]).arg(&path);
            assert!(cmd.status().unwrap().success());
            assert_eq!(has_audio_stream(&path).unwrap(), with_audio);
        }
    }
}
```

Add `pub mod asr;` to `src/ingest/mod.rs`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib asr media`
Expected: compile errors (`chunk_starts`, `to_asr_records`, `has_audio_stream` not found).

- [ ] **Step 3: Add the audio helpers to `src/ingest/media.rs`** (above the test module; add `use crate::ids::ms_to_seconds;` to the imports)

```rust
/// ASR servers expect 16 kHz mono PCM.
const AUDIO_SAMPLE_RATE_HZ: &str = "16000";
const AUDIO_CHANNELS: &str = "1";

/// Whether the file has at least one audio stream (`ffprobe -select_streams a`).
pub fn has_audio_stream(video: &Path) -> Result<bool> {
    let output = run_tool(
        Command::new(FFPROBE)
            .args(["-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0"])
            .arg(video),
        video,
    )?;
    Ok(!String::from_utf8_lossy(&output.stdout).trim().is_empty())
}

/// Write `[start_ms, start_ms + length_ms)` of the audio track as 16 kHz mono WAV to `out`.
///
/// Written to a real file (not a pipe) so the WAV header carries correct sizes.
pub fn extract_wav_chunk(video: &Path, start_ms: i64, length_ms: i64, out: &Path) -> Result<()> {
    run_tool(
        Command::new(FFMPEG)
            .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss"])
            .arg(ms_to_seconds(start_ms).to_string())
            .arg("-t")
            .arg(ms_to_seconds(length_ms).to_string())
            .arg("-i")
            .arg(video)
            .args(["-vn", "-ac", AUDIO_CHANNELS, "-ar", AUDIO_SAMPLE_RATE_HZ, "-f", "wav"])
            .arg(out),
        video,
    )?;
    Ok(())
}
```

- [ ] **Step 4: Implement `src/ingest/asr.rs` (above its tests)**

```rust
//! ASR step: audio → OpenAI-compatible transcription → `raw/asr.jsonl` (spec §4.3).
//!
//! Audio is sent in fixed-length chunks to respect upload limits; segment times
//! are offset by the chunk start. A segment crossing a chunk boundary is split
//! by the server — accepted for phase 1. A video without an audio stream is
//! recorded as evaluated with zero segments; a failed request leaves the video
//! pending (not evaluated).

use std::collections::HashSet;

use futures::{stream, StreamExt};
use serde_json::json;

use super::jsonl::{read_jsonl, JsonlWriter};
use super::manifest::record_step;
use super::media::{extract_wav_chunk, has_audio_stream};
use super::records::{dedup_last_by_key, AsrRecord, DoneRecord, VideoRecord};
use super::{blocking, io_err, Result};
use crate::config::{Config, Endpoint};
use crate::constants::{ASR_DONE_FILE, ASR_FILE, VIDEOS_FILE};
use crate::ids::segment_id;
use crate::models::http::ModelHttp;
use crate::models::transcribe::{transcribe_wav, TranscriptSegment};
use crate::paths::CollectionPaths;

/// Suffix of temporary audio chunk files.
const WAV_SUFFIX: &str = ".wav";
/// Manifest step name.
const STEP: &str = "asr";

/// Start offsets of consecutive chunks covering `[0, duration_ms)`.
pub fn chunk_starts(duration_ms: i64, chunk_ms: i64) -> Vec<i64> {
    let mut starts = Vec::new();
    let mut start = 0;
    while start < duration_ms {
        starts.push(start);
        start += chunk_ms;
    }
    starts
}

/// Convert chunk-relative segments to video-relative records; empty texts are dropped.
pub fn to_asr_records(video_id: &str, chunk_start_ms: i64, segments: &[TranscriptSegment]) -> Vec<AsrRecord> {
    segments
        .iter()
        .filter(|s| !s.text.is_empty())
        .map(|s| {
            let start_ms = chunk_start_ms + s.start_ms;
            let end_ms = chunk_start_ms + s.end_ms;
            AsrRecord {
                segment_id: segment_id(video_id, start_ms, end_ms),
                video_id: video_id.to_string(),
                start_ms,
                end_ms,
                text: s.text.clone(),
            }
        })
        .collect()
}

async fn transcribe_video(http: &ModelHttp, endpoint: &Endpoint, video: &VideoRecord, chunk_ms: i64) -> Result<Vec<AsrRecord>> {
    let probe_path = video.path.clone();
    if !blocking(move || has_audio_stream(&probe_path)).await? {
        return Ok(Vec::new());
    }

    let mut records = Vec::new();
    for start_ms in chunk_starts(video.duration_ms, chunk_ms) {
        let chunk = tempfile::Builder::new().suffix(WAV_SUFFIX).tempfile().map_err(io_err(&video.path))?;
        let (source, target) = (video.path.clone(), chunk.path().to_path_buf());
        blocking(move || extract_wav_chunk(&source, start_ms, chunk_ms, &target)).await?;

        let wav = tokio::fs::read(chunk.path()).await.map_err(io_err(chunk.path()))?;
        let segments = transcribe_wav(http, endpoint, wav).await?;
        records.extend(to_asr_records(&video.video_id, start_ms, &segments));
    }
    Ok(records)
}

/// ASR step over all videos in `raw/videos.jsonl` not yet in `raw/asr_done.jsonl`.
pub async fn run(config: &Config, paths: &CollectionPaths, http: &ModelHttp) -> Result<()> {
    let videos = dedup_last_by_key(read_jsonl::<VideoRecord>(&paths.raw(VIDEOS_FILE))?, |v| v.video_id.clone());
    let done: HashSet<String> = read_jsonl::<DoneRecord>(&paths.raw(ASR_DONE_FILE))?
        .into_iter()
        .map(|d| d.video_id)
        .collect();
    let pending: Vec<VideoRecord> = videos.into_iter().filter(|v| !done.contains(&v.video_id)).collect();
    tracing::info!(pending = pending.len(), done = done.len(), "ASR");

    let endpoint = config.models.transcribe.clone();
    let chunk_ms = config.ingest.asr_chunk_ms as i64;
    let mut segments_out = JsonlWriter::open_append(&paths.raw(ASR_FILE))?;
    let mut done_out = JsonlWriter::open_append(&paths.raw(ASR_DONE_FILE))?;

    let mut results = stream::iter(pending)
        .map(|video| {
            let (http, endpoint) = (http.clone(), endpoint.clone());
            async move {
                let result = transcribe_video(&http, &endpoint, &video, chunk_ms).await;
                (video.video_id, result)
            }
        })
        .buffer_unordered(config.ingest.transcribe_concurrency);

    while let Some((video_id, result)) = results.next().await {
        match result {
            Ok(records) => {
                for record in &records {
                    segments_out.append(record)?;
                }
                segments_out.flush()?;
                done_out.append(&DoneRecord { video_id, item_count: records.len() })?;
                done_out.flush()?;
            }
            Err(error) => tracing::error!(%video_id, %error, "ASR failed; video stays pending"),
        }
    }

    record_step(
        &paths.manifest(),
        STEP,
        json!({ "model": endpoint.model, "endpoint": endpoint.base_url, "chunk_ms": chunk_ms }),
    )
}
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cargo test --lib asr media`
Expected: PASS (asr ×2, media ×1).
Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 6: Commit**

```bash
git add src/ingest/mod.rs src/ingest/media.rs src/ingest/asr.rs
git commit -m "feat(ingest): chunked ASR via OpenAI-compatible transcriptions

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: FrameContext caption step

**Files:**
- Create: `src/ingest/caption.rs`
- Modify: `src/ingest/mod.rs` (add `pub mod caption;`)

**Interfaces:**
- Consumes: `ModelHttp`, `models::chat::caption`, `FrameRecord`, `CaptionRecord`, `dedup_last_by_key`, `read_jsonl`, `JsonlWriter`, `record_step`, `io_err`, `Config.ingest.{caption_prompt, caption_max_tokens, caption_concurrency}`.
- Produces: `caption::{pending_captions(&[FrameRecord], &HashSet<String>) -> Vec<FrameRecord>, run(&Config, &CollectionPaths, &ModelHttp) -> Result<()>}`

- [ ] **Step 1: Write the failing test**

Create `src/ingest/caption.rs` with only its tests:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn frame(id: &str) -> FrameRecord {
        FrameRecord { frame_id: id.into(), video_id: "v".into(), timestamp_ms: 0, image_path: String::new() }
    }

    #[test]
    fn pending_excludes_already_captioned_frames() {
        let frames = vec![frame("v/0"), frame("v/1000"), frame("v/2000")];
        let done: HashSet<String> = ["v/1000".to_string()].into_iter().collect();
        let ids: Vec<String> = pending_captions(&frames, &done).into_iter().map(|f| f.frame_id).collect();
        assert_eq!(ids, vec!["v/0", "v/2000"]);
    }
}
```

Add `pub mod caption;` to `src/ingest/mod.rs`.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test --lib caption`
Expected: compile error (`pending_captions` not found).

- [ ] **Step 3: Implement `src/ingest/caption.rs` (above its tests)**

```rust
//! FrameContext step: one VLM chat call per keyframe → `raw/captions.jsonl` (spec §4.4).
//!
//! The returned description *is* FrameContext; there is no OCR/Object fusion.
//! A frame whose request fails is not written, so it stays "not evaluated" and
//! is retried on the next run. An empty description is written as-is
//! (evaluated, nothing described).

use std::collections::HashSet;
use std::path::Path;

use futures::{stream, StreamExt};
use serde_json::json;

use super::jsonl::{read_jsonl, JsonlWriter};
use super::manifest::record_step;
use super::records::{dedup_last_by_key, CaptionRecord, FrameRecord};
use super::{io_err, Result};
use crate::config::{Config, Endpoint};
use crate::constants::{CAPTIONS_FILE, FRAMES_FILE};
use crate::models::chat::caption;
use crate::models::http::ModelHttp;
use crate::paths::CollectionPaths;

/// Flush and log progress every this many written captions.
const FLUSH_EVERY: usize = 256;
/// Manifest step name.
const STEP: &str = "caption";

/// Frames without a caption record yet, in input order.
pub fn pending_captions(frames: &[FrameRecord], done: &HashSet<String>) -> Vec<FrameRecord> {
    frames.iter().filter(|f| !done.contains(&f.frame_id)).cloned().collect()
}

async fn caption_frame(
    http: &ModelHttp,
    endpoint: &Endpoint,
    prompt: &str,
    max_tokens: u32,
    root: &Path,
    frame: &FrameRecord,
) -> Result<String> {
    let image = root.join(&frame.image_path);
    let jpeg = tokio::fs::read(&image).await.map_err(io_err(&image))?;
    Ok(caption(http, endpoint, prompt, &jpeg, max_tokens).await?)
}

/// Caption every keyframe that has no FrameContext yet.
pub async fn run(config: &Config, paths: &CollectionPaths, http: &ModelHttp) -> Result<()> {
    let frames = dedup_last_by_key(read_jsonl::<FrameRecord>(&paths.raw(FRAMES_FILE))?, |f| f.frame_id.clone());
    let done: HashSet<String> = read_jsonl::<CaptionRecord>(&paths.raw(CAPTIONS_FILE))?
        .into_iter()
        .map(|c| c.frame_id)
        .collect();
    let pending = pending_captions(&frames, &done);
    tracing::info!(pending = pending.len(), done = done.len(), "captioning");

    let endpoint = config.models.caption.clone();
    let prompt = config.ingest.caption_prompt.clone();
    let max_tokens = config.ingest.caption_max_tokens;
    let root = paths.root.clone();
    let mut out = JsonlWriter::open_append(&paths.raw(CAPTIONS_FILE))?;

    let mut results = stream::iter(pending)
        .map(|frame| {
            let (http, endpoint, prompt, root) = (http.clone(), endpoint.clone(), prompt.clone(), root.clone());
            async move {
                let result = caption_frame(&http, &endpoint, &prompt, max_tokens, &root, &frame).await;
                (frame.frame_id, result)
            }
        })
        .buffer_unordered(config.ingest.caption_concurrency);

    let mut written = 0;
    while let Some((frame_id, result)) = results.next().await {
        match result {
            Ok(text) => {
                out.append(&CaptionRecord { frame_id, text })?;
                written += 1;
                if written % FLUSH_EVERY == 0 {
                    out.flush()?;
                    tracing::info!(written, "captions written");
                }
            }
            Err(error) => tracing::warn!(%frame_id, %error, "caption failed; frame stays pending"),
        }
    }
    out.flush()?;

    record_step(
        &paths.manifest(),
        STEP,
        json!({ "model": endpoint.model, "endpoint": endpoint.base_url, "prompt": prompt, "max_tokens": max_tokens }),
    )
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib caption`
Expected: PASS (1 test).
Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 5: Commit**

```bash
git add src/ingest/mod.rs src/ingest/caption.rs
git commit -m "feat(ingest): FrameContext captioning with resumable JSONL output

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: LanceDB store

**Files:**
- Create: `src/store/mod.rs`, `src/store/arrow_io.rs`, `tests/store.rs`
- Modify: `src/lib.rs` (add `pub mod store;`), `src/config.rs` (add the `store` field), `src/ingest/mod.rs` (add `IngestError::Store`)

**Interfaces:**
- Consumes: nothing from ingest.
- Produces:
  - `store::{Store, StoreConfig, StoreError, Result<T>, FrameRow, AsrRow, Hit, sql_in_list}`
  - Table/column constants: `FRAMES_TABLE, ASR_TABLE, COL_FRAME_ID, COL_VIDEO_ID, COL_TIMESTAMP_MS, COL_IMAGE_PATH, COL_CONTEXT, COL_VIS, COL_CTX_VEC, COL_SEGMENT_ID, COL_START_MS, COL_END_MS, COL_TEXT, COL_TEXT_VEC`
  - `FrameRow { frame_id, video_id, timestamp_ms: i64, image_path, context: String, vis: Vec<f32>, ctx_vec: Vec<f32> }`
  - `AsrRow { segment_id, video_id, start_ms: i64, end_ms: i64, text, text_vec: Vec<f32> }`
  - `Hit { id: String, video_id: String, score: f32 }` (higher = better; cosine similarity for vectors, BM25 for FTS)
  - `Store::open(&Path) -> Result<Store>`
  - `add_frames(&self, &[FrameRow]) -> Result<()>`
  - `add_asr(&self, &[AsrRow]) -> Result<()>`
  - `existing_ids(&self, table: &str) -> Result<HashSet<String>>`
  - `count_rows(&self, table: &str) -> Result<usize>`
  - `build_indexes(&self, &StoreConfig) -> Result<()>`
  - `search_vector(&self, table: &str, column: &str, query: &[f32], k: usize, filter: Option<&str>, cfg: &StoreConfig) -> Result<Vec<Hit>>`
  - `search_fts(&self, table: &str, column: &str, text: &str, k: usize, filter: Option<&str>) -> Result<Vec<Hit>>`
  - `read_video_frames(&self, &[String]) -> Result<Vec<FrameRow>>`
  - `read_video_asr(&self, &[String]) -> Result<Vec<AsrRow>>`
  - `Config.store: StoreConfig`

**LanceDB API note:** The following 0.42.1 signatures were verified on docs.rs:
- `lancedb::connect(uri).execute()`
- `create_table(name, RecordBatch)` / `Table::add(RecordBatch)`, since `RecordBatch: Scannable`
- `create_index(&[col], Index::{BTree, FTS, IvfHnswSq})`
- `query().nearest_to(..)?` → `VectorQuery::{column, distance_type, ef, nprobes(..)?}`
- `QueryBase::{limit, only_if, select, full_text_search}`
- `FullTextSearchQuery::new(String).with_column(String)?`
- `execute()` → stream → `try_collect`

If the compiler rejects a call, look up its exact signature at `https://docs.rs/lancedb/0.42.1/lancedb/` and fix it **inside `src/store/` only**. The public interface above must not change. The plain `query()` returning all rows when no `limit` is set is checked by the integration test (`read_video_frames` expects 10 rows).

- [ ] **Step 1: Write the failing integration test**

Create `tests/store.rs`:
```rust
//! Integration test for `store/` on a tiny temporary Lance database (exact scan:
//! row count is far below `DEFAULT_ANN_MIN_ROWS`, so no ANN index is built).

use shi::store::{AsrRow, FrameRow, Store, StoreConfig, ASR_TABLE, COL_CONTEXT, COL_TEXT, COL_VIS, FRAMES_TABLE};

/// Tiny vector dimension for hand-checkable cosine scores.
const DIM: usize = 4;
/// Frames per synthetic video.
const FRAMES_PER_VIDEO: i64 = 10;
/// Spacing of synthetic keyframes.
const STEP_MS: i64 = 1_000;
/// Cosine-similarity tolerance.
const EPS: f32 = 1e-4;

fn unit(axis: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[axis] = 1.0;
    v
}

fn frames_of(video_id: &str) -> Vec<FrameRow> {
    (0..FRAMES_PER_VIDEO)
        .map(|i| {
            let ts = i * STEP_MS;
            let special_vis = video_id == "v2" && ts == 5_000;
            let special_text = video_id == "v1" && ts == 3_000;
            FrameRow {
                frame_id: format!("{video_id}/{ts}"),
                video_id: video_id.to_string(),
                timestamp_ms: ts,
                image_path: format!("keyframes/{video_id}/{ts}.jpg"),
                context: if special_text { "a red bicycle on the street".into() } else { "a person walking".into() },
                vis: if special_vis { unit(2) } else { unit(0) },
                ctx_vec: unit(1),
            }
        })
        .collect()
}

#[tokio::test]
async fn frames_round_trip_search_and_filter() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    let cfg = StoreConfig::default();

    store.add_frames(&frames_of("v1")).await.unwrap();
    store.add_frames(&frames_of("v2")).await.unwrap();
    store.build_indexes(&cfg).await.unwrap();

    assert_eq!(store.count_rows(FRAMES_TABLE).await.unwrap(), 20);
    assert_eq!(store.existing_ids(FRAMES_TABLE).await.unwrap().len(), 20);

    let hits = store.search_vector(FRAMES_TABLE, COL_VIS, &unit(2), 1, None, &cfg).await.unwrap();
    assert_eq!(hits[0].id, "v2/5000");
    assert_eq!(hits[0].video_id, "v2");
    assert!((hits[0].score - 1.0).abs() < EPS);

    let hits = store.search_fts(FRAMES_TABLE, COL_CONTEXT, "bicycle", 5, None).await.unwrap();
    assert_eq!(hits[0].id, "v1/3000");

    let filter = shi::store::sql_in_list("video_id", &["v2".to_string()]);
    let hits = store.search_fts(FRAMES_TABLE, COL_CONTEXT, "person", 50, Some(&filter)).await.unwrap();
    assert!(!hits.is_empty());
    assert!(hits.iter().all(|h| h.video_id == "v2"));

    let rows = store.read_video_frames(&["v2".to_string()]).await.unwrap();
    assert_eq!(rows.len(), 10);
    assert!(rows.iter().all(|r| r.video_id == "v2" && r.vis.len() == DIM));
    let special = rows.iter().find(|r| r.timestamp_ms == 5_000).unwrap();
    assert_eq!(special.vis, unit(2));
}

#[tokio::test]
async fn asr_round_trip_and_fts() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    let rows = vec![
        AsrRow { segment_id: "v1/0-1500".into(), video_id: "v1".into(), start_ms: 0, end_ms: 1_500, text: "hello everyone".into(), text_vec: unit(0) },
        AsrRow { segment_id: "v1/1500-3000".into(), video_id: "v1".into(), start_ms: 1_500, end_ms: 3_000, text: "the weather today".into(), text_vec: unit(1) },
        AsrRow { segment_id: "v2/0-2000".into(), video_id: "v2".into(), start_ms: 0, end_ms: 2_000, text: "cooking pasta".into(), text_vec: unit(2) },
    ];
    store.add_asr(&rows).await.unwrap();
    store.build_indexes(&StoreConfig::default()).await.unwrap();

    let hits = store.search_fts(ASR_TABLE, COL_TEXT, "weather", 3, None).await.unwrap();
    assert_eq!(hits[0].id, "v1/1500-3000");

    let back = store.read_video_asr(&["v1".to_string()]).await.unwrap();
    assert_eq!(back.len(), 2);
}

#[tokio::test]
async fn missing_tables_read_as_empty() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    assert!(store.existing_ids(FRAMES_TABLE).await.unwrap().is_empty());
    assert_eq!(store.count_rows(ASR_TABLE).await.unwrap(), 0);
    store.build_indexes(&StoreConfig::default()).await.unwrap();
}
```

Add `pub mod store;` to `src/lib.rs` and create `src/store/mod.rs` containing only:
```rust
mod arrow_io;
```
plus an empty `src/store/arrow_io.rs`.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test --test store`
Expected: compile errors (`Store`, `FrameRow`, … not found).

- [ ] **Step 3: Implement `src/store/arrow_io.rs`**

```rust
//! Conversions between plain row structs and Arrow `RecordBatch`es.
//!
//! Private to `store`: no Arrow type escapes this module tree. Vector dimensions
//! are taken from the data, and every row of a batch must agree.

use std::sync::Arc;

use lancedb::arrow::arrow_array::cast::AsArray;
use lancedb::arrow::arrow_array::types::{Float32Type, Int64Type};
use lancedb::arrow::arrow_array::{Array, ArrayRef, FixedSizeListArray, Int64Array, RecordBatch, StringArray};
use lancedb::arrow::arrow_schema::{DataType, Field, Schema};

use super::{
    AsrRow, FrameRow, Hit, Result, StoreError, COL_CONTEXT, COL_CTX_VEC, COL_END_MS, COL_FRAME_ID,
    COL_IMAGE_PATH, COL_SEGMENT_ID, COL_START_MS, COL_TEXT, COL_TEXT_VEC, COL_TIMESTAMP_MS, COL_VIDEO_ID,
    COL_VIS,
};

/// Arrow's conventional child field name for list items.
const LIST_ITEM_FIELD: &str = "item";

fn vector_field(name: &str, dim: i32) -> Field {
    Field::new(
        name,
        DataType::FixedSizeList(Arc::new(Field::new(LIST_ITEM_FIELD, DataType::Float32, true)), dim),
        false,
    )
}

fn uniform_dim<'a>(vectors: impl Iterator<Item = &'a Vec<f32>>, column: &str) -> Result<i32> {
    let mut dim: Option<usize> = None;
    for v in vectors {
        match dim {
            None => dim = Some(v.len()),
            Some(d) if d != v.len() => {
                return Err(StoreError::Layout(format!("{column}: mixed vector lengths {d} and {}", v.len())))
            }
            Some(_) => {}
        }
    }
    let dim = dim.ok_or_else(|| StoreError::Layout(format!("{column}: empty batch")))?;
    i32::try_from(dim).map_err(|_| StoreError::Layout(format!("{column}: dimension {dim} too large")))
}

fn vector_array<'a>(vectors: impl Iterator<Item = &'a Vec<f32>>, dim: i32) -> FixedSizeListArray {
    FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        vectors.map(|v| Some(v.iter().copied().map(Some).collect::<Vec<_>>())),
        dim,
    )
}

fn utf8(name: &str) -> Field {
    Field::new(name, DataType::Utf8, false)
}

fn int64(name: &str) -> Field {
    Field::new(name, DataType::Int64, false)
}

/// Build a `frames` batch.
pub fn frames_batch(rows: &[FrameRow]) -> Result<RecordBatch> {
    let vis_dim = uniform_dim(rows.iter().map(|r| &r.vis), COL_VIS)?;
    let ctx_dim = uniform_dim(rows.iter().map(|r| &r.ctx_vec), COL_CTX_VEC)?;
    let schema = Arc::new(Schema::new(vec![
        utf8(COL_FRAME_ID),
        utf8(COL_VIDEO_ID),
        int64(COL_TIMESTAMP_MS),
        utf8(COL_IMAGE_PATH),
        utf8(COL_CONTEXT),
        vector_field(COL_VIS, vis_dim),
        vector_field(COL_CTX_VEC, ctx_dim),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.frame_id.as_str()))),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.video_id.as_str()))),
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.timestamp_ms))),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.image_path.as_str()))),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.context.as_str()))),
        Arc::new(vector_array(rows.iter().map(|r| &r.vis), vis_dim)),
        Arc::new(vector_array(rows.iter().map(|r| &r.ctx_vec), ctx_dim)),
    ];
    Ok(RecordBatch::try_new(schema, columns)?)
}

/// Build an `asr` batch.
pub fn asr_batch(rows: &[AsrRow]) -> Result<RecordBatch> {
    let dim = uniform_dim(rows.iter().map(|r| &r.text_vec), COL_TEXT_VEC)?;
    let schema = Arc::new(Schema::new(vec![
        utf8(COL_SEGMENT_ID),
        utf8(COL_VIDEO_ID),
        int64(COL_START_MS),
        int64(COL_END_MS),
        utf8(COL_TEXT),
        vector_field(COL_TEXT_VEC, dim),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.segment_id.as_str()))),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.video_id.as_str()))),
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.start_ms))),
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.end_ms))),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.text.as_str()))),
        Arc::new(vector_array(rows.iter().map(|r| &r.text_vec), dim)),
    ];
    Ok(RecordBatch::try_new(schema, columns)?)
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef> {
    batch
        .column_by_name(name)
        .ok_or_else(|| StoreError::Layout(format!("missing column {name}")))
}

/// Read a Utf8 column as owned strings.
pub fn strings(batch: &RecordBatch, name: &str) -> Result<Vec<String>> {
    let array = column(batch, name)?
        .as_string_opt::<i32>()
        .ok_or_else(|| StoreError::Layout(format!("{name} is not Utf8")))?;
    Ok((0..array.len()).map(|i| array.value(i).to_string()).collect())
}

fn i64s(batch: &RecordBatch, name: &str) -> Result<Vec<i64>> {
    let array = column(batch, name)?
        .as_primitive_opt::<Int64Type>()
        .ok_or_else(|| StoreError::Layout(format!("{name} is not Int64")))?;
    Ok(array.values().to_vec())
}

fn f32s(batch: &RecordBatch, name: &str) -> Result<Vec<f32>> {
    let array = column(batch, name)?
        .as_primitive_opt::<Float32Type>()
        .ok_or_else(|| StoreError::Layout(format!("{name} is not Float32")))?;
    Ok(array.values().to_vec())
}

fn vectors(batch: &RecordBatch, name: &str) -> Result<Vec<Vec<f32>>> {
    let list = column(batch, name)?
        .as_fixed_size_list_opt()
        .ok_or_else(|| StoreError::Layout(format!("{name} is not FixedSizeList")))?;
    (0..list.len())
        .map(|i| {
            list.value(i)
                .as_primitive_opt::<Float32Type>()
                .map(|p| p.values().to_vec())
                .ok_or_else(|| StoreError::Layout(format!("{name} items are not Float32")))
        })
        .collect()
}

/// Decode full `frames` rows.
// Columns arrive as parallel arrays; an index loop is the clearest way to zip them.
#[allow(clippy::needless_range_loop)]
pub fn frame_rows(batches: &[RecordBatch]) -> Result<Vec<FrameRow>> {
    let mut rows = Vec::new();
    for b in batches {
        let (ids, videos, stamps) = (strings(b, COL_FRAME_ID)?, strings(b, COL_VIDEO_ID)?, i64s(b, COL_TIMESTAMP_MS)?);
        let (images, contexts) = (strings(b, COL_IMAGE_PATH)?, strings(b, COL_CONTEXT)?);
        let (vis, ctx) = (vectors(b, COL_VIS)?, vectors(b, COL_CTX_VEC)?);
        for i in 0..ids.len() {
            rows.push(FrameRow {
                frame_id: ids[i].clone(),
                video_id: videos[i].clone(),
                timestamp_ms: stamps[i],
                image_path: images[i].clone(),
                context: contexts[i].clone(),
                vis: vis[i].clone(),
                ctx_vec: ctx[i].clone(),
            });
        }
    }
    Ok(rows)
}

/// Decode full `asr` rows.
// Columns arrive as parallel arrays; an index loop is the clearest way to zip them.
#[allow(clippy::needless_range_loop)]
pub fn asr_rows(batches: &[RecordBatch]) -> Result<Vec<AsrRow>> {
    let mut rows = Vec::new();
    for b in batches {
        let (ids, videos) = (strings(b, COL_SEGMENT_ID)?, strings(b, COL_VIDEO_ID)?);
        let (starts, ends) = (i64s(b, COL_START_MS)?, i64s(b, COL_END_MS)?);
        let (texts, vecs) = (strings(b, COL_TEXT)?, vectors(b, COL_TEXT_VEC)?);
        for i in 0..ids.len() {
            rows.push(AsrRow {
                segment_id: ids[i].clone(),
                video_id: videos[i].clone(),
                start_ms: starts[i],
                end_ms: ends[i],
                text: texts[i].clone(),
                text_vec: vecs[i].clone(),
            });
        }
    }
    Ok(rows)
}

/// Decode search hits; `to_score` maps the raw score column to "higher is better".
// Columns arrive as parallel arrays; an index loop is the clearest way to zip them.
#[allow(clippy::needless_range_loop)]
pub fn hits(batches: &[RecordBatch], id_column: &str, score_column: &str, to_score: impl Fn(f32) -> f32) -> Result<Vec<Hit>> {
    let mut out = Vec::new();
    for b in batches {
        let (ids, videos, raw) = (strings(b, id_column)?, strings(b, COL_VIDEO_ID)?, f32s(b, score_column)?);
        for i in 0..ids.len() {
            out.push(Hit { id: ids[i].clone(), video_id: videos[i].clone(), score: to_score(raw[i]) });
        }
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    Ok(out)
}
```

- [ ] **Step 4: Implement `src/store/mod.rs`**

```rust
//! The only module that talks to LanceDB / Arrow (spec §4.6).
//!
//! Callers see plain Rust structs (`FrameRow`, `AsrRow`, `Hit`). Tables:
//! `frames` (one row per keyframe, visual + FrameContext vectors, FTS on
//! `context`) and `asr` (one row per segment, FTS on `text`). Lance row order is
//! never relied upon; every row carries its canonical id.

mod arrow_io;

use std::collections::HashSet;
use std::path::Path;

use futures::TryStreamExt;
use lancedb::arrow::arrow_array::RecordBatch;
use lancedb::index::scalar::{BTreeIndexBuilder, FtsIndexBuilder, FullTextSearchQuery};
use lancedb::index::vector::IvfHnswSqIndexBuilder;
use lancedb::index::Index;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::table::OptimizeAction;
use lancedb::DistanceType;
use serde::{Deserialize, Serialize};

pub const FRAMES_TABLE: &str = "frames";
pub const ASR_TABLE: &str = "asr";

pub const COL_FRAME_ID: &str = "frame_id";
pub const COL_VIDEO_ID: &str = "video_id";
pub const COL_TIMESTAMP_MS: &str = "timestamp_ms";
pub const COL_IMAGE_PATH: &str = "image_path";
pub const COL_CONTEXT: &str = "context";
pub const COL_VIS: &str = "vis";
pub const COL_CTX_VEC: &str = "ctx_vec";
pub const COL_SEGMENT_ID: &str = "segment_id";
pub const COL_START_MS: &str = "start_ms";
pub const COL_END_MS: &str = "end_ms";
pub const COL_TEXT: &str = "text";
pub const COL_TEXT_VEC: &str = "text_vec";

/// Column LanceDB adds to vector search results.
const DISTANCE_COLUMN: &str = "_distance";
/// Column LanceDB adds to full-text search results (BM25).
const FTS_SCORE_COLUMN: &str = "_score";
/// Vectors are L2-normalized at ingest, so cosine is used for both index build
/// and search (they must match).
const VECTOR_METRIC: DistanceType = DistanceType::Cosine;

/// Below this many rows no ANN index is built and Lance scans exactly.
pub const DEFAULT_ANN_MIN_ROWS: usize = 100_000;
/// HNSW neighbours per node (LanceDB default).
pub const DEFAULT_HNSW_NUM_EDGES: u32 = 20;
/// HNSW build-time candidate list (LanceDB default); must be ≥ `search_ef`.
pub const DEFAULT_HNSW_EF_CONSTRUCTION: u32 = 300;
/// HNSW search-time candidate list; must be ≥ the requested k.
pub const DEFAULT_SEARCH_EF: usize = 256;
/// IVF partitions probed per search.
pub const DEFAULT_SEARCH_NPROBES: usize = 20;

/// Index build/search tunables (`[store]` in `shi.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StoreConfig {
    pub ann_min_rows: usize,
    /// `None` = LanceDB default (√rows).
    pub ivf_num_partitions: Option<u32>,
    pub hnsw_num_edges: u32,
    pub hnsw_ef_construction: u32,
    pub search_ef: usize,
    pub search_nprobes: usize,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            ann_min_rows: DEFAULT_ANN_MIN_ROWS,
            ivf_num_partitions: None,
            hnsw_num_edges: DEFAULT_HNSW_NUM_EDGES,
            hnsw_ef_construction: DEFAULT_HNSW_EF_CONSTRUCTION,
            search_ef: DEFAULT_SEARCH_EF,
            search_nprobes: DEFAULT_SEARCH_NPROBES,
        }
    }
}

/// Errors from the store.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("lancedb: {0}")]
    Lance(#[from] lancedb::Error),
    #[error("arrow: {0}")]
    Arrow(#[from] lancedb::arrow::arrow_schema::ArrowError),
    #[error("io on {path}: {source}")]
    Io {
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("unexpected layout: {0}")]
    Layout(String),
}

/// Result type of store operations.
pub type Result<T> = std::result::Result<T, StoreError>;

/// One keyframe with its evidence and vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameRow {
    pub frame_id: String,
    pub video_id: String,
    pub timestamp_ms: i64,
    pub image_path: String,
    /// FrameContext description (BM25 field).
    pub context: String,
    /// SigLIP2 image embedding, L2-normalized.
    pub vis: Vec<f32>,
    /// BGE-M3 embedding of `context`, L2-normalized.
    pub ctx_vec: Vec<f32>,
}

/// One ASR segment with its vector.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrRow {
    pub segment_id: String,
    pub video_id: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
    /// BGE-M3 embedding of `text`, L2-normalized.
    pub text_vec: Vec<f32>,
}

/// One search result; `id` is `frame_id` or `segment_id` depending on the table.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub id: String,
    pub video_id: String,
    /// Higher is better: cosine similarity for vectors, BM25 for full text.
    pub score: f32,
}

/// SQL `column IN ('a', 'b')` with single quotes escaped.
pub fn sql_in_list(column: &str, values: &[String]) -> String {
    let quoted: Vec<String> = values.iter().map(|v| format!("'{}'", v.replace('\'', "''"))).collect();
    format!("{column} IN ({})", quoted.join(", "))
}

fn id_column(table: &str) -> Result<&'static str> {
    match table {
        FRAMES_TABLE => Ok(COL_FRAME_ID),
        ASR_TABLE => Ok(COL_SEGMENT_ID),
        other => Err(StoreError::Layout(format!("unknown table {other}"))),
    }
}

/// Handle to one collection's LanceDB database.
pub struct Store {
    db: lancedb::Connection,
}

impl Store {
    /// Open (creating if needed) the database directory.
    pub async fn open(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir).map_err(|source| StoreError::Io { path: dir.to_path_buf(), source })?;
        let uri = dir
            .to_str()
            .ok_or_else(|| StoreError::Layout(format!("non-UTF-8 path {}", dir.display())))?;
        Ok(Self { db: lancedb::connect(uri).execute().await? })
    }

    async fn table_exists(&self, name: &str) -> Result<bool> {
        Ok(self.db.table_names().execute().await?.iter().any(|n| n == name))
    }

    async fn add_batch(&self, name: &str, batch: RecordBatch) -> Result<()> {
        if self.table_exists(name).await? {
            self.db.open_table(name).execute().await?.add(batch).execute().await?;
        } else {
            self.db.create_table(name, batch).execute().await?;
        }
        Ok(())
    }

    /// Append frame rows (creates the table on first call).
    pub async fn add_frames(&self, rows: &[FrameRow]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        self.add_batch(FRAMES_TABLE, arrow_io::frames_batch(rows)?).await
    }

    /// Append ASR rows (creates the table on first call).
    pub async fn add_asr(&self, rows: &[AsrRow]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        self.add_batch(ASR_TABLE, arrow_io::asr_batch(rows)?).await
    }

    /// All ids already stored in `table` (empty if the table does not exist); used to resume.
    pub async fn existing_ids(&self, table: &str) -> Result<HashSet<String>> {
        let id_col = id_column(table)?;
        if !self.table_exists(table).await? {
            return Ok(HashSet::new());
        }
        let batches: Vec<RecordBatch> = self
            .db
            .open_table(table)
            .execute()
            .await?
            .query()
            .select(Select::columns(&[id_col]))
            .execute()
            .await?
            .try_collect()
            .await?;
        let mut ids = HashSet::new();
        for batch in &batches {
            ids.extend(arrow_io::strings(batch, id_col)?);
        }
        Ok(ids)
    }

    /// Row count of `table` (0 if missing).
    pub async fn count_rows(&self, table: &str) -> Result<usize> {
        if !self.table_exists(table).await? {
            return Ok(0);
        }
        Ok(self.db.open_table(table).execute().await?.count_rows(None).await?)
    }

    /// Compact fragments, then (re)build scalar, FTS and — above `ann_min_rows` — ANN indexes.
    pub async fn build_indexes(&self, cfg: &StoreConfig) -> Result<()> {
        let plans: [(&str, &str, &[&str]); 2] = [
            (FRAMES_TABLE, COL_CONTEXT, &[COL_VIS, COL_CTX_VEC]),
            (ASR_TABLE, COL_TEXT, &[COL_TEXT_VEC]),
        ];
        for (table_name, text_column, vector_columns) in plans {
            if !self.table_exists(table_name).await? {
                continue;
            }
            let table = self.db.open_table(table_name).execute().await?;

            // Ingest appends many small batches; compaction keeps scans fast.
            table.optimize(OptimizeAction::All).await?;

            let id_col = id_column(table_name)?;
            for scalar in [id_col, COL_VIDEO_ID] {
                table.create_index(&[scalar], Index::BTree(BTreeIndexBuilder::default())).execute().await?;
            }
            table.create_index(&[text_column], Index::FTS(FtsIndexBuilder::default())).execute().await?;

            let rows = table.count_rows(None).await?;
            if rows < cfg.ann_min_rows {
                tracing::info!(table = table_name, rows, "below ann_min_rows; vector search scans exactly");
                continue;
            }
            for vector_column in vector_columns {
                let mut builder = IvfHnswSqIndexBuilder::default()
                    .distance_type(VECTOR_METRIC)
                    .num_edges(cfg.hnsw_num_edges)
                    .ef_construction(cfg.hnsw_ef_construction);
                if let Some(partitions) = cfg.ivf_num_partitions {
                    builder = builder.num_partitions(partitions);
                }
                table.create_index(&[*vector_column], Index::IvfHnswSq(builder)).execute().await?;
            }
        }
        Ok(())
    }

    /// Top-`k` rows of `table` by cosine similarity on `column`, optionally SQL-filtered.
    pub async fn search_vector(
        &self,
        table: &str,
        column: &str,
        query: &[f32],
        k: usize,
        filter: Option<&str>,
        cfg: &StoreConfig,
    ) -> Result<Vec<Hit>> {
        let id_col = id_column(table)?;
        let handle = self.db.open_table(table).execute().await?;
        let mut q = handle
            .query()
            .nearest_to(query)?
            .column(column)
            .distance_type(VECTOR_METRIC)
            .ef(cfg.search_ef)
            .nprobes(cfg.search_nprobes)?
            .limit(k)
            .select(Select::columns(&[id_col, COL_VIDEO_ID]));
        if let Some(filter) = filter {
            q = q.only_if(filter);
        }
        let batches: Vec<RecordBatch> = q.execute().await?.try_collect().await?;
        // Cosine distance = 1 − cosine similarity.
        arrow_io::hits(&batches, id_col, DISTANCE_COLUMN, |distance| 1.0 - distance)
    }

    /// Top-`k` rows of `table` by BM25 on `column`, optionally SQL-filtered.
    pub async fn search_fts(&self, table: &str, column: &str, text: &str, k: usize, filter: Option<&str>) -> Result<Vec<Hit>> {
        let id_col = id_column(table)?;
        let handle = self.db.open_table(table).execute().await?;
        let fts = FullTextSearchQuery::new(text.to_string()).with_column(column.to_string())?;
        let mut q = handle
            .query()
            .full_text_search(fts)
            .limit(k)
            .select(Select::columns(&[id_col, COL_VIDEO_ID]));
        if let Some(filter) = filter {
            q = q.only_if(filter);
        }
        let batches: Vec<RecordBatch> = q.execute().await?.try_collect().await?;
        arrow_io::hits(&batches, id_col, FTS_SCORE_COLUMN, |score| score)
    }

    /// Every frame (with vectors) of the given videos — tier-2 input.
    pub async fn read_video_frames(&self, video_ids: &[String]) -> Result<Vec<FrameRow>> {
        if video_ids.is_empty() || !self.table_exists(FRAMES_TABLE).await? {
            return Ok(Vec::new());
        }
        let batches: Vec<RecordBatch> = self
            .db
            .open_table(FRAMES_TABLE)
            .execute()
            .await?
            .query()
            .only_if(sql_in_list(COL_VIDEO_ID, video_ids))
            .execute()
            .await?
            .try_collect()
            .await?;
        arrow_io::frame_rows(&batches)
    }

    /// Every ASR segment (with vectors) of the given videos — tier-2 input.
    pub async fn read_video_asr(&self, video_ids: &[String]) -> Result<Vec<AsrRow>> {
        if video_ids.is_empty() || !self.table_exists(ASR_TABLE).await? {
            return Ok(Vec::new());
        }
        let batches: Vec<RecordBatch> = self
            .db
            .open_table(ASR_TABLE)
            .execute()
            .await?
            .query()
            .only_if(sql_in_list(COL_VIDEO_ID, video_ids))
            .execute()
            .await?
            .try_collect()
            .await?;
        arrow_io::asr_rows(&batches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_list_escapes_quotes() {
        let values = vec!["a".to_string(), "o'b".to_string()];
        assert_eq!(sql_in_list("video_id", &values), "video_id IN ('a', 'o''b')");
    }
}
```

- [ ] **Step 5: Wire the store into config and ingest errors**

In `src/config.rs`, add to `Config` after `ingest`:
```rust
    /// LanceDB index tunables (`[store]`), all optional.
    #[serde(default)]
    pub store: crate::store::StoreConfig,
```

In `src/ingest/mod.rs`, add this variant to `IngestError`:
```rust
    #[error(transparent)]
    Store(#[from] crate::store::StoreError),
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cargo test --test store && cargo test --lib store`
Expected: PASS (3 integration + 1 unit).
If a LanceDB call does not compile, fix it inside `src/store/` per the API note above. If an FTS assertion fails because `_score` is missing, print `batches[0].schema()` in a scratch test to get the actual score column name, and update `FTS_SCORE_COLUMN` only.

Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 7: Commit**

```bash
git add src/lib.rs src/config.rs src/ingest/mod.rs src/store/ tests/store.rs
git commit -m "feat(store): LanceDB tables with FTS, scalar and IVF-HNSW-SQ indexes

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Embedding step

**Files:**
- Create: `src/ingest/embed.rs`
- Modify: `src/ingest/mod.rs` (add `pub mod embed;`)

**Interfaces:**
- Consumes: `ModelHttp`, `models::embed::{embed_images, embed_texts}`, `Store::{add_frames, add_asr, existing_ids}`, `FrameRow`, `AsrRow`, `FRAMES_TABLE`, `ASR_TABLE`, `FrameRecord`, `CaptionRecord`, `AsrRecord`, `dedup_last_by_key`, `read_jsonl`, `record_step`, `io_err`, `ModelsConfig`.
- Produces: `embed::{pending_frames(&[FrameRecord], &HashMap<String, String>, &HashSet<String>) -> (Vec<(FrameRecord, String)>, usize), pending_segments(&[AsrRecord], &HashSet<String>) -> Vec<AsrRecord>, run(&Config, &CollectionPaths, &ModelHttp, &Store) -> Result<()>}`

- [ ] **Step 1: Write the failing tests**

Create `src/ingest/embed.rs` with only its tests:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn frame(id: &str) -> FrameRecord {
        FrameRecord { frame_id: id.into(), video_id: "v".into(), timestamp_ms: 0, image_path: String::new() }
    }

    #[test]
    fn frames_need_a_caption_and_must_not_be_stored_yet() {
        let frames = vec![frame("v/0"), frame("v/1000"), frame("v/2000")];
        let captions: HashMap<String, String> =
            [("v/0".to_string(), "a".to_string()), ("v/1000".to_string(), "b".to_string())].into_iter().collect();
        let stored: HashSet<String> = ["v/0".to_string()].into_iter().collect();

        let (pending, missing_caption) = pending_frames(&frames, &captions, &stored);
        let ids: Vec<&str> = pending.iter().map(|(f, _)| f.frame_id.as_str()).collect();
        assert_eq!(ids, vec!["v/1000"]);
        assert_eq!(pending[0].1, "b");
        assert_eq!(missing_caption, 1);
    }

    #[test]
    fn segments_skip_stored_and_blank_text() {
        let seg = |id: &str, text: &str| AsrRecord {
            segment_id: id.into(), video_id: "v".into(), start_ms: 0, end_ms: 1, text: text.into(),
        };
        let segs = vec![seg("v/0-1", "hi"), seg("v/1-2", "  "), seg("v/2-3", "yo")];
        let stored: HashSet<String> = ["v/0-1".to_string()].into_iter().collect();
        let ids: Vec<String> = pending_segments(&segs, &stored).into_iter().map(|s| s.segment_id).collect();
        assert_eq!(ids, vec!["v/2-3"]);
    }
}
```

Add `pub mod embed;` to `src/ingest/mod.rs`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib embed`
Expected: compile errors (`pending_frames`, `pending_segments` not found).

- [ ] **Step 3: Implement `src/ingest/embed.rs` (above its tests)**

```rust
//! Embedding step: raw JSONL → embeddings endpoints → Lance tables (spec §4.5).
//!
//! Frames need FrameContext: a frame without a caption is "not evaluated" and is
//! skipped (logged), never embedded with an empty context. Resume works by
//! reading ids already in Lance. Batches are embedded concurrently but written
//! to Lance sequentially.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use futures::{stream, StreamExt};
use serde_json::json;

use super::jsonl::read_jsonl;
use super::manifest::record_step;
use super::records::{dedup_last_by_key, AsrRecord, CaptionRecord, FrameRecord};
use super::{io_err, Result};
use crate::config::{Config, ModelsConfig};
use crate::constants::{ASR_FILE, CAPTIONS_FILE, FRAMES_FILE};
use crate::models::embed::{embed_images, embed_texts};
use crate::models::http::ModelHttp;
use crate::paths::CollectionPaths;
use crate::store::{AsrRow, FrameRow, Store, ASR_TABLE, FRAMES_TABLE};

/// Manifest step name.
const STEP: &str = "embed";

/// Frames with a caption that are not yet stored, paired with their caption;
/// also returns how many frames were skipped for lacking a caption.
pub fn pending_frames(
    frames: &[FrameRecord],
    captions: &HashMap<String, String>,
    stored: &HashSet<String>,
) -> (Vec<(FrameRecord, String)>, usize) {
    let mut pending = Vec::new();
    let mut missing_caption = 0;
    for frame in frames.iter().filter(|f| !stored.contains(&f.frame_id)) {
        match captions.get(&frame.frame_id) {
            Some(text) => pending.push((frame.clone(), text.clone())),
            None => missing_caption += 1,
        }
    }
    (pending, missing_caption)
}

/// Segments with non-blank text that are not yet stored.
pub fn pending_segments(segments: &[AsrRecord], stored: &HashSet<String>) -> Vec<AsrRecord> {
    segments
        .iter()
        .filter(|s| !stored.contains(&s.segment_id) && !s.text.trim().is_empty())
        .cloned()
        .collect()
}

async fn embed_frame_batch(http: ModelHttp, models: ModelsConfig, root: PathBuf, batch: Vec<(FrameRecord, String)>) -> Result<Vec<FrameRow>> {
    let mut jpegs = Vec::with_capacity(batch.len());
    for (frame, _) in &batch {
        let image = root.join(&frame.image_path);
        jpegs.push(tokio::fs::read(&image).await.map_err(io_err(&image))?);
    }
    let texts: Vec<String> = batch.iter().map(|(_, text)| text.clone()).collect();

    let vis = embed_images(&http, &models.visual_embed, &jpegs).await?;
    let ctx = embed_texts(&http, &models.text_embed, &texts).await?;

    Ok(batch
        .into_iter()
        .zip(vis)
        .zip(ctx)
        .map(|(((frame, context), vis), ctx_vec)| FrameRow {
            frame_id: frame.frame_id,
            video_id: frame.video_id,
            timestamp_ms: frame.timestamp_ms,
            image_path: frame.image_path,
            context,
            vis,
            ctx_vec,
        })
        .collect())
}

async fn embed_segment_batch(http: ModelHttp, models: ModelsConfig, batch: Vec<AsrRecord>) -> Result<Vec<AsrRow>> {
    let texts: Vec<String> = batch.iter().map(|s| s.text.clone()).collect();
    let vectors = embed_texts(&http, &models.text_embed, &texts).await?;
    Ok(batch
        .into_iter()
        .zip(vectors)
        .map(|(s, text_vec)| AsrRow {
            segment_id: s.segment_id,
            video_id: s.video_id,
            start_ms: s.start_ms,
            end_ms: s.end_ms,
            text: s.text,
            text_vec,
        })
        .collect())
}

/// Embed all captioned frames and all ASR segments not yet in Lance.
pub async fn run(config: &Config, paths: &CollectionPaths, http: &ModelHttp, store: &Store) -> Result<()> {
    let batch_size = config.ingest.embed_batch_size;
    let concurrency = config.ingest.embed_concurrency;

    // Frames.
    let frames = dedup_last_by_key(read_jsonl::<FrameRecord>(&paths.raw(FRAMES_FILE))?, |f| f.frame_id.clone());
    let captions: HashMap<String, String> = read_jsonl::<CaptionRecord>(&paths.raw(CAPTIONS_FILE))?
        .into_iter()
        .map(|c| (c.frame_id, c.text))
        .collect();
    let stored = store.existing_ids(FRAMES_TABLE).await?;
    let (pending, missing_caption) = pending_frames(&frames, &captions, &stored);
    if missing_caption > 0 {
        tracing::warn!(missing_caption, "frames without FrameContext skipped (not evaluated); run caption first");
    }
    tracing::info!(pending = pending.len(), stored = stored.len(), "embedding frames");

    let batches: Vec<Vec<(FrameRecord, String)>> = pending.chunks(batch_size).map(<[_]>::to_vec).collect();
    let mut results = stream::iter(batches)
        .map(|batch| embed_frame_batch(http.clone(), config.models.clone(), paths.root.clone(), batch))
        .buffer_unordered(concurrency);
    while let Some(result) = results.next().await {
        match result {
            Ok(rows) => store.add_frames(&rows).await?,
            Err(error) => tracing::warn!(%error, "frame embedding batch failed; frames stay pending"),
        }
    }

    // ASR segments.
    let segments = dedup_last_by_key(read_jsonl::<AsrRecord>(&paths.raw(ASR_FILE))?, |s| s.segment_id.clone());
    let stored = store.existing_ids(ASR_TABLE).await?;
    let pending = pending_segments(&segments, &stored);
    tracing::info!(pending = pending.len(), stored = stored.len(), "embedding ASR segments");

    let batches: Vec<Vec<AsrRecord>> = pending.chunks(batch_size).map(<[_]>::to_vec).collect();
    let mut results = stream::iter(batches)
        .map(|batch| embed_segment_batch(http.clone(), config.models.clone(), batch))
        .buffer_unordered(concurrency);
    while let Some(result) = results.next().await {
        match result {
            Ok(rows) => store.add_asr(&rows).await?,
            Err(error) => tracing::warn!(%error, "ASR embedding batch failed; segments stay pending"),
        }
    }

    record_step(
        &paths.manifest(),
        STEP,
        json!({
            "visual_model": config.models.visual_embed.model,
            "visual_endpoint": config.models.visual_embed.base_url,
            "text_model": config.models.text_embed.model,
            "text_endpoint": config.models.text_embed.base_url,
            "batch_size": batch_size,
        }),
    )
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib embed`
Expected: PASS (2 tests).
Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 5: Commit**

```bash
git add src/ingest/mod.rs src/ingest/embed.rs
git commit -m "feat(ingest): embed frames and ASR segments into Lance with resume

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: `shi ingest` CLI, index step, end-to-end smoke test

**Files:**
- Modify: `src/main.rs`, `shi.toml.example`
- Create: `tests/e2e_smoke.rs`

**Interfaces:**
- Consumes: `ingest::{keyframes, asr, caption, embed}::run`, `Store::{open, build_indexes, count_rows, search_vector}`, `record_step`, `ModelHttp::new`, `CollectionPaths`, `Config`, `models::embed::embed_texts`.
- Produces: the CLI commands `shi ingest keyframes|asr|caption|embed|index|all --collection <name> [--videos <dir>]`.

- [ ] **Step 1: Write the ignored end-to-end smoke test**

Create `tests/e2e_smoke.rs`:
```rust
//! End-to-end smoke test against REAL model servers. Ignored by default.
//!
//! Run with: SHI_E2E_CONFIG=shi.toml cargo test --test e2e_smoke -- --ignored --nocapture

mod common;

use shi::config::Config;
use shi::constants::{ASR_DONE_FILE, CAPTIONS_FILE};
use shi::ingest::records::{CaptionRecord, DoneRecord};
use shi::ingest::{asr, caption, embed, jsonl::read_jsonl, keyframes};
use shi::models::{embed::embed_texts, http::ModelHttp};
use shi::paths::CollectionPaths;
use shi::store::{Store, COL_VIS, FRAMES_TABLE};

/// Env var naming the config file with real endpoints.
const CONFIG_ENV: &str = "SHI_E2E_CONFIG";
/// Clip length → one keyframe per second at the default interval.
const CLIP_SECONDS: u32 = 4;
/// Number of nearest neighbours requested in the final sanity search.
const SEARCH_K: usize = 3;

#[tokio::test]
#[ignore]
async fn ingest_pipeline_end_to_end() {
    let config_path = std::env::var(CONFIG_ENV).expect("set SHI_E2E_CONFIG to a shi.toml with live endpoints");
    let mut config = Config::load(std::path::Path::new(&config_path)).unwrap();

    let work = tempfile::tempdir().unwrap();
    config.artifacts_root = work.path().join("artifacts");
    let videos = work.path().join("videos");
    std::fs::create_dir_all(&videos).unwrap();
    common::make_test_video(&videos.join("clip.mp4"), CLIP_SECONDS, true);

    let paths = CollectionPaths::new(config.collection_dir("smoke"));
    let http = ModelHttp::new();

    keyframes::run(&config, &paths, &videos).await.unwrap();
    asr::run(&config, &paths, &http).await.unwrap();
    caption::run(&config, &paths, &http).await.unwrap();

    let captions: Vec<CaptionRecord> = read_jsonl(&paths.raw(CAPTIONS_FILE)).unwrap();
    assert_eq!(captions.len(), CLIP_SECONDS as usize);
    let asr_done: Vec<DoneRecord> = read_jsonl(&paths.raw(ASR_DONE_FILE)).unwrap();
    assert_eq!(asr_done.len(), 1, "a tone-only clip is evaluated (possibly with 0 segments)");

    let store = Store::open(&paths.lance_dir()).await.unwrap();
    embed::run(&config, &paths, &http, &store).await.unwrap();
    store.build_indexes(&config.store).await.unwrap();
    assert_eq!(store.count_rows(FRAMES_TABLE).await.unwrap(), CLIP_SECONDS as usize);

    let query = embed_texts(&http, &config.models.visual_embed, &["a colorful test pattern".to_string()])
        .await
        .unwrap();
    let hits = store
        .search_vector(FRAMES_TABLE, COL_VIS, &query[0], SEARCH_K, None, &config.store)
        .await
        .unwrap();
    assert!(!hits.is_empty());
    println!("captions: {captions:#?}\nhits: {hits:#?}");
}
```

- [ ] **Step 2: Run it to verify it compiles and is ignored**

Run: `cargo test --test e2e_smoke`
Expected: `1 ignored`. It compiles because all referenced items exist from Tasks 3–9.

- [ ] **Step 3: Replace `src/main.rs` with the full CLI**

```rust
//! `shi` command-line entry point: parses arguments, loads `shi.toml`, and
//! dispatches to offline ingestion. Serving is added in a later plan.

use std::path::{Path, PathBuf};

use anyhow::Context;
use clap::{Parser, Subcommand};
use serde_json::json;
use shi::config::{Config, DEFAULT_CONFIG_PATH};
use shi::ingest::{self, manifest::record_step};
use shi::models::http::ModelHttp;
use shi::paths::CollectionPaths;
use shi::store::Store;

/// Log filter used when `RUST_LOG` is not set.
const DEFAULT_LOG_FILTER: &str = "info";
/// Manifest step name of the index build.
const INDEX_STEP: &str = "index";

#[derive(Parser)]
#[command(name = "shi", about = "SHI interactive video retrieval")]
struct Cli {
    /// Path to the TOML configuration file.
    #[arg(long, default_value = DEFAULT_CONFIG_PATH)]
    config: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the parsed configuration (debugging aid).
    Config,
    /// Offline ingestion steps (each is resumable).
    Ingest {
        #[command(subcommand)]
        step: IngestStep,
    },
}

#[derive(Subcommand)]
enum IngestStep {
    /// Extract keyframes from every video in --videos.
    Keyframes {
        #[arg(long)]
        collection: String,
        #[arg(long)]
        videos: PathBuf,
    },
    /// Transcribe audio of ingested videos.
    Asr {
        #[arg(long)]
        collection: String,
    },
    /// Generate FrameContext for every keyframe.
    Caption {
        #[arg(long)]
        collection: String,
    },
    /// Embed frames and ASR segments into LanceDB.
    Embed {
        #[arg(long)]
        collection: String,
    },
    /// Compact tables and (re)build all indexes.
    Index {
        #[arg(long)]
        collection: String,
    },
    /// Run keyframes → asr → caption → embed → index.
    All {
        #[arg(long)]
        collection: String,
        #[arg(long)]
        videos: PathBuf,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(DEFAULT_LOG_FILTER)),
        )
        .init();

    let cli = Cli::parse();
    let config = Config::load(&cli.config)
        .with_context(|| format!("loading {}", cli.config.display()))?;

    match cli.command {
        Command::Config => println!("{config:#?}"),
        Command::Ingest { step } => run_ingest(&config, step).await?,
    }
    Ok(())
}

async fn run_ingest(config: &Config, step: IngestStep) -> anyhow::Result<()> {
    let http = ModelHttp::new();
    match step {
        IngestStep::Keyframes { collection, videos } => {
            ingest::keyframes::run(config, &paths_for(config, &collection), &videos).await?
        }
        IngestStep::Asr { collection } => ingest::asr::run(config, &paths_for(config, &collection), &http).await?,
        IngestStep::Caption { collection } => {
            ingest::caption::run(config, &paths_for(config, &collection), &http).await?
        }
        IngestStep::Embed { collection } => {
            let paths = paths_for(config, &collection);
            let store = Store::open(&paths.lance_dir()).await?;
            ingest::embed::run(config, &paths, &http, &store).await?
        }
        IngestStep::Index { collection } => build_indexes(config, &paths_for(config, &collection)).await?,
        IngestStep::All { collection, videos } => run_all(config, &paths_for(config, &collection), &videos, &http).await?,
    }
    Ok(())
}

async fn run_all(config: &Config, paths: &CollectionPaths, videos: &Path, http: &ModelHttp) -> anyhow::Result<()> {
    ingest::keyframes::run(config, paths, videos).await?;
    ingest::asr::run(config, paths, http).await?;
    ingest::caption::run(config, paths, http).await?;
    let store = Store::open(&paths.lance_dir()).await?;
    ingest::embed::run(config, paths, http, &store).await?;
    build_indexes(config, paths).await
}

async fn build_indexes(config: &Config, paths: &CollectionPaths) -> anyhow::Result<()> {
    let store = Store::open(&paths.lance_dir()).await?;
    store.build_indexes(&config.store).await?;
    record_step(&paths.manifest(), INDEX_STEP, json!(config.store))?;
    Ok(())
}

fn paths_for(config: &Config, collection: &str) -> CollectionPaths {
    CollectionPaths::new(config.collection_dir(collection))
}
```

- [ ] **Step 4: Document the optional sections in `shi.toml.example`**

Append:
```toml

# --- Optional overrides (defaults live as DEFAULT_* constants in the code) ---
# [ingest]
# keyframe_interval_ms = 1000
# ffmpeg_jobs = 4
# transcribe_concurrency = 4
# asr_chunk_ms = 600000
# caption_concurrency = 16
# caption_max_tokens = 128
# embed_concurrency = 4
# embed_batch_size = 32
#
# [store]
# ann_min_rows = 100000      # below this, vector search scans exactly
# hnsw_num_edges = 20
# hnsw_ef_construction = 300
# search_ef = 256
# search_nprobes = 20
```

- [ ] **Step 5: Verify the CLI and the full test suite**

Run: `cargo run -- ingest --help`
Expected: lists `keyframes`, `asr`, `caption`, `embed`, `index`, `all`.

Run: `cargo run -- ingest keyframes --collection demo --videos /tmp/shi-demo-videos` after creating that folder with one clip:
```bash
mkdir -p /tmp/shi-demo-videos
ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc=duration=3:size=64x48:rate=25 -pix_fmt yuv420p -y /tmp/shi-demo-videos/demo.mp4
cargo run -- ingest keyframes --collection demo --videos /tmp/shi-demo-videos
cat artifacts/demo/raw/frames.jsonl
```
Expected: 3 lines with `timestamp_ms` 0, 1000, 2000. Running the command again adds nothing, because the video is already done.

Run: `cargo test && cargo clippy --all-targets -- -D warnings`
Expected: all tests pass (`e2e_smoke` ignored), no warnings.

If live endpoints are available: `SHI_E2E_CONFIG=shi.toml cargo test --test e2e_smoke -- --ignored --nocapture`
Expected: PASS, and it prints the captions and hits. If no endpoints are available, report that this step was skipped.

Clean up: `rm -rf artifacts/demo /tmp/shi-demo-videos`

- [ ] **Step 6: Commit**

```bash
git add src/main.rs shi.toml.example tests/e2e_smoke.rs
git commit -m "feat(cli): shi ingest subcommands, index step and e2e smoke test

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: Delete `offline/`

**Files:**
- Delete: `offline/` (61 tracked files)
- Modify: `README.md` (only the sections that reference `offline/` or its commands)

**Interfaces:**
- Consumes: the working `shi ingest` from Task 10.
- Produces: a repository with no Python offline pipeline. `llm/` stays, because the Python server still imports it until plan 4.

- [ ] **Step 1: Confirm nothing outside `offline/` imports it**

Run: `grep -rnE '^\s*(from|import) offline\b' --include='*.py' src llm scripts 2>/dev/null`
Expected: no output. If anything matches, stop and report it. Do not delete.

- [ ] **Step 2: Delete the directory**

```bash
git rm -r -q offline
rm -rf offline   # removes untracked __pycache__ leftovers
```

- [ ] **Step 3: Update README references**

Run: `grep -n 'offline' README.md`
For each matching section that documents the Python offline pipeline, replace it with:
```markdown
## Offline ingestion

Ingestion is implemented in Rust. Copy `shi.toml.example` to `shi.toml`, point
the `[models.*]` endpoints at your OpenAI-compatible model servers, then:

    cargo run --release -- ingest all --collection <name> --videos <dir>

Each step (`keyframes`, `asr`, `caption`, `embed`, `index`) can also be run on
its own and is resumable. Outputs live in `artifacts/<name>/` (see
`docs/specs/2026-12-rust-rewrite.md` §4).
```
If `README.md` has no `offline` references, leave it unchanged.

- [ ] **Step 4: Verify**

Run: `cargo test && test ! -d offline && echo OK`
Expected: tests pass, then `OK`.

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "refactor: delete Python offline pipeline, replaced by shi ingest

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
(`git rm` already staged the deletions.)

---

## Self-review

**Spec coverage (steps 0–1):**

| Spec section | Task |
|---|---|
| §11 step 0: AGENTS.md, baseline, crate skeleton, `shi.toml.example` | Tasks 1, 2 |
| §2 single crate/binary, OpenAI-compatible only, LanceDB pinned, config/secrets | Tasks 1, 3, 8 |
| §3 identity | Task 1 (`ids.rs`), used in 5, 6 |
| §4.1 artifact layout, manifest | Tasks 1 (`paths.rs`), 4 |
| §4.2 keyframes with PTS | Task 5 |
| §4.3 ASR, evaluated-empty | Task 6 |
| §4.4 FrameContext, ported prompt | Tasks 4 (prompt), 7 |
| §4.5 embeddings, normalization, resume | Tasks 3, 9 |
| §4.6 Lance tables and indexes, small-table exact scan | Task 8 |
| §4.7 bounded concurrency, retries | Tasks 3, 5–7, 9 |
| §9 code rules | Global Constraints, Task 2 |
| §10 testing (store integration, ignored e2e) | Tasks 8, 10 |
| §11 step 1 deletion | Task 11 (`llm/` deferred to plan 4, see spec) |

Out of scope for this plan (plans 2–5): tier-1/tier-2 scoring, DP, EventTrail, hypothesis, API, DRES, frontend, `shi eval`. The `search_vector`, `search_fts` and `read_video_*` functions in `store/` are built and tested here because they belong to the store interface that plan 2 consumes.

**Placeholder scan:** No TBD/TODO entries. Every code step contains complete code.

**Type consistency:** The following match across tasks:
- `Store::existing_ids(&str)` (Task 8) as called in Task 9
- `record_step(&Path, &str, Value)` (Task 4) in Tasks 5, 6, 7, 9, 10
- `IngestError::Store` (Task 8) for `?` on store calls in Tasks 9 and 10
- `CollectionPaths::raw/keyframes_dir/lance_dir/manifest` throughout
- `FrameRecord.image_path` relative to `paths.root` in Tasks 5, 7, 9
