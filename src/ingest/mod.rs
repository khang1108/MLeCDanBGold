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

/// Chunked ASR transcription step.
pub mod asr;
/// Resumable FrameContext captioning step.
pub mod caption;
/// Embedding ingestion into the store.
pub mod embed;
pub mod jsonl;
/// Uniform keyframe extraction using source timestamps.
pub mod keyframes;
pub mod manifest;
/// Shared media subprocess helpers.
pub mod media;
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
    /// See [`DEFAULT_KEYFRAME_INTERVAL_MS`].
    pub keyframe_interval_ms: u64,
    /// See [`DEFAULT_FFMPEG_JOBS`].
    pub ffmpeg_jobs: usize,
    /// See [`DEFAULT_TRANSCRIBE_CONCURRENCY`].
    pub transcribe_concurrency: usize,
    /// See [`DEFAULT_ASR_CHUNK_MS`].
    pub asr_chunk_ms: u64,
    /// See [`DEFAULT_CAPTION_CONCURRENCY`].
    pub caption_concurrency: usize,
    /// See [`DEFAULT_CAPTION_MAX_TOKENS`].
    pub caption_max_tokens: u32,
    /// See [`DEFAULT_CAPTION_PROMPT`].
    pub caption_prompt: String,
    /// See [`DEFAULT_EMBED_CONCURRENCY`].
    pub embed_concurrency: usize,
    /// See [`DEFAULT_EMBED_BATCH_SIZE`].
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
    /// A file-system operation on `path` failed.
    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// (De)serializing JSON for `path` failed; `line` is 1-based, 0 when not line-oriented.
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
    /// A model server call failed; the affected item stays pending.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// A LanceDB store operation failed.
    #[error(transparent)]
    Store(#[from] crate::store::StoreError),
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
