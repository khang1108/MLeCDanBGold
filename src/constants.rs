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
