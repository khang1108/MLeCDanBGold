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
    /// File stem of the source video.
    pub video_id: String,
    /// Absolute or working-directory-relative path of the source file.
    pub path: PathBuf,
    /// Container duration reported by ffprobe.
    pub duration_ms: i64,
}

/// One keyframe (`raw/frames.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameRecord {
    /// `"{video_id}/{timestamp_ms}"`.
    pub frame_id: String,
    /// Owning video.
    pub video_id: String,
    /// Source PTS in ms as reported by ffmpeg.
    pub timestamp_ms: i64,
    /// JPEG path relative to the collection root.
    pub image_path: String,
}

/// FrameContext description of one keyframe (`raw/captions.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptionRecord {
    /// Captioned keyframe.
    pub frame_id: String,
    /// Caption produced by the VLM.
    pub text: String,
}

/// One ASR segment (`raw/asr.jsonl`), times relative to the whole video.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsrRecord {
    /// `"{video_id}/{start_ms}-{end_ms}"`.
    pub segment_id: String,
    /// Owning video.
    pub video_id: String,
    /// Segment start in ms from the video start.
    pub start_ms: i64,
    /// Segment end in ms from the video start.
    pub end_ms: i64,
    /// Transcribed speech.
    pub text: String,
}

/// Marks a video as fully processed by a step; `item_count` may be 0
/// ("evaluated, empty"), which is different from having no record ("not evaluated").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoneRecord {
    /// Processed video.
    pub video_id: String,
    /// Number of items the step produced for it.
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
