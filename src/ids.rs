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
        assert_eq!(
            video_id_from_path(Path::new("/data/abc.mp4")).as_deref(),
            Some("abc")
        );
    }

    #[test]
    fn seconds_round_trip_to_ms() {
        assert_eq!(seconds_to_ms(1.2344), 1_234);
        assert_eq!(seconds_to_ms(1.2346), 1_235);
        assert_eq!(ms_to_seconds(1_500), 1.5);
    }
}
