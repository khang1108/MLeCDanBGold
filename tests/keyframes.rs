//! Integration test: real ffmpeg extraction on a synthetic clip.

mod common;

use shi::ingest::keyframes::extract_keyframes;

/// Length of the synthetic clip.
const CLIP_SECONDS: u32 = 3;
/// One keyframe per second.
const INTERVAL_MS: u64 = 1_000;
/// Source timestamps expected for the synthetic clip.
const EXPECTED_TIMESTAMPS_MS: [i64; CLIP_SECONDS as usize] = [0, 1_000, 2_000];

#[test]
fn extracts_one_frame_per_interval_with_source_timestamps() {
    let dir = tempfile::tempdir().unwrap();
    let video = dir.path().join("clip.mp4");
    common::make_test_video(&video, CLIP_SECONDS, false);

    let out_dir = dir.path().join("keyframes/clip");
    let stamps = extract_keyframes(&video, &out_dir, INTERVAL_MS).unwrap();

    assert_eq!(stamps, EXPECTED_TIMESTAMPS_MS);
    for ts in &stamps {
        assert!(out_dir.join(format!("{ts}.jpg")).exists());
    }
    assert!(!out_dir.join(".tmp").exists());
}
