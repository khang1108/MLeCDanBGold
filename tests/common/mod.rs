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
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
    ])
    .arg(format!(
        "testsrc=duration={seconds}:size={TEST_SIZE}:rate={TEST_FPS}"
    ));
    if with_audio {
        cmd.args(["-f", "lavfi", "-i"])
            .arg(format!("sine=frequency={TEST_TONE_HZ}:duration={seconds}"));
    }
    cmd.args(["-pix_fmt", "yuv420p"]).arg(path);
    let status = cmd
        .status()
        .expect("ffmpeg must be installed for integration tests");
    assert!(status.success(), "ffmpeg failed to create test video");
}
