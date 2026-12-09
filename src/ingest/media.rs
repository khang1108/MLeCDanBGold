//! ffmpeg / ffprobe subprocess helpers shared by keyframe and audio extraction.
//!
//! We shell out instead of using FFI bindings: simpler builds, and every
//! command can be copied into a terminal for debugging.

use std::path::Path;
use std::process::{Command, Output};

use super::{IngestError, Result};
use crate::ids::{ms_to_seconds, seconds_to_ms};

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
            detail: format!(
                "{:?} exited with {}: {tail}",
                command.get_program(),
                output.status
            ),
        });
    }
    Ok(output)
}

/// Container duration in ms, from `ffprobe format=duration`.
pub fn probe_duration_ms(video: &Path) -> Result<i64> {
    let output = run_tool(
        Command::new(FFPROBE)
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
            ])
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

/// ASR servers expect 16 kHz mono PCM.
const AUDIO_SAMPLE_RATE_HZ: &str = "16000";
/// Mono: one audio channel.
const AUDIO_CHANNELS: &str = "1";

/// Whether the file has at least one audio stream (`ffprobe -select_streams a`).
pub fn has_audio_stream(video: &Path) -> Result<bool> {
    let output = run_tool(
        Command::new(FFPROBE)
            .args([
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
            ])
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
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-ss",
            ])
            .arg(ms_to_seconds(start_ms).to_string())
            .arg("-t")
            .arg(ms_to_seconds(length_ms).to_string())
            .arg("-i")
            .arg(video)
            .args([
                "-vn",
                "-ac",
                AUDIO_CHANNELS,
                "-ar",
                AUDIO_SAMPLE_RATE_HZ,
                "-f",
                "wav",
            ])
            .arg(out),
        video,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_audio_presence_on_generated_clips() {
        let dir = tempfile::tempdir().unwrap();
        for (name, with_audio) in [("silent.mp4", false), ("tone.mp4", true)] {
            let path = dir.path().join(name);
            let mut cmd = Command::new(FFMPEG);
            cmd.args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1:size=64x48:rate=25",
            ]);
            if with_audio {
                cmd.args(["-f", "lavfi", "-i", "sine=frequency=440:duration=1"]);
            }
            cmd.args(["-pix_fmt", "yuv420p"]).arg(&path);
            assert!(cmd.status().unwrap().success());
            assert_eq!(has_audio_stream(&path).unwrap(), with_audio);
        }
    }
}
