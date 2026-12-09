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
