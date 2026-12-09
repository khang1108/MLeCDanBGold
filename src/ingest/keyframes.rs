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
        let video_id = video_id_from_path(&path).ok_or_else(|| {
            IngestError::Input(format!("non-UTF-8 file name: {}", path.display()))
        })?;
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
            .args([
                "-vf",
                &select_filter(interval_ms),
                "-fps_mode",
                "vfr",
                "-q:v",
                JPEG_QSCALE,
            ])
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
            detail: format!(
                "{} images but {} showinfo timestamps",
                files.len(),
                stamps.len()
            ),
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
fn process_video(
    video_id: &str,
    path: &Path,
    out_dir: &Path,
    interval_ms: u64,
) -> Result<(VideoRecord, Vec<FrameRecord>)> {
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
    let video = VideoRecord {
        video_id: video_id.to_string(),
        path: path.to_path_buf(),
        duration_ms,
    };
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
    let pending: Vec<(String, PathBuf)> = videos
        .into_iter()
        .filter(|(id, _)| !done.contains(id))
        .collect();
    tracing::info!(
        pending = pending.len(),
        done = done.len(),
        "keyframe extraction"
    );

    let interval_ms = config.ingest.keyframe_interval_ms;
    let mut videos_out = JsonlWriter::open_append(&paths.raw(VIDEOS_FILE))?;
    let mut frames_out = JsonlWriter::open_append(&paths.raw(FRAMES_FILE))?;
    let mut done_out = JsonlWriter::open_append(&paths.raw(KEYFRAMES_DONE_FILE))?;

    let mut results = stream::iter(pending)
        .map(|(video_id, path)| {
            let out_dir = paths.keyframes_dir().join(&video_id);
            async move {
                let id = video_id.clone();
                (
                    id,
                    blocking(move || process_video(&video_id, &path, &out_dir, interval_ms)).await,
                )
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
                done_out.append(&DoneRecord {
                    video_id,
                    item_count: frames.len(),
                })?;
                done_out.flush()?;
            }
            Err(error) => {
                tracing::error!(%video_id, %error, "keyframe extraction failed; video stays pending")
            }
        }
    }

    record_step(
        &paths.manifest(),
        STEP,
        json!({ "interval_ms": interval_ms }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPECTED_TIMESTAMPS_MS: [i64; 3] = [0, 1_000, 2_020];
    const FILTER_INTERVAL_MS: u64 = 1_500;
    const IMAGE_TIMESTAMP_MS: i64 = 2_000;

    const SHOWINFO_SAMPLE: &str = "\
[Parsed_showinfo_1 @ 0x55d0] config in time_base: 1/12800, frame_rate: 25/1
[Parsed_showinfo_1 @ 0x55d0] n:   0 pts:      0 pts_time:0       duration:    512 fmt:yuv420p
[Parsed_showinfo_1 @ 0x55d0]   color_range:unknown color_space:unknown
[Parsed_showinfo_1 @ 0x55d0] n:   1 pts:  12800 pts_time:1       duration:    512 fmt:yuv420p
[Parsed_showinfo_1 @ 0x55d0] n:   2 pts:  25856 pts_time:2.02    duration:    512 fmt:yuv420p
";

    #[test]
    fn parses_pts_time_lines_only() {
        assert_eq!(
            parse_showinfo_timestamps(SHOWINFO_SAMPLE),
            EXPECTED_TIMESTAMPS_MS
        );
    }

    #[test]
    fn select_filter_uses_interval_in_seconds() {
        assert_eq!(
            select_filter(FILTER_INTERVAL_MS),
            "select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,1.5)',showinfo"
        );
    }

    #[test]
    fn image_path_is_relative_to_collection() {
        assert_eq!(
            relative_image_path("v1", IMAGE_TIMESTAMP_MS),
            "keyframes/v1/2000.jpg"
        );
    }
}
