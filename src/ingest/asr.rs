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
pub fn to_asr_records(
    video_id: &str,
    chunk_start_ms: i64,
    segments: &[TranscriptSegment],
) -> Vec<AsrRecord> {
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

async fn transcribe_video(
    http: &ModelHttp,
    endpoint: &Endpoint,
    video: &VideoRecord,
    chunk_ms: i64,
) -> Result<Vec<AsrRecord>> {
    let probe_path = video.path.clone();
    if !blocking(move || has_audio_stream(&probe_path)).await? {
        return Ok(Vec::new());
    }

    let mut records = Vec::new();
    for start_ms in chunk_starts(video.duration_ms, chunk_ms) {
        let chunk = tempfile::Builder::new()
            .suffix(WAV_SUFFIX)
            .tempfile()
            .map_err(io_err(&video.path))?;
        let (source, target) = (video.path.clone(), chunk.path().to_path_buf());
        blocking(move || extract_wav_chunk(&source, start_ms, chunk_ms, &target)).await?;

        let wav = tokio::fs::read(chunk.path())
            .await
            .map_err(io_err(chunk.path()))?;
        let segments = transcribe_wav(http, endpoint, wav).await?;
        records.extend(to_asr_records(&video.video_id, start_ms, &segments));
    }
    Ok(records)
}

/// ASR step over all videos in `raw/videos.jsonl` not yet in `raw/asr_done.jsonl`.
pub async fn run(config: &Config, paths: &CollectionPaths, http: &ModelHttp) -> Result<()> {
    let videos = dedup_last_by_key(read_jsonl::<VideoRecord>(&paths.raw(VIDEOS_FILE))?, |v| {
        v.video_id.clone()
    });
    let done: HashSet<String> = read_jsonl::<DoneRecord>(&paths.raw(ASR_DONE_FILE))?
        .into_iter()
        .map(|d| d.video_id)
        .collect();
    let pending: Vec<VideoRecord> = videos
        .into_iter()
        .filter(|v| !done.contains(&v.video_id))
        .collect();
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
                done_out.append(&DoneRecord {
                    video_id,
                    item_count: records.len(),
                })?;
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
            TranscriptSegment {
                start_ms: 0,
                end_ms: 1_500,
                text: "hello".into(),
            },
            TranscriptSegment {
                start_ms: 1_500,
                end_ms: 2_000,
                text: "".into(),
            },
        ];
        let records = to_asr_records("v1", 600_000, &segs);
        assert_eq!(
            records,
            vec![AsrRecord {
                segment_id: "v1/600000-601500".into(),
                video_id: "v1".into(),
                start_ms: 600_000,
                end_ms: 601_500,
                text: "hello".into(),
            }]
        );
    }
}
