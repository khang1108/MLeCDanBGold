//! Embedding step: raw JSONL → embeddings endpoints → Lance tables (spec §4.5).
//!
//! Frames need FrameContext: a frame without a caption is "not evaluated" and is
//! skipped (logged), never embedded with an empty context. Resume works by
//! reading ids already in Lance. Batches are embedded concurrently but written
//! to Lance sequentially.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use futures::{stream, StreamExt};
use serde_json::json;

use super::jsonl::read_jsonl;
use super::manifest::record_step;
use super::records::{dedup_last_by_key, AsrRecord, CaptionRecord, FrameRecord};
use super::{io_err, Result};
use crate::config::{Config, ModelsConfig};
use crate::constants::{ASR_FILE, CAPTIONS_FILE, FRAMES_FILE};
use crate::models::embed::{embed_images, embed_texts};
use crate::models::http::ModelHttp;
use crate::paths::CollectionPaths;
use crate::store::{AsrRow, FrameRow, Store, ASR_TABLE, FRAMES_TABLE};

/// Manifest step name.
const STEP: &str = "embed";

/// Frames with a caption that are not yet stored, paired with their caption;
/// also returns how many frames were skipped for lacking a caption.
pub fn pending_frames(
    frames: &[FrameRecord],
    captions: &HashMap<String, String>,
    stored: &HashSet<String>,
) -> (Vec<(FrameRecord, String)>, usize) {
    let mut pending = Vec::new();
    let mut missing_caption = 0;
    for frame in frames.iter().filter(|f| !stored.contains(&f.frame_id)) {
        match captions.get(&frame.frame_id) {
            Some(text) => pending.push((frame.clone(), text.clone())),
            None => missing_caption += 1,
        }
    }
    (pending, missing_caption)
}

/// Segments with non-blank text that are not yet stored.
pub fn pending_segments(segments: &[AsrRecord], stored: &HashSet<String>) -> Vec<AsrRecord> {
    segments
        .iter()
        .filter(|s| !stored.contains(&s.segment_id) && !s.text.trim().is_empty())
        .cloned()
        .collect()
}

async fn embed_frame_batch(
    http: ModelHttp,
    models: ModelsConfig,
    root: PathBuf,
    batch: Vec<(FrameRecord, String)>,
) -> Result<Vec<FrameRow>> {
    let mut jpegs = Vec::with_capacity(batch.len());
    for (frame, _) in &batch {
        let image = root.join(&frame.image_path);
        jpegs.push(tokio::fs::read(&image).await.map_err(io_err(&image))?);
    }
    let texts: Vec<String> = batch.iter().map(|(_, text)| text.clone()).collect();

    let vis = embed_images(&http, &models.visual_embed, &jpegs).await?;
    let ctx = embed_texts(&http, &models.text_embed, &texts).await?;

    Ok(batch
        .into_iter()
        .zip(vis)
        .zip(ctx)
        .map(|(((frame, context), vis), ctx_vec)| FrameRow {
            frame_id: frame.frame_id,
            video_id: frame.video_id,
            timestamp_ms: frame.timestamp_ms,
            image_path: frame.image_path,
            context,
            vis,
            ctx_vec,
        })
        .collect())
}

async fn embed_segment_batch(
    http: ModelHttp,
    models: ModelsConfig,
    batch: Vec<AsrRecord>,
) -> Result<Vec<AsrRow>> {
    let texts: Vec<String> = batch.iter().map(|s| s.text.clone()).collect();
    let vectors = embed_texts(&http, &models.text_embed, &texts).await?;
    Ok(batch
        .into_iter()
        .zip(vectors)
        .map(|(s, text_vec)| AsrRow {
            segment_id: s.segment_id,
            video_id: s.video_id,
            start_ms: s.start_ms,
            end_ms: s.end_ms,
            text: s.text,
            text_vec,
        })
        .collect())
}

/// Embed all captioned frames and all ASR segments not yet in Lance.
pub async fn run(
    config: &Config,
    paths: &CollectionPaths,
    http: &ModelHttp,
    store: &Store,
) -> Result<()> {
    let batch_size = config.ingest.embed_batch_size;
    let concurrency = config.ingest.embed_concurrency;

    // Frames.
    let frames = dedup_last_by_key(read_jsonl::<FrameRecord>(&paths.raw(FRAMES_FILE))?, |f| {
        f.frame_id.clone()
    });
    let captions: HashMap<String, String> = read_jsonl::<CaptionRecord>(&paths.raw(CAPTIONS_FILE))?
        .into_iter()
        .map(|c| (c.frame_id, c.text))
        .collect();
    let stored = store.existing_ids(FRAMES_TABLE).await?;
    let (pending, missing_caption) = pending_frames(&frames, &captions, &stored);
    if missing_caption > 0 {
        tracing::warn!(
            missing_caption,
            "frames without FrameContext skipped (not evaluated); run caption first"
        );
    }
    tracing::info!(
        pending = pending.len(),
        stored = stored.len(),
        "embedding frames"
    );

    let batches: Vec<Vec<(FrameRecord, String)>> =
        pending.chunks(batch_size).map(<[_]>::to_vec).collect();
    let mut results = stream::iter(batches)
        .map(|batch| {
            embed_frame_batch(
                http.clone(),
                config.models.clone(),
                paths.root.clone(),
                batch,
            )
        })
        .buffer_unordered(concurrency);
    while let Some(result) = results.next().await {
        match result {
            Ok(rows) => store.add_frames(&rows).await?,
            Err(error) => {
                tracing::warn!(%error, "frame embedding batch failed; frames stay pending")
            }
        }
    }

    // ASR segments.
    let segments = dedup_last_by_key(read_jsonl::<AsrRecord>(&paths.raw(ASR_FILE))?, |s| {
        s.segment_id.clone()
    });
    let stored = store.existing_ids(ASR_TABLE).await?;
    let pending = pending_segments(&segments, &stored);
    tracing::info!(
        pending = pending.len(),
        stored = stored.len(),
        "embedding ASR segments"
    );

    let batches: Vec<Vec<AsrRecord>> = pending.chunks(batch_size).map(<[_]>::to_vec).collect();
    let mut results = stream::iter(batches)
        .map(|batch| embed_segment_batch(http.clone(), config.models.clone(), batch))
        .buffer_unordered(concurrency);
    while let Some(result) = results.next().await {
        match result {
            Ok(rows) => store.add_asr(&rows).await?,
            Err(error) => {
                tracing::warn!(%error, "ASR embedding batch failed; segments stay pending")
            }
        }
    }

    record_step(
        &paths.manifest(),
        STEP,
        json!({
            "visual_model": config.models.visual_embed.model,
            "visual_endpoint": config.models.visual_embed.base_url,
            "text_model": config.models.text_embed.model,
            "text_endpoint": config.models.text_embed.base_url,
            "batch_size": batch_size,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(id: &str) -> FrameRecord {
        FrameRecord {
            frame_id: id.into(),
            video_id: "v".into(),
            timestamp_ms: 0,
            image_path: String::new(),
        }
    }

    #[test]
    fn frames_need_a_caption_and_must_not_be_stored_yet() {
        let frames = vec![frame("v/0"), frame("v/1000"), frame("v/2000")];
        let captions: HashMap<String, String> = [
            ("v/0".to_string(), "a".to_string()),
            ("v/1000".to_string(), "b".to_string()),
        ]
        .into_iter()
        .collect();
        let stored: HashSet<String> = ["v/0".to_string()].into_iter().collect();

        let (pending, missing_caption) = pending_frames(&frames, &captions, &stored);
        let ids: Vec<&str> = pending.iter().map(|(f, _)| f.frame_id.as_str()).collect();
        assert_eq!(ids, vec!["v/1000"]);
        assert_eq!(pending[0].1, "b");
        assert_eq!(missing_caption, 1);
    }

    #[test]
    fn segments_skip_stored_and_blank_text() {
        let seg = |id: &str, text: &str| AsrRecord {
            segment_id: id.into(),
            video_id: "v".into(),
            start_ms: 0,
            end_ms: 1,
            text: text.into(),
        };
        let segs = vec![seg("v/0-1", "hi"), seg("v/1-2", "  "), seg("v/2-3", "yo")];
        let stored: HashSet<String> = ["v/0-1".to_string()].into_iter().collect();
        let ids: Vec<String> = pending_segments(&segs, &stored)
            .into_iter()
            .map(|s| s.segment_id)
            .collect();
        assert_eq!(ids, vec!["v/2-3"]);
    }
}
