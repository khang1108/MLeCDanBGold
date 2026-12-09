//! FrameContext step: one VLM chat call per keyframe → `raw/captions.jsonl` (spec §4.4).
//!
//! The returned description *is* FrameContext; there is no OCR/Object fusion.
//! A frame whose request fails is not written, so it stays "not evaluated" and
//! is retried on the next run. An empty description is written as-is
//! (evaluated, nothing described).

use std::collections::HashSet;
use std::path::Path;

use futures::{stream, StreamExt};
use serde_json::json;

use super::jsonl::{read_jsonl, JsonlWriter};
use super::manifest::record_step;
use super::records::{dedup_last_by_key, CaptionRecord, FrameRecord};
use super::{io_err, Result};
use crate::config::{Config, Endpoint};
use crate::constants::{CAPTIONS_FILE, FRAMES_FILE};
use crate::models::chat::caption;
use crate::models::http::ModelHttp;
use crate::paths::CollectionPaths;

/// Flush and log progress every this many written captions.
const FLUSH_EVERY: usize = 256;
/// Manifest step name.
const STEP: &str = "caption";

/// Frames without a caption record yet, in input order.
pub fn pending_captions(frames: &[FrameRecord], done: &HashSet<String>) -> Vec<FrameRecord> {
    frames
        .iter()
        .filter(|f| !done.contains(&f.frame_id))
        .cloned()
        .collect()
}

async fn caption_frame(
    http: &ModelHttp,
    endpoint: &Endpoint,
    prompt: &str,
    max_tokens: u32,
    root: &Path,
    frame: &FrameRecord,
) -> Result<String> {
    let image = root.join(&frame.image_path);
    let jpeg = tokio::fs::read(&image).await.map_err(io_err(&image))?;
    Ok(caption(http, endpoint, prompt, &jpeg, max_tokens).await?)
}

/// Caption every keyframe that has no FrameContext yet.
pub async fn run(config: &Config, paths: &CollectionPaths, http: &ModelHttp) -> Result<()> {
    let frames = dedup_last_by_key(read_jsonl::<FrameRecord>(&paths.raw(FRAMES_FILE))?, |f| {
        f.frame_id.clone()
    });
    let done: HashSet<String> = read_jsonl::<CaptionRecord>(&paths.raw(CAPTIONS_FILE))?
        .into_iter()
        .map(|c| c.frame_id)
        .collect();
    let pending = pending_captions(&frames, &done);
    tracing::info!(pending = pending.len(), done = done.len(), "captioning");

    let endpoint = config.models.caption.clone();
    let prompt = config.ingest.caption_prompt.clone();
    let max_tokens = config.ingest.caption_max_tokens;
    let root = paths.root.clone();
    let mut out = JsonlWriter::open_append(&paths.raw(CAPTIONS_FILE))?;

    let mut results = stream::iter(pending)
        .map(|frame| {
            let (http, endpoint, prompt, root) =
                (http.clone(), endpoint.clone(), prompt.clone(), root.clone());
            async move {
                let result =
                    caption_frame(&http, &endpoint, &prompt, max_tokens, &root, &frame).await;
                (frame.frame_id, result)
            }
        })
        .buffer_unordered(config.ingest.caption_concurrency);

    let mut written = 0;
    while let Some((frame_id, result)) = results.next().await {
        match result {
            Ok(text) => {
                out.append(&CaptionRecord { frame_id, text })?;
                written += 1;
                if written % FLUSH_EVERY == 0 {
                    out.flush()?;
                    tracing::info!(written, "captions written");
                }
            }
            Err(error) => tracing::warn!(%frame_id, %error, "caption failed; frame stays pending"),
        }
    }
    out.flush()?;

    record_step(
        &paths.manifest(),
        STEP,
        json!({ "model": endpoint.model, "endpoint": endpoint.base_url, "prompt": prompt, "max_tokens": max_tokens }),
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
    fn pending_excludes_already_captioned_frames() {
        let frames = vec![frame("v/0"), frame("v/1000"), frame("v/2000")];
        let done: HashSet<String> = ["v/1000".to_string()].into_iter().collect();
        let ids: Vec<String> = pending_captions(&frames, &done)
            .into_iter()
            .map(|f| f.frame_id)
            .collect();
        assert_eq!(ids, vec!["v/0", "v/2000"]);
    }
}
