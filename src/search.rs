//! One multi-event search: embed events → tier-1 candidate videos → tier-2
//! component matrices over all candidate frames → calibration + fusion →
//! per-video chronological DP → ranked paths.
//!
//! Owns orchestration only. The algorithms live in `score/` and `decode/`.
//! Identity (`frame_id`, `timestamp_ms`) is copied from store rows into results
//! and never derived from positions.

use serde::{Deserialize, Serialize};

use crate::config::ModelsConfig;
use crate::decode::dp::{rank_paths, DecodeConfig, DecodeError, VideoInput};
use crate::models::embed::{embed_images, embed_texts};
use crate::models::http::{ModelError, ModelHttp};
use crate::score::asr_projection::DEFAULT_ASR_PROJECTION_MAX_GAP_MS;
use crate::score::fuse::{fuse, EventProfile, Fused, FusionConfig};
use crate::score::tier1::{candidate_videos, Tier1Config};
use crate::score::tier2::{build_components, sort_frames};
use crate::score::{ComponentKind, EventVectors, Matrix, ScoreError};
use crate::store::{FrameRow, Store, StoreConfig, StoreError};

/// Search parameters (`[search]` in `shi.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchConfig {
    /// Candidate-video selection.
    pub tier1: Tier1Config,
    /// Calibration and fusion.
    pub fusion: FusionConfig,
    /// DP decoding and path ranking.
    pub decode: DecodeConfig,
    /// See [`DEFAULT_ASR_PROJECTION_MAX_GAP_MS`].
    pub asr_projection_max_gap_ms: i64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            tier1: Tier1Config::default(),
            fusion: FusionConfig::default(),
            decode: DecodeConfig::default(),
            asr_projection_max_gap_ms: DEFAULT_ASR_PROJECTION_MAX_GAP_MS,
        }
    }
}

/// One event as the operator wrote it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EventQuery {
    /// Event description; `None` for an image-only event.
    pub text: Option<String>,
    /// JPEG bytes of reference images.
    pub images: Vec<Vec<u8>>,
}

/// Evidence of one candidate video (Plan 3 builds the Evidence Snapshot from this).
#[derive(Debug, Clone, PartialEq)]
pub struct VideoEvidence {
    /// The video.
    pub video_id: String,
    /// Frame ids in column order.
    pub frame_ids: Vec<String>,
    /// Timestamps in column order (ascending).
    pub timestamps_ms: Vec<i64>,
    /// `[event_count, frame_count]` fused `S`.
    pub fused: Matrix,
    /// Calibrated components, same shape (debug/UI).
    pub calibrated: Vec<(ComponentKind, Matrix)>,
}

/// One ranked path with its identity materialized.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SearchPath {
    /// The video.
    pub video_id: String,
    /// DP path score.
    pub score: f64,
    /// One frame id per event.
    pub frame_ids: Vec<String>,
    /// One timestamp per event (DRES submission coordinate with `video_id`).
    pub timestamps_ms: Vec<i64>,
}

impl SearchPath {
    /// Map a DP path's column positions back to `video`'s frame ids and timestamps.
    pub fn materialize(video: &VideoEvidence, path: &crate::decode::dp::Path) -> Self {
        Self {
            video_id: video.video_id.clone(),
            score: path.score,
            frame_ids: path
                .positions
                .iter()
                .map(|&p| video.frame_ids[p].clone())
                .collect(),
            timestamps_ms: path
                .positions
                .iter()
                .map(|&p| video.timestamps_ms[p])
                .collect(),
        }
    }
}

/// Everything a search produced.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SearchResult {
    /// Tier-1 candidate videos, best first.
    pub candidates: Vec<String>,
    /// Evidence per candidate video that has frames, sorted by `video_id`.
    pub videos: Vec<VideoEvidence>,
    /// Ranked paths.
    pub paths: Vec<SearchPath>,
}

/// Search failures.
#[derive(Debug, thiserror::Error)]
pub enum SearchError {
    /// No events were given.
    #[error("a search needs at least one event")]
    NoEvents,
    /// An event has neither text nor images.
    #[error("event {0} has neither text nor reference images")]
    EmptyEvent(usize),
    /// An embedding call failed.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// Scoring failed.
    #[error(transparent)]
    Score(#[from] ScoreError),
    /// Reading the store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// Decoding failed.
    #[error(transparent)]
    Decode(#[from] DecodeError),
}

/// Collapse whitespace; empty text becomes `None` (Python `normalize_event_texts`).
pub fn normalize_event_text(text: &str) -> Option<String> {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!normalized.is_empty()).then_some(normalized)
}

/// Embed event texts (SigLIP2 + BGE-M3, one batch each) and reference images.
pub async fn embed_events(
    http: &ModelHttp,
    models: &ModelsConfig,
    events: &[EventQuery],
) -> Result<Vec<EventVectors>, SearchError> {
    if events.is_empty() {
        return Err(SearchError::NoEvents);
    }
    let texts: Vec<Option<String>> = events
        .iter()
        .map(|e| e.text.as_deref().and_then(normalize_event_text))
        .collect();
    for (index, (event, text)) in events.iter().zip(&texts).enumerate() {
        if text.is_none() && event.images.is_empty() {
            return Err(SearchError::EmptyEvent(index));
        }
    }

    let present: Vec<String> = texts.iter().flatten().cloned().collect();
    let (visual, text_vecs) = if present.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        (
            embed_texts(http, &models.visual_embed, &present).await?,
            embed_texts(http, &models.text_embed, &present).await?,
        )
    };
    let mut visual = visual.into_iter();
    let mut text_vecs = text_vecs.into_iter();

    let mut out = Vec::with_capacity(events.len());
    for (event, text) in events.iter().zip(texts) {
        let images = if event.images.is_empty() {
            Vec::new()
        } else {
            embed_images(http, &models.visual_embed, &event.images).await?
        };
        let (visual_text, text_vec) = match text {
            Some(_) => (visual.next(), text_vecs.next()),
            None => (None, None),
        };
        out.push(EventVectors {
            text,
            visual_text,
            text_vec,
            images,
        });
    }
    Ok(out)
}

/// Search with already-embedded events (the testable core of [`search`]).
pub async fn search_vectors(
    store: &Store,
    events: &[EventVectors],
    cfg: &SearchConfig,
    store_cfg: &StoreConfig,
) -> Result<SearchResult, SearchError> {
    if events.is_empty() {
        return Err(SearchError::NoEvents);
    }

    let candidates = candidate_videos(store, events, &cfg.tier1, store_cfg).await?;
    if candidates.is_empty() {
        return Ok(SearchResult::default());
    }

    let mut frames = store.read_video_frames(&candidates).await?;
    sort_frames(&mut frames);
    if frames.is_empty() {
        return Ok(SearchResult {
            candidates,
            ..SearchResult::default()
        });
    }
    let asr = store.read_video_asr(&candidates).await?;

    let components = build_components(
        store,
        events,
        &frames,
        &asr,
        &candidates,
        cfg.asr_projection_max_gap_ms,
    )
    .await?;
    let profiles: Vec<EventProfile> = events
        .iter()
        .map(|e| EventProfile {
            text: e.text.clone(),
            has_images: !e.images.is_empty(),
        })
        .collect();
    let fused = fuse(&profiles, &components, &cfg.fusion)?;

    let videos = split_videos(&frames, &fused);
    let inputs: Vec<VideoInput> = videos
        .iter()
        .map(|v| VideoInput {
            scores: &v.fused,
            timestamps_ms: &v.timestamps_ms,
        })
        .collect();
    let ranked = rank_paths(&inputs, &cfg.decode)?;

    let paths = ranked
        .into_iter()
        .map(|row| SearchPath::materialize(&videos[row.video], &row.path))
        .collect();

    Ok(SearchResult {
        candidates,
        videos,
        paths,
    })
}

/// Embed `events`, then run [`search_vectors`].
pub async fn search(
    store: &Store,
    http: &ModelHttp,
    models: &ModelsConfig,
    events: &[EventQuery],
    cfg: &SearchConfig,
    store_cfg: &StoreConfig,
) -> Result<SearchResult, SearchError> {
    let vectors = embed_events(http, models, events).await?;
    search_vectors(store, &vectors, cfg, store_cfg).await
}

/// Split the pooled columns back into contiguous per-video blocks.
fn split_videos(frames: &[FrameRow], fused: &Fused) -> Vec<VideoEvidence> {
    let mut videos = Vec::new();
    let mut start = 0;
    while start < frames.len() {
        let video_id = &frames[start].video_id;
        let end = frames[start..]
            .iter()
            .position(|f| &f.video_id != video_id)
            .map_or(frames.len(), |offset| start + offset);
        let block = &frames[start..end];

        videos.push(VideoEvidence {
            video_id: video_id.clone(),
            frame_ids: block.iter().map(|f| f.frame_id.clone()).collect(),
            timestamps_ms: block.iter().map(|f| f.timestamp_ms).collect(),
            fused: fused.scores.col_range(start, end),
            calibrated: fused
                .calibrated
                .iter()
                .map(|(kind, c)| (*kind, c.scores.col_range(start, end)))
                .collect(),
        });
        start = end;
    }
    videos
}
