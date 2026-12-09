//! Tier 1: pick candidate videos before exact scoring.
//!
//! For every event and channel (visual ANN, FrameContext ANN and BM25, ASR ANN
//! and BM25, reference-image ANN) take the top `top_k` hits, turn them into a
//! video ranking, and merge all rankings with reciprocal rank fusion.
//! **PROPOSED** (spec §5.1): Python scored the full corpus. A video missed here
//! can only be recovered by revising the Query Hypothesis.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::{EventVectors, ScoreError};
use crate::store::{
    Hit, Store, StoreConfig, ASR_TABLE, COL_CONTEXT, COL_CTX_VEC, COL_TEXT, COL_TEXT_VEC, COL_VIS,
    FRAMES_TABLE,
};

/// Hits taken per (event, channel). **PROPOSED**, measured in step 5.
pub const DEFAULT_TIER1_TOP_K: usize = 100;
/// RRF constant `k` in `1 / (k + rank)`.
pub const DEFAULT_TIER1_RRF_K: f64 = 60.0;
/// Videos passed to tier 2. **PROPOSED**, measured in step 5.
pub const DEFAULT_MAX_CANDIDATE_VIDEOS: usize = 50;

/// Tier-1 parameters (`[search.tier1]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Tier1Config {
    /// See [`DEFAULT_TIER1_TOP_K`].
    pub top_k: usize,
    /// See [`DEFAULT_TIER1_RRF_K`].
    pub rrf_k: f64,
    /// See [`DEFAULT_MAX_CANDIDATE_VIDEOS`].
    pub max_candidate_videos: usize,
}

impl Default for Tier1Config {
    fn default() -> Self {
        Self {
            top_k: DEFAULT_TIER1_TOP_K,
            rrf_k: DEFAULT_TIER1_RRF_K,
            max_candidate_videos: DEFAULT_MAX_CANDIDATE_VIDEOS,
        }
    }
}

/// Videos in order of their best hit (each video once).
pub fn video_ranking(hits: &[Hit]) -> Vec<String> {
    let mut sorted: Vec<&Hit> = hits.iter().collect();
    sorted.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut seen = HashSet::new();
    sorted
        .into_iter()
        .filter(|hit| seen.insert(hit.video_id.as_str()))
        .map(|hit| hit.video_id.clone())
        .collect()
}

/// Reciprocal rank fusion (1-based ranks); ties are broken by `video_id`.
pub fn rrf_merge(rankings: &[Vec<String>], rrf_k: f64, max_videos: usize) -> Vec<String> {
    let mut scores: HashMap<&str, f64> = HashMap::new();
    for ranking in rankings {
        for (index, video) in ranking.iter().enumerate() {
            let rank = (index + 1) as f64;
            *scores.entry(video.as_str()).or_default() += 1.0 / (rrf_k + rank);
        }
    }
    let mut merged: Vec<(&str, f64)> = scores.into_iter().collect();
    merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    merged
        .into_iter()
        .take(max_videos)
        .map(|(video, _)| video.to_string())
        .collect()
}

/// Candidate videos for `events`; ASR channels are skipped when the collection has no ASR.
pub async fn candidate_videos(
    store: &Store,
    events: &[EventVectors],
    cfg: &Tier1Config,
    store_cfg: &StoreConfig,
) -> Result<Vec<String>, ScoreError> {
    let has_asr = store.count_rows(ASR_TABLE).await? > 0;
    let mut rankings: Vec<Vec<String>> = Vec::new();

    for event in events {
        if let Some(vector) = &event.visual_text {
            let hits = store
                .search_vector(FRAMES_TABLE, COL_VIS, vector, cfg.top_k, None, store_cfg)
                .await?;
            rankings.push(video_ranking(&hits));
        }
        if let Some(vector) = &event.text_vec {
            let hits = store
                .search_vector(
                    FRAMES_TABLE,
                    COL_CTX_VEC,
                    vector,
                    cfg.top_k,
                    None,
                    store_cfg,
                )
                .await?;
            rankings.push(video_ranking(&hits));
            if has_asr {
                let hits = store
                    .search_vector(ASR_TABLE, COL_TEXT_VEC, vector, cfg.top_k, None, store_cfg)
                    .await?;
                rankings.push(video_ranking(&hits));
            }
        }
        if let Some(text) = &event.text {
            let hits = store
                .search_fts(FRAMES_TABLE, COL_CONTEXT, text, cfg.top_k, None)
                .await?;
            rankings.push(video_ranking(&hits));
            if has_asr {
                let hits = store
                    .search_fts(ASR_TABLE, COL_TEXT, text, cfg.top_k, None)
                    .await?;
                rankings.push(video_ranking(&hits));
            }
        }
        for image in &event.images {
            let hits = store
                .search_vector(FRAMES_TABLE, COL_VIS, image, cfg.top_k, None, store_cfg)
                .await?;
            rankings.push(video_ranking(&hits));
        }
    }

    Ok(rrf_merge(&rankings, cfg.rrf_k, cfg.max_candidate_videos))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(id: &str, video: &str, score: f32) -> Hit {
        Hit {
            id: id.into(),
            video_id: video.into(),
            score,
        }
    }

    #[test]
    fn ranking_sorts_by_score_and_dedups_videos() {
        let hits = [
            hit("a/1", "a", 0.2),
            hit("b/1", "b", 0.9),
            hit("a/2", "a", 0.5),
        ];
        assert_eq!(video_ranking(&hits), vec!["b", "a"]);
    }

    #[test]
    fn rrf_sums_reciprocal_ranks() {
        // b: 1/62 + 1/61 > a: 1/61 > c: 1/62.
        let rankings = vec![
            vec!["a".to_string(), "b".into()],
            vec!["b".into(), "c".into()],
        ];
        assert_eq!(rrf_merge(&rankings, DEFAULT_TIER1_RRF_K, 2), vec!["b", "a"]);
        assert_eq!(
            rrf_merge(&rankings, DEFAULT_TIER1_RRF_K, 10),
            vec!["b", "a", "c"]
        );
    }

    #[test]
    fn rrf_ties_break_by_video_id() {
        let rankings = vec![vec!["z".to_string()], vec!["y".to_string()]];
        assert_eq!(
            rrf_merge(&rankings, DEFAULT_TIER1_RRF_K, 10),
            vec!["y", "z"]
        );
    }
}
