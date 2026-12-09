//! Tier 2: exact raw component matrices over every frame of the candidate videos.
//!
//! - **Dense components** are dot products of unit vectors; `store` holds
//!   L2-normalized vectors and `models::embed` normalizes queries.
//! - **BM25 components** come from Lance FTS restricted to the candidates; a
//!   frame without a hit scores 0, which means "no match", not "not evaluated".
//! - **ASR components** are scored per segment and projected onto frames
//!   (`asr_projection`); dense ASR carries its coverage mask.
//!
//! The input frame order defines the matrix columns; this module never creates
//! or rewrites identity.

use std::collections::HashMap;

use super::asr_projection::{coverage, covered_frames, project, Span};
use super::{Component, ComponentKind, EventVectors, Matrix, ScoreError};
use crate::store::{
    sql_in_list, AsrRow, FrameRow, Hit, Store, ASR_TABLE, COL_CONTEXT, COL_TEXT, COL_VIDEO_ID,
    FRAMES_TABLE,
};

/// Canonical column order: by `video_id`, then `timestamp_ms`.
pub fn sort_frames(frames: &mut [FrameRow]) {
    frames.sort_by(|a, b| {
        a.video_id
            .cmp(&b.video_id)
            .then(a.timestamp_ms.cmp(&b.timestamp_ms))
    });
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `[events, items]` dot products; events without a query vector keep a zero row.
pub fn dense_scores(queries: &[Option<&[f32]>], vectors: &[&[f32]]) -> Matrix {
    let mut out = Matrix::zeros(queries.len(), vectors.len());
    for (e, query) in queries.iter().enumerate() {
        if let Some(query) = query {
            for (row_cell, vector) in out.row_mut(e).iter_mut().zip(vectors) {
                *row_cell = dot(query, vector);
            }
        }
    }
    out
}

/// `[events, frames]` max over each event's reference images; image-less events keep a zero row.
pub fn image_scores(images: &[&[Vec<f32>]], vectors: &[&[f32]]) -> Matrix {
    let mut out = Matrix::zeros(images.len(), vectors.len());
    for (e, exemplars) in images.iter().enumerate() {
        if exemplars.is_empty() {
            continue;
        }
        for (cell, vector) in out.row_mut(e).iter_mut().zip(vectors) {
            *cell = exemplars
                .iter()
                .map(|image| dot(image, vector))
                .fold(f32::NEG_INFINITY, f32::max);
        }
    }
    out
}

/// Scatter BM25 hits into a row indexed by id; ids without a hit score 0.
pub fn hits_to_row(hits: &[Hit], index: &HashMap<&str, usize>, len: usize) -> Vec<f32> {
    let mut row = vec![0.0; len];
    for hit in hits {
        if let Some(&position) = index.get(hit.id.as_str()) {
            row[position] = hit.score;
        }
    }
    row
}

/// Raw components for `events` over `frames` (already sorted, see module docs).
pub async fn build_components(
    store: &Store,
    events: &[EventVectors],
    frames: &[FrameRow],
    asr: &[AsrRow],
    candidates: &[String],
    asr_max_gap_ms: i64,
) -> Result<Vec<Component>, ScoreError> {
    let frame_count = frames.len();
    let filter = sql_in_list(COL_VIDEO_ID, candidates);
    let vis: Vec<&[f32]> = frames.iter().map(|f| f.vis.as_slice()).collect();
    let ctx: Vec<&[f32]> = frames.iter().map(|f| f.ctx_vec.as_slice()).collect();
    let visual_queries: Vec<Option<&[f32]>> =
        events.iter().map(|e| e.visual_text.as_deref()).collect();
    let text_queries: Vec<Option<&[f32]>> = events.iter().map(|e| e.text_vec.as_deref()).collect();

    let mut components = vec![
        Component {
            kind: ComponentKind::VisualDense,
            raw: dense_scores(&visual_queries, &vis),
            coverage: None,
        },
        Component {
            kind: ComponentKind::ContextDense,
            raw: dense_scores(&text_queries, &ctx),
            coverage: None,
        },
    ];

    // ASR projection is shared by the dense and BM25 ASR components.
    let frame_videos: Vec<String> = frames.iter().map(|f| f.video_id.clone()).collect();
    let frame_times: Vec<i64> = frames.iter().map(|f| f.timestamp_ms).collect();
    let spans: Vec<Span> = asr
        .iter()
        .map(|s| Span {
            video_id: &s.video_id,
            start_ms: s.start_ms,
            end_ms: s.end_ms,
        })
        .collect();
    let covered = covered_frames(&frame_videos, &frame_times, &spans, asr_max_gap_ms);

    if !asr.is_empty() {
        let segment_vectors: Vec<&[f32]> = asr.iter().map(|s| s.text_vec.as_slice()).collect();
        let segment_scores = dense_scores(&text_queries, &segment_vectors);
        components.push(Component {
            kind: ComponentKind::AsrDense,
            raw: project(&segment_scores, &covered, frame_count),
            coverage: Some(coverage(&covered, frame_count)),
        });
    }

    let frame_index: HashMap<&str, usize> = frames
        .iter()
        .enumerate()
        .map(|(i, f)| (f.frame_id.as_str(), i))
        .collect();
    let mut bm25_context = Matrix::zeros(events.len(), frame_count);
    for (e, event) in events.iter().enumerate() {
        if let Some(text) = &event.text {
            let hits = store
                .search_fts(FRAMES_TABLE, COL_CONTEXT, text, frame_count, Some(&filter))
                .await?;
            bm25_context
                .row_mut(e)
                .copy_from_slice(&hits_to_row(&hits, &frame_index, frame_count));
        }
    }
    components.push(Component {
        kind: ComponentKind::Bm25Context,
        raw: bm25_context,
        coverage: None,
    });

    if !asr.is_empty() {
        let segment_index: HashMap<&str, usize> = asr
            .iter()
            .enumerate()
            .map(|(i, s)| (s.segment_id.as_str(), i))
            .collect();
        let mut segment_scores = Matrix::zeros(events.len(), asr.len());
        for (e, event) in events.iter().enumerate() {
            if let Some(text) = &event.text {
                let hits = store
                    .search_fts(ASR_TABLE, COL_TEXT, text, asr.len(), Some(&filter))
                    .await?;
                segment_scores.row_mut(e).copy_from_slice(&hits_to_row(
                    &hits,
                    &segment_index,
                    asr.len(),
                ));
            }
        }
        // BM25 support is "score > 0", so no coverage mask (as in Python).
        components.push(Component {
            kind: ComponentKind::Bm25Asr,
            raw: project(&segment_scores, &covered, frame_count),
            coverage: None,
        });
    }

    if events.iter().any(|e| !e.images.is_empty()) {
        let images: Vec<&[Vec<f32>]> = events.iter().map(|e| e.images.as_slice()).collect();
        components.push(Component {
            kind: ComponentKind::VisualImage,
            raw: image_scores(&images, &vis),
            coverage: None,
        });
    }

    Ok(components)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(video: &str, ts: i64) -> FrameRow {
        FrameRow {
            frame_id: format!("{video}/{ts}"),
            video_id: video.into(),
            timestamp_ms: ts,
            image_path: String::new(),
            context: String::new(),
            vis: vec![],
            ctx_vec: vec![],
        }
    }

    #[test]
    fn frames_sort_by_video_then_time() {
        let mut frames = vec![frame("b", 0), frame("a", 2_000), frame("a", 1_000)];
        sort_frames(&mut frames);
        let ids: Vec<&str> = frames.iter().map(|f| f.frame_id.as_str()).collect();
        assert_eq!(ids, ["a/1000", "a/2000", "b/0"]);
    }

    #[test]
    fn dense_rows_without_query_stay_zero() {
        let frames: [&[f32]; 2] = [&[1.0, 0.0], &[0.6, 0.8]];
        let query: &[f32] = &[0.0, 1.0];
        let scores = dense_scores(&[Some(query), None], &frames);
        assert_eq!(scores.row(0), &[0.0, 0.8]);
        assert_eq!(scores.row(1), &[0.0, 0.0]);
    }

    #[test]
    fn image_scores_take_max_over_exemplars() {
        let frames: [&[f32]; 2] = [&[1.0, 0.0], &[0.0, 1.0]];
        let refs = [vec![vec![1.0_f32, 0.0], vec![0.0_f32, 1.0]], vec![]];
        let slices: Vec<&[Vec<f32>]> = refs.iter().map(Vec::as_slice).collect();
        let scores = image_scores(&slices, &frames);
        assert_eq!(scores.row(0), &[1.0, 1.0]);
        assert_eq!(scores.row(1), &[0.0, 0.0]);
    }

    #[test]
    fn bm25_misses_are_zero() {
        let index: HashMap<&str, usize> =
            [("a/0", 0), ("a/1", 1), ("a/2", 2)].into_iter().collect();
        let hits = [Hit {
            id: "a/2".into(),
            video_id: "a".into(),
            score: 3.5,
        }];
        assert_eq!(hits_to_row(&hits, &index, 3), vec![0.0, 0.0, 3.5]);
    }
}
