//! Projection of timestamped ASR segments onto candidate keyframes.
//!
//! Port of `SegmentProjectedASRIndex` (interval mode) and
//! `SegmentFrameProjector` from the Python reference. A segment `[start, end)`
//! covers every frame of its video inside the interval. If none is inside, it
//! covers the single frame nearest to its midpoint, but only when that frame is
//! within `max_gap_ms`. A frame's projected score is the maximum over the
//! segments covering it. Uncovered frames score 0 and are reported by the
//! coverage mask, so fusion treats them as "not evaluated" rather than "no
//! match". ASR stays timeline evidence: speech near a frame does not describe it.

use std::collections::HashMap;

use super::Matrix;

/// Furthest a segment midpoint may be from its fallback frame.
pub const DEFAULT_ASR_PROJECTION_MAX_GAP_MS: i64 = 5_000;

/// Floor-division divisor that turns `start + end` into the midpoint.
const MIDPOINT_DIVISOR: i64 = 2;

/// Time span of one ASR segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span<'a> {
    /// Video the segment belongs to.
    pub video_id: &'a str,
    /// Inclusive start.
    pub start_ms: i64,
    /// Exclusive end.
    pub end_ms: i64,
}

/// Frame positions (indices into `frame_videos`) covered by each span.
///
/// A span with `end_ms <= start_ms` or a negative start covers nothing (Python
/// raised here; one bad segment must not abort a search).
pub fn covered_frames(
    frame_videos: &[String],
    frame_times: &[i64],
    spans: &[Span],
    max_gap_ms: i64,
) -> Vec<Vec<usize>> {
    let mut by_video: HashMap<&str, Vec<usize>> = HashMap::new();
    for (position, video_id) in frame_videos.iter().enumerate() {
        by_video
            .entry(video_id.as_str())
            .or_default()
            .push(position);
    }

    spans
        .iter()
        .map(|span| {
            if span.start_ms < 0 || span.end_ms <= span.start_ms {
                return Vec::new();
            }
            let Some(positions) = by_video.get(span.video_id) else {
                return Vec::new();
            };

            let inside: Vec<usize> = positions
                .iter()
                .copied()
                .filter(|&p| (span.start_ms..span.end_ms).contains(&frame_times[p]))
                .collect();
            if !inside.is_empty() {
                return inside;
            }
            nearest_to_midpoint(positions, frame_times, span, max_gap_ms)
                .into_iter()
                .collect()
        })
        .collect()
}

/// Nearest frame to the midpoint; ties go to the earlier timestamp, then the lower position.
fn nearest_to_midpoint(
    positions: &[usize],
    frame_times: &[i64],
    span: &Span,
    max_gap_ms: i64,
) -> Option<usize> {
    let midpoint = (span.start_ms + span.end_ms).div_euclid(MIDPOINT_DIVISOR);
    let best = positions
        .iter()
        .copied()
        .min_by_key(|&p| ((frame_times[p] - midpoint).abs(), frame_times[p], p))?;
    ((frame_times[best] - midpoint).abs() <= max_gap_ms).then_some(best)
}

/// Per-frame flag: covered by at least one segment.
pub fn coverage(covered: &[Vec<usize>], frame_count: usize) -> Vec<bool> {
    let mut mask = vec![false; frame_count];
    for &position in covered.iter().flatten() {
        mask[position] = true;
    }
    mask
}

/// Project `[event_count, segment_count]` scores to `[event_count, frame_count]`
/// by taking the max over covering segments; uncovered frames score 0.
pub fn project(segment_scores: &Matrix, covered: &[Vec<usize>], frame_count: usize) -> Matrix {
    let events = segment_scores.rows();
    let mut out = Matrix::filled(events, frame_count, f32::NEG_INFINITY);

    for (segment, positions) in covered.iter().enumerate() {
        for e in 0..events {
            let score = segment_scores.get(e, segment);
            let row = out.row_mut(e);
            for &p in positions {
                if score > row[p] {
                    row[p] = score;
                }
            }
        }
    }

    for e in 0..events {
        for cell in out.row_mut(e) {
            if *cell == f32::NEG_INFINITY {
                *cell = 0.0;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_close, bools, i64s, load, matrix};

    #[test]
    fn projection_matches_python_reference() {
        let fx = load("asr_projection.json");
        let frame_videos: Vec<String> = fx["frame_videos"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let frame_times = i64s(&fx["frame_times"]);
        let segments = fx["segments"].as_array().unwrap();
        let spans: Vec<Span> = segments
            .iter()
            .map(|s| Span {
                video_id: s["video_id"].as_str().unwrap(),
                start_ms: s["start_ms"].as_i64().unwrap(),
                end_ms: s["end_ms"].as_i64().unwrap(),
            })
            .collect();

        let covered = covered_frames(
            &frame_videos,
            &frame_times,
            &spans,
            fx["max_gap_ms"].as_i64().unwrap(),
        );

        let expected_covered: Vec<Vec<usize>> = fx["covered"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| i64s(c).into_iter().map(|p| p as usize).collect())
            .collect();
        assert_eq!(covered, expected_covered);
        assert_eq!(
            coverage(&covered, frame_videos.len()),
            bools(&fx["coverage"])
        );

        let projected = project(&matrix(&fx["segment_scores"]), &covered, frame_videos.len());
        let expected = matrix(&fx["scores"]);
        for e in 0..expected.rows() {
            assert_close(projected.row(e), expected.row(e), &format!("event {e}"));
        }
    }

    #[test]
    fn empty_or_inverted_segment_covers_nothing() {
        let videos = vec!["v".to_string(); 2];
        let times = [0, 1_000];
        let spans = [Span {
            video_id: "v",
            start_ms: 500,
            end_ms: 500,
        }];
        assert_eq!(
            covered_frames(&videos, &times, &spans, DEFAULT_ASR_PROJECTION_MAX_GAP_MS),
            vec![Vec::<usize>::new()]
        );
    }
}
