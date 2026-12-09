//! Static chronological DP: one frame per event, strictly increasing in time,
//! maximizing `Σ_e S[e, f_e] − λ Σ_{e>0} (t_{f_e} − t_{f_{e−1}})`.
//!
//! Port of `hcmai/temporal/dp.py`: `align_video`, `align_video_conditioned`
//! and `rank_paths`. The optional score-cluster diversification
//! (`cluster_delta`, default 0 = off) is not ported. Owns numbers only: no
//! identity, no I/O. Paths are column positions into the scores they were
//! decoded from; callers map positions back to `frame_id`/`timestamp_ms`.
//!
//! Tie rules follow numpy: a forward predecessor tie takes the **latest**
//! frame, a backward successor tie the **earliest**. Endpoints with equal
//! scores are taken in ascending position order (numpy's unstable argsort
//! left this unspecified).

use serde::{Deserialize, Serialize};

use crate::score::Matrix;

/// Time-gap penalty λ per millisecond between consecutive events.
pub const DEFAULT_LAMBDA_GAP_PER_MS: f64 = 1e-5;
/// Exponent applied to clipped scores (1.0 = scores used as-is).
pub const DEFAULT_EVENT_POWER: f64 = 1.0;
/// Ranked paths returned by a search.
pub const DEFAULT_TOP_PATHS: usize = 20;
/// Alternative paths one video may contribute.
pub const DEFAULT_PATHS_PER_VIDEO: usize = 1;
/// Minimum distance between the final events of two paths of one video.
pub const DEFAULT_PATH_MIN_SEPARATION_MS: i64 = 0;

/// `event_power` value that leaves scores untouched (no clipping, no power).
const IDENTITY_POWER: f64 = 1.0;

/// Decoder parameters (`[search.decode]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DecodeConfig {
    /// See [`DEFAULT_LAMBDA_GAP_PER_MS`].
    pub lambda_gap_per_ms: f64,
    /// See [`DEFAULT_EVENT_POWER`].
    pub event_power: f64,
    /// See [`DEFAULT_TOP_PATHS`].
    pub top_paths: usize,
    /// See [`DEFAULT_PATHS_PER_VIDEO`].
    pub paths_per_video: usize,
    /// See [`DEFAULT_PATH_MIN_SEPARATION_MS`].
    pub path_min_separation_ms: i64,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            lambda_gap_per_ms: DEFAULT_LAMBDA_GAP_PER_MS,
            event_power: DEFAULT_EVENT_POWER,
            top_paths: DEFAULT_TOP_PATHS,
            paths_per_video: DEFAULT_PATHS_PER_VIDEO,
            path_min_separation_ms: DEFAULT_PATH_MIN_SEPARATION_MS,
        }
    }
}

/// Invalid decoder input.
#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    /// The focused event index is not a row of the score matrix.
    #[error("focus event {focus} out of range for {events} events")]
    FocusOutOfRange {
        /// Requested event.
        focus: usize,
        /// Event count.
        events: usize,
    },
    /// The admissibility mask does not have one cell per score.
    #[error("allowed mask has {actual} cells, expected {expected}")]
    MaskShape {
        /// Mask length.
        actual: usize,
        /// `event_count × frame_count`.
        expected: usize,
    },
    /// One timestamp per frame column is required.
    #[error("{timestamps} timestamps for {frames} frames")]
    TimestampCount {
        /// Timestamps given.
        timestamps: usize,
        /// Frame columns.
        frames: usize,
    },
}

/// One chronological path: a column position per event.
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    /// Strictly increasing column positions, one per event.
    pub positions: Vec<usize>,
    /// Path score (sum of event scores minus the gap penalty).
    pub score: f64,
}

/// A best complete path constrained to pass through one focus frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ConditionedPath {
    /// The path.
    pub path: Path,
    /// Column position of the focused event.
    pub focus_position: usize,
    /// Timestamp of that column.
    pub focus_timestamp_ms: i64,
}

/// One video's scores for ranking.
#[derive(Debug, Clone, Copy)]
pub struct VideoInput<'a> {
    /// `[event_count, frame_count]` fused scores.
    pub scores: &'a Matrix,
    /// One timestamp per column, ascending.
    pub timestamps_ms: &'a [i64],
}

/// A ranked path and the index of its video in the input slice.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedPath {
    /// Index into the `videos` slice given to [`rank_paths`].
    pub video: usize,
    /// The path.
    pub path: Path,
}

/// Best `paths` chronological paths of one video, final events at least
/// `min_separation_ms` apart.
pub fn align(
    scores: &Matrix,
    timestamps_ms: &[i64],
    allowed: Option<&[bool]>,
    cfg: &DecodeConfig,
    paths: usize,
    min_separation_ms: i64,
) -> Result<Vec<Path>, DecodeError> {
    check_timestamps(scores, timestamps_ms)?;
    let Some(rows) = prepare(scores, allowed, cfg.event_power)? else {
        return Ok(Vec::new());
    };
    let events = rows.len();
    let weighted_time = weighted_time(timestamps_ms, cfg.lambda_gap_per_ms);

    let mut current = rows[0].clone();
    let mut back = vec![vec![0_usize; scores.cols()]; events];
    for e in 1..events {
        let (value, predecessor) = forward_step(&current, &rows[e], &weighted_time);
        current = value;
        back[e] = predecessor;
    }

    let mut results = Vec::new();
    let mut accepted: Vec<i64> = Vec::new();
    for endpoint in descending_order(&current) {
        if results.len() >= paths || !current[endpoint].is_finite() {
            break;
        }
        let timestamp = timestamps_ms[endpoint];
        if is_too_close(timestamp, &accepted, min_separation_ms) {
            continue;
        }
        accepted.push(timestamp);

        // Walk back one stored predecessor per earlier event.
        let mut positions = vec![endpoint];
        let mut position = endpoint;
        for e in (1..events).rev() {
            position = back[e][position];
            positions.push(position);
        }
        positions.reverse();
        results.push(Path {
            positions,
            score: current[endpoint],
        });
    }
    Ok(results)
}

/// Best complete paths whose `focus_event` lands on each candidate frame,
/// scored as `prefix + suffix − S[focus, f]` (EventTrail's `C_e(f)`).
// event-indexed backtrack tables walked by event index, as in the Python reference
#[allow(clippy::needless_range_loop)]
pub fn align_conditioned(
    scores: &Matrix,
    timestamps_ms: &[i64],
    focus_event: usize,
    allowed: Option<&[bool]>,
    cfg: &DecodeConfig,
    max_paths: usize,
    min_separation_ms: i64,
) -> Result<Vec<ConditionedPath>, DecodeError> {
    let events = scores.rows();
    if focus_event >= events {
        return Err(DecodeError::FocusOutOfRange {
            focus: focus_event,
            events,
        });
    }
    check_timestamps(scores, timestamps_ms)?;
    let Some(rows) = prepare(scores, allowed, cfg.event_power)? else {
        return Ok(Vec::new());
    };
    let frames = scores.cols();
    let weighted_time = weighted_time(timestamps_ms, cfg.lambda_gap_per_ms);

    // Forward pass: best path ending at (e, t).
    let mut prefix = vec![vec![f64::NEG_INFINITY; frames]; events];
    let mut back = vec![vec![0_usize; frames]; events];
    prefix[0] = rows[0].clone();
    for e in 1..events {
        let (value, predecessor) = forward_step(&prefix[e - 1], &rows[e], &weighted_time);
        prefix[e] = value;
        back[e] = predecessor;
    }

    // Backward pass: best path starting at (e, t).
    let mut suffix = vec![vec![f64::NEG_INFINITY; frames]; events];
    let mut successor = vec![vec![0_usize; frames]; events];
    suffix[events - 1] = rows[events - 1].clone();
    for e in (0..events - 1).rev() {
        let (value, next) = backward_step(&suffix[e + 1], &rows[e], &weighted_time);
        suffix[e] = value;
        successor[e] = next;
    }

    let conditioned: Vec<f64> = (0..frames)
        .map(|t| {
            let (p, s, x) = (
                prefix[focus_event][t],
                suffix[focus_event][t],
                rows[focus_event][t],
            );
            if p.is_finite() && s.is_finite() && x.is_finite() {
                p + s - x
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    let mut results = Vec::new();
    let mut accepted: Vec<i64> = Vec::new();
    for focus in descending_order(&conditioned) {
        if results.len() >= max_paths || !conditioned[focus].is_finite() {
            break;
        }
        let timestamp = timestamps_ms[focus];
        if is_too_close(timestamp, &accepted, min_separation_ms) {
            continue;
        }
        accepted.push(timestamp);

        let mut left = Vec::new();
        let mut position = focus;
        for e in (1..=focus_event).rev() {
            position = back[e][position];
            left.push(position);
        }
        left.reverse();

        let mut right = Vec::new();
        let mut position = focus;
        for e in focus_event..events - 1 {
            position = successor[e][position];
            right.push(position);
        }

        let positions = left
            .into_iter()
            .chain(std::iter::once(focus))
            .chain(right)
            .collect();
        results.push(ConditionedPath {
            path: Path {
                positions,
                score: conditioned[focus],
            },
            focus_position: focus,
            focus_timestamp_ms: timestamp,
        });
    }
    Ok(results)
}

/// Rank paths across videos, each video's best path first (Python `rank_paths`).
pub fn rank_paths(
    videos: &[VideoInput],
    cfg: &DecodeConfig,
) -> Result<Vec<RankedPath>, DecodeError> {
    if videos.is_empty() || cfg.top_paths == 0 {
        return Ok(Vec::new());
    }

    // Ask each video for enough alternatives that level-wise ranking can fill
    // `top_paths` even when some videos have no valid path.
    let depth = cfg
        .paths_per_video
        .max(cfg.top_paths.div_ceil(videos.len()));
    let per_video: Vec<Vec<Path>> = videos
        .iter()
        .map(|v| {
            align(
                v.scores,
                v.timestamps_ms,
                None,
                cfg,
                depth,
                cfg.path_min_separation_ms,
            )
        })
        .collect::<Result<_, _>>()?;

    if cfg.paths_per_video > 1 {
        // Global ranking lets one video surface a second, separated moment.
        let mut all: Vec<RankedPath> = per_video
            .into_iter()
            .enumerate()
            .flat_map(|(video, paths)| {
                paths
                    .into_iter()
                    .map(move |path| RankedPath { video, path })
            })
            .collect();
        all.sort_by(|a, b| b.path.score.total_cmp(&a.path.score));
        all.truncate(cfg.top_paths);
        return Ok(all);
    }

    // Level 0 holds every video's best path, level 1 the second best, and so on.
    // Sorting only inside a level keeps the result diverse across videos.
    let mut rows = Vec::new();
    for level in 0..depth {
        let mut level_rows: Vec<RankedPath> = per_video
            .iter()
            .enumerate()
            .filter_map(|(video, paths)| {
                paths.get(level).map(|path| RankedPath {
                    video,
                    path: path.clone(),
                })
            })
            .collect();
        level_rows.sort_by(|a, b| b.path.score.total_cmp(&a.path.score));
        rows.extend(level_rows);
        if rows.len() >= cfg.top_paths {
            break;
        }
    }
    rows.truncate(cfg.top_paths);
    Ok(rows)
}

fn check_timestamps(scores: &Matrix, timestamps_ms: &[i64]) -> Result<(), DecodeError> {
    if timestamps_ms.len() == scores.cols() {
        Ok(())
    } else {
        Err(DecodeError::TimestampCount {
            timestamps: timestamps_ms.len(),
            frames: scores.cols(),
        })
    }
}

/// f64 rows after power scaling and masking; `None` when fewer frames than events.
fn prepare(
    scores: &Matrix,
    allowed: Option<&[bool]>,
    event_power: f64,
) -> Result<Option<Vec<Vec<f64>>>, DecodeError> {
    let (events, frames) = (scores.rows(), scores.cols());
    if let Some(mask) = allowed {
        if mask.len() != events * frames {
            return Err(DecodeError::MaskShape {
                actual: mask.len(),
                expected: events * frames,
            });
        }
    }
    if frames < events {
        return Ok(None);
    }

    let mut rows: Vec<Vec<f64>> = (0..events)
        .map(|e| {
            scores
                .row(e)
                .iter()
                .map(|&v| {
                    let v = f64::from(v);
                    if event_power == IDENTITY_POWER {
                        v
                    } else {
                        v.max(0.0).powf(event_power)
                    }
                })
                .collect()
        })
        .collect();

    if let Some(mask) = allowed {
        for (e, row) in rows.iter_mut().enumerate() {
            for (f, cell) in row.iter_mut().enumerate() {
                if !mask[e * frames + f] {
                    *cell = f64::NEG_INFINITY;
                }
            }
        }
    }
    Ok(Some(rows))
}

fn weighted_time(timestamps_ms: &[i64], lambda_gap_per_ms: f64) -> Vec<f64> {
    timestamps_ms
        .iter()
        .map(|&t| lambda_gap_per_ms * t as f64)
        .collect()
}

/// `value[t] = current[t] − λt_t + max_{s<t}(previous[s] + λt_s)`, plus the
/// argmax (latest on ties). Splitting the penalty this way turns the O(n²)
/// predecessor search into a running maximum. `t = 0` is unreachable.
fn forward_step(
    previous: &[f64],
    current: &[f64],
    weighted_time: &[f64],
) -> (Vec<f64>, Vec<usize>) {
    let n = previous.len();
    let mut value = vec![f64::NEG_INFINITY; n];
    let mut back = vec![0_usize; n];
    let mut running = f64::NEG_INFINITY;
    let mut argmax = 0_usize;

    for t in 0..n {
        if t >= 1 {
            // `running`/`argmax` summarize predecessors 0..t−1 here.
            value[t] = current[t] - weighted_time[t] + running;
            back[t] = argmax;
        }
        let shifted = previous[t] + weighted_time[t];
        running = if t == 0 {
            shifted
        } else {
            running.max(shifted)
        };
        if shifted == running {
            argmax = t;
        }
    }
    (value, back)
}

/// `value[t] = current[t] + λt_t + max_{u>t}(next[u] − λt_u)`, plus the argmax
/// (earliest on ties), mirroring the Python right-to-left scan with `>=`.
fn backward_step(next: &[f64], current: &[f64], weighted_time: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let n = next.len();
    let mut value = vec![f64::NEG_INFINITY; n];
    let mut successor = vec![0_usize; n];
    let mut best = f64::NEG_INFINITY;
    let mut best_index = 0_usize;

    for t in (0..n).rev() {
        // `best`/`best_index` summarize successors t+1..n−1 here.
        let has_successor = t + 1 < n && best.is_finite();
        if has_successor {
            successor[t] = best_index;
            if current[t].is_finite() {
                value[t] = current[t] + weighted_time[t] + best;
            }
        }
        let shifted = next[t] - weighted_time[t];
        if shifted >= best {
            best = shifted;
            best_index = t;
        }
    }
    (value, successor)
}

/// Indices by descending value; equal values keep ascending index order.
fn descending_order(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    order
}

fn is_too_close(timestamp: i64, accepted: &[i64], min_separation_ms: i64) -> bool {
    accepted
        .iter()
        .any(|&taken| (timestamp - taken).abs() < min_separation_ms)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::Value;

    use super::*;
    use crate::test_util::{assert_close_f64, flat_bools, i64s, load, matrix};

    struct Video {
        scores: Matrix,
        times: Vec<i64>,
    }

    fn videos(fixture: &Value) -> HashMap<String, Video> {
        fixture["videos"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(id, v)| {
                (
                    id.clone(),
                    Video {
                        scores: matrix(&v["scores"]),
                        times: i64s(&v["timestamps_ms"]),
                    },
                )
            })
            .collect()
    }

    fn config(lambda: f64, power: f64) -> DecodeConfig {
        DecodeConfig {
            lambda_gap_per_ms: lambda,
            event_power: power,
            ..DecodeConfig::default()
        }
    }

    fn check(actual: &Path, expected: &Value, what: &str) {
        let positions: Vec<usize> = i64s(&expected["positions"])
            .into_iter()
            .map(|p| p as usize)
            .collect();
        assert_eq!(actual.positions, positions, "{what} positions");
        assert_close_f64(actual.score, expected["score"].as_f64().unwrap(), what);
    }

    #[test]
    fn align_matches_python_reference() {
        let fixture = load("dp.json");
        let videos = videos(&fixture);
        for case in fixture["align"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let video = &videos[case["video"].as_str().unwrap()];
            let mask = case["allowed"]
                .as_array()
                .map(|_| flat_bools(&case["allowed"]));
            let cfg = config(
                case["lambda_gap"].as_f64().unwrap(),
                case["event_power"].as_f64().unwrap(),
            );

            let paths = align(
                &video.scores,
                &video.times,
                mask.as_deref(),
                &cfg,
                case["paths"].as_u64().unwrap() as usize,
                case["min_separation_ms"].as_i64().unwrap(),
            )
            .unwrap();

            let expected = case["expected"].as_array().unwrap();
            assert_eq!(paths.len(), expected.len(), "{name} path count");
            for (i, (path, exp)) in paths.iter().zip(expected).enumerate() {
                check(path, exp, &format!("{name} path {i}"));
            }
        }
    }

    #[test]
    fn conditioned_matches_python_reference() {
        let fixture = load("dp.json");
        let videos = videos(&fixture);
        for case in fixture["conditioned"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let video = &videos[case["video"].as_str().unwrap()];
            let mask = case["allowed"]
                .as_array()
                .map(|_| flat_bools(&case["allowed"]));

            let paths = align_conditioned(
                &video.scores,
                &video.times,
                case["focus_event"].as_u64().unwrap() as usize,
                mask.as_deref(),
                &config(DEFAULT_LAMBDA_GAP_PER_MS, DEFAULT_EVENT_POWER),
                case["max_paths"].as_u64().unwrap() as usize,
                case["min_separation_ms"].as_i64().unwrap(),
            )
            .unwrap();

            let expected = case["expected"].as_array().unwrap();
            assert_eq!(paths.len(), expected.len(), "{name} path count");
            for (i, (c, exp)) in paths.iter().zip(expected).enumerate() {
                check(&c.path, exp, &format!("{name} path {i}"));
                assert_eq!(
                    c.focus_position as u64,
                    exp["focus_position"].as_u64().unwrap()
                );
                assert_eq!(
                    c.focus_timestamp_ms,
                    exp["focus_timestamp_ms"].as_i64().unwrap()
                );
            }
        }
    }

    #[test]
    fn rank_matches_python_reference() {
        let fixture = load("dp.json");
        let videos = videos(&fixture);
        // Python passes the videos in this order.
        let order = ["v1", "v2", "v3", "v4"];
        let inputs: Vec<VideoInput> = order
            .iter()
            .map(|id| VideoInput {
                scores: &videos[*id].scores,
                timestamps_ms: &videos[*id].times,
            })
            .collect();

        for case in fixture["rank"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let cfg = DecodeConfig {
                top_paths: case["max_rows"].as_u64().unwrap() as usize,
                paths_per_video: case["paths_per_video"].as_u64().unwrap() as usize,
                path_min_separation_ms: case["path_min_separation_ms"].as_i64().unwrap(),
                ..DecodeConfig::default()
            };

            let ranked = rank_paths(&inputs, &cfg).unwrap();

            let expected = case["expected"].as_array().unwrap();
            assert_eq!(ranked.len(), expected.len(), "{name} row count");
            for (i, (row, exp)) in ranked.iter().zip(expected).enumerate() {
                assert_eq!(
                    order[row.video],
                    exp["video"].as_str().unwrap(),
                    "{name} row {i}"
                );
                check(&row.path, exp, &format!("{name} row {i}"));
            }
        }
    }

    #[test]
    fn ties_take_the_latest_predecessor() {
        // Event 0 scores frames 0 and 1 equally; with no gap penalty the
        // decoder must pick frame 1 as event 0 (numpy accumulate semantics).
        let scores = Matrix::from_rows(vec![vec![1.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]]);
        let paths = align(&scores, &[0, 1, 2], None, &config(0.0, 1.0), 1, 0).unwrap();
        assert_eq!(paths[0].positions, vec![1, 2]);
        assert_close_f64(paths[0].score, 2.0, "tie score");
    }

    #[test]
    fn focus_out_of_range_is_an_error() {
        let scores = Matrix::zeros(2, 3);
        let result =
            align_conditioned(&scores, &[0, 1, 2], 2, None, &DecodeConfig::default(), 1, 0);
        assert!(matches!(result, Err(DecodeError::FocusOutOfRange { .. })));
    }
}
