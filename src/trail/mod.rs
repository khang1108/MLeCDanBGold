//! EventTrail: constrained re-decoding of one snapshot video, and alternatives
//! for a focused event. Port of `hcmai/event_trail/decoding/decoder.py`.
//!
//! Stateless: every call carries the full constraint set (spec §5.4), and undo
//! is the client dropping a constraint. Owns turning Keep/Use anchors and
//! Reject exclusions into a DP mask. It does not own scores (the snapshot
//! does) or the DP itself (`decode::dp`).
//!
//! Invariant: constraint rows are indexed by event, so `anchors.len()` and
//! `exclusions.len()` both equal the snapshot's event count.

pub mod alternatives;
pub mod constraints;

use serde::{Deserialize, Serialize};

use crate::decode::dp::{align, DecodeConfig, DecodeError};
use crate::search::{SearchPath, VideoEvidence};
use alternatives::{alternatives, Alternative, TrailConfig};
use constraints::{build_mask, Conditions, DomainStatus, Interval};

/// The decoder returns only the best path under constraints.
const SINGLE_PATH: usize = 1;
/// Integer midpoint divisor for rejection-cell boundaries.
const MIDPOINT_DIVISOR: i64 = 2;

/// Operator constraints on one video, one row per event.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Constraints {
    /// Keep / Use: the frame each event must land on.
    pub anchors: Vec<Option<String>>,
    /// Reject: closed millisecond intervals each event must avoid.
    pub exclusions: Vec<Vec<Interval>>,
}

impl Constraints {
    /// No constraints for `events` events.
    pub fn none(events: usize) -> Self {
        Self {
            anchors: vec![None; events],
            exclusions: vec![Vec::new(); events],
        }
    }
}

/// Result class of a constrained decode (Python `DecodeOutcome.status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TrailStatus {
    /// A path satisfies every constraint.
    Ok,
    /// The constraints contradict each other, or the chronological order.
    ContradictoryConditions,
    /// Some event's admissible time contains no sampled frame.
    NoIndexedFrames,
    /// Every event has admissible frames, but no chronological path joins them.
    NoValidPath,
}

/// Status plus the best path when there is one.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrailOutcome {
    /// See [`TrailStatus`].
    pub status: TrailStatus,
    /// Best path under the constraints (`Some` iff `status == Ok`).
    pub path: Option<SearchPath>,
}

/// Re-decode plus, when a focus event was given, its alternatives.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrailResult {
    /// See [`TrailStatus`].
    pub status: TrailStatus,
    /// Best path under the constraints.
    pub path: Option<SearchPath>,
    /// Alternatives for the focus event (empty without a focus or path).
    pub alternatives: Vec<Alternative>,
}

/// Requests that cannot be decoded at all (as opposed to a refusing status).
#[derive(Debug, thiserror::Error)]
pub enum TrailError {
    /// Constraint rows do not match the snapshot's event count.
    #[error("{anchors} anchor rows and {exclusions} exclusion rows for {events} events")]
    EventCount {
        /// Anchor rows given.
        anchors: usize,
        /// Exclusion rows given.
        exclusions: usize,
        /// Events in the snapshot.
        events: usize,
    },
    /// An anchor or rejected frame is not a column of this video.
    #[error("frame {frame_id} is not in video {video_id}")]
    UnknownFrame {
        /// Requested frame.
        frame_id: String,
        /// Video searched.
        video_id: String,
    },
    /// DP input error (e.g. focus event out of range).
    #[error(transparent)]
    Decode(#[from] DecodeError),
}

/// Mask for the DP, or the status explaining why there is none.
pub(crate) enum Admissible {
    /// Row-major `[events × frames]` admissibility.
    Mask(Vec<bool>),
    /// The constraints admit no path.
    Refused(TrailStatus),
}

/// The whole video `[first_ts, last_ts]`; `None` when it has no frames.
pub(crate) fn window(video: &VideoEvidence) -> Option<Interval> {
    Some((*video.timestamps_ms.first()?, *video.timestamps_ms.last()?))
}

fn frame_position(video: &VideoEvidence, frame_id: &str) -> Result<usize, TrailError> {
    video
        .frame_ids
        .iter()
        .position(|id| id == frame_id)
        .ok_or_else(|| TrailError::UnknownFrame {
            frame_id: frame_id.to_string(),
            video_id: video.video_id.clone(),
        })
}

/// Anchored events `i < j` need `p_j − p_i ≥ j − i`: one distinct, later frame per event between them.
fn anchors_fit(positions: &[Option<usize>]) -> bool {
    let anchored: Vec<(usize, usize)> = positions
        .iter()
        .enumerate()
        .filter_map(|(event, position)| position.map(|p| (event, p)))
        .collect();
    anchored
        .windows(2)
        .all(|pair| pair[1].1 >= pair[0].1 + (pair[1].0 - pair[0].0))
}

/// Constraints → DP mask (Python: `build_mask` plus the anchor `&=` step).
pub(crate) fn admissible(
    video: &VideoEvidence,
    constraints: &Constraints,
) -> Result<Admissible, TrailError> {
    let events = video.fused.rows();
    if constraints.anchors.len() != events || constraints.exclusions.len() != events {
        return Err(TrailError::EventCount {
            anchors: constraints.anchors.len(),
            exclusions: constraints.exclusions.len(),
            events,
        });
    }
    let Some(window) = window(video) else {
        return Ok(Admissible::Refused(TrailStatus::NoIndexedFrames));
    };

    let positions = constraints
        .anchors
        .iter()
        .map(|anchor| {
            anchor
                .as_deref()
                .map(|id| frame_position(video, id))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !anchors_fit(&positions) {
        return Ok(Admissible::Refused(TrailStatus::ContradictoryConditions));
    }

    let confirmed: Vec<Option<Interval>> = positions
        .iter()
        .map(|p| p.map(|p| (video.timestamps_ms[p], video.timestamps_ms[p])))
        .collect();
    let conditions = Conditions {
        window,
        confirmed: &confirmed,
        rejected: &constraints.exclusions,
    };
    let mut mask = match build_mask(&video.timestamps_ms, &conditions) {
        Ok((mask, DomainStatus::Ready)) => mask,
        Ok((_, DomainStatus::NoIndexedFrames)) => {
            return Ok(Admissible::Refused(TrailStatus::NoIndexedFrames))
        }
        // Python maps malformed intervals (ValueError) to a contradiction too.
        Ok((_, DomainStatus::ContradictoryConditions)) | Err(_) => {
            return Ok(Admissible::Refused(TrailStatus::ContradictoryConditions))
        }
    };

    // A timestamp interval admits every frame at that time; an anchor names one frame.
    let frames = video.timestamps_ms.len();
    for (row, position) in mask.chunks_mut(frames).zip(&positions) {
        if let Some(anchor) = *position {
            for (column, cell) in row.iter_mut().enumerate() {
                *cell &= column == anchor;
            }
        }
    }
    if mask.chunks(frames).any(|row| !row.contains(&true)) {
        return Ok(Admissible::Refused(TrailStatus::NoValidPath));
    }
    Ok(Admissible::Mask(mask))
}

/// Best path of `video` under `constraints` (Python `TemporalConstraintDecoder.decode`).
pub fn decode(
    video: &VideoEvidence,
    constraints: &Constraints,
    cfg: &DecodeConfig,
) -> Result<TrailOutcome, TrailError> {
    let mask = match admissible(video, constraints)? {
        Admissible::Mask(mask) => mask,
        Admissible::Refused(status) => return Ok(TrailOutcome { status, path: None }),
    };
    let paths = align(
        &video.fused,
        &video.timestamps_ms,
        Some(&mask),
        cfg,
        SINGLE_PATH,
        cfg.path_min_separation_ms,
    )?;
    Ok(match paths.first() {
        Some(path) => TrailOutcome {
            status: TrailStatus::Ok,
            path: Some(SearchPath::materialize(video, path)),
        },
        None => TrailOutcome {
            status: TrailStatus::NoValidPath,
            path: None,
        },
    })
}

/// One `/trail/decode` step: the constrained path, plus alternatives for
/// `focus_event` (marked against that path) when a focus is given.
pub fn run(
    video: &VideoEvidence,
    constraints: &Constraints,
    decode_cfg: &DecodeConfig,
    trail_cfg: &TrailConfig,
    focus_event: Option<usize>,
) -> Result<TrailResult, TrailError> {
    let outcome = decode(video, constraints, decode_cfg)?;
    let alternatives = match focus_event {
        Some(focus) => alternatives(
            video,
            constraints,
            decode_cfg,
            trail_cfg,
            focus,
            outcome.path.as_ref().map(|p| p.timestamps_ms.as_slice()),
        )?,
        None => Vec::new(),
    };
    Ok(TrailResult {
        status: outcome.status,
        path: outcome.path,
        alternatives,
    })
}

/// Interval a Reject on `frame_id` excludes: from just after the midpoint to
/// the previous distinct timestamp, to the midpoint with the next one. The
/// first and last frames extend to the video's ends.
pub fn rejection_cell(video: &VideoEvidence, frame_id: &str) -> Result<Interval, TrailError> {
    let t = video.timestamps_ms[frame_position(video, frame_id)?];
    let mut unique = video.timestamps_ms.clone();
    unique.dedup();
    if unique.len() == 1 {
        return Ok((t, t));
    }

    let i = unique
        .binary_search(&t)
        .expect("a frame's timestamp is among the video's timestamps");
    let left = if i == 0 {
        unique[0]
    } else {
        (unique[i - 1] + t).div_euclid(MIDPOINT_DIVISOR) + 1
    };
    let right = if i == unique.len() - 1 {
        unique[i]
    } else {
        (t + unique[i + 1]).div_euclid(MIDPOINT_DIVISOR)
    };
    Ok((left, right))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::test_util::{assert_close_f64, i64s, load_in, matrix, PLAN3_DIR};
    use serde_json::Value;

    const FIXTURE: &str = "trail.json";

    pub(crate) fn fixture_video(fixture: &Value) -> VideoEvidence {
        let v = &fixture["video"];
        VideoEvidence {
            video_id: v["video_id"].as_str().unwrap().into(),
            frame_ids: v["frame_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f.as_str().unwrap().to_string())
                .collect(),
            timestamps_ms: i64s(&v["timestamps_ms"]),
            fused: matrix(&v["scores"]),
            calibrated: Vec::new(),
        }
    }

    pub(crate) fn fixture_decode_config(fixture: &Value) -> DecodeConfig {
        DecodeConfig {
            lambda_gap_per_ms: fixture["settings"]["lambda_gap_per_ms"].as_f64().unwrap(),
            event_power: fixture["settings"]["event_power"].as_f64().unwrap(),
            ..DecodeConfig::default()
        }
    }

    pub(crate) fn fixture_constraints(case: &Value) -> Constraints {
        Constraints {
            anchors: case["anchors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| a.as_str().map(str::to_string))
                .collect(),
            exclusions: case["rejected"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|pair| {
                            let pair = i64s(pair);
                            (pair[0], pair[1])
                        })
                        .collect()
                })
                .collect(),
        }
    }

    pub(crate) fn assert_path(actual: &SearchPath, expected: &Value, what: &str) {
        assert_close_f64(actual.score, expected["score"].as_f64().unwrap(), what);
        let frame_ids: Vec<&str> = expected["frame_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f.as_str().unwrap())
            .collect();
        assert_eq!(actual.frame_ids, frame_ids, "{what}: frame_ids");
        assert_eq!(
            actual.timestamps_ms,
            i64s(&expected["timestamps_ms"]),
            "{what}: timestamps"
        );
    }

    #[test]
    fn decode_matches_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let cfg = fixture_decode_config(&fixture);
        for case in fixture["decode"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let outcome = decode(&video, &fixture_constraints(case), &cfg).unwrap();
            // Deliberate deviation (plan Decisions table): Python reported
            // out-of-order anchors only after the DP found no path.
            let expected_status = if name == "anchors_out_of_order" {
                Value::from("contradictory_conditions")
            } else {
                case["status"].clone()
            };
            assert_eq!(
                serde_json::to_value(outcome.status).unwrap(),
                expected_status,
                "{name}"
            );
            match (&outcome.path, case["path"].is_null()) {
                (Some(path), false) => assert_path(path, &case["path"], name),
                (None, true) => {}
                (actual, _) => panic!("{name}: path {actual:?} vs {}", case["path"]),
            }
        }
    }

    #[test]
    fn rejection_cells_match_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        for case in fixture["rejection_cells"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let timestamps = i64s(&case["timestamps_ms"]);
            let video = VideoEvidence {
                video_id: name.into(),
                frame_ids: timestamps.iter().map(|t| format!("{name}/{t}")).collect(),
                fused: crate::score::Matrix::zeros(1, timestamps.len()),
                timestamps_ms: timestamps,
                calibrated: Vec::new(),
            };
            let expected = i64s(&case["expected"]);
            let cell = rejection_cell(&video, case["frame_id"].as_str().unwrap()).unwrap();
            assert_eq!(cell, (expected[0], expected[1]), "{case}");
        }
    }

    #[test]
    fn anchors_without_room_between_them_are_contradictory() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        // Events 0 and 2 on adjacent frames leave no frame for event 1.
        let constraints = Constraints {
            anchors: vec![Some("v/4000".into()), None, Some("v/6000".into())],
            exclusions: vec![Vec::new(); 3],
        };
        let outcome = decode(&video, &constraints, &fixture_decode_config(&fixture)).unwrap();
        assert_eq!(outcome.status, TrailStatus::ContradictoryConditions);
    }

    #[test]
    fn unknown_anchor_and_wrong_row_count_are_errors() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let cfg = fixture_decode_config(&fixture);
        let unknown = Constraints {
            anchors: vec![Some("other/0".into()), None, None],
            exclusions: vec![Vec::new(); 3],
        };
        assert!(matches!(
            decode(&video, &unknown, &cfg),
            Err(TrailError::UnknownFrame { .. })
        ));
        assert!(matches!(
            decode(&video, &Constraints::none(2), &cfg),
            Err(TrailError::EventCount { .. })
        ));
        assert!(matches!(
            rejection_cell(&video, "v/1"),
            Err(TrailError::UnknownFrame { .. })
        ));
    }

    #[test]
    fn unconstrained_decode_equals_plain_align() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let cfg = fixture_decode_config(&fixture);
        let outcome = decode(&video, &Constraints::none(3), &cfg).unwrap();
        let plain =
            crate::decode::dp::align(&video.fused, &video.timestamps_ms, None, &cfg, 1, 0).unwrap();
        assert_eq!(
            outcome.path.unwrap(),
            SearchPath::materialize(&video, &plain[0])
        );
    }
}
