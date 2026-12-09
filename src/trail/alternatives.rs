//! Alternatives for one focused EventTrail event. Port of
//! `TemporalConstraintDecoder.alternatives` and `derive_mode_intervals`.
//!
//! Each frame `f` of the focus event is scored by the best complete path through it,
//! `C_e(f) = P_e(f) + Q_e(f) − S[e, f]` (`decode::dp::align_conditioned`).
//! The top `alternatives` frames at least `min_separation_ms` apart become
//! modes, and each mode gets a non-overlapping exclusion window. Rejecting a
//! mode means excluding its window. Owns no state.

use serde::{Deserialize, Serialize};

use super::constraints::Interval;
use super::{admissible, window, Admissible, Constraints, TrailError};
use crate::decode::dp::{align_conditioned, DecodeConfig, DecodeError};
use crate::search::{SearchPath, VideoEvidence};

/// Alternatives returned for a focus event (`K_alt`).
pub const DEFAULT_ALT_COUNT: usize = 4;
/// Minimum distance between two alternatives of one event (`Δ_alt`).
pub const DEFAULT_ALT_MIN_SEPARATION_MS: i64 = 5_000;
/// Largest half-width of an alternative's exclusion window (`r_max`).
pub const DEFAULT_ALT_MAX_RADIUS_MS: i64 = 8_000;

/// Integer midpoint divisor shared by radius and boundary computations.
const MIDPOINT_DIVISOR: i64 = 2;

/// EventTrail tunables (`[trail]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrailConfig {
    /// See [`DEFAULT_ALT_COUNT`].
    pub alternatives: usize,
    /// See [`DEFAULT_ALT_MIN_SEPARATION_MS`].
    pub min_separation_ms: i64,
    /// See [`DEFAULT_ALT_MAX_RADIUS_MS`].
    pub max_radius_ms: i64,
}

impl Default for TrailConfig {
    fn default() -> Self {
        Self {
            alternatives: DEFAULT_ALT_COUNT,
            min_separation_ms: DEFAULT_ALT_MIN_SEPARATION_MS,
            max_radius_ms: DEFAULT_ALT_MAX_RADIUS_MS,
        }
    }
}

/// One alternative frame for the focus event, with the full path through it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Alternative {
    /// The focus event's frame in this alternative.
    pub frame_id: String,
    /// Its timestamp.
    pub timestamp_ms: i64,
    /// Interval a Reject of this alternative excludes.
    pub exclusion_window: Interval,
    /// `C_e(f)`: score of the best complete path through this frame.
    pub score: f64,
    /// True for the alternative matching the currently decoded path.
    pub is_current: bool,
    /// That best complete path.
    pub path: SearchPath,
}

/// Non-overlapping closed windows around `peaks`, returned in input order.
///
/// Radius `r = min(max_radius_ms, nearest other peak distance / 2)`. A window
/// stops at the integer midpoint to its chronological neighbours (the later
/// window starts one millisecond after it) and is clipped to `domain`.
pub fn mode_intervals(
    peaks: &[i64],
    max_radius_ms: i64,
    domain: Option<Interval>,
) -> Vec<Interval> {
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by_key(|&i| (peaks[i], i));

    let mut windows = vec![(0, 0); peaks.len()];
    for (rank, &index) in order.iter().enumerate() {
        let t = peaks[index];
        let nearest_half = order
            .iter()
            .filter(|&&other| other != index)
            .map(|&other| (t - peaks[other]).abs() / MIDPOINT_DIVISOR)
            .min();
        let radius = nearest_half.map_or(max_radius_ms, |half| half.min(max_radius_ms));

        let mut left = t - radius;
        let mut right = t + radius;
        if rank > 0 {
            let previous = peaks[order[rank - 1]];
            left = left.max((previous + t).div_euclid(MIDPOINT_DIVISOR) + 1);
        }
        if rank + 1 < order.len() {
            let following = peaks[order[rank + 1]];
            right = right.min((t + following).div_euclid(MIDPOINT_DIVISOR));
        }
        if let Some((low, high)) = domain {
            left = left.max(low);
            right = right.min(high);
        }
        windows[index] = (left, right);
    }
    windows
}

/// Up to `trail_cfg.alternatives` modes for `focus_event` under `constraints`.
///
/// Empty when the constraints admit no path. `current_timestamps_ms` (the
/// decoded path, one timestamp per event) marks the alternative it matches:
/// first by exact timestamp, otherwise by containing window.
pub fn alternatives(
    video: &VideoEvidence,
    constraints: &Constraints,
    decode_cfg: &DecodeConfig,
    trail_cfg: &TrailConfig,
    focus_event: usize,
    current_timestamps_ms: Option<&[i64]>,
) -> Result<Vec<Alternative>, TrailError> {
    let events = video.fused.rows();
    if focus_event >= events {
        return Err(DecodeError::FocusOutOfRange {
            focus: focus_event,
            events,
        }
        .into());
    }
    let mask = match admissible(video, constraints)? {
        Admissible::Mask(mask) => mask,
        Admissible::Refused(_) => return Ok(Vec::new()),
    };

    let conditioned = align_conditioned(
        &video.fused,
        &video.timestamps_ms,
        focus_event,
        Some(&mask),
        decode_cfg,
        trail_cfg.alternatives,
        trail_cfg.min_separation_ms,
    )?;
    let peaks: Vec<i64> = conditioned.iter().map(|c| c.focus_timestamp_ms).collect();
    let windows = mode_intervals(&peaks, trail_cfg.max_radius_ms, window(video));

    let mut alternatives: Vec<Alternative> = conditioned
        .iter()
        .zip(windows)
        .map(|(c, exclusion_window)| Alternative {
            frame_id: video.frame_ids[c.focus_position].clone(),
            timestamp_ms: c.focus_timestamp_ms,
            exclusion_window,
            score: c.path.score,
            is_current: false,
            path: SearchPath::materialize(video, &c.path),
        })
        .collect();

    if let Some(&current) = current_timestamps_ms.and_then(|ts| ts.get(focus_event)) {
        let matched = alternatives
            .iter()
            .position(|a| a.timestamp_ms == current)
            .or_else(|| {
                alternatives.iter().position(|a| {
                    a.exclusion_window.0 <= current && current <= a.exclusion_window.1
                })
            });
        if let Some(index) = matched {
            alternatives[index].is_current = true;
        }
    }
    Ok(alternatives)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_close_f64, i64s, load_in, PLAN3_DIR};
    use crate::trail::tests::{
        assert_path, fixture_constraints, fixture_decode_config, fixture_video,
    };
    use crate::trail::{run, Constraints, TrailStatus};
    use serde_json::Value;

    const FIXTURE: &str = "trail.json";

    fn pair(value: &Value) -> Interval {
        let p = i64s(value);
        (p[0], p[1])
    }

    fn fixture_trail_config(fixture: &Value) -> TrailConfig {
        let s = &fixture["settings"];
        TrailConfig {
            alternatives: s["alternative_count"].as_u64().unwrap() as usize,
            min_separation_ms: s["mode_min_separation_ms"].as_i64().unwrap(),
            max_radius_ms: s["mode_max_radius_ms"].as_i64().unwrap(),
        }
    }

    #[test]
    fn defaults_match_python_settings() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        assert_eq!(TrailConfig::default(), fixture_trail_config(&fixture));
    }

    #[test]
    fn mode_intervals_match_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        for case in fixture["mode_intervals"].as_array().unwrap() {
            let domain = (!case["domain"].is_null()).then(|| pair(&case["domain"]));
            let actual = mode_intervals(
                &i64s(&case["peaks"]),
                case["max_radius_ms"].as_i64().unwrap(),
                domain,
            );
            let expected: Vec<Interval> = case["expected"]
                .as_array()
                .unwrap()
                .iter()
                .map(pair)
                .collect();
            assert_eq!(actual, expected, "{case}");
        }
    }

    #[test]
    fn alternatives_match_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let decode_cfg = fixture_decode_config(&fixture);
        let trail_cfg = fixture_trail_config(&fixture);
        for case in fixture["alternatives"].as_array().unwrap() {
            let what = format!("{}/focus {}", case["name"], case["focus_event"]);
            let current = (!case["current_timestamps_ms"].is_null())
                .then(|| i64s(&case["current_timestamps_ms"]));
            let actual = alternatives(
                &video,
                &fixture_constraints(case),
                &decode_cfg,
                &trail_cfg,
                case["focus_event"].as_u64().unwrap() as usize,
                current.as_deref(),
            )
            .unwrap();
            let expected = case["expected"].as_array().unwrap();
            assert_eq!(actual.len(), expected.len(), "{what}: count");
            for (alt, exp) in actual.iter().zip(expected) {
                assert_eq!(alt.frame_id, exp["frame_id"].as_str().unwrap(), "{what}");
                assert_eq!(
                    alt.timestamp_ms,
                    exp["timestamp_ms"].as_i64().unwrap(),
                    "{what}"
                );
                assert_eq!(alt.exclusion_window, pair(&exp["interval"]), "{what}");
                assert_eq!(
                    alt.is_current,
                    exp["is_current"].as_bool().unwrap(),
                    "{what}"
                );
                assert_close_f64(alt.score, exp["score"].as_f64().unwrap(), &what);
                assert_path(&alt.path, &exp["path"], &what);
            }
        }
    }

    #[test]
    fn focus_out_of_range_is_an_error() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let result = alternatives(
            &video,
            &Constraints::none(3),
            &fixture_decode_config(&fixture),
            &TrailConfig::default(),
            3,
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn run_returns_path_and_marks_current_alternative() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        let video = fixture_video(&fixture);
        let cfg = fixture_decode_config(&fixture);
        let result = run(
            &video,
            &Constraints::none(3),
            &cfg,
            &TrailConfig::default(),
            Some(1),
        )
        .unwrap();
        assert_eq!(result.status, TrailStatus::Ok);
        let path = result.path.unwrap();
        let current = result.alternatives.iter().find(|a| a.is_current).unwrap();
        assert_eq!(current.timestamp_ms, path.timestamps_ms[1]);

        let without_focus = run(
            &video,
            &Constraints::none(3),
            &cfg,
            &TrailConfig::default(),
            None,
        )
        .unwrap();
        assert!(without_focus.alternatives.is_empty());
    }
}
