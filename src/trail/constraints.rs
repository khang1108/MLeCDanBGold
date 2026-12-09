//! Closed integer-millisecond interval arithmetic and the event×frame
//! admissibility mask used by EventTrail. Port of `hcmai/temporal/constraints.py`.
//!
//! Owns numbers only: no identity, no scores, no I/O. Intervals are closed
//! (`[start, end]`, both inclusive) with non-negative endpoints in order.
//! Masks are row-major `[event_count × frame_count]`, the layout
//! `decode::dp::align` takes as `allowed`.

use serde::Serialize;

/// Closed interval `[start_ms, end_ms]`.
pub type Interval = (i64, i64);

/// Whether a constraint set leaves every event at least one sampled frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainStatus {
    /// Every event has at least one admissible sampled frame.
    Ready,
    /// Some event's admissible time domain is empty. This outranks `NoIndexedFrames`.
    ContradictoryConditions,
    /// Some event's domain is non-empty, but contains no sampled timestamp.
    NoIndexedFrames,
}

/// Malformed constraint input.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum ConstraintError {
    /// Negative endpoint or `start > end`.
    #[error("interval [{0}, {1}] must have non-negative endpoints in order")]
    BadInterval(i64, i64),
    /// Confirmation and rejection rows differ in count.
    #[error("{confirmed} confirmation rows but {rejected} rejection rows")]
    RowCount {
        /// Confirmation rows.
        confirmed: usize,
        /// Rejection rows.
        rejected: usize,
    },
    /// A mask needs at least one event row.
    #[error("constraints need at least one event")]
    NoEvents,
}

/// A time window plus per-event confirmations and rejections (same row count).
#[derive(Debug, Clone, Copy)]
pub struct Conditions<'a> {
    /// Interval every event must fall in.
    pub window: Interval,
    /// Optional interval per event that the event must fall in.
    pub confirmed: &'a [Option<Interval>],
    /// Intervals per event that the event must avoid.
    pub rejected: &'a [Vec<Interval>],
}

fn validate((start_ms, end_ms): Interval) -> Result<(), ConstraintError> {
    if start_ms < 0 || start_ms > end_ms {
        return Err(ConstraintError::BadInterval(start_ms, end_ms));
    }
    Ok(())
}

/// Merge overlapping and integer-adjacent intervals (`[0,3]` + `[4,6]` → `[0,6]`), sorted.
pub fn merge_intervals(intervals: &[Interval]) -> Result<Vec<Interval>, ConstraintError> {
    for &interval in intervals {
        validate(interval)?;
    }
    let mut sorted = intervals.to_vec();
    sorted.sort_unstable();

    let mut merged: Vec<Interval> = Vec::with_capacity(sorted.len());
    for (start_ms, end_ms) in sorted {
        match merged.last_mut() {
            Some(last) if start_ms <= last.1 + 1 => last.1 = last.1.max(end_ms),
            _ => merged.push((start_ms, end_ms)),
        }
    }
    Ok(merged)
}

/// `domain` minus the union of `rejected`, as disjoint sorted intervals.
pub fn remaining_intervals(
    domain: Interval,
    rejected: &[Interval],
) -> Result<Vec<Interval>, ConstraintError> {
    validate(domain)?;
    let mut current = vec![domain];
    for (reject_start, reject_end) in merge_intervals(rejected)? {
        let mut next = Vec::with_capacity(current.len() + 1);
        for (start_ms, end_ms) in current {
            if reject_end < start_ms || reject_start > end_ms {
                next.push((start_ms, end_ms));
                continue;
            }
            if start_ms < reject_start {
                next.push((start_ms, reject_start - 1));
            }
            if reject_end < end_ms {
                next.push((reject_end + 1, end_ms));
            }
        }
        current = next;
    }
    Ok(current)
}

/// Row-major `[events × frames]` mask: frame `f` is admissible for event `e`
/// when its timestamp lies in `e`'s domain (window ∩ confirmation − rejections).
///
/// `timestamps_ms` must be ascending (snapshot columns are). When a row is
/// contradictory its mask row stays all-false.
pub fn build_mask(
    timestamps_ms: &[i64],
    conditions: &Conditions,
) -> Result<(Vec<bool>, DomainStatus), ConstraintError> {
    validate(conditions.window)?;
    let events = conditions.confirmed.len();
    if events == 0 {
        return Err(ConstraintError::NoEvents);
    }
    if conditions.rejected.len() != events {
        return Err(ConstraintError::RowCount {
            confirmed: events,
            rejected: conditions.rejected.len(),
        });
    }
    // Python validates every rejection row before looking at any domain.
    let merged = conditions
        .rejected
        .iter()
        .map(|row| merge_intervals(row))
        .collect::<Result<Vec<_>, _>>()?;

    let (window_start, window_end) = conditions.window;
    let mut domains: Vec<Vec<Interval>> = Vec::with_capacity(events);
    for (confirmation, rejected) in conditions.confirmed.iter().zip(&merged) {
        let domain = match *confirmation {
            Some(confirmed) => {
                validate(confirmed)?;
                (window_start.max(confirmed.0), window_end.min(confirmed.1))
            }
            None => conditions.window,
        };
        if domain.0 > domain.1 {
            domains.push(Vec::new());
        } else {
            domains.push(remaining_intervals(domain, rejected)?);
        }
    }

    let frames = timestamps_ms.len();
    let mut mask = vec![false; events * frames];
    let mut unindexed = false;
    for (event, parts) in domains.iter().enumerate() {
        if parts.is_empty() {
            continue;
        }
        let row = &mut mask[event * frames..(event + 1) * frames];
        for (cell, &t) in row.iter_mut().zip(timestamps_ms) {
            *cell = parts.iter().any(|&(start, end)| start <= t && t <= end);
        }
        if !row.contains(&true) {
            unindexed = true;
        }
    }

    let status = if domains.iter().any(Vec::is_empty) {
        DomainStatus::ContradictoryConditions
    } else if unindexed {
        DomainStatus::NoIndexedFrames
    } else {
        DomainStatus::Ready
    };
    Ok((mask, status))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{bools, i64s, load_in, PLAN3_DIR};
    use serde_json::Value;

    const FIXTURE: &str = "constraints.json";

    fn interval(value: &Value) -> Interval {
        let pair = i64s(value);
        (pair[0], pair[1])
    }

    fn intervals(value: &Value) -> Vec<Interval> {
        value.as_array().unwrap().iter().map(interval).collect()
    }

    #[test]
    fn merge_matches_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        for case in fixture["merge"].as_array().unwrap() {
            let merged = merge_intervals(&intervals(&case["input"])).unwrap();
            assert_eq!(merged, intervals(&case["expected"]), "{case}");
        }
    }

    #[test]
    fn mask_matches_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        for case in fixture["mask"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let confirmed: Vec<Option<Interval>> = case["confirmed"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| (!c.is_null()).then(|| interval(c)))
                .collect();
            let rejected: Vec<Vec<Interval>> = case["rejected"]
                .as_array()
                .unwrap()
                .iter()
                .map(intervals)
                .collect();
            let conditions = Conditions {
                window: interval(&case["window"]),
                confirmed: &confirmed,
                rejected: &rejected,
            };
            let (mask, status) = build_mask(&i64s(&case["timestamps_ms"]), &conditions).unwrap();
            let expected: Vec<bool> = case["mask"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(bools)
                .collect();
            assert_eq!(mask, expected, "{name}: mask");
            assert_eq!(
                serde_json::to_value(status).unwrap(),
                case["status"],
                "{name}: status"
            );
        }
    }

    #[test]
    fn subtracting_a_rejection_splits_the_domain() {
        let parts = remaining_intervals((0, 10), &[(3, 5)]).unwrap();
        assert_eq!(parts, vec![(0, 2), (6, 10)]);
    }

    #[test]
    fn malformed_intervals_are_errors() {
        assert!(merge_intervals(&[(5, 3)]).is_err());
        assert!(merge_intervals(&[(-1, 3)]).is_err());
        let conditions = Conditions {
            window: (0, 10),
            confirmed: &[None],
            rejected: &[],
        };
        assert!(matches!(
            build_mask(&[0], &conditions),
            Err(ConstraintError::RowCount { .. })
        ));
    }
}
