//! Robust quantile calibration and per-event reliability of one component.
//!
//! Port of `hcmai/retrieval/evidence/calibration.py` (`calibrate_component`).
//! Each event row is clipped to the `[q_low, q_high]` quantiles of its
//! supported frames and min-max scaled to `[0, 1]`. Reliability measures how
//! far the row's top values stand above its median (contrast mode) or whether
//! any lexical hit exists (binary mode). Unsupported frames stay 0.
//!
//! `q_high` defaults to 1.0 on purpose: retrieval ranks on the upper tail, and
//! clipping it would tie the very frames the ranking depends on.

use serde::{Deserialize, Serialize};

use super::Matrix;

/// Lower clipping quantile.
pub const DEFAULT_CALIB_Q_LOW: f64 = 0.05;
/// Upper clipping quantile (1.0 = no upper clipping, see module docs).
pub const DEFAULT_CALIB_Q_HIGH: f64 = 1.0;
/// Fraction of supported frames averaged as the "top" in contrast reliability.
pub const DEFAULT_CALIB_TOP_FRACTION: f64 = 0.01;
/// Cap on the number of top frames averaged.
pub const DEFAULT_CALIB_TOP_K_MAX: usize = 128;
/// Spans at or below this are treated as constant.
pub const DEFAULT_CALIB_EPS: f64 = 1e-6;

/// Quantile used as the row median.
const MEDIAN_QUANTILE: f64 = 0.5;
/// Lower quartile of the interquartile range.
const IQR_LOW_QUANTILE: f64 = 0.25;
/// Upper quartile of the interquartile range.
const IQR_HIGH_QUANTILE: f64 = 0.75;

/// Calibration hyperparameters (`[search.fusion.calibration]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CalibrationConfig {
    /// See [`DEFAULT_CALIB_Q_LOW`].
    pub q_low: f64,
    /// See [`DEFAULT_CALIB_Q_HIGH`].
    pub q_high: f64,
    /// See [`DEFAULT_CALIB_TOP_FRACTION`].
    pub top_fraction: f64,
    /// See [`DEFAULT_CALIB_TOP_K_MAX`].
    pub top_k_max: usize,
    /// See [`DEFAULT_CALIB_EPS`].
    pub eps: f64,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            q_low: DEFAULT_CALIB_Q_LOW,
            q_high: DEFAULT_CALIB_Q_HIGH,
            top_fraction: DEFAULT_CALIB_TOP_FRACTION,
            top_k_max: DEFAULT_CALIB_TOP_K_MAX,
            eps: DEFAULT_CALIB_EPS,
        }
    }
}

/// How reliability is derived from a calibrated row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReliabilityMode {
    /// Robust z-score of the top mean over the median (dense components).
    Contrast,
    /// 1 if any supported value is positive, else 0 (BM25 components).
    Binary,
}

/// Which cells of a row inform calibration statistics.
#[derive(Debug, Clone, Copy)]
pub enum Support<'a> {
    /// Every frame.
    All,
    /// Frames whose coverage flag is set (same mask for every event).
    Coverage(&'a [bool]),
    /// Cells with a raw score > 0 (lexical hits).
    Positive,
}

/// Calibrated scores and per-event reliability.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibrated {
    /// `[event_count, frame_count]` in `[0, 1]`.
    pub scores: Matrix,
    /// `[event_count]` in `[0, 1]`.
    pub reliability: Vec<f32>,
}

/// numpy's default ("linear") quantile of an ascending, non-empty slice.
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    let position = q * (sorted.len() - 1) as f64;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    sorted[low] + (sorted[high] - sorted[low]) * (position - low as f64)
}

/// Calibrate every event row of `raw`; see the module docs.
// parallel arrays indexed by the same frame/event
#[allow(clippy::needless_range_loop)]
pub fn calibrate(
    raw: &Matrix,
    support: Support,
    mode: ReliabilityMode,
    cfg: &CalibrationConfig,
) -> Calibrated {
    let (events, frames) = (raw.rows(), raw.cols());
    let mut scores = Matrix::zeros(events, frames);
    let mut reliability = vec![0.0_f32; events];

    for e in 0..events {
        let row = raw.row(e);

        // A flat row carries no ranking information at all.
        if peak_to_peak(row) <= cfg.eps {
            continue;
        }

        let indices: Vec<usize> = (0..frames)
            .filter(|&f| is_supported(support, row, f))
            .collect();
        if indices.is_empty() {
            continue;
        }
        let values: Vec<f64> = indices.iter().map(|&f| f64::from(row[f])).collect();
        let out = scores.row_mut(e);

        if indices.len() == 1 {
            let positive = values[0] > 0.0;
            out[indices[0]] = if positive { 1.0 } else { 0.0 };
            reliability[e] = if mode == ReliabilityMode::Binary || positive {
                1.0
            } else {
                0.0
            };
            continue;
        }

        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);
        let low = quantile(&sorted, cfg.q_low);
        let high = quantile(&sorted, cfg.q_high);
        let span = high - low;
        let any_positive = values.iter().any(|&v| v > 0.0);

        if span > cfg.eps {
            for (&f, &v) in indices.iter().zip(&values) {
                out[f] = ((v.clamp(low, high) - low) / span) as f32;
            }
        } else if mode == ReliabilityMode::Binary && any_positive {
            // Equal-strength lexical hits are still exact evidence; their lack
            // of internal contrast must not erase every supported match.
            for &f in &indices {
                out[f] = 1.0;
            }
        }

        reliability[e] = match mode {
            ReliabilityMode::Binary => {
                if any_positive {
                    1.0
                } else {
                    0.0
                }
            }
            ReliabilityMode::Contrast if span <= cfg.eps => 0.0,
            ReliabilityMode::Contrast => contrast_reliability(&sorted, cfg),
        };
    }

    Calibrated {
        scores,
        reliability,
    }
}

fn is_supported(support: Support, row: &[f32], frame: usize) -> bool {
    match support {
        Support::All => true,
        Support::Coverage(mask) => mask[frame],
        Support::Positive => row[frame] > 0.0,
    }
}

fn peak_to_peak(row: &[f32]) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min = row.iter().copied().fold(f32::INFINITY, f32::min);
    f64::from(max - min)
}

/// `z / (1 + z)` with `z = max(top_mean − median, 0) / (IQR + eps)`.
fn contrast_reliability(sorted: &[f64], cfg: &CalibrationConfig) -> f32 {
    let count = sorted.len();
    let top_k = ((count as f64 * cfg.top_fraction).ceil() as usize)
        .max(1)
        .min(cfg.top_k_max);

    let median = quantile(sorted, MEDIAN_QUANTILE);
    let iqr = quantile(sorted, IQR_HIGH_QUANTILE) - quantile(sorted, IQR_LOW_QUANTILE);
    let top_mean = sorted[count - top_k..].iter().sum::<f64>() / top_k as f64;

    let robust_z = (top_mean - median).max(0.0) / (iqr + cfg.eps);
    (robust_z / (1.0 + robust_z)).clamp(0.0, 1.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_close, bools, f32s, load, matrix};

    #[test]
    fn quantile_matches_numpy_linear() {
        let sorted = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(quantile(&sorted, 0.25), 1.75);
        assert_eq!(quantile(&sorted, 0.5), 2.5);
        assert_eq!(quantile(&sorted, 1.0), 4.0);
    }

    #[test]
    fn calibrate_matches_python_reference() {
        let fixture = load("calibrate.json");
        for case in fixture["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let raw = matrix(&case["raw"]);
            let coverage = case["coverage"]
                .as_array()
                .map(|_| bools(&case["coverage"]));
            let support = match case["support"].as_str().unwrap() {
                "all" => Support::All,
                "positive" => Support::Positive,
                "coverage" => Support::Coverage(coverage.as_deref().unwrap()),
                other => panic!("unknown support {other}"),
            };
            let mode = match case["mode"].as_str().unwrap() {
                "contrast" => ReliabilityMode::Contrast,
                "binary" => ReliabilityMode::Binary,
                other => panic!("unknown mode {other}"),
            };

            let result = calibrate(&raw, support, mode, &CalibrationConfig::default());

            let expected = matrix(&case["scores"]);
            for e in 0..raw.rows() {
                assert_close(
                    result.scores.row(e),
                    expected.row(e),
                    &format!("{name} row {e}"),
                );
            }
            assert_close(
                &result.reliability,
                &f32s(&case["reliability"]),
                &format!("{name} reliability"),
            );
        }
    }
}
