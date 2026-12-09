//! Helpers for unit tests that replay golden fixtures generated from the
//! Python reference (`tests/fixtures/gen_plan2_fixtures.py`). Test-only.

// Some helpers (`i64s`, `flat_bools`, `assert_close_f64`) are consumed only by
// the fixture tests of later tasks (fusion, ASR projection, DP).
#![allow(dead_code)]

use std::path::Path;

use serde_json::Value;

use crate::score::Matrix;

/// Absolute tolerance when comparing Rust results with Python float32 output.
pub const FIXTURE_TOLERANCE: f64 = 1e-5;

/// Fixture directory relative to the crate root.
const FIXTURE_DIR: &str = "tests/fixtures/plan2";

/// Parse one fixture file.
pub fn load(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURE_DIR)
        .join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read fixture {path:?}: {e}"));
    serde_json::from_str(&text).unwrap()
}

/// JSON number array → `Vec<f32>`.
pub fn f32s(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

/// JSON integer array → `Vec<i64>`.
pub fn i64s(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

/// JSON bool array → `Vec<bool>`.
pub fn bools(value: &Value) -> Vec<bool> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_bool().unwrap())
        .collect()
}

/// JSON 2-D bool array → row-major flat `Vec<bool>`.
pub fn flat_bools(value: &Value) -> Vec<bool> {
    value.as_array().unwrap().iter().flat_map(bools).collect()
}

/// JSON 2-D number array → `Matrix`.
pub fn matrix(value: &Value) -> Matrix {
    Matrix::from_rows(value.as_array().unwrap().iter().map(f32s).collect())
}

/// Element-wise comparison within `FIXTURE_TOLERANCE`.
pub fn assert_close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(*a) - f64::from(*e)).abs() <= FIXTURE_TOLERANCE,
            "{what}[{i}]: got {a}, expected {e}"
        );
    }
}

/// Scalar f64 comparison within `FIXTURE_TOLERANCE`.
pub fn assert_close_f64(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= FIXTURE_TOLERANCE,
        "{what}: got {actual}, expected {expected}"
    );
}
