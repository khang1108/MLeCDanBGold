//! `manifest.json`: which model, endpoint and parameters produced each ingest step.
//!
//! Replaces the Python lineage/versioning system with one small JSON file that
//! is rewritten atomically (write temp file, then rename).

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{io_err, IngestError, Result};

/// Suffix of the temporary file used for atomic rewrite.
const TMP_SUFFIX: &str = "tmp";

/// Whole manifest: one record per step name.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Manifest {
    /// Step name → latest run.
    pub steps: BTreeMap<String, StepRecord>,
}

/// Parameters of the latest completed run of a step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    /// Models, endpoints and tunables used (free-form JSON).
    pub params: Value,
    /// Completion time, seconds since the Unix epoch.
    pub finished_at_unix: u64,
}

/// Insert/replace the record of `step` in the manifest at `path`.
pub fn record_step(path: &Path, step: &str, params: Value) -> Result<()> {
    let mut manifest: Manifest = if path.exists() {
        let text = std::fs::read_to_string(path).map_err(io_err(path))?;
        serde_json::from_str(&text).map_err(|source| IngestError::Json {
            path: path.to_path_buf(),
            line: 0,
            source,
        })?
    } else {
        Manifest::default()
    };

    let finished_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default();
    manifest.steps.insert(
        step.to_string(),
        StepRecord {
            params,
            finished_at_unix,
        },
    );

    let tmp = path.with_extension(TMP_SUFFIX);
    let text = serde_json::to_string_pretty(&manifest).map_err(|source| IngestError::Json {
        path: path.to_path_buf(),
        line: 0,
        source,
    })?;
    std::fs::write(&tmp, text).map_err(io_err(&tmp))?;
    std::fs::rename(&tmp, path).map_err(io_err(path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn records_accumulate_per_step() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest.json");
        record_step(&path, "keyframes", json!({"interval_ms": 1000})).unwrap();
        record_step(&path, "asr", json!({"model": "whisper"})).unwrap();
        let manifest: Manifest =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            manifest.steps["keyframes"].params,
            json!({"interval_ms": 1000})
        );
        assert_eq!(manifest.steps["asr"].params, json!({"model": "whisper"}));
    }
}
