//! Sequential, read-only retrieval evaluation. Metrics are PROPOSED proxies for
//! operator submissions; identity uses only video ids and source timestamps.

use std::collections::HashSet;
use std::fmt;
use std::path::Path;
use std::process::Command;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::models::http::ModelHttp;
use crate::search::{self, EventQuery, SearchConfig, SearchPath};
use crate::store::{Store, StoreError};

/// Accepted ground-truth schema.
pub const TEST_SET_SCHEMA: &str = "hcmai-query-test-set-v2";
/// Serialized report schema.
pub const REPORT_SCHEMA: &str = "shi-eval-v1";
/// Case kind evaluated by this module.
pub const KIS_KIND: &str = "kis";
/// Ranked cutoffs for the proposed metrics.
pub const DEFAULT_EVAL_KS: &[usize] = &[1, 5, 10, 20];
/// Default interval widening in milliseconds.
pub const DEFAULT_EVAL_TOLERANCE_MS: i64 = 0;
/// Directory under the collection where reports go by default.
pub const EVAL_DIR: &str = "eval";

/// Position-independent subset of the existing test-set format.
#[derive(Debug, Deserialize)]
pub struct TestSet {
    /// Format identifier.
    pub schema_version: String,
    /// Dataset split.
    pub split: Option<String>,
    /// Original source digest.
    pub source_sha256: Option<String>,
    /// Cases in evaluation order.
    pub cases: Vec<TestCase>,
}

/// One query and its acceptable submission coordinates.
#[derive(Debug, Deserialize)]
pub struct TestCase {
    /// Unique query identifier.
    pub query_id: String,
    /// Only KIS is evaluated.
    pub kind: String,
    /// Original query.
    #[serde(default)]
    pub raw_query: String,
    /// Operator supplied events.
    #[serde(default)]
    pub events: Vec<String>,
    /// Acceptable videos and intervals.
    #[serde(default)]
    pub ground_truth: Vec<GroundTruth>,
}

/// Acceptable source-time intervals for a video.
#[derive(Debug, Deserialize)]
pub struct GroundTruth {
    /// Canonical video identifier.
    pub video_id: String,
    /// Inclusive source-time windows; never inferred from frame positions.
    #[serde(default)]
    pub time_windows_ms: Vec<[i64; 2]>,
}

/// Event-selection ablation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventSource {
    /// Use operator supplied events.
    Given,
    /// Use grounded hypotheses; allow whole-query fallback when no LLM is configured.
    Hypothesis,
    /// Search the entire query as one event.
    Whole,
}

impl fmt::Display for EventSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Given => "given",
            Self::Hypothesis => "hypothesis",
            Self::Whole => "whole",
        })
    }
}

impl FromStr for EventSource {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "given" => Ok(Self::Given),
            "hypothesis" => Ok(Self::Hypothesis),
            "whole" => Ok(Self::Whole),
            _ => Err(format!(
                "unknown event source {value}; expected given, hypothesis or whole"
            )),
        }
    }
}

/// Test-set and collection failures.
#[derive(Debug, thiserror::Error)]
pub enum EvalError {
    /// File access failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// JSON parsing failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Unsupported test-set format.
    #[error("unsupported test-set schema: {found}")]
    Schema {
        /// Actual schema identifier.
        found: String,
    },
    /// Ground truth cannot be matched by canonical identity.
    #[error("invalid case {query_id}: {reason}")]
    InvalidCase {
        /// Query identifier.
        query_id: String,
        /// Validation failure.
        reason: String,
    },
    /// Query identifiers must be unique across all kinds.
    #[error("duplicate query id: {0}")]
    DuplicateQuery(String),
    /// Collection access failed.
    #[error(transparent)]
    Store(#[from] StoreError),
}

/// Load and validate KIS ground truth, retaining other kinds for skip counts.
pub fn load_test_set(path: &Path) -> Result<TestSet, EvalError> {
    let set: TestSet = serde_json::from_slice(&std::fs::read(path)?)?;
    if set.schema_version != TEST_SET_SCHEMA {
        return Err(EvalError::Schema {
            found: set.schema_version,
        });
    }
    let mut ids = HashSet::new();
    for case in &set.cases {
        if !ids.insert(&case.query_id) {
            return Err(EvalError::DuplicateQuery(case.query_id.clone()));
        }
        if case.kind != KIS_KIND {
            continue;
        }
        let reason = if case.ground_truth.is_empty() {
            Some("empty ground_truth")
        } else if case
            .ground_truth
            .iter()
            .any(|g| g.video_id.trim().is_empty())
        {
            Some("empty video_id")
        } else if case
            .ground_truth
            .iter()
            .any(|g| g.time_windows_ms.is_empty())
        {
            Some("missing or empty time_windows_ms")
        } else if case
            .ground_truth
            .iter()
            .flat_map(|g| &g.time_windows_ms)
            .any(|[start, end]| *start < 0 || start > end)
        {
            Some("invalid time window")
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(EvalError::InvalidCase {
                query_id: case.query_id.clone(),
                reason: reason.into(),
            });
        }
    }
    Ok(set)
}

/// PROPOSED 1-based (distinct-video rank, path hit rank); None = not found.
pub fn score_paths(
    paths: &[SearchPath],
    truth: &[GroundTruth],
    tolerance_ms: i64,
) -> (Option<usize>, Option<usize>) {
    let mut seen = HashSet::new();
    let mut video_rank = None;
    let mut hit_rank = None;
    let tolerance = tolerance_ms.max(0);
    for (index, path) in paths.iter().enumerate() {
        if seen.insert(&path.video_id)
            && video_rank.is_none()
            && truth.iter().any(|g| g.video_id == path.video_id)
        {
            video_rank = Some(seen.len());
        }
        if hit_rank.is_none()
            && truth.iter().any(|g| {
                g.video_id == path.video_id
                    && g.time_windows_ms.iter().any(|[start, end]| {
                        path.timestamps_ms.iter().any(|t| {
                            *t >= start.saturating_sub(tolerance)
                                && *t <= end.saturating_add(tolerance)
                        })
                    })
            })
        {
            hit_rank = Some(index + 1);
        }
    }
    (video_rank, hit_rank)
}

/// Per-query evidence for the proposed metrics; errors mean not evaluated.
#[derive(Debug, Serialize)]
pub struct QueryOutcome {
    /// Query identifier.
    pub query_id: String,
    /// Events actually searched.
    pub events: Vec<String>,
    /// Distinct-video rank.
    pub video_rank: Option<usize>,
    /// Timestamp-matching path rank.
    pub hit_rank: Option<usize>,
    /// Best path, for investigating misses.
    pub top_path: Option<SearchPath>,
    /// Failure excluded from metric denominators.
    pub error: Option<String>,
}

/// PROPOSED cumulative metric counts, over successfully evaluated cases only.
#[derive(Debug, Serialize)]
pub struct Summary {
    /// All input cases.
    pub cases: usize,
    /// Cases of other kinds.
    pub skipped_non_kis: usize,
    /// Successful searches, including empty results.
    pub evaluated: usize,
    /// Queries that could not be evaluated.
    pub failed: usize,
    /// One row per cutoff, in `ks` order.
    pub at_k: Vec<AtK>,
}

/// Cumulative counts at one cutoff `k`.
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct AtK {
    /// The cutoff.
    pub k: usize,
    /// Queries whose ground-truth video is among the first `k` distinct videos.
    pub video_recall: usize,
    /// Queries with a timestamp hit among the first `k` paths.
    pub timestamp_hits: usize,
}

/// Summarize proposed metrics, excluding failures from all hit counts.
pub fn summarize(outcomes: &[QueryOutcome], skipped_non_kis: usize, ks: &[usize]) -> Summary {
    let evaluated: Vec<_> = outcomes.iter().filter(|o| o.error.is_none()).collect();
    Summary {
        cases: outcomes.len() + skipped_non_kis,
        skipped_non_kis,
        evaluated: evaluated.len(),
        failed: outcomes.len() - evaluated.len(),
        at_k: ks
            .iter()
            .map(|&k| AtK {
                k,
                video_recall: evaluated
                    .iter()
                    .filter(|o| o.video_rank.is_some_and(|r| r <= k))
                    .count(),
                timestamp_hits: evaluated
                    .iter()
                    .filter(|o| o.hit_rank.is_some_and(|r| r <= k))
                    .count(),
            })
            .collect(),
    }
}

/// Evaluate KIS cases sequentially using the same search entry point as serving.
/// A configured LLM yielding an ungrounded fallback is not evaluated; the
/// hypothesis API hides the underlying failure, so only a generic error is available.
pub async fn run(
    store: &Store,
    http: &ModelHttp,
    config: &Config,
    set: &TestSet,
    source: EventSource,
    tolerance_ms: i64,
) -> Vec<QueryOutcome> {
    let mut cfg = config.search.clone();
    cfg.decode.top_paths = cfg
        .decode
        .top_paths
        .max(DEFAULT_EVAL_KS.iter().copied().max().unwrap_or(1));
    let mut outcomes = Vec::new();
    for case in set.cases.iter().filter(|c| c.kind == KIS_KIND) {
        let mut outcome = QueryOutcome {
            query_id: case.query_id.clone(),
            events: Vec::new(),
            video_rank: None,
            hit_rank: None,
            top_path: None,
            error: None,
        };
        let events = match source {
            EventSource::Given => Ok(case.events.clone()),
            EventSource::Whole => Ok(vec![case.raw_query.clone()]),
            EventSource::Hypothesis => crate::hypothesis::hypothesize(
                http,
                config.models.llm.as_ref(),
                &case.raw_query,
                &config.hypothesis,
            )
            .await
            .map_err(|e| e.to_string())
            .and_then(|h| {
                if config.models.llm.is_some() && !h.grounded {
                    Err(
                        "hypothesis failed; configured LLM returned whole-query fallback"
                            .to_string(),
                    )
                } else {
                    Ok(h.events.into_iter().map(|e| e.text).collect())
                }
            }),
        };
        match events {
            Err(error) => outcome.error = Some(error),
            Ok(events) => {
                outcome.events = events;
                let queries: Vec<_> = outcome
                    .events
                    .iter()
                    .map(|text| EventQuery {
                        text: Some(text.clone()),
                        images: Vec::new(),
                    })
                    .collect();
                match search::search(store, http, &config.models, &queries, &cfg, &config.store)
                    .await
                {
                    Ok(result) => {
                        (outcome.video_rank, outcome.hit_rank) =
                            score_paths(&result.paths, &case.ground_truth, tolerance_ms);
                        outcome.top_path = result.paths.into_iter().next();
                    }
                    Err(error) => outcome.error = Some(error.to_string()),
                }
            }
        }
        if let Some(error) = &outcome.error {
            tracing::warn!(query_id = %case.query_id, %error, "query not evaluated");
        }
        tracing::info!(query_id = %case.query_id, video_rank = ?outcome.video_rank, hit_rank = ?outcome.hit_rank, "evaluation case");
        outcomes.push(outcome);
    }
    outcomes
}

/// Reproducibility metadata and PROPOSED retrieval metrics.
#[derive(Serialize)]
pub struct EvalReport {
    /// Report format.
    pub schema: &'static str,
    /// Metric maturity label.
    pub metric_status: &'static str,
    /// Input path as supplied.
    pub test_set: String,
    /// Dataset split.
    pub split: Option<String>,
    /// Source digest copied from input.
    pub source_sha256: Option<String>,
    /// Collection name.
    pub collection: String,
    /// Event selection.
    pub event_source: String,
    /// Interval widening.
    pub tolerance_ms: i64,
    /// Metric cutoffs.
    pub ks: Vec<usize>,
    /// Best-effort repository revision.
    pub revision: Option<String>,
    /// Effective search parameters.
    pub search_config: SearchConfig,
    /// Aggregate counts.
    pub summary: Summary,
    /// Outcomes in file order.
    pub queries: Vec<QueryOutcome>,
}

/// Best-effort short revision, suffixed with `+dirty` for working-tree changes.
pub fn git_revision() -> Option<String> {
    // The source tree the binary was built from, not the caller's cwd: eval is
    // usually run from a data directory.
    let source = env!("CARGO_MANIFEST_DIR");
    let head = Command::new("git")
        .args(["-C", source, "rev-parse", "--short", "HEAD"])
        .output()
        .ok()?;
    if !head.status.success() {
        return None;
    }
    let status = Command::new("git")
        .args(["-C", source, "status", "--porcelain"])
        .output()
        .ok()?;
    if !status.status.success() {
        return None;
    }
    let mut revision = String::from_utf8(head.stdout).ok()?.trim().to_string();
    if !status.stdout.is_empty() {
        revision.push_str("+dirty");
    }
    Some(revision)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    const FIXTURE: &str = "tests/fixtures/eval/test_set.json";
    const START_MS: i64 = 10;
    const END_MS: i64 = 20;
    const SECOND_RANK: usize = 2;
    const FOURTH_RANK: usize = 4;

    fn fixture() -> Value {
        serde_json::from_str(&std::fs::read_to_string(FIXTURE).unwrap()).unwrap()
    }

    fn load_value(value: Value) -> Result<TestSet, EvalError> {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), value.to_string()).unwrap();
        load_test_set(file.path())
    }

    #[test]
    fn load_eval_fixture_keeps_non_kis() {
        let set = load_test_set(Path::new(FIXTURE)).unwrap();
        assert_eq!(set.cases.len(), SECOND_RANK);
        assert_eq!(set.cases[1].kind, "avs");
        assert!(set.cases[1].ground_truth.is_empty());
    }

    #[test]
    fn rejects_wrong_schema() {
        let mut value = fixture();
        value["schema_version"] = json!("wrong");
        assert!(matches!(load_value(value), Err(EvalError::Schema { .. })));
    }

    #[test]
    fn rejects_missing_windows() {
        let mut value = fixture();
        value["cases"][0]["ground_truth"][0]
            .as_object_mut()
            .unwrap()
            .remove("time_windows_ms");
        assert!(matches!(
            load_value(value),
            Err(EvalError::InvalidCase { .. })
        ));
    }

    #[test]
    fn rejects_reversed_or_negative_windows() {
        for window in [[END_MS, START_MS], [-1, END_MS]] {
            let mut value = fixture();
            value["cases"][0]["ground_truth"][0]["time_windows_ms"] = json!([window]);
            assert!(matches!(
                load_value(value),
                Err(EvalError::InvalidCase { .. })
            ));
        }
    }

    #[test]
    fn rejects_empty_video_id() {
        let mut value = fixture();
        value["cases"][0]["ground_truth"][0]["video_id"] = json!("");
        assert!(matches!(
            load_value(value),
            Err(EvalError::InvalidCase { .. })
        ));
    }

    #[test]
    fn rejects_empty_ground_truth() {
        let mut value = fixture();
        value["cases"][0]["ground_truth"] = json!([]);
        assert!(matches!(
            load_value(value),
            Err(EvalError::InvalidCase { .. })
        ));
    }

    #[test]
    fn rejects_duplicate_query_id_even_across_kinds() {
        let mut value = fixture();
        value["cases"][1]["query_id"] = value["cases"][0]["query_id"].clone();
        assert!(matches!(
            load_value(value),
            Err(EvalError::DuplicateQuery(_))
        ));
    }

    fn path(video: &str, timestamp: i64) -> SearchPath {
        SearchPath {
            video_id: video.into(),
            score: 1.0,
            frame_ids: Vec::new(),
            timestamps_ms: vec![timestamp],
        }
    }

    fn truth(video: &str) -> GroundTruth {
        GroundTruth {
            video_id: video.into(),
            time_windows_ms: vec![[START_MS, END_MS]],
        }
    }

    #[test]
    fn distinct_video_rank_differs_from_path_hit_rank() {
        let paths = vec![
            path("other", START_MS),
            path("other", START_MS),
            path("other", START_MS),
            path("target", START_MS),
        ];
        assert_eq!(
            score_paths(&paths, &[truth("target")], 0),
            (Some(SECOND_RANK), Some(FOURTH_RANK))
        );
    }

    #[test]
    fn inclusive_edges_and_tolerance() {
        for timestamp in [START_MS, END_MS] {
            assert_eq!(
                score_paths(&[path("target", timestamp)], &[truth("target")], 0),
                (Some(1), Some(1))
            );
        }
        for timestamp in [START_MS - 1, END_MS + 1] {
            let paths = [path("target", timestamp)];
            assert_eq!(score_paths(&paths, &[truth("target")], 0), (Some(1), None));
            assert_eq!(
                score_paths(&paths, &[truth("target")], 1),
                (Some(1), Some(1))
            );
        }
    }

    #[test]
    fn either_ground_truth_entry_counts() {
        assert_eq!(
            score_paths(
                &[path("second", START_MS)],
                &[truth("first"), truth("second")],
                0
            ),
            (Some(1), Some(1))
        );
        assert_eq!(score_paths(&[], &[truth("first")], 0), (None, None));
    }

    fn outcome(rank: Option<usize>, error: Option<&str>) -> QueryOutcome {
        QueryOutcome {
            query_id: "q".into(),
            events: Vec::new(),
            video_rank: rank,
            hit_rank: rank,
            top_path: None,
            error: error.map(str::to_string),
        }
    }

    #[test]
    fn summary_excludes_failures_and_counts_cumulatively() {
        let outcomes = [
            outcome(Some(1), None),
            outcome(Some(SECOND_RANK), None),
            outcome(None, None),
            outcome(Some(1), Some("failed")),
        ];
        let summary = summarize(&outcomes, 1, DEFAULT_EVAL_KS);
        assert_eq!(summary.cases, outcomes.len() + 1);
        assert_eq!(summary.evaluated, outcomes.len() - 1);
        assert_eq!(summary.failed, 1);
        let ks: Vec<usize> = summary.at_k.iter().map(|row| row.k).collect();
        assert_eq!(ks, DEFAULT_EVAL_KS);
        for (index, row) in summary.at_k.iter().enumerate() {
            let expected = if index == 0 { 1 } else { SECOND_RANK };
            assert_eq!(row.video_recall, expected);
            assert_eq!(row.timestamp_hits, expected);
        }
    }

    #[test]
    fn event_source_round_trips() {
        for source in [
            EventSource::Given,
            EventSource::Hypothesis,
            EventSource::Whole,
        ] {
            assert_eq!(source.to_string().parse::<EventSource>().unwrap(), source);
        }
        assert!("unknown".parse::<EventSource>().is_err());
    }
}
