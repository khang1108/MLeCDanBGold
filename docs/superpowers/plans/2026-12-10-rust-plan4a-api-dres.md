# Plan 4a: HTTP API and DRES client — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `shi serve --collection X` exposes the spec §6 API (hypothesis, search with
Evidence Snapshot, EventTrail re-decode, keyframes, video stream with Range, a video's
keyframe timeline) and DRES v2 submission and result logging for several operators.

**Architecture:** `src/dres.rs` is a self-contained DRES v2 client. It keeps one
session token per operator (`user_id`), with credentials from `SHI_DRES_USERS_JSON`.
Its wire format, error classification, redaction and outcome mapping are pure,
unit-tested functions. `src/api/` holds thin axum handlers over a shared
`AppState` (config, `Store`, `ModelHttp`, `Mutex<SnapshotStore>`, a
`video_id → source path` map, optional `Dres`). Handlers parse, call existing
library functions (`hypothesize`, `search::search`, `trail::run`), and shape JSON.
Every error is `{ "error": { "code", "message" } }`.

**Tech Stack:** Rust 2021, axum 0.8, tower 0.5 (`util`), tower-http 0.6 (`cors`, `fs`),
reqwest 0.12 (already present), regex 1, tokio.

**Spec:** `docs/specs/2026-12-rust-rewrite.md` (§5.3–5.5, §6, §7 DRES row, §9).
Plan 4b (separate, written after this lands) prunes `frontend/` to the KIS flow
on this API and deletes the remaining Python.

## Global Constraints

- **No ghost numbers.** Every meaningful literal is a named `const` (tunables are `pub const DEFAULT_…` overridable from `shi.toml`). `0`, `1`, `-1` are allowed as indices, increments and identities. HTTP statuses use `StatusCode::…` names.
- `//!` doc on every non-trivial file, `///` on every public item. Comments say *why*.
- Errors: a `thiserror` enum per module; `anyhow` only in `main.rs`.
- Logging with `tracing`. Never log or return DRES passwords or session tokens. Never put a `reqwest::Error`'s text into a DRES error, because its URL carries `?session=`.
- Secrets only from env or `.env`: `SHI_DRES_USERS_JSON`. `shi.toml` holds only non-secret DRES settings.
- `api/` does no scoring, decoding or model logic inline.
- A DRES submission POST is **never** retried automatically. Reads (evaluation list, current task) retry once after re-login on 401.
- Admin task control (switch/start/abort) is **not** ported.
- No HTTP-mocking frameworks. DRES request building and response parsing are tested as pure functions. API handlers are tested in-process with `tower::ServiceExt::oneshot`.
- Build memory: every cargo command runs as `systemd-run --user --scope -q -p MemoryMax=8G cargo …`, one at a time (`jobs=1` is set in `.cargo/config.toml`). Inside the Codex sandbox, run `cargo …` directly.
- Executors never run git write commands. The orchestrator commits the listed paths with `git commit -- <paths>`. Never stage `paper/`, `serving.sh` or `uv.lock`.
- Each task ends green on: `cargo test`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check`.

## File Structure

| File | Responsibility |
|---|---|
| `src/dres.rs` (new) | DRES config, credentials, wire types, classification and redaction, outcome mapping, result-log builder (Task 1); `Dres` HTTP client with the per-operator session cache (Task 2) |
| `src/api/mod.rs` (new) | `ServeConfig`, `AppState`, `ApiError`, `router`, `serve`, `/health`, the test helpers |
| `src/api/retrieval.rs` (new) | `/hypothesis`, `/search`, `/trail/decode` |
| `src/api/media.rs` (new) | `/frames/{video_id}/{timestamp_ms}`, `/videos/{video_id}/stream`, `/videos/{video_id}/frames` |
| `src/api/dres.rs` (new) | `/dres/session/{user_id}`, `/dres/evaluations/{user_id}`, `/dres/task/{user_id}`, `/submit`, best-effort result logging |
| `src/store/mod.rs`, `src/store/arrow_io.rs` | `TimelineFrame`, `Store::read_video_timeline` (Task 5) |
| `src/config.rs` | `Config.serve`, `Config.dres` |
| `src/lib.rs` | `pub mod api; pub mod dres;` |
| `src/main.rs` | `shi serve` |
| `src/test_util.rs` | `MINIMAL_CONFIG` |
| `Cargo.toml` | axum, tower, tower-http, regex |
| `shi.toml.example`, `.env.example`, spec §6/§11 | docs (Task 7) |

---

### Task 1: DRES wire format and pure logic

**Files:**
- Create: `src/dres.rs`
- Modify: `src/lib.rs` (add `pub mod dres;`), `src/config.rs` (add `dres` field + test), `Cargo.toml` (add `regex = "1"`)

**Interfaces:**
- Consumes: `crate::search::SearchPath { video_id, score, frame_ids, timestamps_ms }`.
- Produces (used by Tasks 2, 6):
  - `pub struct DresConfig { pub base_url: String, pub timeout_ms: u64, pub evaluation_id: Option<String>, pub media_id_prefix_to_strip: String }`
  - `pub const DEFAULT_DRES_TIMEOUT_MS: u64`, `pub const DRES_USERS_ENV: &str = "SHI_DRES_USERS_JSON"`
  - `pub struct Credential { pub username: String, /* password private */ }`, with `Credential::new(username, password)` and `fn password(&self) -> &str` (crate-visible)
  - `pub fn parse_credentials(raw: &str) -> Result<HashMap<String, Credential>, DresError>`
  - `pub fn normalize_base_url(raw: &str) -> String`
  - `pub enum Operation { Login, ListEvaluations, CurrentTask, Submit, LogResult }` (Copy, Display)
  - `pub enum DresError { Config(&'static str), UnknownUser(String), NotConnected(String), Unauthorized{operation, detail}, NoActiveTask(String), Rejected{operation, detail}, Unavailable{operation, detail}, EvaluationSelection, InvalidAnswer(&'static str) }`
  - `pub fn classify(operation: Operation, status: StatusCode, detail: String) -> DresError`
  - `pub fn safe_detail(status: StatusCode, body: &[u8], secrets: &[&str]) -> String`, `pub fn redact(text: &str) -> String`
  - `pub struct TaskTemplate { name, task_group, task_type, duration: Option<i64> }`, `pub struct Evaluation { id, name, kind, status, task_templates }`
  - `pub fn select_active(evaluations: &[Evaluation]) -> Result<String, DresError>`
  - `pub struct Answer`, `pub struct Submission`, `pub fn temporal_answer(video_id, timestamp_ms, prefix) -> Result<Answer, DresError>`, `pub fn kis_submission(task_name, answer) -> Submission`, `pub fn media_item_name(video_id, prefix) -> Result<String, DresError>`
  - `pub enum Verdict`, `pub fn parse_submission_status(body: &[u8]) -> Result<Verdict, DresError>`, `pub fn parse_status(operation, body: &[u8]) -> Result<(), DresError>`
  - `pub enum SubmitOutcome { Recorded{verdict, message}, NotRecorded{reason, message}, Unknown{message} }`, `pub fn outcome(result: Result<Verdict, DresError>) -> SubmitOutcome`
  - `pub enum LogCategory { Text, Image }`, `pub struct ResultLog`, `pub fn result_log(now_ms: i64, query: &str, category: LogCategory, paths: &[SearchPath], prefix: &str) -> ResultLog`
  - `Config.dres: Option<DresConfig>`

Behavioral reference: `src/hcmai/vbs/{client,config,models,service}.py` and `src/hcmai/api/result_logging.py`. Read them before starting.

- [ ] **Step 1: Write the failing tests** at the bottom of `src/dres.rs` (create the file with only `//!` doc plus this module first so it compiles to failures).

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SECRET: &str = "hunter2";

    #[test]
    fn credentials_parse_and_hide_password() {
        let raw = format!(r#"{{"op-1": {{"username": "alice", "password": "{SECRET}"}}}}"#);
        let creds = parse_credentials(&raw).unwrap();
        assert_eq!(creds["op-1"].username, "alice");
        assert_eq!(creds["op-1"].password(), SECRET);
        assert!(!format!("{:?}", creds["op-1"]).contains(SECRET));
    }

    #[test]
    fn bad_credentials_never_echo_input() {
        for raw in [
            "not json".to_string(),
            "[]".to_string(),
            format!(r#"{{"op": {{"username": "", "password": "{SECRET}"}}}}"#),
            format!(r#"{{"  ": {{"username": "a", "password": "{SECRET}"}}}}"#),
            r#"{"op": {"username": "a", "password": ""}}"#.to_string(),
        ] {
            let err = parse_credentials(&raw).unwrap_err();
            assert!(matches!(err, DresError::Config(_)));
            assert!(!err.to_string().contains(SECRET));
        }
    }

    #[test]
    fn base_url_drops_trailing_slash_and_api_prefix() {
        assert_eq!(normalize_base_url("https://dres.org/"), "https://dres.org");
        assert_eq!(normalize_base_url("https://dres.org/api/v2/"), "https://dres.org");
        assert_eq!(normalize_base_url("https://dres.org/x"), "https://dres.org/x");
    }

    #[test]
    fn media_item_name_strips_exact_prefix_only() {
        assert_eq!(media_item_name("v3c_00001", "v3c_").unwrap(), "00001");
        assert_eq!(media_item_name("00001", "v3c_").unwrap(), "00001");
        assert_eq!(media_item_name("00001", "").unwrap(), "00001");
        assert!(media_item_name("v3c_", "v3c_").is_err());
        assert!(media_item_name("  ", "").is_err());
    }

    #[test]
    fn kis_submission_has_dres_wire_shape() {
        let answer = temporal_answer("v3c_00001", 12_340, "v3c_").unwrap();
        let body = serde_json::to_value(kis_submission("task-7", answer)).unwrap();
        assert_eq!(
            body,
            json!({"answerSets": [{"taskName": "task-7", "answers": [
                {"mediaItemName": "00001", "start": 12340, "end": 12340}
            ]}]})
        );
        assert!(matches!(
            temporal_answer("v", -1, ""),
            Err(DresError::InvalidAnswer(_))
        ));
    }

    #[test]
    fn submission_status_parsing() {
        let ok = br#"{"status": true, "submission": "CORRECT", "description": "ok"}"#;
        assert_eq!(parse_submission_status(ok).unwrap(), Verdict::Correct);
        let refused = br#"{"status": false, "submission": "WRONG", "description": "late session=abc"}"#;
        match parse_submission_status(refused).unwrap_err() {
            DresError::Rejected { detail, .. } => {
                assert!(detail.contains("late"));
                assert!(!detail.contains("abc"));
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(matches!(
            parse_submission_status(b"{}"),
            Err(DresError::Unavailable { .. })
        ));
    }

    #[test]
    fn status_body_parsing() {
        assert!(parse_status(Operation::LogResult, b"").is_ok());
        assert!(parse_status(Operation::LogResult, br#"{"status": true, "description": "x"}"#).is_ok());
        assert!(matches!(
            parse_status(Operation::LogResult, br#"{"status": false, "description": "no"}"#),
            Err(DresError::Rejected { .. })
        ));
        assert!(matches!(
            parse_status(Operation::LogResult, b"garbage"),
            Err(DresError::Unavailable { .. })
        ));
    }

    #[test]
    fn classification_follows_python_reference() {
        let d = || "x".to_string();
        assert!(matches!(classify(Operation::Submit, StatusCode::UNAUTHORIZED, d()), DresError::Unauthorized { .. }));
        assert!(matches!(classify(Operation::CurrentTask, StatusCode::NOT_FOUND, d()), DresError::NoActiveTask(_)));
        assert!(matches!(classify(Operation::Submit, StatusCode::NOT_FOUND, d()), DresError::Rejected { .. }));
        assert!(matches!(classify(Operation::Submit, StatusCode::PRECONDITION_FAILED, d()), DresError::Rejected { .. }));
        assert!(matches!(
            classify(Operation::Submit, StatusCode::INTERNAL_SERVER_ERROR, "Task is Not Running".into()),
            DresError::Rejected { .. }
        ));
        assert!(matches!(
            classify(Operation::ListEvaluations, StatusCode::INTERNAL_SERVER_ERROR, "Task is not running".into()),
            DresError::Unavailable { .. }
        ));
    }

    #[test]
    fn safe_detail_redacts_secrets_and_sessions() {
        let body = format!(r#"{{"description": "bad {SECRET} session=tok123&x"}}"#);
        let detail = safe_detail(StatusCode::BAD_REQUEST, body.as_bytes(), &[SECRET]);
        assert!(!detail.contains(SECRET));
        assert!(!detail.contains("tok123"));
        assert!(detail.contains(REDACTED));
        assert_eq!(
            safe_detail(StatusCode::BAD_GATEWAY, b"<html>", &[]),
            "DRES returned HTTP 502 Bad Gateway"
        );
        let long = format!(r#"{{"description": "{}"}}"#, "a".repeat(MAX_DETAIL_CHARS * 2));
        assert_eq!(
            safe_detail(StatusCode::BAD_REQUEST, long.as_bytes(), &[]).chars().count(),
            MAX_DETAIL_CHARS
        );
    }

    #[test]
    fn evaluations_read_camel_case_and_write_snake_case() {
        let raw = json!([
            {"id": "e1", "name": "VBS", "type": "SYNCHRONOUS", "status": "ACTIVE", "templateId": "t",
             "teams": [], "taskTemplates": [{"name": "k1", "taskGroup": "KIS", "taskType": "KIS-V", "duration": 300}]},
            {"id": "e2", "name": "old", "type": "SYNCHRONOUS", "status": "TERMINATED", "templateId": "t",
             "teams": [], "taskTemplates": []}
        ]);
        let evals: Vec<Evaluation> = serde_json::from_value(raw).unwrap();
        assert_eq!(evals[0].task_templates[0].task_group, "KIS");
        assert_eq!(select_active(&evals).unwrap(), "e1");
        let out = serde_json::to_value(&evals[0].task_templates[0]).unwrap();
        assert_eq!(out["task_group"], "KIS");

        let both_active: Vec<Evaluation> = evals
            .iter()
            .cloned()
            .map(|mut e| { e.status = ACTIVE_STATUS.into(); e })
            .collect();
        assert!(matches!(select_active(&both_active), Err(DresError::EvaluationSelection)));
        assert!(matches!(select_active(&[]), Err(DresError::EvaluationSelection)));
    }

    #[test]
    fn outcome_mapping() {
        assert!(matches!(outcome(Ok(Verdict::Wrong)), SubmitOutcome::Recorded { verdict: Verdict::Wrong, .. }));
        let auth = DresError::Unauthorized { operation: Operation::Submit, detail: "x".into() };
        assert!(matches!(outcome(Err(auth)), SubmitOutcome::NotRecorded { reason: NotRecordedReason::AuthRejected, .. }));
        let rejected = DresError::Rejected { operation: Operation::Submit, detail: "ended".into() };
        match outcome(Err(rejected)) {
            SubmitOutcome::NotRecorded { reason, message } => {
                assert_eq!(reason, NotRecordedReason::Rejected);
                assert_eq!(message, "ended");
            }
            other => panic!("unexpected {other:?}"),
        }
        let down = DresError::Unavailable { operation: Operation::Submit, detail: "timed out".into() };
        assert!(matches!(outcome(Err(down)), SubmitOutcome::Unknown { .. }));
        let json = serde_json::to_value(outcome(Ok(Verdict::Correct))).unwrap();
        assert_eq!(json["state"], "recorded");
        assert_eq!(json["verdict"], "CORRECT");
    }

    #[test]
    fn result_log_ranks_paths_by_span() {
        let paths = vec![
            SearchPath { video_id: "v3c_1".into(), score: 2.0, frame_ids: vec![], timestamps_ms: vec![1_000, 4_000] },
            SearchPath { video_id: "v3c_2".into(), score: 1.0, frame_ids: vec![], timestamps_ms: vec![7_000] },
        ];
        let log = serde_json::to_value(result_log(99, "a cat | a dog", LogCategory::Text, &paths, "v3c_")).unwrap();
        assert_eq!(log["timestamp"], 99);
        assert_eq!(log["sortType"], SORT_TYPE_LIST);
        assert_eq!(log["results"][0], json!({"answer": {"mediaItemName": "1", "start": 1000, "end": 4000}, "rank": 1}));
        assert_eq!(log["results"][1]["rank"], 2);
        assert_eq!(log["events"][0], json!({"timestamp": 99, "category": "TEXT", "type": "SEARCH", "value": "a cat | a dog"}));
    }
}
```

And in `src/config.rs` tests:

```rust
    #[test]
    fn dres_section_is_optional_with_default_timeout() {
        assert!(Config::from_toml(MINIMAL).unwrap().dres.is_none());
        let text = format!("{MINIMAL}\n[dres]\nbase_url = \"https://dres.example\"\n");
        let dres = Config::from_toml(&text).unwrap().dres.unwrap();
        assert_eq!(dres.timeout_ms, crate::dres::DEFAULT_DRES_TIMEOUT_MS);
        assert_eq!(dres.evaluation_id, None);
        assert_eq!(dres.media_id_prefix_to_strip, "");
    }
```

- [ ] **Step 2: Run to verify failure**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib dres`
Expected: compile errors (items not defined).

- [ ] **Step 3: Implement** `src/dres.rs` above the tests:

```rust
//! DRES (Distributed Retrieval Evaluation System) API v2 client, client-side
//! operations only: login, evaluation list, current task, submit, result log.
//! Port of `hcmai/vbs/{client,config,models,service}.py` without admin task
//! control (spec §6).
//!
//! Owns DRES wire casing, operator credentials, session tokens, error
//! classification and the submission outcome. Does not own HTTP routing (`api::dres`).
//! Invariants: passwords and session tokens never appear in errors, logs or API
//! responses; a submission POST is never retried automatically.

use std::collections::HashMap;
use std::fmt;
use std::sync::LazyLock;

use regex::Regex;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};

use crate::search::SearchPath;

/// Per-request timeout; DRES is on the critical path of a submission, so fail fast.
pub const DEFAULT_DRES_TIMEOUT_MS: u64 = 3_000;
/// Env var holding `{user_id: {username, password}}` for every operator.
pub const DRES_USERS_ENV: &str = "SHI_DRES_USERS_JSON";

/// API version prefix stripped from a configured base URL (paths add it back).
const API_PREFIX: &str = "/api/v2";
/// DRES descriptions are truncated so a huge error page cannot flood logs.
const MAX_DETAIL_CHARS: usize = 500;
/// Replacement for secrets in error text.
const REDACTED: &str = "[redacted]";
/// Evaluation status that makes a run eligible for automatic selection.
const ACTIVE_STATUS: &str = "ACTIVE";
/// Lower-cased phrases DRES uses when a submission arrives outside a running task.
const REJECTION_PHRASES: &[&str] = &["not running", "ended", "cannot submit", "no active task"];
/// `QueryResultLog.sortType` for a ranked list.
const SORT_TYPE_LIST: &str = "list";
/// `QueryResultLog.resultSetAvailability`, empty as in the Python reference.
const RESULT_SET_AVAILABILITY: &str = "";
/// `QueryEvent.type` of a search interaction.
const SEARCH_EVENT_TYPE: &str = "SEARCH";

const MSG_RECORDED: &str = "DRES recorded the answer";
const MSG_AUTH_REJECTED: &str =
    "DRES rejected this operator's session; reconnect before submitting again";

/// Matches `session=<token>` / `session: <token>` inside text returned by DRES.
static SESSION_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(session\s*[=:]\s*)[^&\s,;]+").expect("session pattern is valid")
});

/// Non-secret DRES settings (`[dres]`). Credentials come from [`DRES_USERS_ENV`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DresConfig {
    /// Server root, e.g. `https://vbs.videobrowsershowdown.org` (a trailing `/api/v2` is accepted).
    pub base_url: String,
    /// See [`DEFAULT_DRES_TIMEOUT_MS`].
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Evaluation to use; `None` = the single ACTIVE evaluation visible to the operator.
    #[serde(default)]
    pub evaluation_id: Option<String>,
    /// Exact prefix removed from `video_id` to form DRES `mediaItemName`.
    #[serde(default)]
    pub media_id_prefix_to_strip: String,
}

fn default_timeout_ms() -> u64 {
    DEFAULT_DRES_TIMEOUT_MS
}

/// One operator's DRES login. `Debug` hides the password.
#[derive(Clone, Deserialize)]
pub struct Credential {
    /// DRES username.
    pub username: String,
    password: String,
}

impl Credential {
    /// Build a credential (tests and env parsing).
    pub fn new(username: impl Into<String>, password: impl Into<String>) -> Self {
        Self { username: username.into(), password: password.into() }
    }

    pub(crate) fn password(&self) -> &str {
        &self.password
    }
}

impl fmt::Debug for Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Credential")
            .field("username", &self.username)
            .field("password", &REDACTED)
            .finish()
    }
}

/// DRES call, named in error messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    /// `POST /api/v2/login`.
    Login,
    /// `GET /api/v2/client/evaluation/list`.
    ListEvaluations,
    /// `GET /api/v2/client/evaluation/currentTask/{id}`.
    CurrentTask,
    /// `POST /api/v2/submit/{id}`.
    Submit,
    /// `POST /api/v2/log/result/{id}`.
    LogResult,
}

impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Operation::Login => "login",
            Operation::ListEvaluations => "list evaluations",
            Operation::CurrentTask => "get current task",
            Operation::Submit => "submit",
            Operation::LogResult => "log results",
        })
    }
}

/// DRES failures. Every message is safe to show to an operator.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DresError {
    /// Invalid `[dres]` settings or credentials env (input text is never echoed).
    #[error("invalid DRES configuration: {0}")]
    Config(&'static str),
    /// No credential is configured for this operator.
    #[error("no DRES credential is configured for user {0:?}")]
    UnknownUser(String),
    /// The operator has not connected (no session token cached).
    #[error("user {0:?} is not connected to DRES")]
    NotConnected(String),
    /// DRES returned 401.
    #[error("DRES {operation} was unauthorized: {detail}")]
    Unauthorized { operation: Operation, detail: String },
    /// DRES has no current task for the evaluation.
    #[error("DRES has no active task: {0}")]
    NoActiveTask(String),
    /// DRES definitively refused the request.
    #[error("DRES rejected {operation}: {detail}")]
    Rejected { operation: Operation, detail: String },
    /// DRES could not be reached or answered unusably; the outcome is unknown.
    #[error("DRES {operation} failed: {detail}")]
    Unavailable { operation: Operation, detail: String },
    /// No evaluation configured and not exactly one ACTIVE evaluation visible.
    #[error("DRES must expose exactly one ACTIVE evaluation when no evaluation_id is configured")]
    EvaluationSelection,
    /// The answer cannot be expressed for DRES.
    #[error("invalid answer: {0}")]
    InvalidAnswer(&'static str),
}

/// Parse `{user_id: {username, password}}`; errors never contain the input.
pub fn parse_credentials(raw: &str) -> Result<HashMap<String, Credential>, DresError> {
    const SHAPE: &str = "SHI_DRES_USERS_JSON must be a JSON object keyed by user id";
    const FIELDS: &str = "each DRES credential needs a non-empty username and password";
    let parsed: HashMap<String, Credential> =
        serde_json::from_str(raw).map_err(|_| DresError::Config(SHAPE))?;
    for (user_id, credential) in &parsed {
        if user_id.trim().is_empty()
            || credential.username.trim().is_empty()
            || credential.password.is_empty()
        {
            return Err(DresError::Config(FIELDS));
        }
    }
    Ok(parsed)
}

/// Drop trailing `/` and a trailing `/api/v2`, so paths can add the prefix uniformly.
pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    trimmed
        .strip_suffix(API_PREFIX)
        .unwrap_or(trimmed)
        .trim_end_matches('/')
        .to_string()
}

/// Map a non-success HTTP status to a typed error (Python `DresClient._request`).
pub fn classify(operation: Operation, status: StatusCode, detail: String) -> DresError {
    let lowered = detail.to_lowercase();
    if status == StatusCode::UNAUTHORIZED {
        DresError::Unauthorized { operation, detail }
    } else if status == StatusCode::NOT_FOUND && operation == Operation::CurrentTask {
        DresError::NoActiveTask(detail)
    } else if matches!(
        status,
        StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND | StatusCode::PRECONDITION_FAILED
    ) || (operation == Operation::Submit
        && REJECTION_PHRASES.iter().any(|p| lowered.contains(p)))
    {
        DresError::Rejected { operation, detail }
    } else {
        DresError::Unavailable { operation, detail: format!("HTTP {status}: {detail}") }
    }
}

/// Short, secret-free description of a failed response.
pub fn safe_detail(status: StatusCode, body: &[u8], secrets: &[&str]) -> String {
    let description = serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v.get("description")?.as_str().map(str::to_string));
    let mut detail = match description {
        Some(text) => text.chars().take(MAX_DETAIL_CHARS).collect(),
        None => format!("DRES returned HTTP {status}"),
    };
    for secret in secrets.iter().filter(|s| !s.is_empty()) {
        detail = detail.replace(secret, REDACTED);
    }
    redact(&detail)
}

/// Replace `session=<token>` occurrences DRES may echo back.
pub fn redact(text: &str) -> String {
    SESSION_PATTERN
        .replace_all(text, format!("${{1}}{REDACTED}"))
        .into_owned()
}

/// `POST /login` response; only the token is kept.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LoginResponse {
    pub session_id: String,
}

/// A task template (also the `currentTask` response). Reads DRES camelCase, writes snake_case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all(deserialize = "camelCase"))]
pub struct TaskTemplate {
    /// Task name; submissions are tied to it.
    pub name: String,
    /// Task group, e.g. `KIS`.
    pub task_group: String,
    /// Task type, e.g. `KIS-V`.
    pub task_type: String,
    /// Duration in seconds, when DRES reports it.
    #[serde(default)]
    pub duration: Option<i64>,
}

/// An evaluation run visible to an operator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all(deserialize = "camelCase"))]
pub struct Evaluation {
    /// Evaluation id used in submit/log paths.
    pub id: String,
    /// Display name.
    pub name: String,
    /// DRES evaluation type.
    #[serde(rename = "type")]
    pub kind: String,
    /// `CREATED`, `ACTIVE` or `TERMINATED`.
    pub status: String,
    /// Task templates of the run.
    #[serde(default)]
    pub task_templates: Vec<TaskTemplate>,
}

/// Id of the single ACTIVE evaluation.
pub fn select_active(evaluations: &[Evaluation]) -> Result<String, DresError> {
    let mut active = evaluations.iter().filter(|e| e.status == ACTIVE_STATUS);
    match (active.next(), active.next()) {
        (Some(only), None) => Ok(only.id.clone()),
        _ => Err(DresError::EvaluationSelection),
    }
}

/// One temporal answer.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Answer {
    /// DRES media item name (see [`media_item_name`]).
    pub media_item_name: String,
    /// Start, milliseconds.
    pub start: i64,
    /// End, milliseconds.
    pub end: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
struct AnswerSet {
    task_name: String,
    answers: Vec<Answer>,
}

/// `ApiClientSubmission` body.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Submission {
    answer_sets: Vec<AnswerSet>,
}

/// `video_id` with the configured prefix removed (exact prefix only).
pub fn media_item_name(video_id: &str, prefix: &str) -> Result<String, DresError> {
    let name = if prefix.is_empty() {
        video_id
    } else {
        video_id.strip_prefix(prefix).unwrap_or(video_id)
    };
    if name.trim().is_empty() {
        return Err(DresError::InvalidAnswer("media item name must not be blank"));
    }
    Ok(name.to_string())
}

/// KIS point answer: `start = end = timestamp_ms` (spec §6).
pub fn temporal_answer(video_id: &str, timestamp_ms: i64, prefix: &str) -> Result<Answer, DresError> {
    if timestamp_ms < 0 {
        return Err(DresError::InvalidAnswer("timestamp_ms must be non-negative"));
    }
    Ok(Answer { media_item_name: media_item_name(video_id, prefix)?, start: timestamp_ms, end: timestamp_ms })
}

/// One answer set for `task_name` holding one answer.
pub fn kis_submission(task_name: &str, answer: Answer) -> Submission {
    Submission {
        answer_sets: vec![AnswerSet { task_name: task_name.to_string(), answers: vec![answer] }],
    }
}

/// DRES judgement of a recorded submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    /// Accepted as correct.
    Correct,
    /// Judged wrong.
    Wrong,
    /// Awaiting judgement.
    Indeterminate,
    /// Cannot be judged.
    Undecidable,
}

#[derive(Deserialize)]
struct SubmissionStatus {
    status: bool,
    #[serde(default)]
    submission: Option<Verdict>,
    #[serde(default)]
    description: String,
}

#[derive(Deserialize)]
struct StatusBody {
    status: bool,
    #[serde(default)]
    description: String,
}

/// Verdict from a 200/202 submit body; DRES must send one.
pub fn parse_submission_status(body: &[u8]) -> Result<Verdict, DresError> {
    let invalid = || DresError::Unavailable {
        operation: Operation::Submit,
        detail: "DRES submission returned an invalid status".into(),
    };
    let parsed: SubmissionStatus = serde_json::from_slice(body).map_err(|_| invalid())?;
    if !parsed.status {
        return Err(DresError::Rejected { operation: Operation::Submit, detail: redact(&parsed.description) });
    }
    parsed.submission.ok_or_else(invalid)
}

/// Success body of a status endpoint; an empty body (async 202) counts as success.
pub fn parse_status(operation: Operation, body: &[u8]) -> Result<(), DresError> {
    if body.is_empty() {
        return Ok(());
    }
    let parsed: StatusBody = serde_json::from_slice(body).map_err(|_| DresError::Unavailable {
        operation,
        detail: "DRES returned an invalid status".into(),
    })?;
    if parsed.status {
        Ok(())
    } else {
        Err(DresError::Rejected { operation, detail: redact(&parsed.description) })
    }
}

/// Why a submission was not recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NotRecordedReason {
    /// DRES refused the answer.
    Rejected,
    /// DRES refused the operator's session.
    AuthRejected,
}

/// What the operator is told after a submit. `Unknown` means "check DRES before resubmitting".
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SubmitOutcome {
    /// DRES recorded the answer with this verdict.
    Recorded { verdict: Verdict, message: String },
    /// DRES definitely did not record the answer.
    NotRecorded { reason: NotRecordedReason, message: String },
    /// The request may or may not have reached DRES.
    Unknown { message: String },
}

/// Map the result of the submit POST itself (not of the lookups before it).
pub fn outcome(result: Result<Verdict, DresError>) -> SubmitOutcome {
    match result {
        Ok(verdict) => SubmitOutcome::Recorded { verdict, message: MSG_RECORDED.into() },
        Err(DresError::Unauthorized { .. }) => SubmitOutcome::NotRecorded {
            reason: NotRecordedReason::AuthRejected,
            message: MSG_AUTH_REJECTED.into(),
        },
        Err(DresError::Rejected { detail, .. }) => {
            SubmitOutcome::NotRecorded { reason: NotRecordedReason::Rejected, message: detail }
        }
        Err(other) => SubmitOutcome::Unknown {
            message: format!("DRES outcome is unknown ({other}); check DRES before submitting again"),
        },
    }
}

/// `QueryEvent.category` of a logged search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum LogCategory {
    /// At least one event has text.
    Text,
    /// Reference images only.
    Image,
}

/// One ranked result.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RankedAnswer {
    /// The answer.
    pub answer: Answer,
    /// 1-based rank.
    pub rank: usize,
}

/// One interaction attached to a result log.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QueryEvent {
    /// Unix epoch milliseconds.
    pub timestamp: i64,
    /// Interaction category.
    pub category: LogCategory,
    /// Interaction type.
    #[serde(rename = "type")]
    pub kind: String,
    /// Query text.
    pub value: String,
}

/// `QueryResultLog` body.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ResultLog {
    timestamp: i64,
    sort_type: String,
    result_set_availability: String,
    results: Vec<RankedAnswer>,
    events: Vec<QueryEvent>,
}

/// Result log of one search. Each path is logged as its span
/// `[first event, last event]` (PROPOSED: Python logged single-frame results).
pub fn result_log(now_ms: i64, query: &str, category: LogCategory, paths: &[SearchPath], prefix: &str) -> ResultLog {
    let results = paths
        .iter()
        .enumerate()
        .filter_map(|(index, path)| {
            let start = *path.timestamps_ms.iter().min()?;
            let end = *path.timestamps_ms.iter().max()?;
            let media_item_name = media_item_name(&path.video_id, prefix).ok()?;
            Some(RankedAnswer { answer: Answer { media_item_name, start, end }, rank: index + 1 })
        })
        .collect();
    ResultLog {
        timestamp: now_ms,
        sort_type: SORT_TYPE_LIST.into(),
        result_set_availability: RESULT_SET_AVAILABILITY.into(),
        results,
        events: vec![QueryEvent {
            timestamp: now_ms,
            category,
            kind: SEARCH_EVENT_TYPE.into(),
            value: query.to_string(),
        }],
    }
}
```

In `src/config.rs` add to `Config`:

```rust
    /// DRES submission settings (`[dres]`); `None` disables DRES routes.
    #[serde(default)]
    pub dres: Option<crate::dres::DresConfig>,
```

In `src/lib.rs` add `pub mod dres;`. In `Cargo.toml` `[dependencies]` add `regex = "1"`.

- [ ] **Step 4: Run tests**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib dres` then `… cargo test --lib config`
Expected: PASS.

- [ ] **Step 5: Full check, then commit** (orchestrator)

```bash
systemd-run --user --scope -q -p MemoryMax=8G cargo clippy --all-targets -- -D warnings && cargo fmt --check
git commit -m "feat(dres): DRES v2 wire format, credentials, redaction and outcome mapping" -- src/dres.rs src/lib.rs src/config.rs Cargo.toml Cargo.lock
```

---

### Task 2: DRES HTTP client with per-operator sessions

**Files:**
- Modify: `src/dres.rs` (add `Dres` and its tests)
- Modify: `tests/e2e_smoke.rs` (ignored live test)

**Interfaces:**
- Consumes: everything Task 1 produced.
- Produces (used by Tasks 3, 6):
  - `pub struct Dres`
  - `Dres::new(cfg: DresConfig, credentials: HashMap<String, Credential>) -> Result<Dres, DresError>`
  - `Dres::from_env(cfg: DresConfig) -> Result<Dres, DresError>`
  - `pub fn media_prefix(&self) -> &str`
  - `pub async fn connect(&self, user_id: &str) -> Result<(), DresError>`
  - `pub async fn is_connected(&self, user_id: &str) -> bool`
  - `pub async fn disconnect(&self, user_id: &str)`
  - `pub async fn evaluations(&self, user_id: &str) -> Result<Vec<Evaluation>, DresError>`
  - `pub async fn resolve_evaluation(&self, user_id: &str) -> Result<String, DresError>`
  - `pub async fn current_task(&self, user_id: &str, evaluation_id: &str) -> Result<TaskTemplate, DresError>`
  - `pub async fn submit(&self, user_id: &str, evaluation_id: &str, submission: &Submission) -> Result<Verdict, DresError>`
  - `pub async fn log_results(&self, user_id: &str, evaluation_id: &str, log: &ResultLog) -> Result<(), DresError>`

- [ ] **Step 1: Write failing tests** (append inside `mod tests` of `src/dres.rs`). None of these touch the network: each fails before any request is sent.

```rust
    /// Port nothing listens on; tests below must fail before any request.
    const UNREACHABLE_URL: &str = "http://127.0.0.1:9";

    fn config(base_url: &str) -> DresConfig {
        DresConfig {
            base_url: base_url.into(),
            timeout_ms: DEFAULT_DRES_TIMEOUT_MS,
            evaluation_id: None,
            media_id_prefix_to_strip: String::new(),
        }
    }

    fn client() -> Dres {
        let creds = HashMap::from([("op-1".to_string(), Credential::new("alice", SECRET))]);
        Dres::new(config(UNREACHABLE_URL), creds).unwrap()
    }

    #[test]
    fn rejects_unsafe_base_urls_and_zero_timeout() {
        for url in ["ftp://dres.org", "not a url", "https://user:pw@dres.org"] {
            assert!(matches!(Dres::new(config(url), HashMap::new()), Err(DresError::Config(_))));
        }
        let mut zero = config(UNREACHABLE_URL);
        zero.timeout_ms = 0;
        assert!(matches!(Dres::new(zero, HashMap::new()), Err(DresError::Config(_))));
    }

    #[test]
    fn urls_escape_segments_and_carry_session() {
        let dres = Dres::new(config("https://dres.org/api/v2/"), HashMap::new()).unwrap();
        let url = dres.url(&["submit", "eval/1"], Some("tok")).unwrap();
        assert_eq!(url.as_str(), "https://dres.org/api/v2/submit/eval%2F1?session=tok");
        let prefixed = Dres::new(config("https://host/dres"), HashMap::new()).unwrap();
        assert_eq!(prefixed.url(&["login"], None).unwrap().as_str(), "https://host/dres/api/v2/login");
    }

    #[tokio::test]
    async fn unknown_and_disconnected_users_fail_without_network() {
        let dres = client();
        assert_eq!(dres.connect("nobody").await, Err(DresError::UnknownUser("nobody".into())));
        assert!(!dres.is_connected("op-1").await);
        assert_eq!(dres.evaluations("op-1").await, Err(DresError::NotConnected("op-1".into())));
        let submission = kis_submission("t", temporal_answer("v", 0, "").unwrap());
        assert_eq!(dres.submit("op-1", "e", &submission).await, Err(DresError::NotConnected("op-1".into())));
    }

    #[tokio::test]
    async fn configured_evaluation_skips_listing() {
        let mut cfg = config(UNREACHABLE_URL);
        cfg.evaluation_id = Some("eval-9".into());
        let dres = Dres::new(cfg, HashMap::new()).unwrap();
        assert_eq!(dres.resolve_evaluation("anyone").await.unwrap(), "eval-9");
    }

    #[tokio::test]
    async fn unreachable_server_is_unavailable_and_secret_free() {
        let err = client().connect("op-1").await.unwrap_err();
        assert!(matches!(err, DresError::Unavailable { operation: Operation::Login, .. }));
        assert!(!err.to_string().contains(SECRET));
    }
```

In `tests/e2e_smoke.rs` add:

```rust
/// Operator id (a key of SHI_DRES_USERS_JSON) used by the live DRES test.
const DRES_USER_ENV: &str = "SHI_E2E_DRES_USER";

#[tokio::test]
#[ignore]
async fn dres_login_and_list_evaluations() {
    let config_path =
        std::env::var(CONFIG_ENV).expect("set SHI_E2E_CONFIG to a shi.toml with [dres]");
    let config = Config::load(std::path::Path::new(&config_path)).unwrap();
    let user = std::env::var(DRES_USER_ENV).expect("set SHI_E2E_DRES_USER");
    let dres = shi::dres::Dres::from_env(config.dres.expect("[dres] is required")).unwrap();
    dres.connect(&user).await.unwrap();
    let evaluations = dres.evaluations(&user).await.unwrap();
    println!("{evaluations:#?}");
}
```

- [ ] **Step 2: Run to verify failure**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib dres`
Expected: compile errors (`Dres` not defined).

- [ ] **Step 3: Implement** (in `src/dres.rs`, after `result_log`; add `use std::time::Duration; use reqwest::{Method, Url}; use tokio::sync::Mutex;` and `use serde::de::DeserializeOwned;`)

```rust
/// URL schemes DRES may be reached over.
const ALLOWED_SCHEMES: &[&str] = &["http", "https"];
/// Query parameter carrying the session token.
const SESSION_PARAM: &str = "session";
/// Path segments of the API prefix.
const API_SEGMENTS: &[&str] = &["api", "v2"];

/// DRES client shared by every operator: one HTTP client, one session token per `user_id`.
pub struct Dres {
    http: reqwest::Client,
    base: Url,
    cfg: DresConfig,
    credentials: HashMap<String, Credential>,
    /// `user_id → session token`. Held across a login so two connects cannot race;
    /// logins are rare, so serializing them is fine.
    sessions: Mutex<HashMap<String, String>>,
}

impl Dres {
    /// Validate settings and build the client (no network).
    pub fn new(cfg: DresConfig, credentials: HashMap<String, Credential>) -> Result<Self, DresError> {
        const BAD_URL: &str = "dres.base_url must be an http(s) URL without embedded credentials";
        let base = Url::parse(&normalize_base_url(&cfg.base_url)).map_err(|_| DresError::Config(BAD_URL))?;
        if !ALLOWED_SCHEMES.contains(&base.scheme())
            || base.host_str().is_none()
            || !base.username().is_empty()
            || base.password().is_some()
        {
            return Err(DresError::Config(BAD_URL));
        }
        if cfg.timeout_ms == 0 {
            return Err(DresError::Config("dres.timeout_ms must be positive"));
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(cfg.timeout_ms))
            .build()
            .map_err(|_| DresError::Config("cannot build the DRES HTTP client"))?;
        Ok(Self { http, base, cfg, credentials, sessions: Mutex::new(HashMap::new()) })
    }

    /// [`Dres::new`] with credentials from [`DRES_USERS_ENV`].
    pub fn from_env(cfg: DresConfig) -> Result<Self, DresError> {
        let raw = std::env::var(DRES_USERS_ENV)
            .map_err(|_| DresError::Config("SHI_DRES_USERS_JSON is not set"))?;
        Self::new(cfg, parse_credentials(&raw)?)
    }

    /// Prefix stripped from `video_id` for `mediaItemName`.
    pub fn media_prefix(&self) -> &str {
        &self.cfg.media_id_prefix_to_strip
    }

    /// Log in `user_id` unless a session is already cached.
    pub async fn connect(&self, user_id: &str) -> Result<(), DresError> {
        let mut sessions = self.sessions.lock().await;
        if !sessions.contains_key(user_id) {
            let token = self.login(user_id).await?;
            sessions.insert(user_id.to_string(), token);
        }
        Ok(())
    }

    /// Whether a session token is cached for `user_id`.
    pub async fn is_connected(&self, user_id: &str) -> bool {
        self.sessions.lock().await.contains_key(user_id)
    }

    /// Forget `user_id`'s session (DRES is not told; tokens expire server-side).
    pub async fn disconnect(&self, user_id: &str) {
        self.sessions.lock().await.remove(user_id);
    }

    /// Evaluations visible to `user_id` (retried once after re-login on 401).
    pub async fn evaluations(&self, user_id: &str) -> Result<Vec<Evaluation>, DresError> {
        let session = self.session(user_id).await?;
        match self.get_json(Operation::ListEvaluations, &["client", "evaluation", "list"], &session).await {
            Err(DresError::Unauthorized { .. }) => {
                let fresh = self.relogin(user_id, &session).await?;
                self.get_json(Operation::ListEvaluations, &["client", "evaluation", "list"], &fresh).await
            }
            other => other,
        }
    }

    /// Configured evaluation, else the single ACTIVE one.
    pub async fn resolve_evaluation(&self, user_id: &str) -> Result<String, DresError> {
        if let Some(id) = &self.cfg.evaluation_id {
            return Ok(id.clone());
        }
        select_active(&self.evaluations(user_id).await?)
    }

    /// Current task of `evaluation_id` (retried once after re-login on 401).
    pub async fn current_task(&self, user_id: &str, evaluation_id: &str) -> Result<TaskTemplate, DresError> {
        let segments = ["client", "evaluation", "currentTask", evaluation_id];
        let session = self.session(user_id).await?;
        match self.get_json(Operation::CurrentTask, &segments, &session).await {
            Err(DresError::Unauthorized { .. }) => {
                let fresh = self.relogin(user_id, &session).await?;
                self.get_json(Operation::CurrentTask, &segments, &fresh).await
            }
            other => other,
        }
    }

    /// Send one submission exactly once. A 401 drops the cached session.
    pub async fn submit(&self, user_id: &str, evaluation_id: &str, submission: &Submission) -> Result<Verdict, DresError> {
        let session = self.session(user_id).await?;
        let url = self.url(&["submit", evaluation_id], Some(&session))?;
        let result = self
            .send(Operation::Submit, Method::POST, url, Some(submission), &[&session], &[StatusCode::OK, StatusCode::ACCEPTED])
            .await
            .and_then(|body| parse_submission_status(&body));
        if matches!(result, Err(DresError::Unauthorized { .. })) {
            self.drop_if_current(user_id, &session).await;
        }
        result
    }

    /// Post one result log (best effort; callers ignore failures).
    pub async fn log_results(&self, user_id: &str, evaluation_id: &str, log: &ResultLog) -> Result<(), DresError> {
        let session = self.session(user_id).await?;
        let url = self.url(&["log", "result", evaluation_id], Some(&session))?;
        let body = self
            .send(Operation::LogResult, Method::POST, url, Some(log), &[&session], &[StatusCode::OK, StatusCode::ACCEPTED])
            .await?;
        parse_status(Operation::LogResult, &body)
    }

    /// `base/api/v2/<segments…>[?session=…]`, each segment percent-encoded.
    pub(crate) fn url(&self, segments: &[&str], session: Option<&str>) -> Result<Url, DresError> {
        let mut url = self.base.clone();
        url.path_segments_mut()
            .map_err(|_| DresError::Config("dres.base_url cannot carry a path"))?
            .pop_if_empty()
            .extend(API_SEGMENTS)
            .extend(segments);
        if let Some(token) = session {
            url.query_pairs_mut().append_pair(SESSION_PARAM, token);
        }
        Ok(url)
    }

    async fn session(&self, user_id: &str) -> Result<String, DresError> {
        self.sessions
            .lock()
            .await
            .get(user_id)
            .cloned()
            .ok_or_else(|| DresError::NotConnected(user_id.to_string()))
    }

    async fn login(&self, user_id: &str) -> Result<String, DresError> {
        let credential = self
            .credentials
            .get(user_id)
            .ok_or_else(|| DresError::UnknownUser(user_id.to_string()))?;
        let body = serde_json::json!({ "username": credential.username, "password": credential.password() });
        let url = self.url(&["login"], None)?;
        let bytes = self
            .send(Operation::Login, Method::POST, url, Some(&body), &[credential.password()], &[StatusCode::OK])
            .await?;
        let login: LoginResponse = serde_json::from_slice(&bytes).map_err(|_| DresError::Unavailable {
            operation: Operation::Login,
            detail: "DRES login returned an invalid response".into(),
        })?;
        Ok(login.session_id)
    }

    /// Replace `stale` with a fresh token unless another request already did.
    async fn relogin(&self, user_id: &str, stale: &str) -> Result<String, DresError> {
        let mut sessions = self.sessions.lock().await;
        if let Some(current) = sessions.get(user_id).filter(|t| t.as_str() != stale) {
            return Ok(current.clone());
        }
        let token = self.login(user_id).await?;
        sessions.insert(user_id.to_string(), token.clone());
        Ok(token)
    }

    async fn drop_if_current(&self, user_id: &str, stale: &str) {
        let mut sessions = self.sessions.lock().await;
        if sessions.get(user_id).map(String::as_str) == Some(stale) {
            sessions.remove(user_id);
        }
    }

    async fn get_json<T: DeserializeOwned>(&self, operation: Operation, segments: &[&str], session: &str) -> Result<T, DresError> {
        let url = self.url(segments, Some(session))?;
        let body = self.send::<()>(operation, Method::GET, url, None, &[session], &[StatusCode::OK]).await?;
        serde_json::from_slice(&body).map_err(|_| DresError::Unavailable {
            operation,
            detail: "DRES returned an invalid response".into(),
        })
    }

    /// One request. Transport errors are reduced to fixed text because
    /// `reqwest::Error` prints the URL, which carries the session token.
    async fn send<B: Serialize + ?Sized>(
        &self,
        operation: Operation,
        method: Method,
        url: Url,
        body: Option<&B>,
        secrets: &[&str],
        accepted: &[StatusCode],
    ) -> Result<Vec<u8>, DresError> {
        let mut request = self.http.request(method, url);
        if let Some(body) = body {
            request = request.json(body);
        }
        let response = request.send().await.map_err(|e| DresError::Unavailable {
            operation,
            detail: if e.is_timeout() { "timed out".into() } else { "network error".into() },
        })?;
        let status = response.status();
        let bytes = response.bytes().await.map_err(|_| DresError::Unavailable {
            operation,
            detail: "response body could not be read".into(),
        })?;
        if accepted.contains(&status) {
            Ok(bytes.to_vec())
        } else {
            Err(classify(operation, status, safe_detail(status, &bytes, secrets)))
        }
    }
}
```

- [ ] **Step 4: Run tests**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib dres`
Expected: PASS (all Task 1 and Task 2 tests).

- [ ] **Step 5: Full check, then commit** (orchestrator)

```bash
git commit -m "feat(dres): DRES client with per-operator sessions; never retries a submit" -- src/dres.rs tests/e2e_smoke.rs
```

---

### Task 3: API skeleton, `/health`, `shi serve`

**Files:**
- Create: `src/api/mod.rs`
- Modify: `src/lib.rs` (`pub mod api;`), `src/config.rs` (`serve` field + test), `src/main.rs` (`Serve` subcommand), `src/test_util.rs` (`MINIMAL_CONFIG`), `Cargo.toml`

**Interfaces:**
- Consumes: `Config`, `CollectionPaths`, `Store::open`, `ModelHttp::new`, `SnapshotStore::new`, `read_jsonl::<VideoRecord>`, `Dres::from_env`.
- Produces (used by Tasks 4–6):
  - `pub struct ServeConfig { pub bind: String, pub cors_origins: Vec<String>, pub max_body_bytes: usize }`
  - `pub struct AppState { pub collection: String, pub config: Config, pub paths: CollectionPaths, pub store: Store, pub http: ModelHttp, pub snapshots: std::sync::Mutex<SnapshotStore>, pub videos: HashMap<String, PathBuf>, pub dres: Option<Dres> }`
  - `pub type SharedState = Arc<AppState>`
  - `AppState::open(config: Config, collection: &str) -> Result<AppState, StartError>`
  - `pub struct ApiError`, `ApiError::new(StatusCode, &'static str, impl Into<String>)`, `ApiError::not_found(code, msg)`, `ApiError::invalid(code, msg)` (422)
  - `pub fn router(state: SharedState) -> Router`
  - `pub async fn serve(state: AppState, bind: &str) -> std::io::Result<()>`
  - test helpers in `api::tests` (pub(crate)): `test_state(dir: &Path) -> AppState`, `call(app: Router, request: Request<Body>) -> (StatusCode, serde_json::Value)`, `get(uri) -> Request<Body>`, `post_json(uri, Value) -> Request<Body>`

- [ ] **Step 1: Dependencies.** In `Cargo.toml` `[dependencies]` add:

```toml
axum = "0.8"
tower = { version = "0.5", features = ["util"] }
tower-http = { version = "0.6", features = ["cors", "fs"] }
```

In `src/test_util.rs` add (copy of the config test's minimal file):

```rust
/// Smallest valid `shi.toml`: only the required model endpoints.
pub const MINIMAL_CONFIG: &str = r#"
[models.caption]
base_url = "http://127.0.0.1:9/v1"
model = "caption"

[models.visual_embed]
base_url = "http://127.0.0.1:9/v1"
model = "siglip2"

[models.text_embed]
base_url = "http://127.0.0.1:9/v1"
model = "bge-m3"

[models.transcribe]
base_url = "http://127.0.0.1:9/v1"
model = "whisper"
"#;
```

- [ ] **Step 2: Write the failing tests** (bottom of `src/api/mod.rs`):

```rust
#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::test_util::MINIMAL_CONFIG;
    use axum::body::Body;
    use axum::http::{header, Request};
    use serde_json::Value;
    use tower::ServiceExt;

    /// Collection name used by API tests.
    pub(crate) const TEST_COLLECTION: &str = "test";

    /// State over an empty collection under `dir` (no DRES, no videos).
    pub(crate) async fn test_state(dir: &Path) -> AppState {
        let mut config = Config::from_toml(MINIMAL_CONFIG).unwrap();
        config.artifacts_root = dir.to_path_buf();
        AppState::open(config, TEST_COLLECTION).await.unwrap()
    }

    pub(crate) fn get(uri: &str) -> Request<Body> {
        Request::get(uri).body(Body::empty()).unwrap()
    }

    pub(crate) fn post_json(uri: &str, body: Value) -> Request<Body> {
        Request::post(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    /// Run one request; returns status and JSON body (`Null` when not JSON).
    pub(crate) async fn call(app: Router, request: Request<Body>) -> (StatusCode, Value) {
        let response = app.oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn health_reports_collection() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(Arc::new(test_state(dir.path()).await));
        let (status, body) = call(app, get("/health")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "ok");
        assert_eq!(body["collection"], TEST_COLLECTION);
        assert_eq!(body["videos"], 0);
        assert_eq!(body["dres"], false);
    }

    #[tokio::test]
    async fn errors_use_the_api_envelope() {
        let response = ApiError::not_found("unknown_snapshot", "gone").into_response();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body, serde_json::json!({"error": {"code": "unknown_snapshot", "message": "gone"}}));
    }

    #[tokio::test]
    async fn cors_allows_configured_origin_only() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(Arc::new(test_state(dir.path()).await));
        let allowed = DEFAULT_CORS_ORIGINS[0];
        let request = |origin: &str| {
            Request::get("/health").header(header::ORIGIN, origin).body(Body::empty()).unwrap()
        };
        let response = app.clone().oneshot(request(allowed)).await.unwrap();
        assert_eq!(response.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN], allowed);
        let response = app.oneshot(request("https://evil.example")).await.unwrap();
        assert!(response.headers().get(header::ACCESS_CONTROL_ALLOW_ORIGIN).is_none());
    }
}
```

In `src/config.rs` tests:

```rust
    #[test]
    fn serve_section_defaults_and_overrides() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(config.serve.bind, crate::api::DEFAULT_BIND_ADDR);
        let text = format!("{MINIMAL}\n[serve]\nbind = \"0.0.0.0:9000\"\ncors_origins = [\"https://ui.example\"]\n");
        let config = Config::from_toml(&text).unwrap();
        assert_eq!(config.serve.bind, "0.0.0.0:9000");
        assert_eq!(config.serve.cors_origins, vec!["https://ui.example".to_string()]);
        assert_eq!(config.serve.max_body_bytes, crate::api::DEFAULT_MAX_BODY_BYTES);
    }
```

- [ ] **Step 3: Run to verify failure**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib api`
Expected: compile errors.

- [ ] **Step 4: Implement `src/api/mod.rs`**

```rust
//! HTTP API of `shi serve` (spec §6): thin axum handlers that parse a request,
//! call into the library, and shape JSON.
//!
//! Owns shared server state, the error envelope `{ "error": { code, message } }`,
//! CORS and body limits. Does not own scoring, decoding, model calls or DRES
//! protocol details; handlers delegate to `search`, `trail`, `hypothesis`, `dres`.
//! The only mutable state is the Evidence Snapshot LRU (spec §2).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

use crate::config::Config;
use crate::constants::VIDEOS_FILE;
use crate::dres::{Dres, DresError};
use crate::ingest::jsonl::read_jsonl;
use crate::ingest::records::VideoRecord;
use crate::ingest::IngestError;
use crate::models::http::ModelHttp;
use crate::paths::CollectionPaths;
use crate::snapshot::SnapshotStore;
use crate::store::{Store, StoreError};

/// Address `shi serve` listens on.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8000";
/// Browser origins allowed to call the API (the React dev server).
pub const DEFAULT_CORS_ORIGINS: &[&str] = &["http://localhost:3000"];
/// Bytes per mebibyte.
const BYTES_PER_MIB: usize = 1 << 20;
/// Request body limit in MiB; base64 reference images make search bodies large.
const DEFAULT_MAX_BODY_MIB: usize = 16;
/// Request body limit in bytes.
pub const DEFAULT_MAX_BODY_BYTES: usize = DEFAULT_MAX_BODY_MIB * BYTES_PER_MIB;
/// Panic message if a handler panicked while holding the snapshot lock.
pub(crate) const SNAPSHOT_LOCK_POISONED: &str = "snapshot store lock poisoned";

/// `[serve]` settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServeConfig {
    /// See [`DEFAULT_BIND_ADDR`].
    pub bind: String,
    /// See [`DEFAULT_CORS_ORIGINS`].
    pub cors_origins: Vec<String>,
    /// See [`DEFAULT_MAX_BODY_BYTES`].
    pub max_body_bytes: usize,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            bind: DEFAULT_BIND_ADDR.into(),
            cors_origins: DEFAULT_CORS_ORIGINS.iter().map(|s| s.to_string()).collect(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }
}

/// Everything handlers share. Immutable except the snapshot LRU and DRES sessions.
pub struct AppState {
    /// Collection being served.
    pub collection: String,
    /// Loaded configuration.
    pub config: Config,
    /// Artifact layout of the collection.
    pub paths: CollectionPaths,
    /// LanceDB tables of the collection.
    pub store: Store,
    /// Shared client for model servers.
    pub http: ModelHttp,
    /// Evidence Snapshots of recent searches. Never held across an `.await`.
    pub snapshots: Mutex<SnapshotStore>,
    /// `video_id → source file`, from `raw/videos.jsonl`.
    pub videos: HashMap<String, PathBuf>,
    /// DRES client when `[dres]` is configured.
    pub dres: Option<Dres>,
}

/// State as handlers receive it.
pub type SharedState = Arc<AppState>;

/// Failures while starting the server.
#[derive(Debug, thiserror::Error)]
pub enum StartError {
    /// The Lance database could not be opened.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// `raw/videos.jsonl` is unreadable.
    #[error(transparent)]
    Videos(#[from] IngestError),
    /// `[dres]` or `SHI_DRES_USERS_JSON` is invalid.
    #[error(transparent)]
    Dres(#[from] DresError),
}

impl AppState {
    /// Open `collection`'s artifacts (read-only use; nothing is regenerated).
    pub async fn open(config: Config, collection: &str) -> Result<Self, StartError> {
        let paths = CollectionPaths::new(config.collection_dir(collection));
        let store = Store::open(&paths.lance_dir()).await?;
        let videos = read_jsonl::<VideoRecord>(&paths.raw(VIDEOS_FILE))?
            .into_iter()
            .map(|v| (v.video_id, v.path))
            .collect();
        let dres = config.dres.clone().map(Dres::from_env).transpose()?;
        Ok(Self {
            collection: collection.to_string(),
            snapshots: Mutex::new(SnapshotStore::new(config.snapshots.max_snapshots)),
            http: ModelHttp::new(),
            config,
            paths,
            store,
            videos,
            dres,
        })
    }
}

/// An error response: HTTP status plus a stable machine-readable code.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl ApiError {
    /// Error with an explicit status.
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self { status, code, message: message.into() }
    }

    /// 404.
    pub fn not_found(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, code, message)
    }

    /// 422: well-formed JSON the server cannot act on.
    pub fn invalid(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::UNPROCESSABLE_ENTITY, code, message)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        if self.status.is_server_error() {
            tracing::error!(code = self.code, message = %self.message, "request failed");
        }
        let body = json!({ "error": { "code": self.code, "message": self.message } });
        (self.status, Json(body)).into_response()
    }
}

/// The whole API.
pub fn router(state: SharedState) -> Router {
    let serve = &state.config.serve;
    let limit = DefaultBodyLimit::max(serve.max_body_bytes);
    let cors = cors_layer(&serve.cors_origins);
    Router::new()
        .route("/health", get(health))
        .with_state(state)
        .layer(limit)
        .layer(cors)
}

/// Listen on `bind` until the process is stopped.
pub async fn serve(state: AppState, bind: &str) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(bind).await?;
    tracing::info!(bind, collection = %state.collection, videos = state.videos.len(), "serving");
    axum::serve(listener, router(Arc::new(state))).await
}

fn cors_layer(origins: &[String]) -> CorsLayer {
    let allowed: Vec<HeaderValue> = origins
        .iter()
        .filter_map(|origin| match HeaderValue::from_str(origin) {
            Ok(value) => Some(value),
            Err(_) => {
                tracing::warn!(origin, "ignoring invalid CORS origin");
                None
            }
        })
        .collect();
    CorsLayer::new()
        .allow_origin(AllowOrigin::list(allowed))
        .allow_methods(Any)
        .allow_headers(Any)
}

async fn health(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let snapshots = state.snapshots.lock().expect(SNAPSHOT_LOCK_POISONED).len();
    Json(json!({
        "status": "ok",
        "collection": state.collection,
        "videos": state.videos.len(),
        "snapshots": snapshots,
        "dres": state.dres.is_some(),
    }))
}
```

`src/config.rs` `Config` gains:

```rust
    /// HTTP server settings (`[serve]`), all optional.
    #[serde(default)]
    pub serve: crate::api::ServeConfig,
```

`src/lib.rs`: `pub mod api;`. Update `main.rs`: module doc no longer says "Serving is added in a later plan"; add to `Command`:

```rust
    /// Serve the HTTP API for one collection.
    Serve {
        #[arg(long)]
        collection: String,
        /// Listen address (overrides `[serve].bind`).
        #[arg(long)]
        bind: Option<String>,
    },
```

and in `match`:

```rust
        Command::Serve { collection, bind } => {
            let bind = bind.unwrap_or_else(|| config.serve.bind.clone());
            let state = shi::api::AppState::open(config, &collection).await?;
            shi::api::serve(state, &bind).await?;
        }
```

(`config` is moved here: change the `match` so `Command::Serve` is the arm that consumes it, or pass `config.clone()`.)

- [ ] **Step 5: Run tests**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib api` then `… cargo test --lib config`
Expected: PASS.

- [ ] **Step 6: Manual smoke**

```bash
cp -n shi.toml.example /tmp/shi-smoke.toml
systemd-run --user --scope -q -p MemoryMax=8G cargo build
./target/debug/shi --config /tmp/shi-smoke.toml serve --collection empty --bind 127.0.0.1:8765 &
sleep 2; curl -s 127.0.0.1:8765/health; kill %1
```
Expected: `{"collection":"empty","dres":false,"snapshots":0,"status":"ok","videos":0}`. This creates `artifacts/empty/lance`; delete it afterwards (`rm -r artifacts/empty`).

- [ ] **Step 7: Full check, then commit** (orchestrator)

```bash
git commit -m "feat(api): axum skeleton, /health, error envelope, CORS; shi serve" -- src/api/mod.rs src/lib.rs src/config.rs src/main.rs src/test_util.rs Cargo.toml Cargo.lock
```

---

### Task 4: Retrieval routes: `/hypothesis`, `/search`, `/trail/decode`

**Files:**
- Create: `src/api/retrieval.rs`
- Modify: `src/api/mod.rs` (`mod retrieval;`, merge routes, `From` impls)

**Interfaces:**
- Consumes:
  - Task 3: `SharedState`, `ApiError`, the test helpers.
  - `hypothesize(&ModelHttp, Option<&Endpoint>, &str, &HypothesisConfig) -> Result<Hypothesis, HypothesisError>`
  - `search::search(&Store, &ModelHttp, &ModelsConfig, &[EventQuery], &SearchConfig, &StoreConfig) -> Result<SearchResult, SearchError>`
  - `Snapshot::new(SearchResult, DecodeConfig)`, `SnapshotStore::{insert, get}`, `Snapshot::video(&str)`
  - `trail::{run, rejection_cell, Constraints, TrailResult, TrailError}`, `trail::constraints::Interval = (i64, i64)`
- Produces:
  - `pub fn routes() -> Router<SharedState>`
  - `pub struct SearchEvent { text: Option<String>, reference_images: Vec<String> }`
  - `pub struct SearchRequest { events, top_paths: Option<usize>, user_id: Option<String> }`
  - `pub struct SearchResponse { snapshot_id, paths: Vec<SearchPath> }`
  - `pub struct TrailRequest { snapshot_id, video_id, anchors: Vec<Option<String>>, exclusions: Vec<Vec<Interval>>, rejected_frames: Vec<Vec<String>>, focus_event: Option<usize> }`
  - `pub fn decode_image(data: &str) -> Result<Vec<u8>, ApiError>`
  - `pub fn event_queries(events: &[SearchEvent]) -> Result<Vec<EventQuery>, ApiError>`
  - `pub fn constraints(video: &VideoEvidence, req: &TrailRequest) -> Result<Constraints, ApiError>`
  - Task 6 inserts result logging into `search` where marked.

Wire contract:

| Route | Request | Response 200 |
|---|---|---|
| `POST /hypothesis` | `{ "query": str }` | `{ "events": [{ "text", "start_char", "end_char" }], "grounded": bool }` |
| `POST /search` | `{ "events": [{ "text"?: str, "reference_images"?: [base64 or data URL] }], "top_paths"?: int, "user_id"?: str }` | `{ "snapshot_id": str, "paths": [{ "video_id", "score", "frame_ids", "timestamps_ms" }] }` |
| `POST /trail/decode` | `{ "snapshot_id", "video_id", "anchors": [frame_id or null], "exclusions"?: [[[start_ms, end_ms]]], "rejected_frames"?: [[frame_id]], "focus_event"?: int }` | `{ "status": "ok" or "contradictory_conditions" or "no_indexed_frames" or "no_valid_path", "path": path or null, "alternatives": [{ "frame_id", "timestamp_ms", "exclusion_window": [s, e], "score", "is_current", "path" }] }` |

A non-`ok` trail status is still HTTP 200. It is a refusal the client shows while it keeps its last valid state (spec §5.4). `rejected_frames[e]` entries are turned into rejection cells on the server and appended to `exclusions[e]`.

Error codes: `empty_query` 422; `invalid_events` 422; `invalid_image` 422; `model_unavailable` 502; `search_failed` 500; `unknown_snapshot` 404; `unknown_video` 404; `event_count` 422; `unknown_frame` 422; `invalid_trail` 422.

- [ ] **Step 1: Write failing tests** (bottom of `src/api/retrieval.rs`):

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::tests::{call, post_json, test_state};
    use crate::api::router;
    use crate::decode::dp::DecodeConfig;
    use crate::score::Matrix;
    use crate::search::SearchResult;
    use base64::Engine;
    use serde_json::json;

    const VIDEO: &str = "v";
    const TIMES: [i64; 4] = [0, 1_000, 2_000, 3_000];

    /// Event 0 peaks at 1 s (then 2 s); event 1 peaks at 3 s.
    fn evidence() -> VideoEvidence {
        VideoEvidence {
            video_id: VIDEO.into(),
            frame_ids: TIMES.iter().map(|t| format!("{VIDEO}/{t}")).collect(),
            timestamps_ms: TIMES.to_vec(),
            fused: Matrix::from_rows(vec![vec![0.1, 0.9, 0.5, 0.0], vec![0.0, 0.2, 0.3, 0.8]]),
            calibrated: Vec::new(),
        }
    }

    /// App with one snapshot holding [`evidence`]; returns its id.
    async fn app_with_snapshot(dir: &std::path::Path) -> (Router, String) {
        let state = test_state(dir).await;
        let result = SearchResult { candidates: vec![VIDEO.into()], videos: vec![evidence()], paths: Vec::new() };
        let id = state.snapshots.lock().unwrap().insert(Snapshot::new(result, DecodeConfig::default()));
        (router(std::sync::Arc::new(state)), id)
    }

    fn trail(id: &str, extra: serde_json::Value) -> serde_json::Value {
        let mut body = json!({"snapshot_id": id, "video_id": VIDEO, "anchors": [null, null]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    }

    #[tokio::test]
    async fn hypothesis_without_llm_returns_whole_query() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(std::sync::Arc::new(test_state(dir.path()).await));
        let (status, body) = call(app.clone(), post_json("/hypothesis", json!({"query": "a cat then a dog"}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["grounded"], false);
        assert_eq!(body["events"][0]["text"], "a cat then a dog");
        let (status, body) = call(app, post_json("/hypothesis", json!({"query": "   "}))).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(body["error"]["code"], "empty_query");
    }

    #[tokio::test]
    async fn search_rejects_bad_events_before_calling_models() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(std::sync::Arc::new(test_state(dir.path()).await));
        for events in [json!([]), json!([{}]), json!([{"text": "  "}])] {
            let (status, body) = call(app.clone(), post_json("/search", json!({"events": events}))).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{events}");
            assert_eq!(body["error"]["code"], "invalid_events");
        }
        let (status, body) = call(app, post_json("/search", json!({"events": [{"reference_images": ["%%%"]}]}))).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(body["error"]["code"], "invalid_image");
    }

    #[test]
    fn images_accept_plain_base64_and_data_urls() {
        let bytes = vec![0xFF, 0xD8, 0xFF];
        let plain = base64::engine::general_purpose::STANDARD.encode(&bytes);
        assert_eq!(decode_image(&plain).unwrap(), bytes);
        assert_eq!(decode_image(&format!("data:image/jpeg;base64,{plain}")).unwrap(), bytes);
        let queries = event_queries(&[SearchEvent { text: Some("cat".into()), reference_images: vec![plain] }]).unwrap();
        assert_eq!(queries[0].text.as_deref(), Some("cat"));
        assert_eq!(queries[0].images, vec![bytes]);
    }

    #[tokio::test]
    async fn trail_decodes_with_rejections_and_anchors() {
        let dir = tempfile::tempdir().unwrap();
        let (app, id) = app_with_snapshot(dir.path()).await;

        let (status, body) = call(app.clone(), post_json("/trail/decode", trail(&id, json!({})))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "ok");
        assert_eq!(body["path"]["timestamps_ms"], json!([1000, 3000]));
        assert_eq!(body["alternatives"], json!([]));

        let reject = trail(&id, json!({"rejected_frames": [["v/1000"], []]}));
        let (_, body) = call(app.clone(), post_json("/trail/decode", reject)).await;
        assert_eq!(body["path"]["timestamps_ms"], json!([2000, 3000]));

        let anchored = json!({"snapshot_id": id, "video_id": VIDEO, "anchors": [null, "v/2000"]});
        let (_, body) = call(app.clone(), post_json("/trail/decode", anchored)).await;
        assert_eq!(body["path"]["timestamps_ms"], json!([1000, 2000]));

        let excluded = trail(&id, json!({"exclusions": [[[0, 3000]], []]}));
        let (status, body) = call(app.clone(), post_json("/trail/decode", excluded)).await;
        assert_eq!(status, StatusCode::OK);
        assert_ne!(body["status"], "ok");
        assert_eq!(body["path"], serde_json::Value::Null);

        let (_, body) = call(app, post_json("/trail/decode", trail(&id, json!({"focus_event": 0})))).await;
        let alternatives = body["alternatives"].as_array().unwrap();
        assert!(!alternatives.is_empty());
        for alt in alternatives {
            let t = alt["timestamp_ms"].as_i64().unwrap();
            assert!(alt["exclusion_window"][0].as_i64().unwrap() <= t);
            assert!(t <= alt["exclusion_window"][1].as_i64().unwrap());
        }
    }

    #[tokio::test]
    async fn trail_errors() {
        let dir = tempfile::tempdir().unwrap();
        let (app, id) = app_with_snapshot(dir.path()).await;
        let cases = [
            (json!({"snapshot_id": "nope", "video_id": VIDEO, "anchors": [null, null]}), StatusCode::NOT_FOUND, "unknown_snapshot"),
            (json!({"snapshot_id": id, "video_id": "other", "anchors": [null, null]}), StatusCode::NOT_FOUND, "unknown_video"),
            (json!({"snapshot_id": id, "video_id": VIDEO, "anchors": [null]}), StatusCode::UNPROCESSABLE_ENTITY, "event_count"),
            (trail(&id, json!({"rejected_frames": [[]]})), StatusCode::UNPROCESSABLE_ENTITY, "event_count"),
            (trail(&id, json!({"rejected_frames": [["v/999"], []]})), StatusCode::UNPROCESSABLE_ENTITY, "unknown_frame"),
            (trail(&id, json!({"focus_event": 5})), StatusCode::UNPROCESSABLE_ENTITY, "invalid_trail"),
        ];
        for (body, status, code) in cases {
            let (got, response) = call(app.clone(), post_json("/trail/decode", body.clone())).await;
            assert_eq!(got, status, "{body}");
            assert_eq!(response["error"]["code"], code, "{body}");
        }
    }
}
```

The `invalid_trail` case assumes an out-of-range focus event surfaces as `TrailError::Decode`. Check `alternatives()` in `src/trail/alternatives.rs`. If it panics or returns a different variant instead, add an explicit `focus_event < anchors.len()` check in the handler that returns `invalid_trail`.

- [ ] **Step 2: Run to verify failure**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib api::retrieval`
Expected: compile errors.

- [ ] **Step 3: Implement `src/api/retrieval.rs`**

```rust
//! Retrieval routes: Query Hypothesis, multi-event search (which stores an
//! Evidence Snapshot), and EventTrail re-decoding on a snapshot.
//!
//! Thin by design: parsing and shaping only; the work is in `hypothesis`,
//! `search` and `trail`. Trail refusals (non-`ok` status) are HTTP 200 so the
//! client can show them and keep its last valid state (spec §5.4).

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine;
use serde::{Deserialize, Serialize};

use super::{ApiError, SharedState, SNAPSHOT_LOCK_POISONED};
use crate::hypothesis::{hypothesize, Hypothesis, HypothesisError};
use crate::search::{self, EventQuery, SearchError, SearchPath, VideoEvidence};
use crate::snapshot::Snapshot;
use crate::trail::constraints::Interval;
use crate::trail::{self, Constraints, TrailError, TrailResult};

/// Separator between the media type and the payload of a base64 data URL.
const DATA_URL_MARKER: &str = ";base64,";
/// Scheme prefix of a data URL.
const DATA_URL_SCHEME: &str = "data:";

/// Routes of this module.
pub fn routes() -> Router<SharedState> {
    Router::new()
        .route("/hypothesis", post(hypothesis))
        .route("/search", post(search_route))
        .route("/trail/decode", post(trail_decode))
}

/// `POST /hypothesis` body.
#[derive(Debug, Deserialize)]
pub struct HypothesisRequest {
    /// Free-text KIS query.
    pub query: String,
}

/// One event of a search.
#[derive(Debug, Clone, Deserialize)]
pub struct SearchEvent {
    /// Event description; may be omitted for an image-only event.
    #[serde(default)]
    pub text: Option<String>,
    /// JPEG reference images as base64 or `data:` URLs.
    #[serde(default)]
    pub reference_images: Vec<String>,
}

/// `POST /search` body.
#[derive(Debug, Deserialize)]
pub struct SearchRequest {
    /// Events in chronological order.
    pub events: Vec<SearchEvent>,
    /// Paths to return (overrides `[search.decode].top_paths`).
    #[serde(default)]
    pub top_paths: Option<usize>,
    /// Operator id; when connected to DRES, results are logged (best effort).
    #[serde(default)]
    pub user_id: Option<String>,
}

/// `POST /search` response.
#[derive(Debug, Serialize)]
pub struct SearchResponse {
    /// Id for `/trail/decode`.
    pub snapshot_id: String,
    /// Ranked paths, best first.
    pub paths: Vec<SearchPath>,
}

/// `POST /trail/decode` body: the full constraint set (stateless, spec §5.4).
#[derive(Debug, Deserialize)]
pub struct TrailRequest {
    /// Snapshot from `/search`.
    pub snapshot_id: String,
    /// Candidate video of that snapshot.
    pub video_id: String,
    /// Keep / Use: one entry per event.
    pub anchors: Vec<Option<String>>,
    /// Reject intervals per event; omitted = none.
    #[serde(default)]
    pub exclusions: Vec<Vec<Interval>>,
    /// Rejected single frames per event, expanded to rejection cells; omitted = none.
    #[serde(default)]
    pub rejected_frames: Vec<Vec<String>>,
    /// Event to compute alternatives for.
    #[serde(default)]
    pub focus_event: Option<usize>,
}

/// Bytes of a base64 image, with or without a `data:…;base64,` prefix.
pub fn decode_image(data: &str) -> Result<Vec<u8>, ApiError> {
    let payload = match data.strip_prefix(DATA_URL_SCHEME) {
        Some(rest) => rest.split_once(DATA_URL_MARKER).map_or(rest, |(_, b64)| b64),
        None => data,
    };
    base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|_| ApiError::invalid("invalid_image", "reference image is not valid base64"))
}

/// Wire events → search events (images decoded).
pub fn event_queries(events: &[SearchEvent]) -> Result<Vec<EventQuery>, ApiError> {
    events
        .iter()
        .map(|event| {
            Ok(EventQuery {
                text: event.text.clone(),
                images: event.reference_images.iter().map(|i| decode_image(i)).collect::<Result<_, _>>()?,
            })
        })
        .collect()
}

/// Request rows → `Constraints`, expanding rejected frames into rejection cells.
pub fn constraints(video: &VideoEvidence, req: &TrailRequest) -> Result<Constraints, ApiError> {
    let events = req.anchors.len();
    let mut exclusions = if req.exclusions.is_empty() { vec![Vec::new(); events] } else { req.exclusions.clone() };
    if !req.rejected_frames.is_empty() {
        if req.rejected_frames.len() != events || exclusions.len() != events {
            return Err(ApiError::invalid("event_count", format!("constraint rows must match the {events} anchors")));
        }
        for (row, frames) in exclusions.iter_mut().zip(&req.rejected_frames) {
            for frame_id in frames {
                row.push(trail::rejection_cell(video, frame_id)?);
            }
        }
    }
    Ok(Constraints { anchors: req.anchors.clone(), exclusions })
}

async fn hypothesis(
    State(state): State<SharedState>,
    Json(req): Json<HypothesisRequest>,
) -> Result<Json<Hypothesis>, ApiError> {
    let result = hypothesize(&state.http, state.config.models.llm.as_ref(), &req.query, &state.config.hypothesis).await?;
    Ok(Json(result))
}

async fn search_route(
    State(state): State<SharedState>,
    Json(req): Json<SearchRequest>,
) -> Result<Json<SearchResponse>, ApiError> {
    let queries = event_queries(&req.events)?;
    let mut cfg = state.config.search.clone();
    if let Some(top) = req.top_paths {
        cfg.decode.top_paths = top;
    }

    let result = search::search(&state.store, &state.http, &state.config.models, &queries, &cfg, &state.config.store).await?;
    let paths = result.paths.clone();
    let snapshot_id = state
        .snapshots
        .lock()
        .expect(SNAPSHOT_LOCK_POISONED)
        .insert(Snapshot::new(result, cfg.decode.clone()));

    // Task 6: best-effort DRES result log goes here.

    Ok(Json(SearchResponse { snapshot_id, paths }))
}

async fn trail_decode(
    State(state): State<SharedState>,
    Json(req): Json<TrailRequest>,
) -> Result<Json<TrailResult>, ApiError> {
    let snapshot = state
        .snapshots
        .lock()
        .expect(SNAPSHOT_LOCK_POISONED)
        .get(&req.snapshot_id)
        .ok_or_else(|| ApiError::not_found("unknown_snapshot", "snapshot expired or never existed; search again"))?;
    let video = snapshot
        .video(&req.video_id)
        .ok_or_else(|| ApiError::not_found("unknown_video", "video is not a candidate of this snapshot"))?;

    let constraints = constraints(video, &req)?;
    let result = trail::run(video, &constraints, &snapshot.decode, &state.config.trail, req.focus_event)?;
    Ok(Json(result))
}

impl From<HypothesisError> for ApiError {
    fn from(error: HypothesisError) -> Self {
        match error {
            HypothesisError::EmptyQuery => ApiError::invalid("empty_query", error.to_string()),
        }
    }
}

impl From<SearchError> for ApiError {
    fn from(error: SearchError) -> Self {
        match error {
            SearchError::NoEvents | SearchError::EmptyEvent(_) => ApiError::invalid("invalid_events", error.to_string()),
            SearchError::Model(_) => ApiError::new(StatusCode::BAD_GATEWAY, "model_unavailable", error.to_string()),
            _ => ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "search_failed", error.to_string()),
        }
    }
}

impl From<TrailError> for ApiError {
    fn from(error: TrailError) -> Self {
        let code = match error {
            TrailError::EventCount { .. } => "event_count",
            TrailError::UnknownFrame { .. } => "unknown_frame",
            TrailError::Decode(_) => "invalid_trail",
        };
        ApiError::invalid(code, error.to_string())
    }
}
```

In `src/api/mod.rs`: add `mod retrieval;` (pub is not needed) and `.merge(retrieval::routes())` before `.with_state(state)`.

- [ ] **Step 4: Run tests**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib api`
Expected: PASS. If `trail_decodes_with_rejections_and_anchors` disagrees on a path, check the hand calculation (λ = 1e-5/ms):
- Unconstrained: 0.9 + 0.8 − 0.02 gives `[1000, 3000]`.
- Rejecting `v/1000` excludes the cell `[501, 1500]`, so the path becomes `[2000, 3000]` (1.29).
- Anchoring event 1 at `v/2000` gives `[1000, 2000]` (1.19).

Fix the code, not the expectation, unless the DP's `event_power` changes the result.

- [ ] **Step 5: Full check, then commit** (orchestrator)

```bash
git commit -m "feat(api): /hypothesis, /search with Evidence Snapshot, /trail/decode" -- src/api/mod.rs src/api/retrieval.rs
```

---

### Task 5: Media routes: keyframes, video stream with Range, video timeline

**Files:**
- Create: `src/api/media.rs`
- Modify: `src/api/mod.rs` (`mod media;`, merge), `src/store/mod.rs`, `src/store/arrow_io.rs`, `tests/store.rs`

**Interfaces:**
- Consumes: `SharedState` (`paths.keyframes_dir()`, `videos`, `store`), `JPEG_EXTENSION`, `tower_http::services::ServeFile`.
- Produces:
  - `pub struct TimelineFrame { pub frame_id: String, pub timestamp_ms: i64, pub context: String }` (Serialize) in `store`
  - `Store::read_video_timeline(&self, video_id: &str) -> Result<Vec<TimelineFrame>>`, sorted by `timestamp_ms`, no vectors
  - `pub fn valid_video_id(id: &str) -> bool`
  - Routes:
    - `GET /frames/{video_id}/{timestamp_ms}`: the keyframe JPEG. The URL is `/frames/` followed by the `frame_id`, with each segment URL-encoded.
    - `GET|HEAD /videos/{video_id}/stream`: the source file, with Range, conditional requests and ETag handled by `ServeFile`.
    - `GET /videos/{video_id}/frames`: `[{ frame_id, timestamp_ms, context }]`.

- [ ] **Step 1: Store test** (append to `tests/store.rs`, reusing its `frames_of` helper):

```rust
#[tokio::test]
async fn timeline_lists_one_video_sorted_without_vectors() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    let mut rows = frames_of("v1");
    rows.reverse();
    store.add_frames(&rows).await.unwrap();
    store.add_frames(&frames_of("v2")).await.unwrap();

    let timeline = store.read_video_timeline("v1").await.unwrap();
    assert_eq!(timeline.len(), frames_of("v1").len());
    assert!(timeline.windows(2).all(|w| w[0].timestamp_ms < w[1].timestamp_ms));
    assert!(timeline.iter().all(|f| f.frame_id.starts_with("v1/")));
    assert!(store.read_video_timeline("missing").await.unwrap().is_empty());
}
```

(If `frames_of` in `tests/store.rs` has a different signature, adapt the calls; it builds `FrameRow`s for one video.)

- [ ] **Step 2: API tests** (bottom of `src/api/media.rs`):

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::router;
    use crate::api::tests::{call, get, test_state};
    use crate::store::FrameRow;
    use axum::body::Body;
    use axum::http::{header, Request};
    use std::sync::Arc;
    use tower::ServiceExt;

    const VIDEO_BYTES: usize = 100;
    const JPEG: &[u8] = &[0xFF, 0xD8, 0xFF, 0xD9];
    const FRAME_TS: i64 = 1_000;
    const RANGE_START: usize = 10;
    const RANGE_END: usize = 19;

    /// State with one keyframe `v1/1000.jpg` and one 100-byte video `v1`.
    async fn app(dir: &std::path::Path) -> Router {
        let mut state = test_state(dir).await;
        let frame_dir = state.paths.keyframes_dir().join("v1");
        std::fs::create_dir_all(&frame_dir).unwrap();
        std::fs::write(frame_dir.join(format!("{FRAME_TS}.{JPEG_EXTENSION}")), JPEG).unwrap();
        let video = dir.join("v1.mp4");
        std::fs::write(&video, (0..VIDEO_BYTES).map(|i| i as u8).collect::<Vec<_>>()).unwrap();
        state.videos.insert("v1".into(), video);
        state
            .store
            .add_frames(&[FrameRow {
                frame_id: format!("v1/{FRAME_TS}"),
                video_id: "v1".into(),
                timestamp_ms: FRAME_TS,
                image_path: String::new(),
                context: "a red car".into(),
                vis: vec![1.0, 0.0],
                ctx_vec: vec![0.0, 1.0],
            }])
            .await
            .unwrap();
        router(Arc::new(state))
    }

    async fn bytes(app: Router, request: Request<Body>) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
        let response = app.oneshot(request).await.unwrap();
        let (parts, body) = response.into_parts();
        let body = axum::body::to_bytes(body, usize::MAX).await.unwrap().to_vec();
        (parts.status, parts.headers, body)
    }

    #[test]
    fn video_ids_cannot_escape_the_collection() {
        assert!(valid_video_id("v3c_00001"));
        assert!(valid_video_id("clip one"));
        for bad in ["", ".", "..", "a/b", "a\\b", "a\0b"] {
            assert!(!valid_video_id(bad), "{bad:?}");
        }
    }

    #[tokio::test]
    async fn serves_keyframes_by_frame_id() {
        let dir = tempfile::tempdir().unwrap();
        let app = app(dir.path()).await;
        let (status, headers, body) = bytes(app.clone(), get("/frames/v1/1000")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "image/jpeg");
        assert_eq!(body, JPEG);
        for uri in ["/frames/v1/2000", "/frames/v1/abc", "/frames/%2E%2E/1000"] {
            let (status, json) = call(app.clone(), get(uri)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
            assert_eq!(json["error"]["code"], "unknown_frame", "{uri}");
        }
    }

    #[tokio::test]
    async fn streams_videos_with_range() {
        let dir = tempfile::tempdir().unwrap();
        let app = app(dir.path()).await;
        let (status, _, body) = bytes(app.clone(), get("/videos/v1/stream")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.len(), VIDEO_BYTES);

        let request = Request::get("/videos/v1/stream")
            .header(header::RANGE, format!("bytes={RANGE_START}-{RANGE_END}"))
            .body(Body::empty())
            .unwrap();
        let (status, headers, body) = bytes(app.clone(), request).await;
        assert_eq!(status, StatusCode::PARTIAL_CONTENT);
        assert_eq!(headers[header::CONTENT_RANGE], format!("bytes {RANGE_START}-{RANGE_END}/{VIDEO_BYTES}"));
        assert_eq!(body, (RANGE_START..=RANGE_END).map(|i| i as u8).collect::<Vec<_>>());

        let (status, json) = call(app, get("/videos/nope/stream")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(json["error"]["code"], "unknown_video");
    }

    #[tokio::test]
    async fn lists_a_video_timeline() {
        let dir = tempfile::tempdir().unwrap();
        let app = app(dir.path()).await;
        let (status, json) = call(app.clone(), get("/videos/v1/frames")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json, serde_json::json!([{"frame_id": "v1/1000", "timestamp_ms": 1000, "context": "a red car"}]));
        let (status, _) = call(app, get("/videos/nope/frames")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }
}
```

- [ ] **Step 3: Run to verify failure**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib api::media` and `… cargo test --test store`
Expected: compile errors.

- [ ] **Step 4: Implement the store part.** In `src/store/mod.rs`:

```rust
/// One keyframe of a video's timeline (no vectors): browsing, not scoring.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TimelineFrame {
    /// Canonical frame id.
    pub frame_id: String,
    /// Source presentation time.
    pub timestamp_ms: i64,
    /// FrameContext text.
    pub context: String,
}
```

and in `impl Store`:

```rust
    /// Every keyframe of `video_id`, sorted by time, without vectors.
    pub async fn read_video_timeline(&self, video_id: &str) -> Result<Vec<TimelineFrame>> {
        if !self.table_exists(FRAMES_TABLE).await? {
            return Ok(Vec::new());
        }
        let batches: Vec<RecordBatch> = self
            .db
            .open_table(FRAMES_TABLE)
            .execute()
            .await?
            .query()
            .only_if(sql_in_list(COL_VIDEO_ID, &[video_id.to_string()]))
            .select(Select::columns(&[COL_FRAME_ID, COL_TIMESTAMP_MS, COL_CONTEXT]))
            .execute()
            .await?
            .try_collect()
            .await?;
        let mut frames = arrow_io::timeline_frames(&batches)?;
        frames.sort_by_key(|f| f.timestamp_ms);
        Ok(frames)
    }
```

In `src/store/arrow_io.rs` (import `TimelineFrame` from `super`):

```rust
/// Decode `frame_id`, `timestamp_ms`, `context` columns into timeline rows.
pub fn timeline_frames(batches: &[RecordBatch]) -> Result<Vec<TimelineFrame>> {
    let mut out = Vec::new();
    for batch in batches {
        let ids = strings(batch, COL_FRAME_ID)?;
        let times = i64s(batch, COL_TIMESTAMP_MS)?;
        let contexts = strings(batch, COL_CONTEXT)?;
        for ((frame_id, timestamp_ms), context) in ids.into_iter().zip(times).zip(contexts) {
            out.push(TimelineFrame { frame_id, timestamp_ms, context });
        }
    }
    Ok(out)
}
```

- [ ] **Step 5: Implement `src/api/media.rs`**

```rust
//! Media routes: keyframe JPEGs, source-video streaming with HTTP Range, and a
//! video's keyframe timeline for browsing.
//!
//! Owns path validation: a `video_id` from a URL is only ever used as one path
//! component and must not escape the collection. File serving (Range,
//! conditional requests, content type) is delegated to `tower_http::ServeFile`.

use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::get;
use axum::{Json, Router};
use tower::ServiceExt;
use tower_http::services::ServeFile;

use super::{ApiError, SharedState};
use crate::constants::JPEG_EXTENSION;
use crate::store::{StoreError, TimelineFrame};

/// Path components that would walk out of a directory.
const DOT_COMPONENTS: &[&str] = &[".", ".."];
/// Characters never allowed in a `video_id` taken from a URL.
const FORBIDDEN_CHARS: &[char] = &['/', '\\', '\0'];

/// Routes of this module.
pub fn routes() -> Router<SharedState> {
    Router::new()
        .route("/frames/{video_id}/{timestamp_ms}", get(frame_image))
        .route("/videos/{video_id}/stream", get(stream_video))
        .route("/videos/{video_id}/frames", get(video_frames))
}

/// True when `id` is safe to use as a single path component.
pub fn valid_video_id(id: &str) -> bool {
    !id.is_empty() && !DOT_COMPONENTS.contains(&id) && !id.contains(FORBIDDEN_CHARS)
}

async fn frame_image(
    State(state): State<SharedState>,
    Path((video_id, timestamp)): Path<(String, String)>,
    request: Request,
) -> Result<Response, ApiError> {
    let unknown = || ApiError::not_found("unknown_frame", "no keyframe with this id");
    let timestamp_ms: i64 = timestamp.parse().map_err(|_| unknown())?;
    if !valid_video_id(&video_id) {
        return Err(unknown());
    }
    let file = state
        .paths
        .keyframes_dir()
        .join(&video_id)
        .join(format!("{timestamp_ms}.{JPEG_EXTENSION}"));
    if !file.is_file() {
        return Err(unknown());
    }
    serve_file(file, request).await
}

async fn stream_video(
    State(state): State<SharedState>,
    Path(video_id): Path<String>,
    request: Request,
) -> Result<Response, ApiError> {
    let file = state
        .videos
        .get(&video_id)
        .ok_or_else(|| ApiError::not_found("unknown_video", "video is not in this collection"))?;
    serve_file(file.clone(), request).await
}

async fn video_frames(
    State(state): State<SharedState>,
    Path(video_id): Path<String>,
) -> Result<Json<Vec<TimelineFrame>>, ApiError> {
    if !state.videos.contains_key(&video_id) {
        return Err(ApiError::not_found("unknown_video", "video is not in this collection"));
    }
    Ok(Json(state.store.read_video_timeline(&video_id).await?))
}

async fn serve_file(file: std::path::PathBuf, request: Request) -> Result<Response, ApiError> {
    let response = ServeFile::new(file).oneshot(request).await.map_err(|e| {
        ApiError::new(axum::http::StatusCode::INTERNAL_SERVER_ERROR, "file_error", e.to_string())
    })?;
    Ok(response.map(Body::new))
}

impl From<StoreError> for ApiError {
    fn from(error: StoreError) -> Self {
        ApiError::new(axum::http::StatusCode::INTERNAL_SERVER_ERROR, "store_failed", error.to_string())
    }
}
```

`ServeFile`'s error type is `Infallible`. If clippy flags the `map_err` as unreachable, replace it with `let Ok(response) = …;` or `.unwrap_or_else(|never| match never {})`. In `src/api/mod.rs`: add `mod media;` and `.merge(media::routes())`.

- [ ] **Step 6: Run tests**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib api` then `… cargo test --test store`
Expected: PASS.

- [ ] **Step 7: Full check, then commit** (orchestrator)

```bash
git commit -m "feat(api): keyframe images, video stream with Range, video timeline" -- src/api/mod.rs src/api/media.rs src/store/mod.rs src/store/arrow_io.rs tests/store.rs
```

---

### Task 6: DRES routes and best-effort result logging

**Files:**
- Create: `src/api/dres.rs`
- Modify: `src/api/mod.rs` (`mod dres;`, merge, `From<DresError>`), `src/api/retrieval.rs` (call the result log)

**Interfaces:**
- Consumes: Task 2's `Dres` methods; Task 1's `temporal_answer`, `kis_submission`, `outcome`, `result_log`, `LogCategory`, `Evaluation`, `TaskTemplate`, `SubmitOutcome`; Task 4's `SearchEvent`.
- Produces:
  - Routes:
    - `GET|POST|DELETE /dres/session/{user_id}`: returns `{ user_id, connected }`.
    - `GET /dres/evaluations/{user_id}`: returns `[Evaluation]` in snake_case.
    - `GET /dres/task/{user_id}`: returns `{ evaluation_id, name, task_group, task_type, duration }`.
    - `POST /submit`: takes `{ user_id, video_id, timestamp_ms, task_name? }` and returns a `SubmitOutcome` tagged by `state` (`recorded`, `not_recorded` or `unknown`).
  - `pub(crate) fn log_query(events: &[SearchEvent]) -> (String, LogCategory)`
  - `pub(crate) fn spawn_result_log(state: SharedState, user_id: String, events: &[SearchEvent], paths: Vec<SearchPath>)`

`/submit` checks run in this order. Each check fails before any DRES call unless noted:
1. DRES configured, else 503 `dres_not_configured`.
2. `video_id` is in this collection, else 422 `unknown_video`.
3. The answer is valid, else 422 `invalid_answer`.
4. Resolve the evaluation.
5. Read the current task.
6. If a `task_name` was sent and differs from the current task, return 409 `task_changed`. The operator was looking at a different task.
7. Submit once and return 200 with the outcome.

`DresError → ApiError`:

| Error | Status | Code |
|---|---|---|
| `Config` | 500 | `dres_config` |
| `UnknownUser` | 403 | `unknown_user` |
| `NotConnected` | 401 | `not_connected` |
| `Unauthorized` | 401 | `dres_unauthorized` |
| `NoActiveTask` | 503 | `no_active_task` |
| `EvaluationSelection` | 503 | `evaluation_selection` |
| `Rejected` | 422 | `dres_rejected` |
| `Unavailable` | 502 | `dres_unavailable` |
| `InvalidAnswer` | 422 | `invalid_answer` |

- [ ] **Step 1: Write failing tests** (bottom of `src/api/dres.rs`):

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::router;
    use crate::api::tests::{call, get, post_json, test_state};
    use crate::dres::{Credential, DresConfig, DEFAULT_DRES_TIMEOUT_MS};
    use axum::http::Request;
    use serde_json::json;
    use std::collections::HashMap;
    use std::sync::Arc;

    /// Nothing listens here; every test below fails before a request is sent.
    const UNREACHABLE_URL: &str = "http://127.0.0.1:9";

    async fn app(dir: &std::path::Path, with_dres: bool) -> Router {
        let mut state = test_state(dir).await;
        state.videos.insert("v1".into(), dir.join("v1.mp4"));
        if with_dres {
            let cfg = DresConfig {
                base_url: UNREACHABLE_URL.into(),
                timeout_ms: DEFAULT_DRES_TIMEOUT_MS,
                evaluation_id: Some("eval-1".into()),
                media_id_prefix_to_strip: String::new(),
            };
            let creds = HashMap::from([("op-1".to_string(), Credential::new("alice", "pw"))]);
            state.dres = Some(Dres::new(cfg, creds).unwrap());
        }
        router(Arc::new(state))
    }

    fn submit(user: &str, video: &str, ts: i64) -> serde_json::Value {
        json!({"user_id": user, "video_id": video, "timestamp_ms": ts})
    }

    #[tokio::test]
    async fn routes_report_missing_dres_config() {
        let dir = tempfile::tempdir().unwrap();
        let app = app(dir.path(), false).await;
        for request in [get("/dres/session/op-1"), post_json("/submit", submit("op-1", "v1", 0))] {
            let (status, body) = call(app.clone(), request).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(body["error"]["code"], "dres_not_configured");
        }
    }

    #[tokio::test]
    async fn sessions_and_submit_validation_without_network() {
        let dir = tempfile::tempdir().unwrap();
        let app = app(dir.path(), true).await;

        let (status, body) = call(app.clone(), get("/dres/session/op-1")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, json!({"user_id": "op-1", "connected": false}));

        let connect_unknown = Request::post("/dres/session/nobody").body(axum::body::Body::empty()).unwrap();
        let (status, body) = call(app.clone(), connect_unknown).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "unknown_user");

        let cases = [
            (submit("op-1", "nope", 0), StatusCode::UNPROCESSABLE_ENTITY, "unknown_video"),
            (submit("op-1", "v1", -5), StatusCode::UNPROCESSABLE_ENTITY, "invalid_answer"),
            (submit("op-1", "v1", 1_000), StatusCode::UNAUTHORIZED, "not_connected"),
        ];
        for (request, status, code) in cases {
            let (got, body) = call(app.clone(), post_json("/submit", request.clone())).await;
            assert_eq!(got, status, "{request}");
            assert_eq!(body["error"]["code"], code, "{request}");
        }
    }

    #[test]
    fn log_query_joins_event_texts() {
        let events = vec![
            SearchEvent { text: Some("a cat".into()), reference_images: vec![] },
            SearchEvent { text: None, reference_images: vec!["x".into()] },
            SearchEvent { text: Some(" a dog ".into()), reference_images: vec![] },
        ];
        assert_eq!(log_query(&events), ("a cat | a dog".to_string(), LogCategory::Text));
        let images = vec![SearchEvent { text: None, reference_images: vec!["x".into()] }];
        assert_eq!(log_query(&images), (String::new(), LogCategory::Image));
    }
}
```

- [ ] **Step 2: Run to verify failure**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib api::dres`
Expected: compile errors.

- [ ] **Step 3: Implement `src/api/dres.rs`**

```rust
//! DRES routes: operator sessions, evaluation/task lookup, KIS submission, and
//! best-effort result logging after a search.
//!
//! Thin over `crate::dres`. Submission is never retried; an `unknown` outcome
//! tells the operator to check DRES before submitting again. Result logging
//! runs in a spawned task and can never fail or slow down a search.

use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use super::retrieval::SearchEvent;
use super::{ApiError, SharedState};
use crate::dres::{
    kis_submission, outcome, result_log, temporal_answer, Dres, DresError, Evaluation, LogCategory,
    SubmitOutcome, TaskTemplate,
};
use crate::search::SearchPath;

/// Separator between event texts in a logged query.
const LOG_EVENT_SEPARATOR: &str = " | ";

/// Routes of this module.
pub fn routes() -> Router<SharedState> {
    Router::new()
        .route("/dres/session/{user_id}", get(session_status).post(connect).delete(disconnect))
        .route("/dres/evaluations/{user_id}", get(evaluations))
        .route("/dres/task/{user_id}", get(current_task))
        .route("/submit", post(submit))
}

/// Connection state of one operator (never the token).
#[derive(Debug, Serialize)]
pub struct SessionStatus {
    /// Operator id.
    pub user_id: String,
    /// Whether a DRES session is cached.
    pub connected: bool,
}

/// Current task plus the evaluation it belongs to.
#[derive(Debug, Serialize)]
pub struct TaskResponse {
    /// Evaluation the task runs in.
    pub evaluation_id: String,
    /// Task template fields.
    #[serde(flatten)]
    pub task: TaskTemplate,
}

/// `POST /submit` body.
#[derive(Debug, Deserialize)]
pub struct SubmitRequest {
    /// Operator id (key of `SHI_DRES_USERS_JSON`).
    pub user_id: String,
    /// Canonical video id.
    pub video_id: String,
    /// Submission time in the source video.
    pub timestamp_ms: i64,
    /// Task the operator saw; a mismatch with DRES's current task is refused.
    #[serde(default)]
    pub task_name: Option<String>,
}

fn dres(state: &SharedState) -> Result<&Dres, ApiError> {
    state
        .dres
        .as_ref()
        .ok_or_else(|| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "dres_not_configured", "add a [dres] section to shi.toml"))
}

async fn session_status(State(state): State<SharedState>, Path(user_id): Path<String>) -> Result<Json<SessionStatus>, ApiError> {
    let connected = dres(&state)?.is_connected(&user_id).await;
    Ok(Json(SessionStatus { user_id, connected }))
}

async fn connect(State(state): State<SharedState>, Path(user_id): Path<String>) -> Result<Json<SessionStatus>, ApiError> {
    dres(&state)?.connect(&user_id).await?;
    Ok(Json(SessionStatus { user_id, connected: true }))
}

async fn disconnect(State(state): State<SharedState>, Path(user_id): Path<String>) -> Result<Json<SessionStatus>, ApiError> {
    dres(&state)?.disconnect(&user_id).await;
    Ok(Json(SessionStatus { user_id, connected: false }))
}

async fn evaluations(State(state): State<SharedState>, Path(user_id): Path<String>) -> Result<Json<Vec<Evaluation>>, ApiError> {
    Ok(Json(dres(&state)?.evaluations(&user_id).await?))
}

async fn current_task(State(state): State<SharedState>, Path(user_id): Path<String>) -> Result<Json<TaskResponse>, ApiError> {
    let dres = dres(&state)?;
    let evaluation_id = dres.resolve_evaluation(&user_id).await?;
    let task = dres.current_task(&user_id, &evaluation_id).await?;
    Ok(Json(TaskResponse { evaluation_id, task }))
}

async fn submit(State(state): State<SharedState>, Json(req): Json<SubmitRequest>) -> Result<Json<SubmitOutcome>, ApiError> {
    let dres = dres(&state)?;
    if !state.videos.contains_key(&req.video_id) {
        return Err(ApiError::invalid("unknown_video", "video is not in this collection"));
    }
    let answer = temporal_answer(&req.video_id, req.timestamp_ms, dres.media_prefix())?;

    let evaluation_id = dres.resolve_evaluation(&req.user_id).await?;
    let task = dres.current_task(&req.user_id, &evaluation_id).await?;
    if let Some(expected) = &req.task_name {
        if expected != &task.name {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "task_changed",
                format!("DRES moved on to task {:?}; check before submitting", task.name),
            ));
        }
    }

    let result = outcome(dres.submit(&req.user_id, &evaluation_id, &kis_submission(&task.name, answer)).await);
    tracing::info!(user_id = %req.user_id, video_id = %req.video_id, timestamp_ms = req.timestamp_ms, task = %task.name, ?result, "submission");
    Ok(Json(result))
}

/// Query text and category of a search, for the result log.
pub(crate) fn log_query(events: &[SearchEvent]) -> (String, LogCategory) {
    let texts: Vec<&str> = events
        .iter()
        .filter_map(|e| e.text.as_deref().map(str::trim))
        .filter(|t| !t.is_empty())
        .collect();
    let category = if texts.is_empty() { LogCategory::Image } else { LogCategory::Text };
    (texts.join(LOG_EVENT_SEPARATOR), category)
}

/// Log a search's ranked paths to DRES in the background when `user_id` is connected.
pub(crate) fn spawn_result_log(state: SharedState, user_id: String, events: &[SearchEvent], paths: Vec<SearchPath>) {
    if state.dres.is_none() {
        return;
    }
    let (query, category) = log_query(events);
    tokio::spawn(async move {
        let Some(dres) = state.dres.as_ref() else { return };
        if !dres.is_connected(&user_id).await {
            return;
        }
        let sent = async {
            let evaluation_id = dres.resolve_evaluation(&user_id).await?;
            let log = result_log(now_ms(), &query, category, &paths, dres.media_prefix());
            dres.log_results(&user_id, &evaluation_id, &log).await
        }
        .await;
        if let Err(error) = sent {
            tracing::warn!(%user_id, %error, "DRES result log failed");
        }
    });
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or_default()
}

impl From<DresError> for ApiError {
    fn from(error: DresError) -> Self {
        let (status, code) = match &error {
            DresError::Config(_) => (StatusCode::INTERNAL_SERVER_ERROR, "dres_config"),
            DresError::UnknownUser(_) => (StatusCode::FORBIDDEN, "unknown_user"),
            DresError::NotConnected(_) => (StatusCode::UNAUTHORIZED, "not_connected"),
            DresError::Unauthorized { .. } => (StatusCode::UNAUTHORIZED, "dres_unauthorized"),
            DresError::NoActiveTask(_) => (StatusCode::SERVICE_UNAVAILABLE, "no_active_task"),
            DresError::EvaluationSelection => (StatusCode::SERVICE_UNAVAILABLE, "evaluation_selection"),
            DresError::Rejected { .. } => (StatusCode::UNPROCESSABLE_ENTITY, "dres_rejected"),
            DresError::Unavailable { .. } => (StatusCode::BAD_GATEWAY, "dres_unavailable"),
            DresError::InvalidAnswer(_) => (StatusCode::UNPROCESSABLE_ENTITY, "invalid_answer"),
        };
        ApiError::new(status, code, error.to_string())
    }
}
```

In `src/api/retrieval.rs`, replace the `// Task 6` marker with:

```rust
    if let Some(user_id) = req.user_id.clone().filter(|u| !u.trim().is_empty()) {
        super::dres::spawn_result_log(state.clone(), user_id, &req.events, paths.clone());
    }
```

In `src/api/mod.rs`: `mod dres;` and `.merge(dres::routes())`. Note: the module `api::dres` shadows the crate module name inside `api`, so `src/api/mod.rs` must keep using `crate::dres::…` paths.

- [ ] **Step 4: Run tests**

Run: `systemd-run --user --scope -q -p MemoryMax=8G cargo test --lib api`
Expected: PASS.

- [ ] **Step 5: Full check, then commit** (orchestrator)

```bash
git commit -m "feat(api): DRES sessions, task lookup, KIS submit, best-effort result log" -- src/api/mod.rs src/api/dres.rs src/api/retrieval.rs
```

---

### Task 7: Docs, example config, live smoke test, final verification

**Files:**
- Modify: `docs/specs/2026-12-rust-rewrite.md` (§6 table, §11 step 4), `shi.toml.example`, `.env.example`, `tests/e2e_smoke.rs`

- [ ] **Step 1: Spec §6.** Replace the route table and the "Exact field names are finalized…" sentence with the final contract:
  - the wire-contract table from Task 4;
  - the media routes from Task 5;
  - the DRES routes from Task 6;
  - the error-code lists;
  - "Trail refusals are HTTP 200 with a non-`ok` `status`";
  - "`/search` logs results to DRES in the background when `user_id` is connected; each path is logged as its `[first, last]` event span (PROPOSED)";
  - "Admin task control is not ported; `/submit` refuses with 409 when `task_name` differs from DRES's current task".

  In §6 DRES, set the credentials env to `SHI_DRES_USERS_JSON = {user_id: {username, password}}` (several operators, one server). In §11 step 4, note that it is split into 4a (API + DRES) and 4b (frontend prune + Python deletion).

- [ ] **Step 2: `shi.toml.example`.** Append:

```toml
# [serve]
# bind = "127.0.0.1:8000"
# cors_origins = ["http://localhost:3000"]
# max_body_bytes = 16777216   # base64 reference images make /search bodies large

# [dres]                     # DRES v2; operator credentials come from SHI_DRES_USERS_JSON in .env
# base_url = "https://vbs.videobrowsershowdown.org"
# timeout_ms = 3000
# evaluation_id = "…"        # omit to use the single ACTIVE evaluation
# media_id_prefix_to_strip = ""
```

- [ ] **Step 3: `.env.example`.** Append (the Python `HCMAI_*` lines stay until Plan 4b deletes Python):

```bash
# --- shi (Rust) ---
# DRES operators: {user_id: {username, password}}; user_id is what the UI sends.
SHI_DRES_USERS_JSON={"member-1":{"username":"member-1","password":"change-me"}}
```

- [ ] **Step 4: Live API smoke.** In `tests/e2e_smoke.rs`, at the end of `ingest_pipeline_end_to_end`, exercise the API on the just-ingested collection:

```rust
    let state = shi::api::AppState::open(config.clone(), "smoke").await.unwrap();
    let app = shi::api::router(std::sync::Arc::new(state));
    let request = axum::http::Request::post("/search")
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            serde_json::json!({"events": [{"text": "a colorful test pattern"}]}).to_string(),
        ))
        .unwrap();
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
```

(`config` may have been moved earlier in the test; clone before the first move if needed.)

- [ ] **Step 5: Final verification** (one command at a time)

```bash
systemd-run --user --scope -q -p MemoryMax=8G cargo test
systemd-run --user --scope -q -p MemoryMax=8G cargo clippy --all-targets -- -D warnings
cargo fmt --check
```
Expected: everything passes. The ignored tests stay ignored. Then repeat the Task 3 Step 6 curl smoke, adding `curl -s -X POST 127.0.0.1:8765/hypothesis -H 'content-type: application/json' -d '{"query":"a cat then a dog"}'`. Expected output: the whole-query fallback.

- [ ] **Step 6: Commit** (orchestrator)

```bash
git commit -m "docs(spec): final HTTP API contract; serve/dres config examples; API e2e smoke" -- docs/specs/2026-12-rust-rewrite.md shi.toml.example .env.example tests/e2e_smoke.rs
```

---

## Self-review notes

- **Spec coverage:**
  - §6 routes: `/hypothesis` (T4), `/search` (T4), `/trail/decode` (T4), frames (T5), stream with Range (T5), `/submit` (T6).
  - §6 DRES `login`, `evaluation/list`, `submit`, `log/result` (T1–T2, T6); admin control is excluded.
  - §5.3 snapshot from `/search` (T4).
  - §5.4 statuses as refusals, and rejection cells for single-frame Reject (T4).
  - §5.5 stateless hypothesis (T4).
  - §9 secrets from env (T2), errors via thiserror (every module), no ghost numbers (named consts throughout).
- **Added beyond the spec:**
  - `/videos/{id}/frames` (timeline): the pruned frontend's timeline and image modal need it.
  - `/dres/session|evaluations|task`: the operator must connect and see the current task before submitting.
- **Deferred to 4b or phase 2:**
  - Per-component evidence in API responses (the snapshot keeps `calibrated`; expose it only if the pruned UI needs it).
  - Checking the task type (QA versus temporal) on submit.
  - Nearest-frame lookup for a typed timestamp.
