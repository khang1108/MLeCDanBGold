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
use std::time::Duration;

use regex::Regex;
use reqwest::{Method, StatusCode, Url};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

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
        Self {
            username: username.into(),
            password: password.into(),
        }
    }

    /// Password used by the DRES login request.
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
    Unauthorized {
        operation: Operation,
        detail: String,
    },
    /// DRES has no current task for the evaluation.
    #[error("DRES has no active task: {0}")]
    NoActiveTask(String),
    /// DRES definitively refused the request.
    #[error("DRES rejected {operation}: {detail}")]
    Rejected {
        operation: Operation,
        detail: String,
    },
    /// DRES could not be reached or answered unusably; the outcome is unknown.
    #[error("DRES {operation} failed: {detail}")]
    Unavailable {
        operation: Operation,
        detail: String,
    },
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
        DresError::Unavailable {
            operation,
            detail: format!("HTTP {status}: {detail}"),
        }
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
        return Err(DresError::InvalidAnswer(
            "media item name must not be blank",
        ));
    }
    Ok(name.to_string())
}

/// KIS point answer: `start = end = timestamp_ms` (spec §6).
pub fn temporal_answer(
    video_id: &str,
    timestamp_ms: i64,
    prefix: &str,
) -> Result<Answer, DresError> {
    if timestamp_ms < 0 {
        return Err(DresError::InvalidAnswer(
            "timestamp_ms must be non-negative",
        ));
    }
    Ok(Answer {
        media_item_name: media_item_name(video_id, prefix)?,
        start: timestamp_ms,
        end: timestamp_ms,
    })
}

/// One answer set for `task_name` holding one answer.
pub fn kis_submission(task_name: &str, answer: Answer) -> Submission {
    Submission {
        answer_sets: vec![AnswerSet {
            task_name: task_name.to_string(),
            answers: vec![answer],
        }],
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
        return Err(DresError::Rejected {
            operation: Operation::Submit,
            detail: redact(&parsed.description),
        });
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
        Err(DresError::Rejected {
            operation,
            detail: redact(&parsed.description),
        })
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
    NotRecorded {
        reason: NotRecordedReason,
        message: String,
    },
    /// The request may or may not have reached DRES.
    Unknown { message: String },
}

/// Map the result of the submit POST itself (not of the lookups before it).
pub fn outcome(result: Result<Verdict, DresError>) -> SubmitOutcome {
    match result {
        Ok(verdict) => SubmitOutcome::Recorded {
            verdict,
            message: MSG_RECORDED.into(),
        },
        Err(DresError::Unauthorized { .. }) => SubmitOutcome::NotRecorded {
            reason: NotRecordedReason::AuthRejected,
            message: MSG_AUTH_REJECTED.into(),
        },
        Err(DresError::Rejected { detail, .. }) => SubmitOutcome::NotRecorded {
            reason: NotRecordedReason::Rejected,
            message: detail,
        },
        Err(other) => SubmitOutcome::Unknown {
            message: format!(
                "DRES outcome is unknown ({other}); check DRES before submitting again"
            ),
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
pub fn result_log(
    now_ms: i64,
    query: &str,
    category: LogCategory,
    paths: &[SearchPath],
    prefix: &str,
) -> ResultLog {
    let results = paths
        .iter()
        .enumerate()
        .filter_map(|(index, path)| {
            let start = *path.timestamps_ms.iter().min()?;
            let end = *path.timestamps_ms.iter().max()?;
            let media_item_name = media_item_name(&path.video_id, prefix).ok()?;
            Some(RankedAnswer {
                answer: Answer {
                    media_item_name,
                    start,
                    end,
                },
                rank: index + 1,
            })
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
    pub fn new(
        cfg: DresConfig,
        credentials: HashMap<String, Credential>,
    ) -> Result<Self, DresError> {
        const BAD_URL: &str = "dres.base_url must be an http(s) URL without embedded credentials";
        let base = Url::parse(&normalize_base_url(&cfg.base_url))
            .map_err(|_| DresError::Config(BAD_URL))?;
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
        Ok(Self {
            http,
            base,
            cfg,
            credentials,
            sessions: Mutex::new(HashMap::new()),
        })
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
        match self
            .get_json(
                Operation::ListEvaluations,
                &["client", "evaluation", "list"],
                &session,
            )
            .await
        {
            Err(DresError::Unauthorized { .. }) => {
                let fresh = self.relogin(user_id, &session).await?;
                self.get_json(
                    Operation::ListEvaluations,
                    &["client", "evaluation", "list"],
                    &fresh,
                )
                .await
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
    pub async fn current_task(
        &self,
        user_id: &str,
        evaluation_id: &str,
    ) -> Result<TaskTemplate, DresError> {
        let segments = ["client", "evaluation", "currentTask", evaluation_id];
        let session = self.session(user_id).await?;
        match self
            .get_json(Operation::CurrentTask, &segments, &session)
            .await
        {
            Err(DresError::Unauthorized { .. }) => {
                let fresh = self.relogin(user_id, &session).await?;
                self.get_json(Operation::CurrentTask, &segments, &fresh)
                    .await
            }
            other => other,
        }
    }

    /// Send one submission exactly once. A 401 drops the cached session.
    pub async fn submit(
        &self,
        user_id: &str,
        evaluation_id: &str,
        submission: &Submission,
    ) -> Result<Verdict, DresError> {
        let session = self.session(user_id).await?;
        let url = self.url(&["submit", evaluation_id], Some(&session))?;
        let result = self
            .send(
                Operation::Submit,
                Method::POST,
                url,
                Some(submission),
                &[&session],
                &[StatusCode::OK, StatusCode::ACCEPTED],
            )
            .await
            .and_then(|body| parse_submission_status(&body));
        if matches!(result, Err(DresError::Unauthorized { .. })) {
            self.drop_if_current(user_id, &session).await;
        }
        result
    }

    /// Post one result log (best effort; callers ignore failures).
    pub async fn log_results(
        &self,
        user_id: &str,
        evaluation_id: &str,
        log: &ResultLog,
    ) -> Result<(), DresError> {
        let session = self.session(user_id).await?;
        let url = self.url(&["log", "result", evaluation_id], Some(&session))?;
        let body = self
            .send(
                Operation::LogResult,
                Method::POST,
                url,
                Some(log),
                &[&session],
                &[StatusCode::OK, StatusCode::ACCEPTED],
            )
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
            .send(
                Operation::Login,
                Method::POST,
                url,
                Some(&body),
                &[credential.password()],
                &[StatusCode::OK],
            )
            .await?;
        let login: LoginResponse =
            serde_json::from_slice(&bytes).map_err(|_| DresError::Unavailable {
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

    async fn get_json<T: DeserializeOwned>(
        &self,
        operation: Operation,
        segments: &[&str],
        session: &str,
    ) -> Result<T, DresError> {
        let url = self.url(segments, Some(session))?;
        let body = self
            .send::<()>(
                operation,
                Method::GET,
                url,
                None,
                &[session],
                &[StatusCode::OK],
            )
            .await?;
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
            detail: if e.is_timeout() {
                "timed out".into()
            } else {
                "network error".into()
            },
        })?;
        let status = response.status();
        let bytes = response.bytes().await.map_err(|_| DresError::Unavailable {
            operation,
            detail: "response body could not be read".into(),
        })?;
        if accepted.contains(&status) {
            Ok(bytes.to_vec())
        } else {
            Err(classify(
                operation,
                status,
                safe_detail(status, &bytes, secrets),
            ))
        }
    }
}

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
        assert_eq!(
            normalize_base_url("https://dres.org/api/v2/"),
            "https://dres.org"
        );
        assert_eq!(
            normalize_base_url("https://dres.org/x"),
            "https://dres.org/x"
        );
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
        let refused =
            br#"{"status": false, "submission": "WRONG", "description": "late session=abc"}"#;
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
        assert!(parse_status(
            Operation::LogResult,
            br#"{"status": true, "description": "x"}"#
        )
        .is_ok());
        assert!(matches!(
            parse_status(
                Operation::LogResult,
                br#"{"status": false, "description": "no"}"#
            ),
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
        assert!(matches!(
            classify(Operation::Submit, StatusCode::UNAUTHORIZED, d()),
            DresError::Unauthorized { .. }
        ));
        assert!(matches!(
            classify(Operation::CurrentTask, StatusCode::NOT_FOUND, d()),
            DresError::NoActiveTask(_)
        ));
        assert!(matches!(
            classify(Operation::Submit, StatusCode::NOT_FOUND, d()),
            DresError::Rejected { .. }
        ));
        assert!(matches!(
            classify(Operation::Submit, StatusCode::PRECONDITION_FAILED, d()),
            DresError::Rejected { .. }
        ));
        assert!(matches!(
            classify(
                Operation::Submit,
                StatusCode::INTERNAL_SERVER_ERROR,
                "Task is Not Running".into()
            ),
            DresError::Rejected { .. }
        ));
        assert!(matches!(
            classify(
                Operation::ListEvaluations,
                StatusCode::INTERNAL_SERVER_ERROR,
                "Task is not running".into()
            ),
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
        let long = format!(
            r#"{{"description": "{}"}}"#,
            "a".repeat(MAX_DETAIL_CHARS * 2)
        );
        assert_eq!(
            safe_detail(StatusCode::BAD_REQUEST, long.as_bytes(), &[])
                .chars()
                .count(),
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
            .map(|mut e| {
                e.status = ACTIVE_STATUS.into();
                e
            })
            .collect();
        assert!(matches!(
            select_active(&both_active),
            Err(DresError::EvaluationSelection)
        ));
        assert!(matches!(
            select_active(&[]),
            Err(DresError::EvaluationSelection)
        ));
    }

    #[test]
    fn outcome_mapping() {
        assert!(matches!(
            outcome(Ok(Verdict::Wrong)),
            SubmitOutcome::Recorded {
                verdict: Verdict::Wrong,
                ..
            }
        ));
        let auth = DresError::Unauthorized {
            operation: Operation::Submit,
            detail: "x".into(),
        };
        assert!(matches!(
            outcome(Err(auth)),
            SubmitOutcome::NotRecorded {
                reason: NotRecordedReason::AuthRejected,
                ..
            }
        ));
        let rejected = DresError::Rejected {
            operation: Operation::Submit,
            detail: "ended".into(),
        };
        match outcome(Err(rejected)) {
            SubmitOutcome::NotRecorded { reason, message } => {
                assert_eq!(reason, NotRecordedReason::Rejected);
                assert_eq!(message, "ended");
            }
            other => panic!("unexpected {other:?}"),
        }
        let down = DresError::Unavailable {
            operation: Operation::Submit,
            detail: "timed out".into(),
        };
        assert!(matches!(outcome(Err(down)), SubmitOutcome::Unknown { .. }));
        let json = serde_json::to_value(outcome(Ok(Verdict::Correct))).unwrap();
        assert_eq!(json["state"], "recorded");
        assert_eq!(json["verdict"], "CORRECT");
    }

    #[test]
    fn result_log_ranks_paths_by_span() {
        let paths = vec![
            SearchPath {
                video_id: "v3c_1".into(),
                score: 2.0,
                frame_ids: vec![],
                timestamps_ms: vec![1_000, 4_000],
            },
            SearchPath {
                video_id: "v3c_2".into(),
                score: 1.0,
                frame_ids: vec![],
                timestamps_ms: vec![7_000],
            },
        ];
        let log = serde_json::to_value(result_log(
            99,
            "a cat | a dog",
            LogCategory::Text,
            &paths,
            "v3c_",
        ))
        .unwrap();
        assert_eq!(log["timestamp"], 99);
        assert_eq!(log["sortType"], SORT_TYPE_LIST);
        assert_eq!(
            log["results"][0],
            json!({"answer": {"mediaItemName": "1", "start": 1000, "end": 4000}, "rank": 1})
        );
        assert_eq!(log["results"][1]["rank"], 2);
        assert_eq!(
            log["events"][0],
            json!({"timestamp": 99, "category": "TEXT", "type": "SEARCH", "value": "a cat | a dog"})
        );
    }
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
            assert!(matches!(
                Dres::new(config(url), HashMap::new()),
                Err(DresError::Config(_))
            ));
        }
        let mut zero = config(UNREACHABLE_URL);
        zero.timeout_ms = 0;
        assert!(matches!(
            Dres::new(zero, HashMap::new()),
            Err(DresError::Config(_))
        ));
    }

    #[test]
    fn urls_escape_segments_and_carry_session() {
        let dres = Dres::new(config("https://dres.org/api/v2/"), HashMap::new()).unwrap();
        let url = dres.url(&["submit", "eval/1"], Some("tok")).unwrap();
        assert_eq!(
            url.as_str(),
            "https://dres.org/api/v2/submit/eval%2F1?session=tok"
        );
        let prefixed = Dres::new(config("https://host/dres"), HashMap::new()).unwrap();
        assert_eq!(
            prefixed.url(&["login"], None).unwrap().as_str(),
            "https://host/dres/api/v2/login"
        );
    }

    #[tokio::test]
    async fn unknown_and_disconnected_users_fail_without_network() {
        let dres = client();
        assert_eq!(
            dres.connect("nobody").await,
            Err(DresError::UnknownUser("nobody".into()))
        );
        assert!(!dres.is_connected("op-1").await);
        assert_eq!(
            dres.evaluations("op-1").await,
            Err(DresError::NotConnected("op-1".into()))
        );
        let submission = kis_submission("t", temporal_answer("v", 0, "").unwrap());
        assert_eq!(
            dres.submit("op-1", "e", &submission).await,
            Err(DresError::NotConnected("op-1".into()))
        );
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
        assert!(matches!(
            err,
            DresError::Unavailable {
                operation: Operation::Login,
                ..
            }
        ));
        assert!(!err.to_string().contains(SECRET));
    }
}
