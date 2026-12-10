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
use super::{ApiError, ApiJson, SharedState};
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
        .route(
            "/dres/session/{user_id}",
            get(session_status).post(connect).delete(disconnect),
        )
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
    state.dres.as_ref().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "dres_not_configured",
            "add a [dres] section to shi.toml",
        )
    })
}

async fn session_status(
    State(state): State<SharedState>,
    Path(user_id): Path<String>,
) -> Result<Json<SessionStatus>, ApiError> {
    let connected = dres(&state)?.is_connected(&user_id).await;
    Ok(Json(SessionStatus { user_id, connected }))
}

async fn connect(
    State(state): State<SharedState>,
    Path(user_id): Path<String>,
) -> Result<Json<SessionStatus>, ApiError> {
    dres(&state)?.connect(&user_id).await?;
    Ok(Json(SessionStatus {
        user_id,
        connected: true,
    }))
}

async fn disconnect(
    State(state): State<SharedState>,
    Path(user_id): Path<String>,
) -> Result<Json<SessionStatus>, ApiError> {
    dres(&state)?.disconnect(&user_id).await;
    Ok(Json(SessionStatus {
        user_id,
        connected: false,
    }))
}

async fn evaluations(
    State(state): State<SharedState>,
    Path(user_id): Path<String>,
) -> Result<Json<Vec<Evaluation>>, ApiError> {
    Ok(Json(dres(&state)?.evaluations(&user_id).await?))
}

async fn current_task(
    State(state): State<SharedState>,
    Path(user_id): Path<String>,
) -> Result<Json<TaskResponse>, ApiError> {
    let dres = dres(&state)?;
    let evaluation_id = dres.resolve_evaluation(&user_id).await?;
    let task = dres.current_task(&user_id, &evaluation_id).await?;
    Ok(Json(TaskResponse {
        evaluation_id,
        task,
    }))
}

async fn submit(
    State(state): State<SharedState>,
    ApiJson(req): ApiJson<SubmitRequest>,
) -> Result<Json<SubmitOutcome>, ApiError> {
    let dres = dres(&state)?;
    if !state.videos.contains_key(&req.video_id) {
        return Err(ApiError::invalid(
            "unknown_video",
            "video is not in this collection",
        ));
    }
    let answer = temporal_answer(&req.video_id, req.timestamp_ms, dres.media_prefix())?;

    let evaluation_id = dres.resolve_evaluation(&req.user_id).await?;
    let task = dres.current_task(&req.user_id, &evaluation_id).await?;
    if let Some(expected) = &req.task_name {
        if expected != &task.name {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "task_changed",
                format!(
                    "DRES moved on to task {:?}; check before submitting",
                    task.name
                ),
            ));
        }
    }

    let result = outcome(
        dres.submit(
            &req.user_id,
            &evaluation_id,
            &kis_submission(&task.name, answer),
        )
        .await,
    );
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
    let category = if texts.is_empty() {
        LogCategory::Image
    } else {
        LogCategory::Text
    };
    (texts.join(LOG_EVENT_SEPARATOR), category)
}

/// Log a search's ranked paths to DRES in the background when `user_id` is connected.
pub(crate) fn spawn_result_log(
    state: SharedState,
    user_id: String,
    events: &[SearchEvent],
    paths: Vec<SearchPath>,
) {
    if state.dres.is_none() {
        return;
    }
    let (query, category) = log_query(events);
    tokio::spawn(async move {
        let Some(dres) = state.dres.as_ref() else {
            return;
        };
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
            DresError::EvaluationSelection => {
                (StatusCode::SERVICE_UNAVAILABLE, "evaluation_selection")
            }
            DresError::Rejected { .. } => (StatusCode::UNPROCESSABLE_ENTITY, "dres_rejected"),
            DresError::Unavailable { .. } => (StatusCode::BAD_GATEWAY, "dres_unavailable"),
            DresError::InvalidAnswer(_) => (StatusCode::UNPROCESSABLE_ENTITY, "invalid_answer"),
        };
        ApiError::new(status, code, error.to_string())
    }
}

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
        for request in [
            get("/dres/session/op-1"),
            post_json("/submit", submit("op-1", "v1", 0)),
        ] {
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

        let connect_unknown = Request::post("/dres/session/nobody")
            .body(axum::body::Body::empty())
            .unwrap();
        let (status, body) = call(app.clone(), connect_unknown).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "unknown_user");

        let cases = [
            (
                submit("op-1", "nope", 0),
                StatusCode::UNPROCESSABLE_ENTITY,
                "unknown_video",
            ),
            (
                submit("op-1", "v1", -5),
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_answer",
            ),
            (
                submit("op-1", "v1", 1_000),
                StatusCode::UNAUTHORIZED,
                "not_connected",
            ),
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
            SearchEvent {
                text: Some("a cat".into()),
                reference_images: vec![],
            },
            SearchEvent {
                text: None,
                reference_images: vec!["x".into()],
            },
            SearchEvent {
                text: Some(" a dog ".into()),
                reference_images: vec![],
            },
        ];
        assert_eq!(
            log_query(&events),
            ("a cat | a dog".to_string(), LogCategory::Text)
        );
        let images = vec![SearchEvent {
            text: None,
            reference_images: vec!["x".into()],
        }];
        assert_eq!(log_query(&images), (String::new(), LogCategory::Image));
    }
}
