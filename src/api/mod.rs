//! HTTP API of `shi serve` (spec §6): thin axum handlers that parse a request,
//! call into the library, and shape JSON.
//!
//! Owns shared server state, the error envelope `{ "error": { code, message } }`,
//! CORS and body limits. Does not own scoring, decoding, model calls or DRES
//! protocol details; handlers delegate to `search`, `trail`, `hypothesis`, `dres`.
//! The only mutable state is the Evidence Snapshot LRU (spec §2).

mod dres;
mod media;
mod retrieval;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, FromRequest, Request, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde::de::DeserializeOwned;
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
        Self {
            status,
            code,
            message: message.into(),
        }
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

/// Error code for a request body that is not the expected JSON.
const INVALID_BODY_CODE: &str = "invalid_body";
/// Error code for a request body over `[serve].max_body_bytes`.
const BODY_TOO_LARGE_CODE: &str = "body_too_large";

/// `Json<T>` whose rejections (bad JSON, wrong shape, missing content type,
/// body too large) use the API error envelope instead of axum's plain text.
pub struct ApiJson<T>(pub T);

impl<S, T> FromRequest<S> for ApiJson<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(value)) => Ok(Self(value)),
            Err(rejection) => Err(body_rejection(rejection)),
        }
    }
}

/// Keep axum's status (400/413/415/422) and message; add a stable code.
fn body_rejection(rejection: JsonRejection) -> ApiError {
    let status = rejection.status();
    let code = if status == StatusCode::PAYLOAD_TOO_LARGE {
        BODY_TOO_LARGE_CODE
    } else {
        INVALID_BODY_CODE
    };
    ApiError::new(status, code, rejection.body_text())
}

/// The whole API.
pub fn router(state: SharedState) -> Router {
    let serve = &state.config.serve;
    let limit = DefaultBodyLimit::max(serve.max_body_bytes);
    let cors = cors_layer(&serve.cors_origins);
    Router::new()
        .route("/health", get(health))
        .merge(retrieval::routes())
        .merge(media::routes())
        .merge(dres::routes())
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::test_util::MINIMAL_CONFIG;
    use axum::body::Body;
    use axum::http::{header, Request};
    use serde_json::Value;
    use std::path::Path;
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
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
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
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body,
            serde_json::json!({"error": {"code": "unknown_snapshot", "message": "gone"}})
        );
    }

    #[tokio::test]
    async fn malformed_bodies_use_the_api_envelope() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(Arc::new(test_state(dir.path()).await));

        let (status, body) = call(app.clone(), post_json("/hypothesis", json!({"nope": 1}))).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(body["error"]["code"], INVALID_BODY_CODE);

        let not_json = Request::post("/search")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from("{oops"))
            .unwrap();
        let (status, body) = call(app.clone(), not_json).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], INVALID_BODY_CODE);

        let no_type = Request::post("/search").body(Body::from("{}")).unwrap();
        let (status, body) = call(app, no_type).await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(body["error"]["code"], INVALID_BODY_CODE);
    }

    #[tokio::test]
    async fn cors_allows_configured_origin_only() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(Arc::new(test_state(dir.path()).await));
        let allowed = DEFAULT_CORS_ORIGINS[0];
        let request = |origin: &str| {
            Request::get("/health")
                .header(header::ORIGIN, origin)
                .body(Body::empty())
                .unwrap()
        };
        let response = app.clone().oneshot(request(allowed)).await.unwrap();
        assert_eq!(
            response.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN],
            allowed
        );
        let response = app.oneshot(request("https://evil.example")).await.unwrap();
        assert!(response
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none());
    }
}
