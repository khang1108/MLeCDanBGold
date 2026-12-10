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

use super::{ApiError, ApiJson, SharedState, SNAPSHOT_LOCK_POISONED};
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
        Some(rest) => rest
            .split_once(DATA_URL_MARKER)
            .map_or(rest, |(_, b64)| b64),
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
                images: event
                    .reference_images
                    .iter()
                    .map(|i| decode_image(i))
                    .collect::<Result<_, _>>()?,
            })
        })
        .collect()
}

/// Request rows → `Constraints`, expanding rejected frames into rejection cells.
pub fn constraints(video: &VideoEvidence, req: &TrailRequest) -> Result<Constraints, ApiError> {
    let events = req.anchors.len();
    let mut exclusions = if req.exclusions.is_empty() {
        vec![Vec::new(); events]
    } else {
        req.exclusions.clone()
    };
    if !req.rejected_frames.is_empty() {
        if req.rejected_frames.len() != events || exclusions.len() != events {
            return Err(ApiError::invalid(
                "event_count",
                format!("constraint rows must match the {events} anchors"),
            ));
        }
        for (row, frames) in exclusions.iter_mut().zip(&req.rejected_frames) {
            for frame_id in frames {
                row.push(trail::rejection_cell(video, frame_id)?);
            }
        }
    }
    Ok(Constraints {
        anchors: req.anchors.clone(),
        exclusions,
    })
}

async fn hypothesis(
    State(state): State<SharedState>,
    ApiJson(req): ApiJson<HypothesisRequest>,
) -> Result<Json<Hypothesis>, ApiError> {
    let result = hypothesize(
        &state.http,
        state.config.models.llm.as_ref(),
        &req.query,
        &state.config.hypothesis,
    )
    .await?;
    Ok(Json(result))
}

async fn search_route(
    State(state): State<SharedState>,
    ApiJson(req): ApiJson<SearchRequest>,
) -> Result<Json<SearchResponse>, ApiError> {
    let queries = event_queries(&req.events)?;
    let mut cfg = state.config.search.clone();
    if let Some(top) = req.top_paths {
        cfg.decode.top_paths = top;
    }

    let result = search::search(
        &state.store,
        &state.http,
        &state.config.models,
        &queries,
        &cfg,
        &state.config.store,
    )
    .await?;
    let paths = result.paths.clone();
    let snapshot_id = state
        .snapshots
        .lock()
        .expect(SNAPSHOT_LOCK_POISONED)
        .insert(Snapshot::new(result, cfg.decode.clone()));

    if let Some(user_id) = req.user_id.clone().filter(|u| !u.trim().is_empty()) {
        super::dres::spawn_result_log(state.clone(), user_id, &req.events, paths.clone());
    }

    Ok(Json(SearchResponse { snapshot_id, paths }))
}

async fn trail_decode(
    State(state): State<SharedState>,
    ApiJson(req): ApiJson<TrailRequest>,
) -> Result<Json<TrailResult>, ApiError> {
    let snapshot = state
        .snapshots
        .lock()
        .expect(SNAPSHOT_LOCK_POISONED)
        .get(&req.snapshot_id)
        .ok_or_else(|| {
            ApiError::not_found(
                "unknown_snapshot",
                "snapshot expired or never existed; search again",
            )
        })?;
    let video = snapshot.video(&req.video_id).ok_or_else(|| {
        ApiError::not_found("unknown_video", "video is not a candidate of this snapshot")
    })?;

    let constraints = constraints(video, &req)?;
    let result = trail::run(
        video,
        &constraints,
        &snapshot.decode,
        &state.config.trail,
        req.focus_event,
    )?;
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
            SearchError::NoEvents | SearchError::EmptyEvent(_) => {
                ApiError::invalid("invalid_events", error.to_string())
            }
            SearchError::Model(_) => ApiError::new(
                StatusCode::BAD_GATEWAY,
                "model_unavailable",
                error.to_string(),
            ),
            _ => ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "search_failed",
                error.to_string(),
            ),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::router;
    use crate::api::tests::{call, post_json, test_state};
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
        let result = SearchResult {
            candidates: vec![VIDEO.into()],
            videos: vec![evidence()],
            paths: Vec::new(),
        };
        let id = state
            .snapshots
            .lock()
            .unwrap()
            .insert(Snapshot::new(result, DecodeConfig::default()));
        (router(std::sync::Arc::new(state)), id)
    }

    fn trail(id: &str, extra: serde_json::Value) -> serde_json::Value {
        let mut body = json!({"snapshot_id": id, "video_id": VIDEO, "anchors": [null, null]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        body
    }

    #[tokio::test]
    async fn hypothesis_without_llm_returns_whole_query() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(std::sync::Arc::new(test_state(dir.path()).await));
        let (status, body) = call(
            app.clone(),
            post_json("/hypothesis", json!({"query": "a cat then a dog"})),
        )
        .await;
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
            let (status, body) =
                call(app.clone(), post_json("/search", json!({"events": events}))).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{events}");
            assert_eq!(body["error"]["code"], "invalid_events");
        }
        let (status, body) = call(
            app,
            post_json(
                "/search",
                json!({"events": [{"reference_images": ["%%%"]}]}),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(body["error"]["code"], "invalid_image");
    }

    #[test]
    fn images_accept_plain_base64_and_data_urls() {
        let bytes = vec![0xFF, 0xD8, 0xFF];
        let plain = base64::engine::general_purpose::STANDARD.encode(&bytes);
        assert_eq!(decode_image(&plain).unwrap(), bytes);
        assert_eq!(
            decode_image(&format!("data:image/jpeg;base64,{plain}")).unwrap(),
            bytes
        );
        let queries = event_queries(&[SearchEvent {
            text: Some("cat".into()),
            reference_images: vec![plain],
        }])
        .unwrap();
        assert_eq!(queries[0].text.as_deref(), Some("cat"));
        assert_eq!(queries[0].images, vec![bytes]);
    }

    #[tokio::test]
    async fn trail_decodes_with_rejections_and_anchors() {
        let dir = tempfile::tempdir().unwrap();
        let (app, id) = app_with_snapshot(dir.path()).await;

        let (status, body) = call(
            app.clone(),
            post_json("/trail/decode", trail(&id, json!({}))),
        )
        .await;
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

        let (_, body) = call(
            app,
            post_json("/trail/decode", trail(&id, json!({"focus_event": 0}))),
        )
        .await;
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
            (
                json!({"snapshot_id": "nope", "video_id": VIDEO, "anchors": [null, null]}),
                StatusCode::NOT_FOUND,
                "unknown_snapshot",
            ),
            (
                json!({"snapshot_id": id, "video_id": "other", "anchors": [null, null]}),
                StatusCode::NOT_FOUND,
                "unknown_video",
            ),
            (
                json!({"snapshot_id": id, "video_id": VIDEO, "anchors": [null]}),
                StatusCode::UNPROCESSABLE_ENTITY,
                "event_count",
            ),
            (
                trail(&id, json!({"rejected_frames": [[]]})),
                StatusCode::UNPROCESSABLE_ENTITY,
                "event_count",
            ),
            (
                trail(&id, json!({"rejected_frames": [["v/999"], []]})),
                StatusCode::UNPROCESSABLE_ENTITY,
                "unknown_frame",
            ),
            (
                trail(&id, json!({"focus_event": 5})),
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_trail",
            ),
        ];
        for (body, status, code) in cases {
            let (got, response) = call(app.clone(), post_json("/trail/decode", body.clone())).await;
            assert_eq!(got, status, "{body}");
            assert_eq!(response["error"]["code"], code, "{body}");
        }
    }
}
