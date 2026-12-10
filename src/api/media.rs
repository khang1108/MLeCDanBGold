//! Media routes: keyframe JPEGs, source-video streaming with HTTP Range, and a
//! video's keyframe timeline for browsing.
//!
//! Owns path validation: a `video_id` from a URL is only ever used as one path
//! component and must not escape the collection. File serving (Range,
//! conditional requests, content type) is delegated to `tower_http::ServeFile`.

use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::http::StatusCode;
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
    Ok(serve_file(file, request).await)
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
    Ok(serve_file(file.clone(), request).await)
}

async fn video_frames(
    State(state): State<SharedState>,
    Path(video_id): Path<String>,
) -> Result<Json<Vec<TimelineFrame>>, ApiError> {
    if !state.videos.contains_key(&video_id) {
        return Err(ApiError::not_found(
            "unknown_video",
            "video is not in this collection",
        ));
    }
    Ok(Json(state.store.read_video_timeline(&video_id).await?))
}

/// `ServeFile` never fails: I/O problems become 404/500 responses inside it.
async fn serve_file(file: std::path::PathBuf, request: Request) -> Response {
    let response = ServeFile::new(file)
        .oneshot(request)
        .await
        .unwrap_or_else(|never| match never {});
    response.map(Body::new)
}

impl From<StoreError> for ApiError {
    fn from(error: StoreError) -> Self {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "store_failed",
            error.to_string(),
        )
    }
}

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
        std::fs::write(
            &video,
            (0..VIDEO_BYTES).map(|i| i as u8).collect::<Vec<_>>(),
        )
        .unwrap();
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

    async fn bytes(
        app: Router,
        request: Request<Body>,
    ) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
        let response = app.oneshot(request).await.unwrap();
        let (parts, body) = response.into_parts();
        let body = axum::body::to_bytes(body, usize::MAX)
            .await
            .unwrap()
            .to_vec();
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
        assert_eq!(
            headers[header::CONTENT_RANGE],
            format!("bytes {RANGE_START}-{RANGE_END}/{VIDEO_BYTES}")
        );
        assert_eq!(
            body,
            (RANGE_START..=RANGE_END)
                .map(|i| i as u8)
                .collect::<Vec<_>>()
        );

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
        assert_eq!(
            json,
            serde_json::json!([{"frame_id": "v1/1000", "timestamp_ms": 1000, "context": "a red car"}])
        );
        let (status, _) = call(app, get("/videos/nope/frames")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }
}
