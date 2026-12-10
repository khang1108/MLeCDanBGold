//! End-to-end smoke test against REAL model servers. Ignored by default.
//!
//! Run with: SHI_E2E_CONFIG=shi.toml cargo test --test e2e_smoke -- --ignored --nocapture

mod common;

use shi::config::Config;
use shi::constants::{ASR_DONE_FILE, CAPTIONS_FILE};
use shi::ingest::records::{CaptionRecord, DoneRecord};
use shi::ingest::{asr, caption, embed, jsonl::read_jsonl, keyframes};
use shi::models::{embed::embed_texts, http::ModelHttp};
use shi::paths::CollectionPaths;
use shi::search::{search, EventQuery};
use shi::store::{Store, COL_VIS, FRAMES_TABLE};

/// Env var naming the config file with real endpoints.
const CONFIG_ENV: &str = "SHI_E2E_CONFIG";
/// Clip length → one keyframe per second at the default interval.
const CLIP_SECONDS: u32 = 4;
/// Number of nearest neighbours requested in the final sanity search.
const SEARCH_K: usize = 3;

#[tokio::test]
#[ignore]
async fn ingest_pipeline_end_to_end() {
    let config_path =
        std::env::var(CONFIG_ENV).expect("set SHI_E2E_CONFIG to a shi.toml with live endpoints");
    let mut config = Config::load(std::path::Path::new(&config_path)).unwrap();

    let work = tempfile::tempdir().unwrap();
    config.artifacts_root = work.path().join("artifacts");
    let videos = work.path().join("videos");
    std::fs::create_dir_all(&videos).unwrap();
    common::make_test_video(&videos.join("clip.mp4"), CLIP_SECONDS, true);

    let paths = CollectionPaths::new(config.collection_dir("smoke"));
    let http = ModelHttp::new();

    keyframes::run(&config, &paths, &videos).await.unwrap();
    asr::run(&config, &paths, &http).await.unwrap();
    caption::run(&config, &paths, &http).await.unwrap();

    let captions: Vec<CaptionRecord> = read_jsonl(&paths.raw(CAPTIONS_FILE)).unwrap();
    assert_eq!(captions.len(), CLIP_SECONDS as usize);
    let asr_done: Vec<DoneRecord> = read_jsonl(&paths.raw(ASR_DONE_FILE)).unwrap();
    assert_eq!(
        asr_done.len(),
        1,
        "a tone-only clip is evaluated (possibly with 0 segments)"
    );

    let store = Store::open(&paths.lance_dir()).await.unwrap();
    embed::run(&config, &paths, &http, &store).await.unwrap();
    store.build_indexes(&config.store).await.unwrap();
    assert_eq!(
        store.count_rows(FRAMES_TABLE).await.unwrap(),
        CLIP_SECONDS as usize
    );

    let query = embed_texts(
        &http,
        &config.models.visual_embed,
        &["a colorful test pattern".to_string()],
    )
    .await
    .unwrap();
    let hits = store
        .search_vector(
            FRAMES_TABLE,
            COL_VIS,
            &query[0],
            SEARCH_K,
            None,
            &config.store,
        )
        .await
        .unwrap();
    assert!(!hits.is_empty());
    println!("captions: {captions:#?}\nhits: {hits:#?}");
    let result = search(
        &store,
        &http,
        &config.models,
        &[EventQuery {
            text: Some("a colorful test pattern".into()),
            images: Vec::new(),
        }],
        &config.search,
        &config.store,
    )
    .await
    .unwrap();
    assert_eq!(result.paths[0].video_id, "clip");
    println!("search: {:#?}", result.paths);

    // The same search through the HTTP API on the just-ingested collection.
    let state = shi::api::AppState::open(config.clone(), "smoke")
        .await
        .unwrap();
    let app = shi::api::router(std::sync::Arc::new(state));
    let request = axum::http::Request::post("/search")
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            serde_json::json!({"events": [{"text": "a colorful test pattern"}]}).to_string(),
        ))
        .unwrap();
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
}

#[tokio::test]
#[ignore]
async fn hypothesis_against_live_llm() {
    let config_path =
        std::env::var(CONFIG_ENV).expect("set SHI_E2E_CONFIG to a shi.toml with live endpoints");
    let config = Config::load(std::path::Path::new(&config_path)).unwrap();
    let endpoint = config
        .models
        .llm
        .as_ref()
        .expect("[models.llm] is required for this test");
    let query = "A man walks into a kitchen, then he opens the fridge.";
    let hypothesis =
        shi::hypothesis::hypothesize(&ModelHttp::new(), Some(endpoint), query, &config.hypothesis)
            .await
            .unwrap();
    println!("{hypothesis:#?}");
    assert!(!hypothesis.events.is_empty());
    for event in &hypothesis.events {
        let span: String = query
            .chars()
            .skip(event.start_char)
            .take(event.end_char - event.start_char)
            .collect();
        assert_eq!(span, event.text, "offsets must point at the event text");
    }
}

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
