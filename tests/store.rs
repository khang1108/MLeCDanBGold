//! Integration test for `store/` on a tiny temporary Lance database (exact scan:
//! row count is far below `DEFAULT_ANN_MIN_ROWS`, so no ANN index is built).

use shi::store::{
    AsrRow, FrameRow, Store, StoreConfig, ASR_TABLE, COL_CONTEXT, COL_TEXT, COL_VIS, FRAMES_TABLE,
};

/// Tiny vector dimension for hand-checkable cosine scores.
const DIM: usize = 4;
/// Frames per synthetic video.
const FRAMES_PER_VIDEO: i64 = 10;
/// Spacing of synthetic keyframes.
const STEP_MS: i64 = 1_000;
/// Cosine-similarity tolerance.
const EPS: f32 = 1e-4;

fn unit(axis: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[axis] = 1.0;
    v
}

fn frames_of(video_id: &str) -> Vec<FrameRow> {
    (0..FRAMES_PER_VIDEO)
        .map(|i| {
            let ts = i * STEP_MS;
            let special_vis = video_id == "v2" && ts == 5_000;
            let special_text = video_id == "v1" && ts == 3_000;
            FrameRow {
                frame_id: format!("{video_id}/{ts}"),
                video_id: video_id.to_string(),
                timestamp_ms: ts,
                image_path: format!("keyframes/{video_id}/{ts}.jpg"),
                context: if special_text {
                    "a red bicycle on the street".into()
                } else {
                    "a person walking".into()
                },
                vis: if special_vis { unit(2) } else { unit(0) },
                ctx_vec: unit(1),
            }
        })
        .collect()
}

#[tokio::test]
async fn frames_round_trip_search_and_filter() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    let cfg = StoreConfig::default();

    store.add_frames(&frames_of("v1")).await.unwrap();
    store.add_frames(&frames_of("v2")).await.unwrap();
    store.build_indexes(&cfg).await.unwrap();

    assert_eq!(store.count_rows(FRAMES_TABLE).await.unwrap(), 20);
    assert_eq!(store.existing_ids(FRAMES_TABLE).await.unwrap().len(), 20);

    let hits = store
        .search_vector(FRAMES_TABLE, COL_VIS, &unit(2), 1, None, &cfg)
        .await
        .unwrap();
    assert_eq!(hits[0].id, "v2/5000");
    assert_eq!(hits[0].video_id, "v2");
    assert!((hits[0].score - 1.0).abs() < EPS);

    let hits = store
        .search_fts(FRAMES_TABLE, COL_CONTEXT, "bicycle", 5, None)
        .await
        .unwrap();
    assert_eq!(hits[0].id, "v1/3000");

    let filter = shi::store::sql_in_list("video_id", &["v2".to_string()]);
    let hits = store
        .search_fts(FRAMES_TABLE, COL_CONTEXT, "person", 50, Some(&filter))
        .await
        .unwrap();
    assert!(!hits.is_empty());
    assert!(hits.iter().all(|h| h.video_id == "v2"));

    let rows = store.read_video_frames(&["v2".to_string()]).await.unwrap();
    assert_eq!(rows.len(), 10);
    assert!(rows
        .iter()
        .all(|r| r.video_id == "v2" && r.vis.len() == DIM));
    let special = rows.iter().find(|r| r.timestamp_ms == 5_000).unwrap();
    assert_eq!(special.vis, unit(2));
}

#[tokio::test]
async fn asr_round_trip_and_fts() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    let rows = vec![
        AsrRow {
            segment_id: "v1/0-1500".into(),
            video_id: "v1".into(),
            start_ms: 0,
            end_ms: 1_500,
            text: "hello everyone".into(),
            text_vec: unit(0),
        },
        AsrRow {
            segment_id: "v1/1500-3000".into(),
            video_id: "v1".into(),
            start_ms: 1_500,
            end_ms: 3_000,
            text: "the weather today".into(),
            text_vec: unit(1),
        },
        AsrRow {
            segment_id: "v2/0-2000".into(),
            video_id: "v2".into(),
            start_ms: 0,
            end_ms: 2_000,
            text: "cooking pasta".into(),
            text_vec: unit(2),
        },
    ];
    store.add_asr(&rows).await.unwrap();
    store.build_indexes(&StoreConfig::default()).await.unwrap();

    let hits = store
        .search_fts(ASR_TABLE, COL_TEXT, "weather", 3, None)
        .await
        .unwrap();
    assert_eq!(hits[0].id, "v1/1500-3000");

    let back = store.read_video_asr(&["v1".to_string()]).await.unwrap();
    assert_eq!(back.len(), 2);
}

#[tokio::test]
async fn missing_tables_read_as_empty() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    assert!(store.existing_ids(FRAMES_TABLE).await.unwrap().is_empty());
    assert_eq!(store.count_rows(ASR_TABLE).await.unwrap(), 0);
    store.build_indexes(&StoreConfig::default()).await.unwrap();
}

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
    assert!(timeline
        .windows(2)
        .all(|w| w[0].timestamp_ms < w[1].timestamp_ms));
    assert!(timeline.iter().all(|f| f.frame_id.starts_with("v1/")));
    assert!(store
        .read_video_timeline("missing")
        .await
        .unwrap()
        .is_empty());
}
