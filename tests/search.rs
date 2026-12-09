//! Whole-search integration test (tier 1 → tier 2 → fusion → DP) on a tiny
//! temporary Lance database with hand-made unit vectors; no model servers.

use shi::score::EventVectors;
use shi::search::{search_vectors, SearchConfig};
use shi::store::{FrameRow, Store, StoreConfig};

/// Tiny vector dimension for hand-checkable dot products.
const DIM: usize = 4;
/// Frames per synthetic video.
const FRAMES_PER_VIDEO: i64 = 10;
/// Keyframe spacing.
const STEP_MS: i64 = 1_000;
/// Axis of event 0 ("red bicycle") in the visual space.
const AXIS_BICYCLE: usize = 2;
/// Axis of event 1 ("blue car") in the visual space.
const AXIS_CAR: usize = 3;
/// Axis shared by every frame's context vector (uninformative on purpose).
const AXIS_CONTEXT: usize = 1;
/// Background visual axis.
const AXIS_BACKGROUND: usize = 0;

fn unit(axis: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[axis] = 1.0;
    v
}

/// v2 shows the bicycle at 2 s then the car at 6 s (correct order);
/// v1 shows the car at 1 s then the bicycle at 8 s (wrong order); v3 shows neither.
fn frames_of(video_id: &str) -> Vec<FrameRow> {
    (0..FRAMES_PER_VIDEO)
        .map(|i| {
            let ts = i * STEP_MS;
            let (axis, context) = match (video_id, ts) {
                ("v2", 2_000) | ("v1", 8_000) => (AXIS_BICYCLE, "a red bicycle on the street"),
                ("v2", 6_000) | ("v1", 1_000) => (AXIS_CAR, "a blue car parked outside"),
                _ => (AXIS_BACKGROUND, "a person walking"),
            };
            FrameRow {
                frame_id: format!("{video_id}/{ts}"),
                video_id: video_id.to_string(),
                timestamp_ms: ts,
                image_path: format!("keyframes/{video_id}/{ts}.jpg"),
                context: context.into(),
                vis: unit(axis),
                ctx_vec: unit(AXIS_CONTEXT),
            }
        })
        .collect()
}

fn event(text: &str, axis: usize) -> EventVectors {
    EventVectors {
        text: Some(text.into()),
        visual_text: Some(unit(axis)),
        text_vec: Some(unit(AXIS_CONTEXT)),
        images: Vec::new(),
    }
}

#[tokio::test]
async fn search_finds_events_in_chronological_order() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    let store_cfg = StoreConfig::default();
    for video in ["v1", "v2", "v3"] {
        store.add_frames(&frames_of(video)).await.unwrap();
    }
    store.build_indexes(&store_cfg).await.unwrap();

    let events = [
        event("red bicycle", AXIS_BICYCLE),
        event("blue car", AXIS_CAR),
    ];
    let result = search_vectors(&store, &events, &SearchConfig::default(), &store_cfg)
        .await
        .unwrap();

    assert!(result.paths.len() <= SearchConfig::default().decode.top_paths);
    let best = &result.paths[0];
    assert_eq!(best.video_id, "v2");
    assert_eq!(best.timestamps_ms, vec![2_000, 6_000]);
    assert_eq!(best.frame_ids, vec!["v2/2000", "v2/6000"]);

    // Every candidate's evidence is kept for the snapshot, split per video.
    assert_eq!(result.videos.len(), result.candidates.len());
    let v2 = result.videos.iter().find(|v| v.video_id == "v2").unwrap();
    assert_eq!(v2.timestamps_ms.len(), FRAMES_PER_VIDEO as usize);
    assert_eq!(v2.fused.cols(), FRAMES_PER_VIDEO as usize);
    assert_eq!(v2.fused.rows(), events.len());
}

#[tokio::test]
async fn search_on_empty_collection_returns_no_paths() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).await.unwrap();
    let events = [event("red bicycle", AXIS_BICYCLE)];
    let result = search_vectors(
        &store,
        &events,
        &SearchConfig::default(),
        &StoreConfig::default(),
    )
    .await;
    // An empty collection has no frames table: tier 1 must not panic. It either
    // errors cleanly or returns nothing.
    if let Ok(result) = result {
        assert!(result.paths.is_empty());
    }
}
