//! Evidence Snapshot: the per-video evidence of one `/search`, kept in RAM so
//! EventTrail can re-decode without touching LanceDB or the models (spec §5.3).
//!
//! Owns the bounded LRU of snapshots. Does not own decoding (`trail`) or the
//! evidence's construction (`search`). Snapshots are immutable once stored and
//! shared as `Arc`, so a request never holds the store's lock while decoding.
//! Lost on restart by design.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::decode::dp::DecodeConfig;
use crate::search::{SearchPath, SearchResult, VideoEvidence};

/// Snapshots kept before the least recently used is evicted.
pub const DEFAULT_MAX_SNAPSHOTS: usize = 64;

/// Prefix of every snapshot id.
const SNAPSHOT_ID_PREFIX: &str = "snap";

/// Snapshot tunables (`[snapshots]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SnapshotConfig {
    /// See [`DEFAULT_MAX_SNAPSHOTS`].
    pub max_snapshots: usize,
}

impl Default for SnapshotConfig {
    fn default() -> Self {
        Self {
            max_snapshots: DEFAULT_MAX_SNAPSHOTS,
        }
    }
}

/// Evidence of one search: per-video matrices, the ranked paths, and the decoder parameters used.
#[derive(Debug, Clone)]
pub struct Snapshot {
    /// Candidate videos' evidence, sorted by `video_id`.
    pub videos: Vec<VideoEvidence>,
    /// Ranked paths the search returned.
    pub paths: Vec<SearchPath>,
    /// Decoder parameters, reused by every re-decode of this snapshot.
    pub decode: DecodeConfig,
}

impl Snapshot {
    /// Keep a search's evidence and the decoder parameters it used.
    pub fn new(result: SearchResult, decode: DecodeConfig) -> Self {
        Self {
            videos: result.videos,
            paths: result.paths,
            decode,
        }
    }

    /// Evidence of one candidate video.
    pub fn video(&self, video_id: &str) -> Option<&VideoEvidence> {
        self.videos
            .binary_search_by(|v| v.video_id.as_str().cmp(video_id))
            .ok()
            .map(|i| &self.videos[i])
    }
}

/// Bounded LRU of snapshots keyed by id.
#[derive(Debug)]
pub struct SnapshotStore {
    capacity: usize,
    /// Distinguishes ids across server restarts, so a stale client id misses instead of hitting a new snapshot.
    epoch: u128,
    next: u64,
    entries: HashMap<String, Arc<Snapshot>>,
    /// Ids from least to most recently used.
    recency: VecDeque<String>,
}

impl SnapshotStore {
    /// Empty store holding at most `capacity` snapshots (at least one).
    pub fn new(capacity: usize) -> Self {
        let epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default();
        Self {
            capacity: capacity.max(1),
            epoch,
            next: 0,
            entries: HashMap::new(),
            recency: VecDeque::new(),
        }
    }

    /// Store `snapshot`, evicting the least recently used one when full; returns its id.
    pub fn insert(&mut self, snapshot: Snapshot) -> String {
        self.next += 1;
        let id = format!("{SNAPSHOT_ID_PREFIX}-{:x}-{}", self.epoch, self.next);
        while self.entries.len() >= self.capacity {
            let Some(oldest) = self.recency.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
        self.entries.insert(id.clone(), Arc::new(snapshot));
        self.recency.push_back(id.clone());
        id
    }

    /// The snapshot `id`, marking it most recently used.
    pub fn get(&mut self, id: &str) -> Option<Arc<Snapshot>> {
        let snapshot = self.entries.get(id)?.clone();
        if let Some(position) = self.recency.iter().position(|entry| entry == id) {
            let entry = self.recency.remove(position).expect("position is in range");
            self.recency.push_back(entry);
        }
        Some(snapshot)
    }

    /// Snapshots currently stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when nothing is stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::Matrix;

    fn evidence(video_id: &str) -> VideoEvidence {
        VideoEvidence {
            video_id: video_id.into(),
            frame_ids: vec![format!("{video_id}/0")],
            timestamps_ms: vec![0],
            fused: Matrix::zeros(1, 1),
            calibrated: Vec::new(),
        }
    }

    fn snapshot(videos: &[&str]) -> Snapshot {
        let result = SearchResult {
            candidates: videos.iter().map(|v| v.to_string()).collect(),
            videos: videos.iter().map(|v| evidence(v)).collect(),
            paths: Vec::new(),
        };
        Snapshot::new(result, DecodeConfig::default())
    }

    #[test]
    fn finds_videos_by_id() {
        let s = snapshot(&["a", "b", "c"]);
        assert_eq!(s.video("b").unwrap().video_id, "b");
        assert!(s.video("z").is_none());
    }

    #[test]
    fn ids_are_unique_and_retrievable() {
        let mut store = SnapshotStore::new(DEFAULT_MAX_SNAPSHOTS);
        let first = store.insert(snapshot(&["a"]));
        let second = store.insert(snapshot(&["b"]));
        assert_ne!(first, second);
        assert_eq!(store.get(&first).unwrap().videos[0].video_id, "a");
        assert_eq!(store.len(), 2);
        assert!(store.get("missing").is_none());
    }

    #[test]
    fn evicts_least_recently_used() {
        const CAPACITY: usize = 2;
        let mut store = SnapshotStore::new(CAPACITY);
        let a = store.insert(snapshot(&["a"]));
        let b = store.insert(snapshot(&["b"]));
        store.get(&a); // a is now more recent than b
        let c = store.insert(snapshot(&["c"]));
        assert_eq!(store.len(), CAPACITY);
        assert!(store.get(&b).is_none());
        assert!(store.get(&a).is_some());
        assert!(store.get(&c).is_some());
    }

    #[test]
    fn zero_capacity_still_keeps_the_latest() {
        let mut store = SnapshotStore::new(0);
        let id = store.insert(snapshot(&["a"]));
        assert!(store.get(&id).is_some());
    }
}
