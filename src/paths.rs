//! Filesystem layout of one collection under `artifacts/<collection>/`.
//!
//! Every module asks `CollectionPaths` for locations instead of joining strings,
//! so the layout in spec §4.1 is defined in exactly one place.

use std::path::PathBuf;

use crate::constants::{KEYFRAMES_DIR, LANCE_DIR, MANIFEST_FILE, RAW_DIR};

/// Locations of all artifacts belonging to one collection.
#[derive(Debug, Clone)]
pub struct CollectionPaths {
    /// `artifacts/<collection>`; keyframe `image_path`s are relative to this.
    pub root: PathBuf,
}

impl CollectionPaths {
    /// Wrap a collection root directory (not created until `create_dirs`).
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// Path of a raw JSONL artifact, e.g. `raw("frames.jsonl")`.
    pub fn raw(&self, file: &str) -> PathBuf {
        self.root.join(RAW_DIR).join(file)
    }

    /// Directory containing `<video_id>/<timestamp_ms>.jpg`.
    pub fn keyframes_dir(&self) -> PathBuf {
        self.root.join(KEYFRAMES_DIR)
    }

    /// Directory of the LanceDB database (rebuildable from `raw/`).
    pub fn lance_dir(&self) -> PathBuf {
        self.root.join(LANCE_DIR)
    }

    /// Path of `manifest.json`.
    pub fn manifest(&self) -> PathBuf {
        self.root.join(MANIFEST_FILE)
    }

    /// Create the root, `raw/`, `keyframes/` and `lance/` directories if missing.
    pub fn create_dirs(&self) -> std::io::Result<()> {
        for dir in [
            self.root.join(RAW_DIR),
            self.keyframes_dir(),
            self.lance_dir(),
        ] {
            std::fs::create_dir_all(dir)?;
        }
        Ok(())
    }
}
