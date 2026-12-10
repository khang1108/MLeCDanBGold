//! The only module that talks to LanceDB / Arrow (spec §4.6).
//!
//! Callers see plain Rust structs (`FrameRow`, `AsrRow`, `Hit`). Tables:
//! `frames` (one row per keyframe, visual + FrameContext vectors, FTS on
//! `context`) and `asr` (one row per segment, FTS on `text`). Lance row order is
//! never relied upon; every row carries its canonical id.

mod arrow_io;

use std::collections::HashSet;
use std::path::Path;

use futures::TryStreamExt;
use lancedb::arrow::arrow_array::RecordBatch;
use lancedb::index::scalar::{BTreeIndexBuilder, FtsIndexBuilder, FullTextSearchQuery};
use lancedb::index::vector::IvfHnswSqIndexBuilder;
use lancedb::index::Index;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::table::OptimizeAction;
use lancedb::DistanceType;
use serde::{Deserialize, Serialize};

/// Table with one row per keyframe.
pub const FRAMES_TABLE: &str = "frames";
/// Table with one row per ASR segment.
pub const ASR_TABLE: &str = "asr";

/// Canonical `frame_id` column (`frames`).
pub const COL_FRAME_ID: &str = "frame_id";
/// `video_id` column (both tables).
pub const COL_VIDEO_ID: &str = "video_id";
/// Source PTS of the keyframe in ms (`frames`).
pub const COL_TIMESTAMP_MS: &str = "timestamp_ms";
/// Keyframe JPEG path relative to the collection (`frames`).
pub const COL_IMAGE_PATH: &str = "image_path";
/// FrameContext description, FTS-indexed (`frames`).
pub const COL_CONTEXT: &str = "context";
/// SigLIP2 visual vector (`frames`).
pub const COL_VIS: &str = "vis";
/// BGE-M3 vector of the FrameContext (`frames`).
pub const COL_CTX_VEC: &str = "ctx_vec";
/// Canonical `segment_id` column (`asr`).
pub const COL_SEGMENT_ID: &str = "segment_id";
/// Segment start in ms (`asr`).
pub const COL_START_MS: &str = "start_ms";
/// Segment end in ms (`asr`).
pub const COL_END_MS: &str = "end_ms";
/// Transcript text, FTS-indexed (`asr`).
pub const COL_TEXT: &str = "text";
/// BGE-M3 vector of the transcript (`asr`).
pub const COL_TEXT_VEC: &str = "text_vec";

/// Column LanceDB adds to vector search results.
const DISTANCE_COLUMN: &str = "_distance";
/// Column LanceDB adds to full-text search results (BM25).
const FTS_SCORE_COLUMN: &str = "_score";
/// Vectors are L2-normalized at ingest, so cosine is used for both index build
/// and search (they must match).
const VECTOR_METRIC: DistanceType = DistanceType::Cosine;

/// Below this many rows no ANN index is built and Lance scans exactly.
pub const DEFAULT_ANN_MIN_ROWS: usize = 100_000;
/// HNSW neighbours per node (LanceDB default).
pub const DEFAULT_HNSW_NUM_EDGES: u32 = 20;
/// HNSW build-time candidate list (LanceDB default); must be ≥ `search_ef`.
pub const DEFAULT_HNSW_EF_CONSTRUCTION: u32 = 300;
/// HNSW search-time candidate list; must be ≥ the requested k.
pub const DEFAULT_SEARCH_EF: usize = 256;
/// IVF partitions probed per search.
pub const DEFAULT_SEARCH_NPROBES: usize = 20;

/// Index build/search tunables (`[store]` in `shi.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StoreConfig {
    /// Tables with fewer rows get no ANN index (exact scan).
    pub ann_min_rows: usize,
    /// `None` = LanceDB default (√rows).
    pub ivf_num_partitions: Option<u32>,
    /// HNSW neighbours per node.
    pub hnsw_num_edges: u32,
    /// HNSW build-time candidate list size.
    pub hnsw_ef_construction: u32,
    /// HNSW search-time candidate list size.
    pub search_ef: usize,
    /// IVF partitions probed per search.
    pub search_nprobes: usize,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            ann_min_rows: DEFAULT_ANN_MIN_ROWS,
            ivf_num_partitions: None,
            hnsw_num_edges: DEFAULT_HNSW_NUM_EDGES,
            hnsw_ef_construction: DEFAULT_HNSW_EF_CONSTRUCTION,
            search_ef: DEFAULT_SEARCH_EF,
            search_nprobes: DEFAULT_SEARCH_NPROBES,
        }
    }
}

/// Errors from the store.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// A LanceDB call failed.
    #[error("lancedb: {0}")]
    Lance(#[from] lancedb::Error),
    /// Building or decoding an Arrow batch failed.
    #[error("arrow: {0}")]
    Arrow(#[from] lancedb::arrow::arrow_schema::ArrowError),
    /// A file-system operation on `path` failed.
    #[error("io on {path}: {source}")]
    Io {
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// Data or schema did not have the expected shape.
    #[error("unexpected layout: {0}")]
    Layout(String),
}

/// Result type of store operations.
pub type Result<T> = std::result::Result<T, StoreError>;

/// One keyframe with its evidence and vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameRow {
    /// `"{video_id}/{timestamp_ms}"`.
    pub frame_id: String,
    /// Source video file stem.
    pub video_id: String,
    /// Source PTS in ms.
    pub timestamp_ms: i64,
    /// Keyframe JPEG path relative to the collection.
    pub image_path: String,
    /// FrameContext description (BM25 field).
    pub context: String,
    /// SigLIP2 image embedding, L2-normalized.
    pub vis: Vec<f32>,
    /// BGE-M3 embedding of `context`, L2-normalized.
    pub ctx_vec: Vec<f32>,
}

/// One ASR segment with its vector.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrRow {
    /// `"{video_id}/{start_ms}-{end_ms}"`.
    pub segment_id: String,
    /// Source video file stem.
    pub video_id: String,
    /// Segment start in ms.
    pub start_ms: i64,
    /// Segment end in ms.
    pub end_ms: i64,
    /// Transcript text (BM25 field).
    pub text: String,
    /// BGE-M3 embedding of `text`, L2-normalized.
    pub text_vec: Vec<f32>,
}

/// One keyframe of a video's timeline (no vectors): browsing, not scoring.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TimelineFrame {
    /// Canonical frame id.
    pub frame_id: String,
    /// Source presentation time.
    pub timestamp_ms: i64,
    /// FrameContext text.
    pub context: String,
}

/// One search result; `id` is `frame_id` or `segment_id` depending on the table.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    /// `frame_id` or `segment_id`.
    pub id: String,
    /// Source video file stem.
    pub video_id: String,
    /// Higher is better: cosine similarity for vectors, BM25 for full text.
    pub score: f32,
}

/// SQL `column IN ('a', 'b')` with single quotes escaped.
pub fn sql_in_list(column: &str, values: &[String]) -> String {
    let quoted: Vec<String> = values
        .iter()
        .map(|v| format!("'{}'", v.replace('\'', "''")))
        .collect();
    format!("{column} IN ({})", quoted.join(", "))
}

fn id_column(table: &str) -> Result<&'static str> {
    match table {
        FRAMES_TABLE => Ok(COL_FRAME_ID),
        ASR_TABLE => Ok(COL_SEGMENT_ID),
        other => Err(StoreError::Layout(format!("unknown table {other}"))),
    }
}

/// Handle to one collection's LanceDB database.
pub struct Store {
    db: lancedb::Connection,
}

impl Store {
    /// Open (creating if needed) the database directory.
    pub async fn open(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir).map_err(|source| StoreError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let uri = dir
            .to_str()
            .ok_or_else(|| StoreError::Layout(format!("non-UTF-8 path {}", dir.display())))?;
        Ok(Self {
            db: lancedb::connect(uri).execute().await?,
        })
    }

    async fn table_exists(&self, name: &str) -> Result<bool> {
        Ok(self
            .db
            .table_names()
            .execute()
            .await?
            .iter()
            .any(|n| n == name))
    }

    async fn add_batch(&self, name: &str, batch: RecordBatch) -> Result<()> {
        if self.table_exists(name).await? {
            self.db
                .open_table(name)
                .execute()
                .await?
                .add(batch)
                .execute()
                .await?;
        } else {
            self.db.create_table(name, batch).execute().await?;
        }
        Ok(())
    }

    /// Append frame rows (creates the table on first call).
    pub async fn add_frames(&self, rows: &[FrameRow]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        self.add_batch(FRAMES_TABLE, arrow_io::frames_batch(rows)?)
            .await
    }

    /// Append ASR rows (creates the table on first call).
    pub async fn add_asr(&self, rows: &[AsrRow]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        self.add_batch(ASR_TABLE, arrow_io::asr_batch(rows)?).await
    }

    /// All ids already stored in `table` (empty if the table does not exist); used to resume.
    pub async fn existing_ids(&self, table: &str) -> Result<HashSet<String>> {
        let id_col = id_column(table)?;
        if !self.table_exists(table).await? {
            return Ok(HashSet::new());
        }
        let batches: Vec<RecordBatch> = self
            .db
            .open_table(table)
            .execute()
            .await?
            .query()
            .select(Select::columns(&[id_col]))
            .execute()
            .await?
            .try_collect()
            .await?;
        let mut ids = HashSet::new();
        for batch in &batches {
            ids.extend(arrow_io::strings(batch, id_col)?);
        }
        Ok(ids)
    }

    /// Row count of `table` (0 if missing).
    pub async fn count_rows(&self, table: &str) -> Result<usize> {
        if !self.table_exists(table).await? {
            return Ok(0);
        }
        Ok(self
            .db
            .open_table(table)
            .execute()
            .await?
            .count_rows(None)
            .await?)
    }

    /// Compact fragments, then (re)build scalar, FTS and — above `ann_min_rows` — ANN indexes.
    pub async fn build_indexes(&self, cfg: &StoreConfig) -> Result<()> {
        let plans: [(&str, &str, &[&str]); 2] = [
            (FRAMES_TABLE, COL_CONTEXT, &[COL_VIS, COL_CTX_VEC]),
            (ASR_TABLE, COL_TEXT, &[COL_TEXT_VEC]),
        ];
        for (table_name, text_column, vector_columns) in plans {
            if !self.table_exists(table_name).await? {
                continue;
            }
            let table = self.db.open_table(table_name).execute().await?;

            // Ingest appends many small batches; compaction keeps scans fast.
            table.optimize(OptimizeAction::All).await?;

            let id_col = id_column(table_name)?;
            for scalar in [id_col, COL_VIDEO_ID] {
                table
                    .create_index(&[scalar], Index::BTree(BTreeIndexBuilder::default()))
                    .execute()
                    .await?;
            }
            table
                .create_index(&[text_column], Index::FTS(FtsIndexBuilder::default()))
                .execute()
                .await?;

            let rows = table.count_rows(None).await?;
            if rows < cfg.ann_min_rows {
                tracing::info!(
                    table = table_name,
                    rows,
                    "below ann_min_rows; vector search scans exactly"
                );
                continue;
            }
            for vector_column in vector_columns {
                let mut builder = IvfHnswSqIndexBuilder::default()
                    .distance_type(VECTOR_METRIC)
                    .num_edges(cfg.hnsw_num_edges)
                    .ef_construction(cfg.hnsw_ef_construction);
                if let Some(partitions) = cfg.ivf_num_partitions {
                    builder = builder.num_partitions(partitions);
                }
                table
                    .create_index(&[*vector_column], Index::IvfHnswSq(builder))
                    .execute()
                    .await?;
            }
        }
        Ok(())
    }

    /// Top-`k` rows of `table` by cosine similarity on `column`, optionally SQL-filtered.
    pub async fn search_vector(
        &self,
        table: &str,
        column: &str,
        query: &[f32],
        k: usize,
        filter: Option<&str>,
        cfg: &StoreConfig,
    ) -> Result<Vec<Hit>> {
        let id_col = id_column(table)?;
        let handle = self.db.open_table(table).execute().await?;
        let mut q = handle
            .query()
            .nearest_to(query)?
            .column(column)
            .distance_type(VECTOR_METRIC)
            .ef(cfg.search_ef)
            .nprobes(cfg.search_nprobes)?
            .limit(k)
            .select(Select::columns(&[id_col, COL_VIDEO_ID]));
        if let Some(filter) = filter {
            q = q.only_if(filter);
        }
        let batches: Vec<RecordBatch> = q.execute().await?.try_collect().await?;
        // Cosine distance = 1 − cosine similarity.
        arrow_io::hits(&batches, id_col, DISTANCE_COLUMN, |distance| 1.0 - distance)
    }

    /// Top-`k` rows of `table` by BM25 on `column`, optionally SQL-filtered.
    pub async fn search_fts(
        &self,
        table: &str,
        column: &str,
        text: &str,
        k: usize,
        filter: Option<&str>,
    ) -> Result<Vec<Hit>> {
        let id_col = id_column(table)?;
        let handle = self.db.open_table(table).execute().await?;
        // `with_column` returns a lance (not lancedb) error; lancedb converts it.
        let fts = FullTextSearchQuery::new(text.to_string())
            .with_column(column.to_string())
            .map_err(lancedb::Error::from)?;
        let mut q = handle
            .query()
            .full_text_search(fts)
            .limit(k)
            .select(Select::columns(&[id_col, COL_VIDEO_ID]));
        if let Some(filter) = filter {
            q = q.only_if(filter);
        }
        let batches: Vec<RecordBatch> = q.execute().await?.try_collect().await?;
        arrow_io::hits(&batches, id_col, FTS_SCORE_COLUMN, |score| score)
    }

    /// Every frame (with vectors) of the given videos — tier-2 input.
    pub async fn read_video_frames(&self, video_ids: &[String]) -> Result<Vec<FrameRow>> {
        if video_ids.is_empty() || !self.table_exists(FRAMES_TABLE).await? {
            return Ok(Vec::new());
        }
        let batches: Vec<RecordBatch> = self
            .db
            .open_table(FRAMES_TABLE)
            .execute()
            .await?
            .query()
            .only_if(sql_in_list(COL_VIDEO_ID, video_ids))
            .execute()
            .await?
            .try_collect()
            .await?;
        arrow_io::frame_rows(&batches)
    }

    /// Every ASR segment (with vectors) of the given videos — tier-2 input.
    pub async fn read_video_asr(&self, video_ids: &[String]) -> Result<Vec<AsrRow>> {
        if video_ids.is_empty() || !self.table_exists(ASR_TABLE).await? {
            return Ok(Vec::new());
        }
        let batches: Vec<RecordBatch> = self
            .db
            .open_table(ASR_TABLE)
            .execute()
            .await?
            .query()
            .only_if(sql_in_list(COL_VIDEO_ID, video_ids))
            .execute()
            .await?
            .try_collect()
            .await?;
        arrow_io::asr_rows(&batches)
    }

    /// Every keyframe of `video_id`, sorted by time, without vectors.
    pub async fn read_video_timeline(&self, video_id: &str) -> Result<Vec<TimelineFrame>> {
        if !self.table_exists(FRAMES_TABLE).await? {
            return Ok(Vec::new());
        }
        let batches: Vec<RecordBatch> = self
            .db
            .open_table(FRAMES_TABLE)
            .execute()
            .await?
            .query()
            .only_if(sql_in_list(COL_VIDEO_ID, &[video_id.to_string()]))
            .select(Select::columns(&[
                COL_FRAME_ID,
                COL_TIMESTAMP_MS,
                COL_CONTEXT,
            ]))
            .execute()
            .await?
            .try_collect()
            .await?;
        let mut frames = arrow_io::timeline_frames(&batches)?;
        frames.sort_by_key(|f| f.timestamp_ms);
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_list_escapes_quotes() {
        let values = vec!["a".to_string(), "o'b".to_string()];
        assert_eq!(
            sql_in_list("video_id", &values),
            "video_id IN ('a', 'o''b')"
        );
    }
}
