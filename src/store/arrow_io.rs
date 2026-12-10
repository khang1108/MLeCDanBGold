//! Conversions between plain row structs and Arrow `RecordBatch`es.
//!
//! Private to `store`: no Arrow type escapes this module tree. Vector dimensions
//! are taken from the data, and every row of a batch must agree.

use std::sync::Arc;

use lancedb::arrow::arrow_array::cast::AsArray;
use lancedb::arrow::arrow_array::types::{Float32Type, Int64Type};
use lancedb::arrow::arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Int64Array, RecordBatch, StringArray,
};
use lancedb::arrow::arrow_schema::{DataType, Field, Schema};

use super::{
    AsrRow, FrameRow, Hit, Result, StoreError, TimelineFrame, COL_CONTEXT, COL_CTX_VEC, COL_END_MS,
    COL_FRAME_ID, COL_IMAGE_PATH, COL_SEGMENT_ID, COL_START_MS, COL_TEXT, COL_TEXT_VEC,
    COL_TIMESTAMP_MS, COL_VIDEO_ID, COL_VIS,
};

/// Arrow's conventional child field name for list items.
const LIST_ITEM_FIELD: &str = "item";

fn vector_field(name: &str, dim: i32) -> Field {
    Field::new(
        name,
        DataType::FixedSizeList(
            Arc::new(Field::new(LIST_ITEM_FIELD, DataType::Float32, true)),
            dim,
        ),
        false,
    )
}

fn uniform_dim<'a>(vectors: impl Iterator<Item = &'a Vec<f32>>, column: &str) -> Result<i32> {
    let mut dim: Option<usize> = None;
    for v in vectors {
        match dim {
            None => dim = Some(v.len()),
            Some(d) if d != v.len() => {
                return Err(StoreError::Layout(format!(
                    "{column}: mixed vector lengths {d} and {}",
                    v.len()
                )))
            }
            Some(_) => {}
        }
    }
    let dim = dim.ok_or_else(|| StoreError::Layout(format!("{column}: empty batch")))?;
    i32::try_from(dim)
        .map_err(|_| StoreError::Layout(format!("{column}: dimension {dim} too large")))
}

fn vector_array<'a>(vectors: impl Iterator<Item = &'a Vec<f32>>, dim: i32) -> FixedSizeListArray {
    FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        vectors.map(|v| Some(v.iter().copied().map(Some).collect::<Vec<_>>())),
        dim,
    )
}

fn utf8(name: &str) -> Field {
    Field::new(name, DataType::Utf8, false)
}

fn int64(name: &str) -> Field {
    Field::new(name, DataType::Int64, false)
}

/// Build a `frames` batch.
pub fn frames_batch(rows: &[FrameRow]) -> Result<RecordBatch> {
    let vis_dim = uniform_dim(rows.iter().map(|r| &r.vis), COL_VIS)?;
    let ctx_dim = uniform_dim(rows.iter().map(|r| &r.ctx_vec), COL_CTX_VEC)?;
    let schema = Arc::new(Schema::new(vec![
        utf8(COL_FRAME_ID),
        utf8(COL_VIDEO_ID),
        int64(COL_TIMESTAMP_MS),
        utf8(COL_IMAGE_PATH),
        utf8(COL_CONTEXT),
        vector_field(COL_VIS, vis_dim),
        vector_field(COL_CTX_VEC, ctx_dim),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.frame_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.video_id.as_str()),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.timestamp_ms),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.image_path.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.context.as_str()),
        )),
        Arc::new(vector_array(rows.iter().map(|r| &r.vis), vis_dim)),
        Arc::new(vector_array(rows.iter().map(|r| &r.ctx_vec), ctx_dim)),
    ];
    Ok(RecordBatch::try_new(schema, columns)?)
}

/// Build an `asr` batch.
pub fn asr_batch(rows: &[AsrRow]) -> Result<RecordBatch> {
    let dim = uniform_dim(rows.iter().map(|r| &r.text_vec), COL_TEXT_VEC)?;
    let schema = Arc::new(Schema::new(vec![
        utf8(COL_SEGMENT_ID),
        utf8(COL_VIDEO_ID),
        int64(COL_START_MS),
        int64(COL_END_MS),
        utf8(COL_TEXT),
        vector_field(COL_TEXT_VEC, dim),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.segment_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.video_id.as_str()),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.start_ms),
        )),
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.end_ms))),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.text.as_str()),
        )),
        Arc::new(vector_array(rows.iter().map(|r| &r.text_vec), dim)),
    ];
    Ok(RecordBatch::try_new(schema, columns)?)
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef> {
    batch
        .column_by_name(name)
        .ok_or_else(|| StoreError::Layout(format!("missing column {name}")))
}

/// Read a Utf8 column as owned strings.
pub fn strings(batch: &RecordBatch, name: &str) -> Result<Vec<String>> {
    let array = column(batch, name)?
        .as_string_opt::<i32>()
        .ok_or_else(|| StoreError::Layout(format!("{name} is not Utf8")))?;
    Ok((0..array.len())
        .map(|i| array.value(i).to_string())
        .collect())
}

fn i64s(batch: &RecordBatch, name: &str) -> Result<Vec<i64>> {
    let array = column(batch, name)?
        .as_primitive_opt::<Int64Type>()
        .ok_or_else(|| StoreError::Layout(format!("{name} is not Int64")))?;
    Ok(array.values().to_vec())
}

fn f32s(batch: &RecordBatch, name: &str) -> Result<Vec<f32>> {
    let array = column(batch, name)?
        .as_primitive_opt::<Float32Type>()
        .ok_or_else(|| StoreError::Layout(format!("{name} is not Float32")))?;
    Ok(array.values().to_vec())
}

fn vectors(batch: &RecordBatch, name: &str) -> Result<Vec<Vec<f32>>> {
    let list = column(batch, name)?
        .as_fixed_size_list_opt()
        .ok_or_else(|| StoreError::Layout(format!("{name} is not FixedSizeList")))?;
    (0..list.len())
        .map(|i| {
            list.value(i)
                .as_primitive_opt::<Float32Type>()
                .map(|p| p.values().to_vec())
                .ok_or_else(|| StoreError::Layout(format!("{name} items are not Float32")))
        })
        .collect()
}

/// Decode full `frames` rows.
// Columns arrive as parallel arrays; an index loop is the clearest way to zip them.
#[allow(clippy::needless_range_loop)]
pub fn frame_rows(batches: &[RecordBatch]) -> Result<Vec<FrameRow>> {
    let mut rows = Vec::new();
    for b in batches {
        let (ids, videos, stamps) = (
            strings(b, COL_FRAME_ID)?,
            strings(b, COL_VIDEO_ID)?,
            i64s(b, COL_TIMESTAMP_MS)?,
        );
        let (images, contexts) = (strings(b, COL_IMAGE_PATH)?, strings(b, COL_CONTEXT)?);
        let (vis, ctx) = (vectors(b, COL_VIS)?, vectors(b, COL_CTX_VEC)?);
        for i in 0..ids.len() {
            rows.push(FrameRow {
                frame_id: ids[i].clone(),
                video_id: videos[i].clone(),
                timestamp_ms: stamps[i],
                image_path: images[i].clone(),
                context: contexts[i].clone(),
                vis: vis[i].clone(),
                ctx_vec: ctx[i].clone(),
            });
        }
    }
    Ok(rows)
}

/// Decode `frame_id`, `timestamp_ms`, `context` columns into timeline rows.
pub fn timeline_frames(batches: &[RecordBatch]) -> Result<Vec<TimelineFrame>> {
    let mut out = Vec::new();
    for batch in batches {
        let ids = strings(batch, COL_FRAME_ID)?;
        let times = i64s(batch, COL_TIMESTAMP_MS)?;
        let contexts = strings(batch, COL_CONTEXT)?;
        for ((frame_id, timestamp_ms), context) in ids.into_iter().zip(times).zip(contexts) {
            out.push(TimelineFrame {
                frame_id,
                timestamp_ms,
                context,
            });
        }
    }
    Ok(out)
}

/// Decode full `asr` rows.
// Columns arrive as parallel arrays; an index loop is the clearest way to zip them.
#[allow(clippy::needless_range_loop)]
pub fn asr_rows(batches: &[RecordBatch]) -> Result<Vec<AsrRow>> {
    let mut rows = Vec::new();
    for b in batches {
        let (ids, videos) = (strings(b, COL_SEGMENT_ID)?, strings(b, COL_VIDEO_ID)?);
        let (starts, ends) = (i64s(b, COL_START_MS)?, i64s(b, COL_END_MS)?);
        let (texts, vecs) = (strings(b, COL_TEXT)?, vectors(b, COL_TEXT_VEC)?);
        for i in 0..ids.len() {
            rows.push(AsrRow {
                segment_id: ids[i].clone(),
                video_id: videos[i].clone(),
                start_ms: starts[i],
                end_ms: ends[i],
                text: texts[i].clone(),
                text_vec: vecs[i].clone(),
            });
        }
    }
    Ok(rows)
}

/// Decode search hits; `to_score` maps the raw score column to "higher is better".
// Columns arrive as parallel arrays; an index loop is the clearest way to zip them.
#[allow(clippy::needless_range_loop)]
pub fn hits(
    batches: &[RecordBatch],
    id_column: &str,
    score_column: &str,
    to_score: impl Fn(f32) -> f32,
) -> Result<Vec<Hit>> {
    let mut out = Vec::new();
    for b in batches {
        let (ids, videos, raw) = (
            strings(b, id_column)?,
            strings(b, COL_VIDEO_ID)?,
            f32s(b, score_column)?,
        );
        for i in 0..ids.len() {
            out.push(Hit {
                id: ids[i].clone(),
                video_id: videos[i].clone(),
                score: to_score(raw[i]),
            });
        }
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    Ok(out)
}
