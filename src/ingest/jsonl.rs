//! Append-only JSONL files: the raw, human-inspectable source of truth.
//!
//! A crash can leave a half-written last line. Readers would fail on it and an
//! appender would glue the next record onto it, so `open_append` truncates the
//! file back to its last complete line before appending.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{de::DeserializeOwned, Serialize};

use super::{io_err, IngestError, Result};

const NEWLINE: u8 = b'\n';

/// Read every non-empty line of `path` as `T`; a missing file is an empty list.
pub fn read_jsonl<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let reader = BufReader::new(File::open(path).map_err(io_err(path))?);

    let mut rows = Vec::new();
    for (index, line) in reader.lines().enumerate() {
        let line = line.map_err(io_err(path))?;
        if line.trim().is_empty() {
            continue;
        }
        let row = serde_json::from_str(&line).map_err(|source| IngestError::Json {
            path: path.to_path_buf(),
            line: index + 1,
            source,
        })?;
        rows.push(row);
    }
    Ok(rows)
}

/// Buffered appender for one JSONL file. Call `flush` at durable checkpoints.
pub struct JsonlWriter {
    path: PathBuf,
    writer: BufWriter<File>,
}

impl JsonlWriter {
    /// Open `path` for appending, creating parent dirs and repairing a truncated tail.
    pub fn open_append(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(io_err(parent))?;
        }
        repair_truncated_tail(path)?;
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(io_err(path))?;
        Ok(Self {
            path: path.to_path_buf(),
            writer: BufWriter::new(file),
        })
    }

    /// Serialize one record as a single line.
    pub fn append<T: Serialize>(&mut self, record: &T) -> Result<()> {
        serde_json::to_writer(&mut self.writer, record).map_err(|source| IngestError::Json {
            path: self.path.clone(),
            line: 0,
            source,
        })?;
        self.writer
            .write_all(&[NEWLINE])
            .map_err(io_err(&self.path))
    }

    /// Flush buffered lines to the OS.
    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush().map_err(io_err(&self.path))
    }
}

/// If the file does not end with a newline, cut it back to the last full line.
fn repair_truncated_tail(path: &Path) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(io_err(path))?;
    let len = file.metadata().map_err(io_err(path))?.len();
    if len == 0 {
        return Ok(());
    }

    let mut last = [0u8; 1];
    file.seek(SeekFrom::End(-1)).map_err(io_err(path))?;
    file.read_exact(&mut last).map_err(io_err(path))?;
    if last[0] == NEWLINE {
        return Ok(());
    }

    // Rare crash path only: reading the whole file is acceptable here.
    let data = std::fs::read(path).map_err(io_err(path))?;
    let keep = data
        .iter()
        .rposition(|b| *b == NEWLINE)
        .map(|pos| pos + 1)
        .unwrap_or(0);
    tracing::warn!(path = %path.display(), dropped_bytes = data.len() - keep, "dropping truncated JSONL tail");
    file.set_len(keep as u64).map_err(io_err(path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Row {
        a: i64,
    }

    #[test]
    fn missing_file_reads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        let rows: Vec<Row> = read_jsonl(&dir.path().join("none.jsonl")).unwrap();
        assert!(rows.is_empty());
    }

    #[test]
    fn append_then_read_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub/rows.jsonl");
        let mut writer = JsonlWriter::open_append(&path).unwrap();
        writer.append(&Row { a: 1 }).unwrap();
        writer.append(&Row { a: 2 }).unwrap();
        writer.flush().unwrap();
        assert_eq!(
            read_jsonl::<Row>(&path).unwrap(),
            vec![Row { a: 1 }, Row { a: 2 }]
        );
    }

    #[test]
    fn open_append_drops_a_truncated_last_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rows.jsonl");
        std::fs::write(&path, "{\"a\":1}\n{\"a\":").unwrap();
        let mut writer = JsonlWriter::open_append(&path).unwrap();
        writer.append(&Row { a: 2 }).unwrap();
        writer.flush().unwrap();
        assert_eq!(
            read_jsonl::<Row>(&path).unwrap(),
            vec![Row { a: 1 }, Row { a: 2 }]
        );
    }
}
