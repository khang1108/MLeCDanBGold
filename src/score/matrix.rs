//! Dense row-major `[rows, cols]` f32 matrix for event × frame scores.
//!
//! Rows are events, columns are frames in the order of the frame list the
//! matrix was built from; a column index is never an identity by itself.

/// Row-major f32 matrix.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    /// All-zero matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::filled(rows, cols, 0.0)
    }

    /// Matrix with every cell set to `value`.
    pub fn filled(rows: usize, cols: usize, value: f32) -> Self {
        Self {
            rows,
            cols,
            data: vec![value; rows * cols],
        }
    }

    /// Build from equal-length rows. Panics on ragged input (programming error).
    pub fn from_rows(rows: Vec<Vec<f32>>) -> Self {
        let cols = rows.first().map_or(0, Vec::len);
        assert!(
            rows.iter().all(|r| r.len() == cols),
            "Matrix::from_rows: ragged rows"
        );
        Self {
            rows: rows.len(),
            cols,
            data: rows.into_iter().flatten().collect(),
        }
    }

    /// Number of rows (events).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns (frames).
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// One cell.
    pub fn get(&self, row: usize, col: usize) -> f32 {
        self.data[row * self.cols + col]
    }

    /// One row as a slice.
    pub fn row(&self, row: usize) -> &[f32] {
        &self.data[row * self.cols..(row + 1) * self.cols]
    }

    /// One row as a mutable slice.
    pub fn row_mut(&mut self, row: usize) -> &mut [f32] {
        &mut self.data[row * self.cols..(row + 1) * self.cols]
    }

    /// Copy of columns `start..end` (used to split the candidate pool per video).
    pub fn col_range(&self, start: usize, end: usize) -> Matrix {
        let rows = (0..self.rows)
            .map(|r| self.row(r)[start..end].to_vec())
            .collect::<Vec<_>>();
        let mut out = Matrix::from_rows(rows);
        // A matrix with zero rows still keeps its column count.
        out.cols = end - start;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_and_column_ranges() {
        let m = Matrix::from_rows(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        assert_eq!((m.rows(), m.cols()), (2, 3));
        assert_eq!(m.get(1, 2), 6.0);
        assert_eq!(m.row(0), &[1.0, 2.0, 3.0]);
        let right = m.col_range(1, 3);
        assert_eq!(right.row(1), &[5.0, 6.0]);
        assert_eq!(right.cols(), 2);
    }
}
