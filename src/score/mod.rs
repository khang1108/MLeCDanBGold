//! Retrieval scoring: tier-1 candidate videos, tier-2 raw component matrices,
//! robust calibration, and text-routed reliability fusion into `S[e, f]`.
//!
//! Calibration, fusion and ASR projection are pure functions ported as-is from
//! the Python reference; only `tier1`/`tier2` call `store`. Decoding lives in
//! `decode/`.

pub mod asr_projection;
pub mod calibrate;
pub mod fuse;
pub mod matrix;
pub mod tier1;
pub mod tier2;

pub use matrix::Matrix;

use crate::store::StoreError;

/// One evidence component of the fused score (names match the Python keys,
/// except `bm25_context`, formerly `bm25_caption`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ComponentKind {
    /// SigLIP2 text embedding · frame image embedding.
    VisualDense,
    /// BGE-M3 text embedding · FrameContext embedding.
    ContextDense,
    /// BGE-M3 text embedding · ASR segment embedding, projected to frames.
    AsrDense,
    /// BM25 over FrameContext text.
    Bm25Context,
    /// BM25 over ASR segment text, projected to frames.
    Bm25Asr,
    /// SigLIP2 reference-image embedding · frame image embedding (max over exemplars).
    VisualImage,
}

impl ComponentKind {
    /// Every component, in fusion order.
    pub const ALL: [ComponentKind; 6] = [
        ComponentKind::VisualDense,
        ComponentKind::ContextDense,
        ComponentKind::AsrDense,
        ComponentKind::Bm25Context,
        ComponentKind::Bm25Asr,
        ComponentKind::VisualImage,
    ];

    /// Stable snake_case name (fixtures, logs, API).
    pub fn name(self) -> &'static str {
        match self {
            ComponentKind::VisualDense => "visual_dense",
            ComponentKind::ContextDense => "context_dense",
            ComponentKind::AsrDense => "asr_dense",
            ComponentKind::Bm25Context => "bm25_context",
            ComponentKind::Bm25Asr => "bm25_asr",
            ComponentKind::VisualImage => "visual_image",
        }
    }

    /// Inverse of [`ComponentKind::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// Lexical components use positive-score support and binary reliability.
    pub fn is_bm25(self) -> bool {
        matches!(self, ComponentKind::Bm25Context | ComponentKind::Bm25Asr)
    }
}

/// Raw scores of one component over the candidate frames.
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    /// Which evidence this is.
    pub kind: ComponentKind,
    /// `[event_count, frame_count]` raw scores.
    pub raw: Matrix,
    /// Per-frame "evaluated" mask; `None` means every frame was evaluated.
    pub coverage: Option<Vec<bool>>,
}

/// One event query in embedded form — the input of tier 1 and tier 2.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EventVectors {
    /// Whitespace-normalized event text (BM25 query and fusion routing); `None` for image-only events.
    pub text: Option<String>,
    /// SigLIP2 text embedding of `text`.
    pub visual_text: Option<Vec<f32>>,
    /// BGE-M3 text embedding of `text`.
    pub text_vec: Option<Vec<f32>>,
    /// SigLIP2 embeddings of the event's reference images.
    pub images: Vec<Vec<f32>>,
}

/// Errors of the scoring pipeline.
#[derive(Debug, thiserror::Error)]
pub enum ScoreError {
    /// A LanceDB read or search failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// Inputs disagree in shape (event count, frame count, coverage length).
    #[error("shape mismatch: {0}")]
    Shape(String),
}
