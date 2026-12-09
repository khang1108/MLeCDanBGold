//! Query Hypothesis: LLM decomposition of a query into ordered, verbatim
//! events, verified against the source text (spec §5.5).
//!
//! Stateless: edits, previews, revisions and undo are frontend state. A
//! failed or missing LLM never fails the request. It yields one
//! whole-query event with `grounded: false`.

pub mod decompose;
pub mod grounding;

use serde::Serialize;

pub use decompose::{hypothesize, HypothesisConfig};
pub use grounding::GroundedEvent;

/// Ordered events proposed for a query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Hypothesis {
    /// Events in chronological order.
    pub events: Vec<GroundedEvent>,
    /// True when the events are LLM fragments verified against the query;
    /// false for the whole-query fallback.
    pub grounded: bool,
}

/// Requests that cannot produce any hypothesis.
#[derive(Debug, thiserror::Error)]
pub enum HypothesisError {
    /// The query is empty after whitespace normalization.
    #[error("query is empty")]
    EmptyQuery,
}
