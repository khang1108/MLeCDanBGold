//! Verifies that LLM-proposed event fragments are verbatim, ordered pieces of
//! the operator's query. Port of `align_source_fragments` in
//! `hcmai/kis/hypothesis/grounding.py`.
//!
//! Owns only string alignment. Offsets are Unicode code points, the same as
//! Python `str` indices, so the UI can highlight spans in the original query.

use serde::Serialize;

/// One event text with its span in the query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GroundedEvent {
    /// The fragment, whitespace-normalized.
    pub text: String,
    /// First code point of the fragment in the query.
    pub start_char: usize,
    /// One past its last code point.
    pub end_char: usize,
}

/// A fragment that is not a verbatim, in-order piece of the query.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("fragment is not grounded in the query: {0:?}")]
pub struct GroundingError(pub String);

/// Collapse every whitespace run to one space and trim both ends.
pub fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Find each fragment in `query` left to right, each search starting where
/// the previous match ended. The fragments must keep the query's order and
/// may not overlap.
pub fn ground(query: &str, fragments: &[String]) -> Result<Vec<GroundedEvent>, GroundingError> {
    let mut cursor = 0;
    let mut events = Vec::with_capacity(fragments.len());
    for raw in fragments {
        let fragment = normalize_whitespace(raw);
        let start = query[cursor..]
            .find(&fragment)
            .map(|offset| cursor + offset)
            .ok_or_else(|| GroundingError(fragment.clone()))?;
        let end = start + fragment.len();
        events.push(GroundedEvent {
            start_char: query[..start].chars().count(),
            end_char: query[..end].chars().count(),
            text: fragment,
        });
        cursor = end;
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{load_in, PLAN3_DIR};

    const FIXTURE: &str = "grounding.json";

    #[test]
    fn grounding_matches_python() {
        let fixture = load_in(PLAN3_DIR, FIXTURE);
        for case in fixture["cases"].as_array().unwrap() {
            let query = case["query"].as_str().unwrap();
            let fragments: Vec<String> = case["fragments"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f.as_str().unwrap().to_string())
                .collect();
            let actual = ground(query, &fragments);
            if case["expected"].is_null() {
                assert!(actual.is_err(), "{case}");
                continue;
            }
            let actual = actual.unwrap();
            let expected = case["expected"].as_array().unwrap();
            assert_eq!(actual.len(), expected.len(), "{case}");
            for (a, e) in actual.iter().zip(expected) {
                assert_eq!(a.text, e["text"].as_str().unwrap());
                assert_eq!(
                    a.start_char as u64,
                    e["start_char"].as_u64().unwrap(),
                    "{case}"
                );
                assert_eq!(a.end_char as u64, e["end_char"].as_u64().unwrap(), "{case}");
            }
        }
    }

    #[test]
    fn whitespace_is_collapsed() {
        assert_eq!(normalize_whitespace("  a \t red\n car "), "a red car");
    }
}
