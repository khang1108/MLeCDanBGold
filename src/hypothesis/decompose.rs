//! LLM decomposition of a query into chronologically ordered, verbatim event
//! fragments. Port of `KISIntentResolver._resolve` and
//! `build_kis_initial_messages` (`hcmai/kis/resolution/`).
//!
//! Request building and response parsing are pure functions. `hypothesize` is
//! the only I/O. Any model or validation failure degrades to the whole-query
//! event instead of failing the request.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::grounding::{ground, normalize_whitespace, GroundedEvent};
use super::{Hypothesis, HypothesisError};
use crate::config::Endpoint;
use crate::models::chat::{parse_chat_text, CHAT_PATH};
use crate::models::http::ModelHttp;

/// Completion budget; fragments are short (Python `DEFAULT_INITIAL_RESOLVER_MAX_TOKENS`).
pub const DEFAULT_HYPOTHESIS_MAX_TOKENS: u32 = 256;
/// Most events one query may yield (Python `DEFAULT_MAX_TEMPORAL_EVENT_COUNT`).
pub const MAX_HYPOTHESIS_EVENTS: usize = 32;
/// Longest fragment accepted, in code points (Python `InitialEventText`).
pub const MAX_EVENT_CHARS: usize = 240;

/// Greedy decoding: the same query must give the same events.
const HYPOTHESIS_TEMPERATURE: f64 = 0.0;
/// JSON-schema name sent to the server (Python's response model name).
const SCHEMA_NAME: &str = "KISInitialResolution";
/// Instruction preceding the clue list in the user message.
const USER_INSTRUCTION: &str = "Return the chronological retrievable moments for this input. \
A single clue may contain multiple events.";

/// System prompt, verbatim from `KIS_INITIAL_RESOLVER_SYSTEM_PROMPT`.
pub const SYSTEM_PROMPT: &str = r#"You segment a video-search description into chronologically ordered retrievable moments.

Rules:
- One event is one distinct retrievable visual moment.
- Copy every returned event directly from the user's source text; do not translate or paraphrase.
- Sequential views or actions are separate events, even when one continuous camera shot or pan connects them.
- Create the smallest chronological units that could reasonably occur at different timestamps.
- Keep attributes that are simultaneous in one visual moment together.
- A continuous camera movement may contain multiple events when it reveals distinct retrievable moments.
- Preserve uncertainty and do not invent details.
- Do not explain reasoning, summarize the whole query, or invent details.
- Return only source fragments in chronological order.

Examples:
Input: The camera starts on a framed certificate, then pans right to a craftsperson engraving a metal plate with an unusual tool.
Events:
1. a framed certificate
2. a craftsperson engraving a metal plate with an unusual tool

Input: Người đàn ông bước vào phòng, sau đó lấy chiếc cốc, rồi ngồi xuống bàn.
Events:
1. Người đàn ông bước vào phòng
2. sau đó lấy chiếc cốc
3. rồi ngồi xuống bàn

Input: Cận cảnh một chiếc cốc đỏ trên bàn gỗ.
Events:
1. Cận cảnh một chiếc cốc đỏ trên bàn gỗ.

Input: Máy quay cho thấy hải sản, chuyển sang các nguyên liệu nhiều màu sắc, cuối cùng là toàn cảnh tất cả nguyên liệu.
Events:
1. Máy quay cho thấy hải sản
2. chuyển sang các nguyên liệu nhiều màu sắc
3. cuối cùng là toàn cảnh tất cả nguyên liệu
"#;

/// Hypothesis tunables (`[hypothesis]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HypothesisConfig {
    /// See [`DEFAULT_HYPOTHESIS_MAX_TOKENS`].
    pub max_tokens: u32,
    /// Sent as `chat_template_kwargs.enable_thinking` when set. Qwen3 thinking
    /// can use the whole token budget before emitting JSON.
    pub enable_thinking: Option<bool>,
}

impl Default for HypothesisConfig {
    fn default() -> Self {
        Self {
            max_tokens: DEFAULT_HYPOTHESIS_MAX_TOKENS,
            enable_thinking: None,
        }
    }
}

/// User message for one query (Python numbers clues; the API sends one).
pub fn user_message(query: &str) -> String {
    format!("{USER_INSTRUCTION}\n\nClue 1: {query}")
}

/// JSON schema of the expected output (Python `KISInitialResolution.model_json_schema()`).
pub fn response_schema() -> Value {
    json!({
        "$defs": {
            "KISInitialResolutionEvent": {
                "additionalProperties": false,
                "description": "One concise retrievable visual moment returned by the initial resolver.",
                "properties": {
                    "source_text": {
                        "description": "Verbatim source-language fragment for one retrievable chronological moment.",
                        "maxLength": MAX_EVENT_CHARS,
                        "minLength": 1,
                        "title": "Source Text",
                        "type": "string"
                    }
                },
                "required": ["source_text"],
                "title": "KISInitialResolutionEvent",
                "type": "object"
            }
        },
        "additionalProperties": false,
        "description": "Event-only output contract for initial natural-language KIS resolution.",
        "properties": {
            "events": {
                "description": "Chronologically ordered distinct retrievable visual moments.",
                "items": {"$ref": "#/$defs/KISInitialResolutionEvent"},
                "maxItems": MAX_HYPOTHESIS_EVENTS,
                "minItems": 1,
                "title": "Events",
                "type": "array"
            }
        },
        "required": ["events"],
        "title": SCHEMA_NAME,
        "type": "object"
    })
}

/// OpenAI-compatible chat request with a strict JSON-schema response format.
pub fn request_body(model: &str, query: &str, cfg: &HypothesisConfig) -> Value {
    let mut body = json!({
        "model": model,
        "temperature": HYPOTHESIS_TEMPERATURE,
        "max_tokens": cfg.max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message(query)}
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": SCHEMA_NAME, "schema": response_schema()}
        }
    });
    if let Some(enable) = cfg.enable_thinking {
        body["chat_template_kwargs"] = json!({ "enable_thinking": enable });
    }
    body
}

/// Fragments from a chat response, or `None` if the output violates the schema.
///
/// Each event needs a string `source_text` (or `text`, which Python also
/// accepted), 1..=`MAX_EVENT_CHARS` code points after trimming. There must be
/// 1..=`MAX_HYPOTHESIS_EVENTS` events.
pub fn parse_fragments(response: &Value) -> Option<Vec<String>> {
    let content = parse_chat_text(response)?;
    let parsed: Value = serde_json::from_str(&content).ok()?;
    let events = parsed.get("events")?.as_array()?;
    if events.is_empty() || events.len() > MAX_HYPOTHESIS_EVENTS {
        return None;
    }
    events
        .iter()
        .map(|event| {
            let text = event
                .get("source_text")
                .or_else(|| event.get("text"))?
                .as_str()?
                .trim();
            let chars = text.chars().count();
            (chars > 0 && chars <= MAX_EVENT_CHARS).then(|| text.to_string())
        })
        .collect()
}

/// The fallback: the whole (normalized) query as one ungrounded event.
pub fn whole_query(query: &str) -> Hypothesis {
    Hypothesis {
        events: vec![GroundedEvent {
            text: query.to_string(),
            start_char: 0,
            end_char: query.chars().count(),
        }],
        grounded: false,
    }
}

/// Ground `fragments` in `query` (already normalized), or fall back.
pub fn from_fragments(query: &str, fragments: Option<Vec<String>>) -> Hypothesis {
    let Some(fragments) = fragments else {
        return whole_query(query);
    };
    match ground(query, &fragments) {
        Ok(events) => Hypothesis {
            events,
            grounded: true,
        },
        Err(error) => {
            tracing::warn!(%error, "hypothesis fragment not grounded; using the whole query");
            whole_query(query)
        }
    }
}

/// Decompose `query` with the LLM at `endpoint`; whole-query fallback when the
/// endpoint is absent or anything fails.
pub async fn hypothesize(
    http: &ModelHttp,
    endpoint: Option<&Endpoint>,
    query: &str,
    cfg: &HypothesisConfig,
) -> Result<Hypothesis, HypothesisError> {
    let query = normalize_whitespace(query);
    if query.is_empty() {
        return Err(HypothesisError::EmptyQuery);
    }
    let Some(endpoint) = endpoint else {
        return Ok(whole_query(&query));
    };

    let body = request_body(&endpoint.model, &query, cfg);
    let fragments = match http.post_json(endpoint, CHAT_PATH, &body).await {
        Ok(response) => {
            let fragments = parse_fragments(&response);
            if fragments.is_none() {
                tracing::warn!("hypothesis LLM output violates the schema; using the whole query");
            }
            fragments
        }
        Err(error) => {
            tracing::warn!(%error, "hypothesis LLM call failed; using the whole query");
            None
        }
    };
    Ok(from_fragments(&query, fragments))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chat_response(content: &str) -> Value {
        json!({"choices": [{"message": {"content": content}}]})
    }

    #[test]
    fn request_matches_python_payload() {
        let cfg = HypothesisConfig::default();
        let body = request_body("qwen", "a cat then a dog", &cfg);
        assert_eq!(body["model"], "qwen");
        assert_eq!(body["temperature"], 0.0);
        assert_eq!(body["max_tokens"], DEFAULT_HYPOTHESIS_MAX_TOKENS);
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], SYSTEM_PROMPT);
        assert_eq!(
            body["messages"][1]["content"],
            "Return the chronological retrievable moments for this input. \
             A single clue may contain multiple events.\n\nClue 1: a cat then a dog"
        );
        assert_eq!(body["response_format"]["type"], "json_schema");
        assert_eq!(
            body["response_format"]["json_schema"]["name"],
            "KISInitialResolution"
        );
        let events = &body["response_format"]["json_schema"]["schema"]["properties"]["events"];
        assert_eq!(events["maxItems"], MAX_HYPOTHESIS_EVENTS);
        assert!(body.get("chat_template_kwargs").is_none());

        let thinking_off = HypothesisConfig {
            enable_thinking: Some(false),
            ..HypothesisConfig::default()
        };
        let body = request_body("qwen", "q", &thinking_off);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn parses_source_text_and_text_alias() {
        let response =
            chat_response(r#"{"events": [{"source_text": " a cat "}, {"text": "a dog"}]}"#);
        assert_eq!(parse_fragments(&response).unwrap(), vec!["a cat", "a dog"]);
    }

    #[test]
    fn rejects_invalid_outputs() {
        let too_long = "x".repeat(MAX_EVENT_CHARS + 1);
        let too_many: Vec<Value> = (0..=MAX_HYPOTHESIS_EVENTS)
            .map(|_| json!({"source_text": "a"}))
            .collect();
        for content in [
            "not json".to_string(),
            r#"{"events": []}"#.to_string(),
            r#"{"events": [{"source_text": "   "}]}"#.to_string(),
            r#"{"events": [{"other": "a"}]}"#.to_string(),
            json!({"events": [{"source_text": too_long}]}).to_string(),
            json!({ "events": too_many }).to_string(),
        ] {
            assert!(
                parse_fragments(&chat_response(&content)).is_none(),
                "{content}"
            );
        }
        assert!(parse_fragments(&json!({"choices": []})).is_none());
    }

    #[test]
    fn grounded_fragments_become_events() {
        let h = from_fragments(
            "a cat then a dog",
            Some(vec!["a cat".into(), "a dog".into()]),
        );
        assert!(h.grounded);
        assert_eq!(h.events.len(), 2);
        assert_eq!((h.events[1].start_char, h.events[1].end_char), (11, 16));
    }

    #[test]
    fn ungrounded_or_missing_fragments_fall_back_to_the_whole_query() {
        let query = "Người đàn ông bước vào phòng";
        for fragments in [None, Some(vec!["a horse".to_string()])] {
            let h = from_fragments(query, fragments);
            assert!(!h.grounded);
            assert_eq!(h.events.len(), 1);
            assert_eq!(h.events[0].text, query);
            assert_eq!(h.events[0].start_char, 0);
            assert_eq!(h.events[0].end_char, query.chars().count());
        }
    }

    #[tokio::test]
    async fn without_an_llm_the_query_is_one_event() {
        let http = crate::models::http::ModelHttp::new();
        let h = hypothesize(
            &http,
            None,
            "  a cat   then a dog ",
            &HypothesisConfig::default(),
        )
        .await
        .unwrap();
        assert!(!h.grounded);
        assert_eq!(h.events[0].text, "a cat then a dog");
        assert!(matches!(
            hypothesize(&http, None, "  ", &HypothesisConfig::default()).await,
            Err(HypothesisError::EmptyQuery)
        ));
    }
}
