//! Chat-completions client used for FrameContext captioning.
//!
//! The request mirrors the Python captioner it replaces (image first, then the
//! prompt, deterministic decoding) so FrameContext stays comparable.

use serde_json::{json, Value};

use super::http::{ModelError, ModelHttp};
use super::jpeg_data_uri;
use crate::config::Endpoint;

/// OpenAI-compatible chat completions path (relative to `base_url`).
pub const CHAT_PATH: &str = "chat/completions";
/// Greedy decoding so re-running captioning is reproducible.
const CAPTION_TEMPERATURE: f64 = 0.0;

/// Build a single-turn request: one JPEG plus the caption prompt.
pub fn caption_body(model: &str, prompt: &str, jpeg: &[u8], max_tokens: u32) -> Value {
    json!({
        "model": model,
        "max_tokens": max_tokens,
        "temperature": CAPTION_TEMPERATURE,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": jpeg_data_uri(jpeg)}},
                {"type": "text", "text": prompt}
            ]
        }]
    })
}

/// Extract `choices[0].message.content`, trimmed; `None` if absent.
pub fn parse_chat_text(response: &Value) -> Option<String> {
    response["choices"][0]["message"]["content"]
        .as_str()
        .map(|text| text.trim().to_string())
}

/// Caption one JPEG with the configured VLM.
pub async fn caption(
    http: &ModelHttp,
    endpoint: &Endpoint,
    prompt: &str,
    jpeg: &[u8],
    max_tokens: u32,
) -> Result<String, ModelError> {
    let body = caption_body(&endpoint.model, prompt, jpeg, max_tokens);
    let response = http.post_json(endpoint, CHAT_PATH, &body).await?;
    parse_chat_text(&response).ok_or_else(|| ModelError::Shape {
        url: endpoint.url(CHAT_PATH),
        detail: "missing choices[0].message.content".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn caption_body_puts_image_before_prompt() {
        let body = caption_body("qwen", "describe", b"abc", 128);
        assert_eq!(body["model"], "qwen");
        assert_eq!(body["max_tokens"], 128);
        assert_eq!(body["temperature"], 0.0);
        let content = &body["messages"][0]["content"];
        assert_eq!(content[0]["type"], "image_url");
        assert_eq!(
            content[0]["image_url"]["url"],
            "data:image/jpeg;base64,YWJj"
        );
        assert_eq!(content[1]["text"], "describe");
    }

    #[test]
    fn parses_first_choice_trimmed() {
        let resp = json!({"choices": [{"message": {"content": "  A man runs.\n"}}]});
        assert_eq!(parse_chat_text(&resp).as_deref(), Some("A man runs."));
        assert_eq!(parse_chat_text(&json!({"choices": []})), None);
    }
}
