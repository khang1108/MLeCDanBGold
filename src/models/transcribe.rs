//! Speech-to-text client for `/v1/audio/transcriptions` with segment timestamps.
//!
//! ASR is timeline evidence: we keep the server's segment boundaries as-is and
//! convert seconds to ms. No VAD or diarization happens here.

use reqwest::multipart::{Form, Part};
use serde_json::Value;

use super::http::{ModelError, ModelHttp};
use crate::config::Endpoint;
use crate::ids::seconds_to_ms;

/// OpenAI-compatible transcription path (relative to `base_url`).
pub const TRANSCRIPTIONS_PATH: &str = "audio/transcriptions";
/// Response format that includes per-segment start/end times.
const RESPONSE_FORMAT: &str = "verbose_json";
/// Ask for segment-level (not word-level) timestamps.
const TIMESTAMP_GRANULARITY: &str = "segment";
/// File name and MIME type sent for the uploaded audio chunk.
const AUDIO_FILE_NAME: &str = "chunk.wav";
const WAV_MIME: &str = "audio/wav";

/// One transcript segment in source-relative milliseconds (before chunk offset).
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptSegment {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

/// Parse `segments[*].{start,end,text}` from a `verbose_json` response.
///
/// A response without `segments` is accepted only when its `text` is empty
/// (some servers omit segments for silence); otherwise it is a shape error.
pub fn parse_verbose_segments(response: &Value) -> Result<Vec<TranscriptSegment>, String> {
    let Some(segments) = response["segments"].as_array() else {
        let text = response["text"].as_str().unwrap_or_default();
        return if text.trim().is_empty() {
            Ok(Vec::new())
        } else {
            Err(
                "response has text but no segments; is response_format=verbose_json supported?"
                    .into(),
            )
        };
    };

    segments
        .iter()
        .map(|segment| {
            let start = segment["start"]
                .as_f64()
                .ok_or_else(|| "segment without start".to_string())?;
            let end = segment["end"]
                .as_f64()
                .ok_or_else(|| "segment without end".to_string())?;
            let text = segment["text"]
                .as_str()
                .ok_or_else(|| "segment without text".to_string())?;
            Ok(TranscriptSegment {
                start_ms: seconds_to_ms(start),
                end_ms: seconds_to_ms(end),
                text: text.trim().to_string(),
            })
        })
        .collect()
}

/// Upload one WAV chunk and return its segments (times relative to the chunk).
pub async fn transcribe_wav(
    http: &ModelHttp,
    endpoint: &Endpoint,
    wav: Vec<u8>,
) -> Result<Vec<TranscriptSegment>, ModelError> {
    let response = http
        .post_multipart(endpoint, TRANSCRIPTIONS_PATH, || {
            let file = Part::bytes(wav.clone())
                .file_name(AUDIO_FILE_NAME)
                .mime_str(WAV_MIME)
                .expect("static MIME type is valid");
            Form::new()
                .text("model", endpoint.model.clone())
                .text("response_format", RESPONSE_FORMAT)
                .text("timestamp_granularities[]", TIMESTAMP_GRANULARITY)
                .part("file", file)
        })
        .await?;

    parse_verbose_segments(&response).map_err(|detail| ModelError::Shape {
        url: endpoint.url(TRANSCRIPTIONS_PATH),
        detail,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_segments_to_ms() {
        let resp = json!({"text": "hi there", "segments": [
            {"start": 0.0, "end": 1.25, "text": " hi"},
            {"start": 1.25, "end": 2.5, "text": " there "}
        ]});
        let segs = parse_verbose_segments(&resp).unwrap();
        assert_eq!(
            segs,
            vec![
                TranscriptSegment {
                    start_ms: 0,
                    end_ms: 1_250,
                    text: "hi".into()
                },
                TranscriptSegment {
                    start_ms: 1_250,
                    end_ms: 2_500,
                    text: "there".into()
                },
            ]
        );
    }

    #[test]
    fn missing_segments_with_empty_text_is_no_speech() {
        assert_eq!(
            parse_verbose_segments(&json!({"text": ""})).unwrap(),
            vec![]
        );
        assert!(parse_verbose_segments(&json!({"text": "speech"})).is_err());
    }
}
