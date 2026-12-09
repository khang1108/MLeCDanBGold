//! Clients for separately hosted models behind OpenAI-compatible HTTP APIs.
//!
//! No model runs inside the Rust process. Request bodies and response parsing
//! are pure functions so they can be unit-tested without a server.

use base64::prelude::{Engine as _, BASE64_STANDARD};

pub mod chat;
pub mod embed;
pub mod http;
pub mod transcribe;

/// Encode JPEG bytes as a `data:` URI, the image format accepted by
/// OpenAI-compatible chat (`image_url`) and by vLLM/Infinity embeddings.
pub fn jpeg_data_uri(jpeg: &[u8]) -> String {
    format!("data:image/jpeg;base64,{}", BASE64_STANDARD.encode(jpeg))
}

#[cfg(test)]
mod tests {
    #[test]
    fn data_uri_is_base64_jpeg() {
        assert_eq!(super::jpeg_data_uri(b"abc"), "data:image/jpeg;base64,YWJj");
    }
}
