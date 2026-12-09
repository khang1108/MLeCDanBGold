//! Shared HTTP plumbing for OpenAI-compatible model servers: one reqwest client,
//! bearer auth, timeouts, and retry with exponential backoff.
//!
//! Retries cover transport errors, HTTP 429 and 5xx — the transient failures of a
//! busy GPU server. Client errors (4xx) and malformed responses fail immediately.

use std::time::Duration;

use reqwest::{multipart::Form, RequestBuilder, StatusCode};
use serde_json::Value;

use crate::config::Endpoint;

/// Whole-request timeout; long because a VLM caption or ASR chunk can be slow.
const HTTP_TIMEOUT_SECS: u64 = 300;
/// Total attempts per request, including the first.
const HTTP_MAX_ATTEMPTS: u32 = 3;
/// First backoff delay; doubled after each failed attempt.
const BACKOFF_INITIAL_MS: u64 = 500;
/// Upper bound for a single backoff delay.
const BACKOFF_MAX_MS: u64 = 8_000;
/// Error bodies are truncated so a huge HTML error page does not flood logs.
const MAX_ERROR_BODY_CHARS: usize = 500;

/// Failure talking to a model server.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// Network/TLS/timeout failure or undecodable body.
    #[error("request to {url} failed: {source}")]
    Transport {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    /// Server answered with a non-success status.
    #[error("{url} returned HTTP {status}: {body}")]
    Status {
        url: String,
        status: u16,
        body: String,
    },
    /// Server answered 2xx but the JSON did not have the expected shape.
    #[error("unexpected response from {url}: {detail}")]
    Shape { url: String, detail: String },
}

/// Whether a failed request is worth retrying (transient server/network issue).
pub fn is_retryable(error: &ModelError) -> bool {
    match error {
        ModelError::Transport { .. } => true,
        ModelError::Status { status, .. } => StatusCode::from_u16(*status)
            .map(|s| s == StatusCode::TOO_MANY_REQUESTS || s.is_server_error())
            .unwrap_or(false),
        ModelError::Shape { .. } => false,
    }
}

/// Cheaply clonable HTTP client shared by all model calls.
#[derive(Clone)]
pub struct ModelHttp {
    client: reqwest::Client,
}

impl Default for ModelHttp {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelHttp {
    /// Build the shared client with the global timeout.
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS))
            .build()
            .expect("reqwest client with rustls must build");
        Self { client }
    }

    /// POST a JSON body to `endpoint.url(path)` and return the JSON response.
    pub async fn post_json(
        &self,
        endpoint: &Endpoint,
        path: &str,
        body: &Value,
    ) -> Result<Value, ModelError> {
        let url = endpoint.url(path);
        self.send_with_retry(&url, || {
            self.authed(endpoint, self.client.post(&url).json(body))
        })
        .await
    }

    /// POST a multipart form; `make_form` is called once per attempt because a
    /// `Form` is consumed by sending it.
    pub async fn post_multipart(
        &self,
        endpoint: &Endpoint,
        path: &str,
        make_form: impl Fn() -> Form,
    ) -> Result<Value, ModelError> {
        let url = endpoint.url(path);
        self.send_with_retry(&url, || {
            self.authed(endpoint, self.client.post(&url).multipart(make_form()))
        })
        .await
    }

    fn authed(&self, endpoint: &Endpoint, request: RequestBuilder) -> RequestBuilder {
        match endpoint.api_key() {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    async fn send_with_retry(
        &self,
        url: &str,
        make: impl Fn() -> RequestBuilder,
    ) -> Result<Value, ModelError> {
        let mut delay_ms = BACKOFF_INITIAL_MS;
        let mut attempt = 1;
        loop {
            match send_once(url, make()).await {
                Ok(value) => return Ok(value),
                Err(error) if attempt < HTTP_MAX_ATTEMPTS && is_retryable(&error) => {
                    tracing::warn!(%url, attempt, %error, "model request failed; retrying");
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    delay_ms = (delay_ms * 2).min(BACKOFF_MAX_MS);
                    attempt += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }
}

async fn send_once(url: &str, request: RequestBuilder) -> Result<Value, ModelError> {
    let response = request
        .send()
        .await
        .map_err(|source| ModelError::Transport {
            url: url.to_string(),
            source,
        })?;

    let status = response.status();
    if !status.is_success() {
        let body: String = response
            .text()
            .await
            .unwrap_or_default()
            .chars()
            .take(MAX_ERROR_BODY_CHARS)
            .collect();
        return Err(ModelError::Status {
            url: url.to_string(),
            status: status.as_u16(),
            body,
        });
    }

    response
        .json::<Value>()
        .await
        .map_err(|source| ModelError::Transport {
            url: url.to_string(),
            source,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(code: u16) -> ModelError {
        ModelError::Status {
            url: "u".into(),
            status: code,
            body: String::new(),
        }
    }

    #[test]
    fn retries_rate_limit_and_server_errors_only() {
        assert!(is_retryable(&status(429)));
        assert!(is_retryable(&status(503)));
        assert!(!is_retryable(&status(400)));
        assert!(!is_retryable(&ModelError::Shape {
            url: "u".into(),
            detail: "x".into()
        }));
    }
}
