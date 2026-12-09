//! Embeddings client for text (BGE-M3, SigLIP2 text tower) and images (SigLIP2
//! image tower via base64 data URIs).
//!
//! Vectors are always L2-normalized here, regardless of server behavior, so
//! cosine similarity equals the dot product everywhere downstream.

use serde_json::{json, Value};

use super::http::{ModelError, ModelHttp};
use super::jpeg_data_uri;
use crate::config::Endpoint;

/// OpenAI-compatible embeddings path (relative to `base_url`).
pub const EMBEDDINGS_PATH: &str = "embeddings";
/// Norms below this are treated as zero vectors and left unchanged.
const NORM_EPSILON: f32 = 1e-12;

/// Build an embeddings request for a batch of inputs (texts or data URIs).
pub fn embed_body(model: &str, inputs: &[String]) -> Value {
    json!({"model": model, "input": inputs})
}

/// Parse `data[*].embedding`, ordered by `data[*].index`; requires exactly `expected` items.
pub fn parse_embeddings(response: &Value, expected: usize) -> Result<Vec<Vec<f32>>, String> {
    let data = response["data"]
        .as_array()
        .ok_or_else(|| "missing data array".to_string())?;
    if data.len() != expected {
        return Err(format!(
            "expected {expected} embeddings, got {}",
            data.len()
        ));
    }

    let mut ordered: Vec<Option<Vec<f32>>> = vec![None; expected];
    for item in data {
        let index = item["index"]
            .as_u64()
            .ok_or_else(|| "missing index".to_string())? as usize;
        if index >= expected {
            return Err(format!("index {index} out of range"));
        }
        let values = item["embedding"]
            .as_array()
            .ok_or_else(|| format!("missing embedding at index {index}"))?
            .iter()
            .map(|x| {
                x.as_f64()
                    .map(|f| f as f32)
                    .ok_or_else(|| "non-numeric embedding value".to_string())
            })
            .collect::<Result<Vec<f32>, String>>()?;
        ordered[index] = Some(values);
    }

    ordered
        .into_iter()
        .enumerate()
        .map(|(i, v)| v.ok_or_else(|| format!("missing embedding for index {i}")))
        .collect()
}

/// Scale a vector to unit L2 norm in place; zero vectors are left as-is.
pub fn l2_normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > NORM_EPSILON {
        for x in vector.iter_mut() {
            *x /= norm;
        }
    }
}

/// Embed texts; returns one normalized vector per input, in input order.
pub async fn embed_texts(
    http: &ModelHttp,
    endpoint: &Endpoint,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, ModelError> {
    embed_inputs(http, endpoint, texts).await
}

/// Embed JPEG images (sent as data URIs); one normalized vector per image.
pub async fn embed_images(
    http: &ModelHttp,
    endpoint: &Endpoint,
    jpegs: &[Vec<u8>],
) -> Result<Vec<Vec<f32>>, ModelError> {
    let inputs: Vec<String> = jpegs.iter().map(|jpeg| jpeg_data_uri(jpeg)).collect();
    embed_inputs(http, endpoint, &inputs).await
}

async fn embed_inputs(
    http: &ModelHttp,
    endpoint: &Endpoint,
    inputs: &[String],
) -> Result<Vec<Vec<f32>>, ModelError> {
    let response = http
        .post_json(
            endpoint,
            EMBEDDINGS_PATH,
            &embed_body(&endpoint.model, inputs),
        )
        .await?;
    let mut vectors =
        parse_embeddings(&response, inputs.len()).map_err(|detail| ModelError::Shape {
            url: endpoint.url(EMBEDDINGS_PATH),
            detail,
        })?;
    for vector in &mut vectors {
        l2_normalize(vector);
    }
    Ok(vectors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_embeddings_in_index_order() {
        let resp = json!({"data": [
            {"index": 1, "embedding": [0.0, 2.0]},
            {"index": 0, "embedding": [1.0, 0.0]}
        ]});
        let vecs = parse_embeddings(&resp, 2).unwrap();
        assert_eq!(vecs, vec![vec![1.0, 0.0], vec![0.0, 2.0]]);
    }

    #[test]
    fn rejects_wrong_count() {
        let resp = json!({"data": [{"index": 0, "embedding": [1.0]}]});
        assert!(parse_embeddings(&resp, 2).is_err());
    }

    #[test]
    fn l2_normalize_makes_unit_length_and_keeps_zero() {
        let mut v = vec![3.0, 4.0];
        l2_normalize(&mut v);
        assert_eq!(v, vec![0.6, 0.8]);
        let mut z = vec![0.0, 0.0];
        l2_normalize(&mut z);
        assert_eq!(z, vec![0.0, 0.0]);
    }

    #[test]
    fn embed_body_lists_inputs() {
        let body = embed_body("bge", &["a".to_string(), "b".to_string()]);
        assert_eq!(body, json!({"model": "bge", "input": ["a", "b"]}));
    }
}
