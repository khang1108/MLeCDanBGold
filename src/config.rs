//! Typed configuration loaded from `shi.toml`.
//!
//! Every field not present in the file falls back to a `DEFAULT_*` constant
//! owned by the module that uses it. Secrets are never stored here: an endpoint
//! names the environment variable holding its API key (`api_key_env`).

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// Config file read when `--config` is not given.
pub const DEFAULT_CONFIG_PATH: &str = "shi.toml";
/// Root directory containing one sub-directory per collection.
pub const DEFAULT_ARTIFACTS_ROOT: &str = "artifacts";

/// Errors raised while loading configuration.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The file could not be read.
    #[error("cannot read config {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// The file is not valid TOML for `Config`.
    #[error("invalid config: {0}")]
    Parse(#[from] toml::de::Error),
}

/// One OpenAI-compatible model endpoint.
#[derive(Debug, Clone, Deserialize)]
pub struct Endpoint {
    /// Base URL including the API prefix, e.g. `http://gpu:8000/v1`.
    pub base_url: String,
    /// Model name sent in the request body.
    pub model: String,
    /// Name of the environment variable holding the bearer token; `None` = no auth.
    #[serde(default)]
    pub api_key_env: Option<String>,
}

impl Endpoint {
    /// Join `base_url` and an API path such as `chat/completions` with exactly one `/`.
    pub fn url(&self, path: &str) -> String {
        format!(
            "{}/{}",
            self.base_url.trim_end_matches('/'),
            path.trim_start_matches('/')
        )
    }

    /// Resolve the API key from the environment at call time (never cached in config).
    pub fn api_key(&self) -> Option<String> {
        self.api_key_env
            .as_ref()
            .and_then(|name| std::env::var(name).ok())
    }
}

/// Endpoints of the separately hosted models used by ingestion and serving.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelsConfig {
    /// VLM producing FrameContext descriptions (Qwen3-VL).
    pub caption: Endpoint,
    /// Image/text embedding model for the visual channel (SigLIP2).
    pub visual_embed: Endpoint,
    /// Text embedding model for FrameContext and ASR (BGE-M3).
    pub text_embed: Endpoint,
    /// Speech-to-text model returning segment timestamps (Whisper-compatible).
    pub transcribe: Endpoint,
    /// Chat LLM for Query Hypothesis decomposition. Optional: without it,
    /// `/hypothesis` returns the whole query as one event.
    #[serde(default)]
    pub llm: Option<Endpoint>,
}

/// Whole-program configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    /// Directory holding one sub-directory per collection.
    #[serde(default = "default_artifacts_root")]
    pub artifacts_root: PathBuf,
    /// Model endpoints.
    pub models: ModelsConfig,
    /// Ingest tunables (`[ingest]`), all optional.
    #[serde(default)]
    pub ingest: crate::ingest::IngestConfig,
    /// LanceDB index tunables (`[store]`), all optional.
    #[serde(default)]
    pub store: crate::store::StoreConfig,
    /// Retrieval tunables (`[search]`), all optional.
    #[serde(default)]
    pub search: crate::search::SearchConfig,
    /// EventTrail tunables (`[trail]`), all optional.
    #[serde(default)]
    pub trail: crate::trail::alternatives::TrailConfig,
    /// Evidence Snapshot tunables (`[snapshots]`), all optional.
    #[serde(default)]
    pub snapshots: crate::snapshot::SnapshotConfig,
    /// Query Hypothesis tunables (`[hypothesis]`), all optional.
    #[serde(default)]
    pub hypothesis: crate::hypothesis::HypothesisConfig,
    /// DRES submission settings (`[dres]`); `None` disables DRES routes.
    #[serde(default)]
    pub dres: Option<crate::dres::DresConfig>,
    /// HTTP server settings (`[serve]`), all optional.
    #[serde(default)]
    pub serve: crate::api::ServeConfig,
}

fn default_artifacts_root() -> PathBuf {
    PathBuf::from(DEFAULT_ARTIFACTS_ROOT)
}

impl Config {
    /// Read and parse a TOML config file.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml(&text)
    }

    /// Parse config from a TOML string (used by `load` and tests).
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        Ok(toml::from_str(text)?)
    }

    /// Directory of one collection: `<artifacts_root>/<collection>`.
    pub fn collection_dir(&self, collection: &str) -> PathBuf {
        self.artifacts_root.join(collection)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = r#"
[models.caption]
base_url = "http://gpu:8000/v1/"
model = "Qwen/Qwen3-VL-8B-Instruct"

[models.visual_embed]
base_url = "http://gpu:7997/v1"
model = "google/siglip2-base-patch16-224"

[models.text_embed]
base_url = "http://gpu:7997/v1"
model = "BAAI/bge-m3"

[models.transcribe]
base_url = "http://gpu:8001/v1"
model = "openai/whisper-large-v3"
api_key_env = "SHI_ASR_KEY"
"#;

    #[test]
    fn serve_section_defaults_and_overrides() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(config.serve.bind, crate::api::DEFAULT_BIND_ADDR);
        let text = format!("{MINIMAL}\n[serve]\nbind = \"0.0.0.0:9000\"\ncors_origins = [\"https://ui.example\"]\n");
        let config = Config::from_toml(&text).unwrap();
        assert_eq!(config.serve.bind, "0.0.0.0:9000");
        assert_eq!(
            config.serve.cors_origins,
            vec!["https://ui.example".to_string()]
        );
        assert_eq!(
            config.serve.max_body_bytes,
            crate::api::DEFAULT_MAX_BODY_BYTES
        );
    }

    #[test]
    fn minimal_config_uses_defaults() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(config.artifacts_root, PathBuf::from(DEFAULT_ARTIFACTS_ROOT));
        assert_eq!(config.collection_dir("v3c"), PathBuf::from("artifacts/v3c"));
        assert_eq!(
            config.models.transcribe.api_key_env.as_deref(),
            Some("SHI_ASR_KEY")
        );
        assert_eq!(config.models.caption.api_key_env, None);
    }

    #[test]
    fn endpoint_url_joins_without_double_slash() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(
            config.models.caption.url("/chat/completions"),
            "http://gpu:8000/v1/chat/completions"
        );
    }

    #[test]
    fn ingest_section_is_optional_and_overridable() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(
            config.ingest.keyframe_interval_ms,
            crate::ingest::DEFAULT_KEYFRAME_INTERVAL_MS
        );

        let text = format!("{MINIMAL}\n[ingest]\nkeyframe_interval_ms = 2000\n");
        let config = Config::from_toml(&text).unwrap();
        assert_eq!(config.ingest.keyframe_interval_ms, 2000);
        assert_eq!(
            config.ingest.caption_prompt,
            crate::ingest::DEFAULT_CAPTION_PROMPT
        );
    }

    #[test]
    fn search_section_is_optional_and_overridable() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(config.search, crate::search::SearchConfig::default());

        let text = format!("{MINIMAL}\n[search.decode]\ntop_paths = 5\n");
        let config = Config::from_toml(&text).unwrap();
        assert_eq!(config.search.decode.top_paths, 5);
    }

    #[test]
    fn trail_snapshot_and_hypothesis_sections_default_and_override() {
        let config = Config::from_toml(MINIMAL).unwrap();
        assert_eq!(
            config.trail,
            crate::trail::alternatives::TrailConfig::default()
        );
        assert_eq!(
            config.snapshots.max_snapshots,
            crate::snapshot::DEFAULT_MAX_SNAPSHOTS
        );

        let text =
            format!("{MINIMAL}\n[trail]\nalternatives = 6\n[snapshots]\nmax_snapshots = 8\n");
        let config = Config::from_toml(&text).unwrap();
        assert_eq!(config.trail.alternatives, 6);
        assert_eq!(
            config.trail.max_radius_ms,
            crate::trail::alternatives::DEFAULT_ALT_MAX_RADIUS_MS
        );
        assert_eq!(config.snapshots.max_snapshots, 8);

        assert!(config.models.llm.is_none());
        let text = format!(
            "{MINIMAL}\n[models.llm]\nbase_url = \"http://gpu:8002/v1\"\nmodel = \"Qwen/Qwen3-8B\"\n\
             [hypothesis]\nenable_thinking = false\n"
        );
        let config = Config::from_toml(&text).unwrap();
        assert_eq!(config.models.llm.unwrap().model, "Qwen/Qwen3-8B");
        assert_eq!(config.hypothesis.enable_thinking, Some(false));
        assert_eq!(
            config.hypothesis.max_tokens,
            crate::hypothesis::decompose::DEFAULT_HYPOTHESIS_MAX_TOKENS
        );
    }

    #[test]
    fn dres_section_is_optional_with_default_timeout() {
        assert!(Config::from_toml(MINIMAL).unwrap().dres.is_none());
        let text = format!("{MINIMAL}\n[dres]\nbase_url = \"https://dres.example\"\n");
        let dres = Config::from_toml(&text).unwrap().dres.unwrap();
        assert_eq!(dres.timeout_ms, crate::dres::DEFAULT_DRES_TIMEOUT_MS);
        assert_eq!(dres.evaluation_id, None);
        assert_eq!(dres.media_id_prefix_to_strip, "");
    }
}
