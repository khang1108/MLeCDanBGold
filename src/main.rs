//! `shi` command-line entry point: parses arguments, loads `shi.toml`, and
//! dispatches to offline ingestion, search, query hypothesis and the HTTP API.

use std::path::{Path, PathBuf};

use anyhow::Context;
use clap::{Parser, Subcommand};
use serde_json::json;
use shi::config::{Config, DEFAULT_CONFIG_PATH};
use shi::hypothesis::hypothesize;
use shi::ingest::{self, manifest::record_step};
use shi::models::http::ModelHttp;
use shi::paths::CollectionPaths;
use shi::search::{self, EventQuery};
use shi::store::Store;

/// Log filter used when `RUST_LOG` is not set.
const DEFAULT_LOG_FILTER: &str = "info";
/// Manifest step name of the index build.
const INDEX_STEP: &str = "index";

#[derive(Parser)]
#[command(name = "shi", about = "SHI interactive video retrieval")]
struct Cli {
    /// Path to the TOML configuration file.
    #[arg(long, default_value = DEFAULT_CONFIG_PATH)]
    config: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run one multi-event search and print the ranked paths as JSON.
    Search {
        #[arg(long)]
        collection: String,
        /// One event description; repeat the flag, in chronological order.
        #[arg(long = "event", required = true)]
        events: Vec<String>,
        /// Paths to print (overrides `[search.decode].top_paths`).
        #[arg(long)]
        top: Option<usize>,
    },
    /// Decompose a query into ordered events with the LLM and print them as JSON.
    Hypothesis {
        #[arg(long)]
        query: String,
    },
    /// Print the parsed configuration (debugging aid).
    Config,
    /// Serve the HTTP API for one collection.
    Serve {
        #[arg(long)]
        collection: String,
        /// Listen address (overrides `[serve].bind`).
        #[arg(long)]
        bind: Option<String>,
    },
    /// Offline ingestion steps (each is resumable).
    Ingest {
        #[command(subcommand)]
        step: IngestStep,
    },
}

#[derive(Subcommand)]
enum IngestStep {
    /// Extract keyframes from every video in --videos.
    Keyframes {
        #[arg(long)]
        collection: String,
        #[arg(long)]
        videos: PathBuf,
    },
    /// Transcribe audio of ingested videos.
    Asr {
        #[arg(long)]
        collection: String,
    },
    /// Generate FrameContext for every keyframe.
    Caption {
        #[arg(long)]
        collection: String,
    },
    /// Embed frames and ASR segments into LanceDB.
    Embed {
        #[arg(long)]
        collection: String,
    },
    /// Compact tables and (re)build all indexes.
    Index {
        #[arg(long)]
        collection: String,
    },
    /// Run keyframes → asr → caption → embed → index.
    All {
        #[arg(long)]
        collection: String,
        #[arg(long)]
        videos: PathBuf,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(DEFAULT_LOG_FILTER)),
        )
        .init();

    let cli = Cli::parse();
    let config =
        Config::load(&cli.config).with_context(|| format!("loading {}", cli.config.display()))?;

    match cli.command {
        Command::Config => println!("{config:#?}"),
        Command::Ingest { step } => run_ingest(&config, step).await?,
        Command::Search {
            collection,
            events,
            top,
        } => run_search(&config, &collection, events, top).await?,
        Command::Hypothesis { query } => run_hypothesis(&config, &query).await?,
        Command::Serve { collection, bind } => {
            let bind = bind.unwrap_or_else(|| config.serve.bind.clone());
            let state = shi::api::AppState::open(config, &collection).await?;
            shi::api::serve(state, &bind).await?;
        }
    }
    Ok(())
}

/// Dispatch one `shi ingest` subcommand.
async fn run_ingest(config: &Config, step: IngestStep) -> anyhow::Result<()> {
    let http = ModelHttp::new();
    match step {
        IngestStep::Keyframes { collection, videos } => {
            ingest::keyframes::run(config, &paths_for(config, &collection), &videos).await?
        }
        IngestStep::Asr { collection } => {
            ingest::asr::run(config, &paths_for(config, &collection), &http).await?
        }
        IngestStep::Caption { collection } => {
            ingest::caption::run(config, &paths_for(config, &collection), &http).await?
        }
        IngestStep::Embed { collection } => {
            let paths = paths_for(config, &collection);
            let store = Store::open(&paths.lance_dir()).await?;
            ingest::embed::run(config, &paths, &http, &store).await?
        }
        IngestStep::Index { collection } => {
            build_indexes(config, &paths_for(config, &collection)).await?
        }
        IngestStep::All { collection, videos } => {
            run_all(config, &paths_for(config, &collection), &videos, &http).await?
        }
    }
    Ok(())
}

/// Run every ingest step in order; each step skips work already done.
async fn run_all(
    config: &Config,
    paths: &CollectionPaths,
    videos: &Path,
    http: &ModelHttp,
) -> anyhow::Result<()> {
    ingest::keyframes::run(config, paths, videos).await?;
    ingest::asr::run(config, paths, http).await?;
    ingest::caption::run(config, paths, http).await?;
    let store = Store::open(&paths.lance_dir()).await?;
    ingest::embed::run(config, paths, http, &store).await?;
    build_indexes(config, paths).await
}

/// Text-only search from the command line (reference images come with the API in plan 4).
async fn run_search(
    config: &Config,
    collection: &str,
    events: Vec<String>,
    top: Option<usize>,
) -> anyhow::Result<()> {
    let paths = paths_for(config, collection);
    let store = Store::open(&paths.lance_dir()).await?;

    let mut search_cfg = config.search.clone();
    if let Some(top) = top {
        search_cfg.decode.top_paths = top;
    }
    let queries: Vec<EventQuery> = events
        .into_iter()
        .map(|text| EventQuery {
            text: Some(text),
            images: Vec::new(),
        })
        .collect();

    let result = search::search(
        &store,
        &ModelHttp::new(),
        &config.models,
        &queries,
        &search_cfg,
        &config.store,
    )
    .await?;
    println!("{}", serde_json::to_string_pretty(&result.paths)?);
    Ok(())
}

/// Query Hypothesis from the command line (whole-query fallback without `[models.llm]`).
async fn run_hypothesis(config: &Config, query: &str) -> anyhow::Result<()> {
    let http = ModelHttp::new();
    let hypothesis =
        hypothesize(&http, config.models.llm.as_ref(), query, &config.hypothesis).await?;
    println!("{}", serde_json::to_string_pretty(&hypothesis)?);
    Ok(())
}

/// Build all store indexes and record the parameters in the manifest.
async fn build_indexes(config: &Config, paths: &CollectionPaths) -> anyhow::Result<()> {
    let store = Store::open(&paths.lance_dir()).await?;
    store.build_indexes(&config.store).await?;
    record_step(&paths.manifest(), INDEX_STEP, json!(config.store))?;
    Ok(())
}

/// Artifact layout of `collection` under the configured artifacts root.
fn paths_for(config: &Config, collection: &str) -> CollectionPaths {
    CollectionPaths::new(config.collection_dir(collection))
}
