//! `shi` command-line entry point: parses arguments, loads `shi.toml`, and
//! dispatches to offline ingestion, search, query hypothesis and the HTTP API.

use std::path::{Path, PathBuf};

use anyhow::Context;
use clap::{Parser, Subcommand};
use serde_json::json;
use shi::config::{Config, DEFAULT_CONFIG_PATH};
use shi::eval::{
    self, EvalReport, EventSource, DEFAULT_EVAL_KS, DEFAULT_EVAL_TOLERANCE_MS, EVAL_DIR,
};
use shi::hypothesis::hypothesize;
use shi::ingest::{self, manifest::record_step};
use shi::models::http::ModelHttp;
use shi::paths::CollectionPaths;
use shi::search::{self, EventQuery};
use shi::store::Store;

/// Log filter used when `RUST_LOG` is not set: our info logs, but only
/// warnings from lance, whose per-dataset info lines drown everything else.
const DEFAULT_LOG_FILTER: &str = "info,lance=warn,lancedb=warn";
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
    /// Measure PROPOSED retrieval metrics on a ground-truth test set.
    Eval {
        #[arg(long)]
        collection: String,
        #[arg(long)]
        test_set: PathBuf,
        #[arg(long, default_value = "given")]
        events: EventSource,
        #[arg(long, default_value_t = DEFAULT_EVAL_TOLERANCE_MS, value_parser = clap::value_parser!(i64).range(0..))]
        tolerance_ms: i64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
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
        // Logs go to stderr so `shi search` / `hypothesis` JSON on stdout can be piped.
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let config =
        Config::load(&cli.config).with_context(|| format!("loading {}", cli.config.display()))?;

    match cli.command {
        Command::Eval {
            collection,
            test_set,
            events,
            tolerance_ms,
            out,
        } => {
            run_eval(&config, &collection, &test_set, events, tolerance_ms, out).await?;
        }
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

/// Run sequential evaluation and persist a reproducible report.
async fn run_eval(
    config: &Config,
    collection: &str,
    test_set: &Path,
    events: EventSource,
    tolerance_ms: i64,
    out: Option<PathBuf>,
) -> anyhow::Result<()> {
    let set = eval::load_test_set(test_set)?;
    let store = Store::open(&paths_for(config, collection).lance_dir()).await?;
    let queries = eval::run(
        &store,
        &ModelHttp::new(),
        config,
        &set,
        events,
        tolerance_ms,
    )
    .await;
    let skipped = set
        .cases
        .iter()
        .filter(|c| c.kind != eval::KIS_KIND)
        .count();
    let summary = eval::summarize(&queries, skipped, DEFAULT_EVAL_KS);
    let mut search_config = config.search.clone();
    search_config.decode.top_paths = search_config
        .decode
        .top_paths
        .max(DEFAULT_EVAL_KS.iter().copied().max().unwrap_or(1));
    let report = EvalReport {
        schema: eval::REPORT_SCHEMA,
        metric_status: "PROPOSED",
        test_set: test_set.display().to_string(),
        split: set.split,
        source_sha256: set.source_sha256,
        collection: collection.into(),
        event_source: events.to_string(),
        tolerance_ms,
        ks: DEFAULT_EVAL_KS.to_vec(),
        revision: eval::git_revision(),
        search_config,
        summary,
        queries,
    };
    let out = out.unwrap_or_else(|| {
        config
            .collection_dir(collection)
            .join(EVAL_DIR)
            .join(format!(
                "{}-{events}.json",
                test_set.file_stem().unwrap_or_default().to_string_lossy()
            ))
    });
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&out, serde_json::to_vec_pretty(&report)?)?;
    let summary = &report.summary;
    println!(
        "evaluated {}/{} KIS ({} failed, {} skipped)",
        summary.evaluated,
        summary.evaluated + summary.failed,
        summary.failed,
        summary.skipped_non_kis
    );
    println!("k   video_recall  timestamp_hits");
    for row in &summary.at_k {
        println!(
            "{:<3} {}/{}           {}/{}",
            row.k, row.video_recall, summary.evaluated, row.timestamp_hits, summary.evaluated
        );
    }
    println!("{}", out.display());
    Ok(())
}
