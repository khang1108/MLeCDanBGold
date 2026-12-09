//! `shi` command-line entry point: parses arguments, loads `shi.toml`, and
//! dispatches to subcommands. All logic lives in the library crate.

use std::path::PathBuf;

use anyhow::Context;
use clap::{Parser, Subcommand};
use shi::config::{Config, DEFAULT_CONFIG_PATH};

/// Log filter used when `RUST_LOG` is not set.
const DEFAULT_LOG_FILTER: &str = "info";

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
    /// Print the parsed configuration (debugging aid).
    Config,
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
    }
    Ok(())
}
