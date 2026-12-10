//! SHI: interactive multi-event video retrieval for the Video Browser Showdown.
//!
//! Offline, `ingest` turns a folder of videos into raw JSONL evidence and LanceDB
//! tables. Model inference always happens on separately hosted OpenAI-compatible
//! servers reached through `models`; `store` is the only module touching LanceDB.

pub mod api;
pub mod config;
pub mod constants;
pub mod decode;
pub mod dres;
pub mod eval;
pub mod hypothesis;
pub mod ids;
pub mod ingest;
pub mod models;
pub mod paths;
pub mod score;
pub mod search;
pub mod snapshot;
pub mod store;
pub mod trail;

#[cfg(test)]
mod test_util;
