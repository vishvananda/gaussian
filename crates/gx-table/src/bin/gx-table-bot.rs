#![forbid(unsafe_code)]
#![deny(clippy::wildcard_enum_match_arm)]

//! `gx-table-bot`: Gaussian dual-transport (`--stdio` or `--connect ws://...`)
//! Guest Bot binary for `magic-table/v1`, running `gx-server::shadow` +
//! `gx-search` PUCT tree search by default with `--mode heuristic` fallback.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use gx_table::{GxBot, GxBotConfig, GxBotMode};
use magic_table_botkit::{BotClient, RemoteJoinConfig};
use magic_table_proto::{ObservationMode, SeatRole};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ModeArg {
    Tree,
    Heuristic,
}

#[derive(Parser)]
#[command(
    name = "gx-table-bot",
    about = "Gaussian Guest Bot for magic-table/v1 (stdio NDJSON or remote WebSocket)"
)]
struct Cli {
    /// Display name announced during `hello`.
    #[arg(long, default_value = "gaussian-bot")]
    name: String,
    /// Bot policy mode (`tree` PUCT default, or fast `heuristic` fallback).
    #[arg(long, value_enum, default_value_t = ModeArg::Tree)]
    mode: ModeArg,
    /// PUCT simulations per decision (defaults to 100 without `--net`, 400 with `--net`).
    #[arg(long)]
    sims: Option<u32>,
    /// Optional `.gxn` neural network weights path.
    #[arg(long)]
    net: Option<PathBuf>,
    /// Per-decision anytime wall-clock cap in milliseconds.
    #[arg(long, default_value_t = 250)]
    deadline_ms: u64,
    /// Run over local stdio NDJSON pipes (default when `--connect` is omitted).
    #[arg(long, default_value_t = false)]
    stdio: bool,
    /// Connect to a remote `table-server` WebSocket endpoint (e.g. `ws://127.0.0.1:8080/v1/tables/{id}/ws`).
    #[arg(long)]
    connect: Option<String>,
    /// Remote table ID (required with `--connect`).
    #[arg(long)]
    table: Option<String>,
    /// Remote seat authentication token (required with `--connect`).
    #[arg(long)]
    token: Option<String>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let cfg = GxBotConfig {
        name: cli.name,
        mode: match cli.mode {
            ModeArg::Tree => GxBotMode::Tree,
            ModeArg::Heuristic => GxBotMode::Heuristic,
        },
        sims: cli.sims,
        deadline_ms: cli.deadline_ms,
        net_path: cli.net,
    };
    let bot = match GxBot::with_config(cfg) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("gx-table-bot init error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut client = BotClient::new(bot);

    if let Some(url) = cli.connect {
        let Some(table_id) = cli.table else {
            eprintln!("gx-table-bot error: --table is required with --connect");
            return ExitCode::FAILURE;
        };
        let Some(seat_token) = cli.token else {
            eprintln!("gx-table-bot error: --token is required with --connect");
            return ExitCode::FAILURE;
        };
        let rt = match tokio::runtime::Runtime::new() {
            Ok(rt) => rt,
            Err(err) => {
                eprintln!("gx-table-bot runtime error: {err}");
                return ExitCode::FAILURE;
            }
        };
        let cfg = RemoteJoinConfig {
            table_id,
            seat_token,
            role: SeatRole::Player,
            preferred_observation_mode: ObservationMode::FullEveryDecision,
        };
        match rt.block_on(client.connect_and_run(&url, cfg)) {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("gx-table-bot ws error: {err}");
                ExitCode::FAILURE
            }
        }
    } else {
        match client.run_stdio() {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("gx-table-bot stdio error: {err}");
                ExitCode::FAILURE
            }
        }
    }
}
