#![forbid(unsafe_code)]
#![deny(clippy::wildcard_enum_match_arm)]

//! `gx-table-host`: Gaussian stdio NDJSON Host engine for `magic-table/v1`.

use std::process::ExitCode;

use gx_table::GxHost;

fn main() -> ExitCode {
    let mut host = match GxHost::new() {
        Ok(h) => h,
        Err(err) => {
            eprintln!("gx-table-host init error: {err}");
            return ExitCode::FAILURE;
        }
    };
    match host.serve_stdio() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("gx-table-host runtime error: {err}");
            ExitCode::FAILURE
        }
    }
}
