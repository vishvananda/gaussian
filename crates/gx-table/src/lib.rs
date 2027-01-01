#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! Gaussian Host and Guest Bot adapters for `magic-table/v1`.
//!
//! - [`GxHost`]: stdio NDJSON Host engine wrapping `gx-core` + `gx-state::store::n4::Store`
//!   (2..=4 seats, standard/freeform/modern/commander) with strictly Hidden-Twin-invariant
//!   CR 400.7 per-viewer handles, CR 601.2i `in_flight` silence + `Cancel` rollback,
//!   atomic batch combat expansion, and hash-chained `StreamCursor`s.
//! - [`GxBot`]: dual-transport (`--stdio` / `--connect ws://...`) Guest Bot combining
//!   `magic-table-botkit` (`BeliefTracker`, `CastPlanCache`, `DeckPosterior`) with
//!   tactical Magic evaluation.

pub mod bot;
pub mod events;
pub mod handles;
pub mod host;
pub mod pool;
pub mod project;
pub mod prompt;
pub mod shadow;

pub use bot::{GxBot, GxBotConfig, GxBotMode};
pub use host::GxHost;
pub use pool::CardPool;
