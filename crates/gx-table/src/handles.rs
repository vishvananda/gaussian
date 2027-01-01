#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! Strictly Hidden-Twin-invariant per-viewer CR 400.7 opaque handle allocation
//! and hash-chained `StreamCursor` bookkeeping.
//!
//! Handles are allocated sequentially ONLY in visible encounter order keyed by
//! `(slot, incarnation, zone_group, shuffle_epoch)` with a fixed viewer-scoped
//! salt (NEVER `host_seed`, NEVER raw engine `slot` values). This ensures:
//! 1. Hidden-Twin Permutation Invariance: permuting hidden opponent decks,
//!    unknown library orders, or `host_seed` produces byte-identical handles
//!    for all visible objects.
//! 2. CR 400.7 Lifecycle Integrity: zone transitions bump `incarnation` (and/or
//!    change `zone_group`) and shuffles bump `shuffle_epoch`, guaranteeing
//!    strictly distinct handles across every zone move and post-shuffle draw.

use std::collections::BTreeMap;

use magic_table_botkit::belief::GENESIS_CURSOR_DIGEST;
use magic_table_proto::{ObjHandle, RedactedEvent, SeatId, StreamCursor, compute_cursor_digest};

const HANDLE_SALT: u64 = 0x4758_5441_424c_4501;

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Internal CR 400.7 identity key inside one Gaussian store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ObjKey {
    pub slot: u16,
    pub incarnation: u16,
    pub zone_group: u8,
    pub shuffle_epoch: u32,
}

/// Per-viewer sequential opaque handle table and cursor state.
#[derive(Clone, Debug)]
pub struct ViewerStreamState {
    viewer: Option<SeatId>,
    next_seq_id: u64,
    key_to_handle: BTreeMap<ObjKey, ObjHandle>,
    handle_to_slot: BTreeMap<ObjHandle, u16>,
    shuffle_epochs: [u32; 8],
    cursor_seq: u64,
    cursor_digest: String,
}

impl ViewerStreamState {
    /// Creates a fresh viewer state initialized at `genesis`.
    #[must_use]
    pub fn new(viewer: Option<SeatId>) -> Self {
        Self {
            viewer,
            next_seq_id: 1,
            key_to_handle: BTreeMap::new(),
            handle_to_slot: BTreeMap::new(),
            shuffle_epochs: [0; 8],
            cursor_seq: 0,
            cursor_digest: GENESIS_CURSOR_DIGEST.to_owned(),
        }
    }

    /// Viewer identity (`Some(seat)` or `None` for public spectator).
    #[must_use]
    pub const fn viewer(&self) -> Option<SeatId> {
        self.viewer
    }

    /// Bumps the hidden-zone shuffle epoch for `seat`.
    pub fn on_shuffle(&mut self, seat: u8) {
        if let Some(ep) = self.shuffle_epochs.get_mut(usize::from(seat)) {
            *ep = ep.wrapping_add(1);
        }
    }

    /// Current shuffle epoch for `seat`.
    #[must_use]
    pub fn shuffle_epoch(&self, seat: u8) -> u32 {
        self.shuffle_epochs
            .get(usize::from(seat))
            .copied()
            .unwrap_or(0)
    }

    /// Returns an existing handle or mints a fresh sequential handle for `key`.
    pub fn handle_for(&mut self, key: ObjKey) -> ObjHandle {
        if let Some(&existing) = self.key_to_handle.get(&key) {
            return existing;
        }
        let ord = self.next_seq_id;
        self.next_seq_id = self.next_seq_id.saturating_add(1);
        let viewer_tag = self.viewer.map_or(0xffu64, |s| u64::from(s.0));
        let raw =
            splitmix64(HANDLE_SALT ^ (viewer_tag << 48) ^ ord.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let handle = ObjHandle::from_raw(if raw == 0 { 1 } else { raw });
        self.key_to_handle.insert(key, handle);
        self.handle_to_slot.insert(handle, key.slot);
        handle
    }

    /// Looks up an existing handle without minting a new one.
    #[must_use]
    pub fn existing_handle(&self, key: ObjKey) -> Option<ObjHandle> {
        self.key_to_handle.get(&key).copied()
    }

    /// Resolves a wire `ObjHandle` back to its last known store slot.
    #[must_use]
    pub fn slot_for_handle(&self, handle: ObjHandle) -> Option<u16> {
        self.handle_to_slot.get(&handle).copied()
    }

    /// Current cursor snapshot without advancing.
    #[must_use]
    pub fn current_cursor(&self) -> StreamCursor {
        StreamCursor {
            viewer: self.viewer,
            prev_seq: self.cursor_seq,
            seq: self.cursor_seq,
            digest: self.cursor_digest.clone(),
        }
    }

    /// Advances the hash-chained cursor over `events` (always advances on `is_initial`
    /// or non-empty `events`; otherwise returns the unchanged cursor).
    pub fn advance_cursor(&mut self, events: &[RedactedEvent], is_initial: bool) -> StreamCursor {
        if !is_initial && events.is_empty() {
            return self.current_cursor();
        }
        let prev_seq = self.cursor_seq;
        let next_seq = prev_seq.saturating_add(events.len() as u64);
        let next_digest = compute_cursor_digest(&self.cursor_digest, self.viewer, next_seq, events)
            .unwrap_or_else(|_| self.cursor_digest.clone());
        self.cursor_seq = next_seq;
        self.cursor_digest = next_digest.clone();
        StreamCursor {
            viewer: self.viewer,
            prev_seq,
            seq: next_seq,
            digest: next_digest,
        }
    }
}
