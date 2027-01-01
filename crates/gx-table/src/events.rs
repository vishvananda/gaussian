#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! Gaussian `FullLog` event collector and per-viewer `RedactedEvent` projector.

use gx_core::control::step as gx_step;
use gx_state::event::{Event, EventKind as K, push_ability};
use gx_state::journal::{FullLog, FullLogError, FullMark};
use gx_state::store::ObjRef;
use gx_state::store::d01_store_identity_zones::Slot;
use gx_state::zone::{self, Cause, ZoneKind as GxZone};
use gx_view::seat_view;
use magic_table_proto::{
    AttackTargetRef, CardRef, CastMethodTag, DeclaredAttackFact, DeclaredBlockFact, LossReasonTag,
    MoveReasonTag, PhaseKind, RedactedEvent, SeatId, StepKind, TargetRef, ZoneKind,
    ZonePositionRef,
};

use crate::handles::{ObjKey, ViewerStreamState};

/// Snapshot of one emitted Gaussian event with the slot state captured right
/// after the fold (so visibility is checked at event time).
#[derive(Clone, Debug)]
pub struct RecordedEvent {
    pub ev: Event,
    pub slot_a: Option<Slot>,
    pub slot_b: Option<Slot>,
    pub left_mask: u8,
}

/// Lightweight in-memory `FullLog` collecting events emitted during a transition.
#[derive(Clone, Debug, Default)]
pub struct EventCollector {
    pub rows: Vec<RecordedEvent>,
    base: u64,
    hash: u64,
}

impl EventCollector {
    /// Drains all collected events since the last drain.
    pub fn drain_rows(&mut self) -> Vec<RecordedEvent> {
        let out = core::mem::take(&mut self.rows);
        self.base = self.base.saturating_add(out.len() as u64);
        out
    }

    /// Clears pending rows without advancing external history.
    pub fn clear(&mut self) {
        self.rows.clear();
    }
}

impl FullLog for EventCollector {
    fn append(&mut self, ev: &Event) {
        self.hash = self
            .hash
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(u64::from(ev.a) ^ (u64::from(ev.b) << 16) ^ u64::from(ev.c()));
        self.rows.push(RecordedEvent {
            ev: *ev,
            slot_a: None,
            slot_b: None,
            left_mask: 0,
        });
    }

    fn folded(&mut self, ev: &Event, slots: &[Slot], left: u8) {
        let Some(last) = self.rows.last_mut() else {
            return;
        };
        last.left_mask = left;
        let slot_of = |word: u32| -> Option<Slot> {
            let idx = usize::from(ObjRef::from_u32(word).slot);
            slots.get(idx).copied()
        };
        let a_slot = if ev.event_kind() == Some(K::ZoneMove) {
            slots.get(usize::from((ev.a & 0xffff) as u16)).copied()
        } else {
            slot_of(ev.a)
        };
        last.slot_a = a_slot;
        last.slot_b = slot_of(ev.b);
    }

    fn mark(&self) -> FullMark {
        FullMark {
            ring_tail: self.base.saturating_add(self.rows.len() as u64),
            chain_hash: self.hash,
        }
    }

    fn check(&self, mark: FullMark) -> Result<(), FullLogError> {
        let tail = self.base.saturating_add(self.rows.len() as u64);
        if mark.ring_tail < self.base {
            return Err(FullLogError::Overwritten {
                mark: mark.ring_tail,
                oldest: self.base,
            });
        }
        if mark.ring_tail > tail {
            return Err(FullLogError::Ahead {
                mark: mark.ring_tail,
                tail,
            });
        }
        Ok(())
    }

    fn restore(&mut self, mark: FullMark) -> Result<(), FullLogError> {
        self.check(mark)?;
        let keep = usize::try_from(mark.ring_tail.saturating_sub(self.base)).unwrap_or(0);
        self.rows.truncate(keep);
        self.hash = mark.chain_hash;
        Ok(())
    }
}

/// Maps Gaussian step byte to `(PhaseKind, StepKind)`.
#[must_use]
pub fn map_step_phase(step_byte: u8, in_pregame: bool) -> (PhaseKind, StepKind) {
    if in_pregame {
        return (PhaseKind::Pregame, StepKind::Pregame);
    }
    let phase = match gx_step::phase_of(step_byte) {
        0 => PhaseKind::Beginning,
        1 => PhaseKind::PrecombatMain,
        2 => PhaseKind::Combat,
        3 => PhaseKind::PostcombatMain,
        _ => PhaseKind::Ending,
    };
    let step = match step_byte {
        0 => StepKind::Untap,
        1 => StepKind::Upkeep,
        2 => StepKind::Draw,
        3 => StepKind::PrecombatMain,
        4 => StepKind::BeginCombat,
        5 => StepKind::DeclareAttackers,
        6 => StepKind::DeclareBlockers,
        7 => StepKind::CombatDamage,
        8 => StepKind::EndCombat,
        9 => StepKind::PostcombatMain,
        10 => StepKind::End,
        _ => StepKind::Cleanup,
    };
    (phase, step)
}

/// Maps a Gaussian `zone::ZoneKind` to protocol `ZoneKind`.
#[must_use]
pub const fn map_zone_kind(z: GxZone) -> ZoneKind {
    match z {
        GxZone::Library => ZoneKind::Library,
        GxZone::Hand => ZoneKind::Hand,
        GxZone::Battlefield => ZoneKind::Battlefield,
        GxZone::Graveyard => ZoneKind::Graveyard,
        GxZone::Stack => ZoneKind::Stack,
        GxZone::Exile => ZoneKind::Exile,
        GxZone::Command => ZoneKind::Command,
        GxZone::Ante
        | GxZone::SubgameHeld
        | GxZone::AttractionDeck
        | GxZone::Junkyard
        | GxZone::SchemeDeck
        | GxZone::PlanarDeck
        | GxZone::ContraptionDeck
        | GxZone::Scrapheap
        | GxZone::None => ZoneKind::Sideboard,
    }
}

/// Discriminant for CR 400.7 zone-group separation in handle keys.
#[must_use]
pub const fn zone_group(z: ZoneKind) -> u8 {
    match z {
        ZoneKind::Library => 1,
        ZoneKind::Hand => 2,
        ZoneKind::Battlefield => 3,
        ZoneKind::Graveyard => 4,
        ZoneKind::Stack => 5,
        ZoneKind::Exile => 6,
        ZoneKind::Command => 7,
        ZoneKind::Sideboard => 8,
    }
}

/// Checks whether a viewer (seated or public spectator) is permitted to see `slot`'s identity.
#[must_use]
pub fn viewer_knows_slot(
    slot: &Slot,
    viewer: Option<SeatId>,
    num_seats: usize,
    left_mask: u8,
) -> bool {
    if !seat_view::live(slot, num_seats) {
        return false;
    }
    match viewer {
        Some(seat) => seat_view::sees(slot, seat.0, num_seats),
        None => {
            if matches!(
                zone::kind(slot.zone, num_seats),
                GxZone::Hand | GxZone::Library | GxZone::None
            ) {
                return false;
            }
            (0..num_seats as u8).all(|s| {
                (left_mask & (1u8 << (s & 7)) != 0) || (slot.known & (1u8 << (s & 7)) != 0)
            })
        }
    }
}

/// Translates a batch of recorded Gaussian events into redacted per-viewer protocol events.
pub fn project_events(
    rows: &[RecordedEvent],
    viewer_state: &mut ViewerStreamState,
    num_seats: usize,
    card_refs: &[CardRef],
) -> Vec<RedactedEvent> {
    let viewer = viewer_state.viewer();
    let mut out = Vec::new();
    let mut pending_attacks: Vec<DeclaredAttackFact> = Vec::new();
    let mut attack_seat: Option<SeatId> = None;
    let mut pending_blocks: Vec<DeclaredBlockFact> = Vec::new();
    let mut block_seat: Option<SeatId> = None;

    let card_for = |card_id: u16| -> Option<CardRef> {
        card_id
            .checked_sub(1)
            .and_then(|idx| card_refs.get(usize::from(idx)))
            .cloned()
    };

    for row in rows {
        let ev = &row.ev;
        let Some(kind) = ev.event_kind() else {
            continue;
        };

        if kind != K::DeclareAttacker
            && !pending_attacks.is_empty()
            && let Some(active_seat) = attack_seat.take()
        {
            out.push(RedactedEvent::AttackersDeclared {
                active_seat,
                attacks: core::mem::take(&mut pending_attacks),
            });
        }
        if kind != K::DeclareBlocker
            && !pending_blocks.is_empty()
            && let Some(defending_seat) = block_seat.take()
        {
            out.push(RedactedEvent::BlockersDeclared {
                defending_seat,
                blocks: core::mem::take(&mut pending_blocks),
            });
        }

        if kind == K::TurnBegin {
            out.push(RedactedEvent::TurnBegan {
                turn: ev.b,
                active_seat: SeatId(ev.seat()),
            });
        } else if kind == K::StepBegin {
            let (phase, step) = map_step_phase(ev.a as u8, false);
            out.push(RedactedEvent::StepChanged { phase, step });
        } else if kind == K::Shuffle {
            let seat = ev.seat();
            viewer_state.on_shuffle(seat);
            out.push(RedactedEvent::LibraryShuffled {
                owner: SeatId(seat),
            });
        } else if kind == K::Draw {
            let seat = ev.seat();
            let (to_handle, card) = if viewer == Some(SeatId(seat)) {
                if let Some(slot) = row.slot_a {
                    let slot_idx = ObjRef::from_u32(ev.a).slot;
                    let ep = viewer_state.shuffle_epoch(seat);
                    let h = viewer_state.handle_for(ObjKey {
                        slot: slot_idx,
                        incarnation: slot.incarnation,
                        zone_group: zone_group(ZoneKind::Hand),
                        shuffle_epoch: ep,
                    });
                    (Some(h), card_for(slot.card))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            out.push(RedactedEvent::ZoneMove {
                owner: SeatId(seat),
                from: ZonePositionRef {
                    zone: ZoneKind::Library,
                    position_from_top: Some(0),
                    position_from_bottom: None,
                },
                to: ZonePositionRef {
                    zone: ZoneKind::Hand,
                    position_from_top: None,
                    position_from_bottom: None,
                },
                from_handle: None,
                to_handle,
                card,
                reason: MoveReasonTag::Draw,
            });
        } else if kind == K::ZoneMove {
            let Some(slot) = row.slot_a else {
                continue;
            };
            let dst_zone_raw = (ev.c() & 0xff) as u8;
            let dst_gx = zone::kind(dst_zone_raw, num_seats);
            if dst_gx == GxZone::Library && ev.cause == Cause::Create as u8 {
                continue;
            }
            let to_zone = map_zone_kind(dst_gx);
            let owner = SeatId(slot.owner());
            let slot_idx = (ev.a & 0xffff) as u16;
            let sees = viewer_knows_slot(&slot, viewer, num_seats, row.left_mask);
            let to_visible = match to_zone {
                ZoneKind::Library => false,
                ZoneKind::Hand => viewer == Some(owner),
                ZoneKind::Battlefield
                | ZoneKind::Graveyard
                | ZoneKind::Stack
                | ZoneKind::Exile
                | ZoneKind::Command
                | ZoneKind::Sideboard => true,
            };
            let to_handle = if to_visible {
                let ep = if matches!(to_zone, ZoneKind::Hand | ZoneKind::Library) {
                    viewer_state.shuffle_epoch(owner.0)
                } else {
                    0
                };
                Some(viewer_state.handle_for(ObjKey {
                    slot: slot_idx,
                    incarnation: slot.incarnation,
                    zone_group: zone_group(to_zone),
                    shuffle_epoch: ep,
                }))
            } else {
                None
            };
            let card = if sees { card_for(slot.card) } else { None };
            let (from_zone, reason) = match ev.cause {
                c if c == Cause::Create as u8 => (ZoneKind::Sideboard, MoveReasonTag::TokenCreated),
                c if c == Cause::Play as u8 => (ZoneKind::Hand, MoveReasonTag::PlayLand),
                c if c == Cause::Destroy as u8 => (ZoneKind::Battlefield, MoveReasonTag::Destroy),
                c if c == Cause::Sacrifice as u8 => {
                    (ZoneKind::Battlefield, MoveReasonTag::Sacrifice)
                }
                c if c == Cause::Discard as u8 => (ZoneKind::Hand, MoveReasonTag::Discard),
                c if c == Cause::Exile as u8 => (ZoneKind::Battlefield, MoveReasonTag::Exile),
                c if c == Cause::Resolve as u8 => (ZoneKind::Stack, MoveReasonTag::Resolve),
                c if c == Cause::Counter as u8 => (ZoneKind::Stack, MoveReasonTag::Countered),
                c if c == Cause::Sba as u8 => {
                    (ZoneKind::Battlefield, MoveReasonTag::StateBasedAction)
                }
                c if c == Cause::Mill as u8 => (ZoneKind::Library, MoveReasonTag::Mill),
                _ => (ZoneKind::Library, MoveReasonTag::Put),
            };
            out.push(RedactedEvent::ZoneMove {
                owner,
                from: ZonePositionRef {
                    zone: from_zone,
                    position_from_top: None,
                    position_from_bottom: None,
                },
                to: ZonePositionRef {
                    zone: to_zone,
                    position_from_top: None,
                    position_from_bottom: None,
                },
                from_handle: None,
                to_handle,
                card,
                reason,
            });
        } else if kind == K::CastCommitted {
            if let Some(slot) = row.slot_a {
                let slot_idx = ObjRef::from_u32(ev.a).slot;
                let stack_handle = viewer_state.handle_for(ObjKey {
                    slot: slot_idx,
                    incarnation: slot.incarnation,
                    zone_group: zone_group(ZoneKind::Stack),
                    shuffle_epoch: 0,
                });
                let sees = viewer_knows_slot(&slot, viewer, num_seats, row.left_mask);
                let face_down = slot.status & zone::status::FACE_DOWN != 0;
                out.push(RedactedEvent::SpellCastCommitted {
                    caster: SeatId(ev.seat()),
                    stack_handle,
                    card: if sees { card_for(slot.card) } else { None },
                    face_down,
                    cast_method: CastMethodTag::Normal,
                    from_zone: ZoneKind::Hand,
                });
            }
        } else if kind == K::PushAbility {
            if let Some(slot) = row.slot_a {
                let slot_idx = ObjRef::from_u32(ev.a).slot;
                let stack_handle = viewer_state.handle_for(ObjKey {
                    slot: slot_idx,
                    incarnation: slot.incarnation,
                    zone_group: zone_group(ZoneKind::Stack),
                    shuffle_epoch: 0,
                });
                let src_handle = row.slot_b.map_or(stack_handle, |src| {
                    let src_idx = ObjRef::from_u32(ev.b).slot;
                    let z = map_zone_kind(zone::kind(src.zone, num_seats));
                    viewer_state.handle_for(ObjKey {
                        slot: src_idx,
                        incarnation: src.incarnation,
                        zone_group: zone_group(z),
                        shuffle_epoch: 0,
                    })
                });
                let is_activated = (ev.flags() & push_ability::ACTIVATED_FLAG) != 0;
                if is_activated {
                    out.push(RedactedEvent::AbilityActivatedCommitted {
                        activator: SeatId(ev.seat()),
                        stack_handle,
                        source_handle: src_handle,
                        ability_ordinal: Some(u32::from(slot.stack_ability)),
                    });
                } else {
                    out.push(RedactedEvent::AbilityTriggeredPutOnStack {
                        controller: SeatId(ev.seat()),
                        stack_handle,
                        source_handle: src_handle,
                        ability_ordinal: Some(u32::from(slot.stack_ability)),
                    });
                }
            }
        } else if kind == K::GainLife {
            let amt = ev.b as i32;
            let new_life = ev.c() as i32;
            out.push(RedactedEvent::LifeChanged {
                seat: SeatId(ev.seat()),
                delta: amt,
                new_life,
                is_damage: false,
                is_combat_damage: false,
            });
        } else if kind == K::LoseLife {
            let amt = ev.b as i32;
            let new_life = ev.c() as i32;
            out.push(RedactedEvent::LifeChanged {
                seat: SeatId(ev.seat()),
                delta: -amt,
                new_life,
                is_damage: ev.cause != 0,
                is_combat_damage: false,
            });
        } else if kind == K::Tap || kind == K::Untap {
            if let Some(slot) = row.slot_a {
                let slot_idx = ObjRef::from_u32(ev.a).slot;
                let handle = viewer_state.handle_for(ObjKey {
                    slot: slot_idx,
                    incarnation: slot.incarnation,
                    zone_group: zone_group(ZoneKind::Battlefield),
                    shuffle_epoch: 0,
                });
                out.push(RedactedEvent::PermanentTappedChanged {
                    handle,
                    tapped: kind == K::Tap,
                });
            }
        } else if kind == K::TurnFaceUp || kind == K::TurnFaceDown {
            if let Some(slot) = row.slot_a {
                let slot_idx = ObjRef::from_u32(ev.a).slot;
                let handle = viewer_state.handle_for(ObjKey {
                    slot: slot_idx,
                    incarnation: slot.incarnation,
                    zone_group: zone_group(ZoneKind::Battlefield),
                    shuffle_epoch: 0,
                });
                let sees = viewer_knows_slot(&slot, viewer, num_seats, row.left_mask);
                out.push(RedactedEvent::FaceTurned {
                    handle,
                    face_down: kind == K::TurnFaceDown,
                    card: if sees { card_for(slot.card) } else { None },
                });
            }
        } else if kind == K::DeclareAttacker {
            if let Some(slot) = row.slot_a {
                let slot_idx = ObjRef::from_u32(ev.a).slot;
                let attacker = viewer_state.handle_for(ObjKey {
                    slot: slot_idx,
                    incarnation: slot.incarnation,
                    zone_group: zone_group(ZoneKind::Battlefield),
                    shuffle_epoch: 0,
                });
                let target = if ev.b < 16 {
                    AttackTargetRef::Player {
                        seat: SeatId(ev.b as u8),
                    }
                } else if let Some(tslot) = row.slot_b {
                    let t_idx = ObjRef::from_u32(ev.b).slot;
                    let th = viewer_state.handle_for(ObjKey {
                        slot: t_idx,
                        incarnation: tslot.incarnation,
                        zone_group: zone_group(ZoneKind::Battlefield),
                        shuffle_epoch: 0,
                    });
                    AttackTargetRef::Planeswalker { handle: th }
                } else {
                    AttackTargetRef::Player {
                        seat: SeatId(ev.seat()),
                    }
                };
                attack_seat = Some(SeatId(slot.controller()));
                pending_attacks.push(DeclaredAttackFact { attacker, target });
            }
        } else if kind == K::DeclareBlocker {
            if let (Some(bslot), Some(aslot)) = (row.slot_a, row.slot_b) {
                let b_idx = ObjRef::from_u32(ev.a).slot;
                let a_idx = ObjRef::from_u32(ev.b).slot;
                let blocker = viewer_state.handle_for(ObjKey {
                    slot: b_idx,
                    incarnation: bslot.incarnation,
                    zone_group: zone_group(ZoneKind::Battlefield),
                    shuffle_epoch: 0,
                });
                let attacker = viewer_state.handle_for(ObjKey {
                    slot: a_idx,
                    incarnation: aslot.incarnation,
                    zone_group: zone_group(ZoneKind::Battlefield),
                    shuffle_epoch: 0,
                });
                block_seat = Some(SeatId(bslot.controller()));
                pending_blocks.push(DeclaredBlockFact { blocker, attacker });
            }
        } else if kind == K::DamageDealt {
            if let Some(src) = row.slot_a {
                let src_idx = ObjRef::from_u32(ev.a).slot;
                let z = map_zone_kind(zone::kind(src.zone, num_seats));
                let source_handle = viewer_state.handle_for(ObjKey {
                    slot: src_idx,
                    incarnation: src.incarnation,
                    zone_group: zone_group(z),
                    shuffle_epoch: 0,
                });
                let target = if ev.b < 16 {
                    TargetRef::Player {
                        seat: SeatId(ev.b as u8),
                    }
                } else if let Some(tslot) = row.slot_b {
                    let t_idx = ObjRef::from_u32(ev.b).slot;
                    let th = viewer_state.handle_for(ObjKey {
                        slot: t_idx,
                        incarnation: tslot.incarnation,
                        zone_group: zone_group(ZoneKind::Battlefield),
                        shuffle_epoch: 0,
                    });
                    TargetRef::Object { handle: th }
                } else {
                    continue;
                };
                out.push(RedactedEvent::DamageDealt {
                    source_handle,
                    target,
                    amount: ev.c() & 0xffff,
                    is_combat: (ev.flags() & 1) != 0,
                    deathtouch: (ev.flags() & 2) != 0,
                });
            }
        } else if kind == K::SeatLeaves {
            out.push(RedactedEvent::PlayerEliminated {
                seat: SeatId(ev.seat()),
                reason: if ev.cause == 1 {
                    LossReasonTag::Conceded
                } else {
                    LossReasonTag::LifeZero
                },
            });
        }
    }

    if !pending_attacks.is_empty()
        && let Some(active_seat) = attack_seat
    {
        out.push(RedactedEvent::AttackersDeclared {
            active_seat,
            attacks: pending_attacks,
        });
    }
    if !pending_blocks.is_empty()
        && let Some(defending_seat) = block_seat
    {
        out.push(RedactedEvent::BlockersDeclared {
            defending_seat,
            blocks: pending_blocks,
        });
    }

    out
}
