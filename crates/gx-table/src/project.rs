#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! Projects a Gaussian `n4::Store` + `n4::Derived` into a strictly redacted
//! `magic_table_proto::SeatObservation` for either a seated player or public
//! spectator (`viewer = None`).

use std::collections::BTreeMap;

use gx_core::control::{FrameKind, frame_at};
use gx_encode::view::{Board, Named, Object as GxObj, Place, SeatView, StackKind};
use gx_prog::subtype_kinds::ty;
use gx_state::event::EmitStore;
use gx_state::store::n4::{Derived, Store};
use gx_state::zone::{self, status};
use gx_view::derive::Buffer;
use magic_table_proto::{
    AttackTargetRef, CardRef, CastMethodTag, CharacteristicsView, DayNightState,
    InFlightAnnouncement, KeywordInstance, LkiObjectView, LossReasonTag, ManaPoolView, ObjHandle,
    PermanentView, PlayerDesignation, PlayerStatus, PlayerView, SeatId, SeatObservation,
    StackItemKind, StackItemView, TargetBinding, TargetRef, TurnHistoryFacts, ZoneKind,
    ZoneObjectView,
};

use crate::events::{map_step_phase, viewer_knows_slot, zone_group};
use crate::handles::{ObjKey, ViewerStreamState};

const TYPE_NAMES: [&str; 15] = [
    "Artifact",
    "Battle",
    "Conspiracy",
    "Creature",
    "Dungeon",
    "Enchantment",
    "Instant",
    "Kindred",
    "Land",
    "Phenomenon",
    "Plane",
    "Planeswalker",
    "Scheme",
    "Sorcery",
    "Vanguard",
];

const KEYWORD_NAMES: [&str; 53] = [
    "flying",
    "reach",
    "first_strike",
    "double_strike",
    "deathtouch",
    "lifelink",
    "trample",
    "vigilance",
    "haste",
    "menace",
    "defender",
    "indestructible",
    "hexproof",
    "shroud",
    "flash",
    "infect",
    "wither",
    "ward",
    "protection",
    "landwalk",
    "fear",
    "intimidate",
    "shadow",
    "horsemanship",
    "skulk",
    "flanking",
    "banding",
    "hexproof_from",
    "toxic",
    "split_second",
    "phasing",
    "decayed",
    "changeling",
    "devoid",
    "prowess",
    "exalted",
    "morph",
    "disguise",
    "kicker",
    "convoke",
    "affinity",
    "suspend",
    "cumulative_upkeep",
    "unearth",
    "madness",
    "foretell",
    "cascade",
    "flashback",
    "storm",
    "delve",
    "escape",
    "plot",
    "saddle",
];

const COLOR_SYMBOLS: [&str; 5] = ["W", "U", "B", "R", "G"];

/// Projects the current store into a `SeatObservation` and records visible
/// `(slot -> ObjHandle)` mappings into `viewer_state`.
#[expect(
    clippy::too_many_arguments,
    reason = "projection needs store, derived, metadata, viewer state, and announcement context"
)]
pub fn project_observation(
    store: &Store,
    derived: &Derived,
    chars_valid: bool,
    num_seats: u8,
    starting_life: i32,
    card_refs: &[CardRef],
    viewer_state: &mut ViewerStreamState,
    in_flight: Option<InFlightAnnouncement>,
) -> SeatObservation {
    let viewer = viewer_state.viewer();
    let seat_for_view = viewer.map_or(0u8, |s| s.0);
    let regions = store.regions_ref();
    let left_mask = zone::left_seats(&regions.header.seat_fields);
    let board = Board::from_ref(store, chars_valid.then(|| derived.view()));
    let sv = SeatView::new(board, seat_for_view);

    let in_pregame = is_pregame(regions.frames, regions.control.used);
    let (phase, step) = map_step_phase(sv.step(), in_pregame);
    let turn = if in_pregame { 0 } else { sv.turn() };
    let active_seat = if in_pregame {
        SeatId(0)
    } else {
        SeatId(sv.abs(sv.active()))
    };
    let priority_seat = if in_pregame {
        None
    } else {
        Some(SeatId(sv.abs(sv.priority())))
    };

    // Map SeatView listed positions `at` to strictly Hidden-Twin-invariant handles.
    let mut at_to_handle: BTreeMap<u16, ObjHandle> = BTreeMap::new();
    let mut raw_objs: Vec<(GxObj, gx_encode::view::ObjectExtra, u16, ObjHandle)> = Vec::new();
    sv.for_each_object_full(|obj, extra| {
        // For spectator (`viewer == None`), NEVER allocate handles for seat 0's hand!
        if viewer.is_none() && obj.place == Place::Hand {
            return;
        }
        let Some(slot_idx) = slot_for_listed(
            regions,
            seat_for_view,
            obj.place,
            obj.zone_seat,
            obj.at,
            &sv,
        ) else {
            return;
        };
        let Some(raw_slot) = regions.slots.get(usize::from(slot_idx)) else {
            return;
        };
        let z = place_to_zone(obj.place);
        let owner_abs = sv.abs(obj.owner);
        let ep = if matches!(z, ZoneKind::Hand | ZoneKind::Library) {
            viewer_state.shuffle_epoch(owner_abs)
        } else {
            0
        };
        let h = viewer_state.handle_for(ObjKey {
            slot: slot_idx,
            incarnation: raw_slot.incarnation,
            zone_group: zone_group(z),
            shuffle_epoch: ep,
        });
        at_to_handle.insert(obj.at, h);
        raw_objs.push((obj, extra, slot_idx, h));
    });

    // Combat relations & stack target bindings.
    let mut attacks_by_at: BTreeMap<u16, AttackTargetRef> = BTreeMap::new();
    for a in sv.attacks() {
        let tgt = match a.target {
            Named::Seat(rel) => AttackTargetRef::Player {
                seat: SeatId(sv.abs(rel)),
            },
            Named::Object(at) => match at_to_handle.get(&at).copied() {
                Some(handle) => AttackTargetRef::Planeswalker { handle },
                None => continue,
            },
            Named::None | Named::Unlisted | Named::Card { .. } | Named::NameRange { .. } => {
                continue;
            }
        };
        attacks_by_at.insert(a.attacker, tgt);
    }

    let mut blocking_by_at: BTreeMap<u16, Vec<ObjHandle>> = BTreeMap::new();
    let mut blocked_by_at: BTreeMap<u16, Vec<ObjHandle>> = BTreeMap::new();
    for b in sv.blocks() {
        if let (Some(&bh), Some(&ah)) =
            (at_to_handle.get(&b.blocker), at_to_handle.get(&b.attacker))
        {
            blocking_by_at.entry(b.blocker).or_default().push(ah);
            blocked_by_at.entry(b.attacker).or_default().push(bh);
        }
    }

    let mut targets_by_src: BTreeMap<u16, Vec<TargetBinding>> = BTreeMap::new();
    for st in sv.stack_targets() {
        let target = match st.target {
            Named::Seat(rel) => TargetRef::Player {
                seat: SeatId(sv.abs(rel)),
            },
            Named::Object(at) => match at_to_handle.get(&at).copied() {
                Some(handle) => TargetRef::Object { handle },
                None => continue,
            },
            Named::None | Named::Unlisted | Named::Card { .. } | Named::NameRange { .. } => {
                continue;
            }
        };
        let entry = targets_by_src.entry(st.source).or_default();
        let slot_id = entry.len() as u16;
        entry.push(TargetBinding { slot_id, target });
    }

    let card_for = |card_id: u16| -> Option<CardRef> {
        card_id
            .checked_sub(1)
            .and_then(|idx| card_refs.get(usize::from(idx)))
            .cloned()
    };

    let mut players: Vec<PlayerView> = (0..num_seats)
        .map(|s| {
            let rel = sv.rel(s);
            let f = sv.seat_facts(rel);
            let th = sv.turn_history(rel);
            let mut counters = BTreeMap::new();
            if f.poison > 0 {
                counters.insert("poison".to_owned(), u32::from(f.poison));
            }
            if f.energy > 0 {
                counters.insert("energy".to_owned(), u32::from(f.energy));
            }
            if f.rad > 0 {
                counters.insert("rad".to_owned(), u32::from(f.rad));
            }
            let mut designations = Vec::new();
            if f.designations & 1 != 0 {
                designations.push(PlayerDesignation::Monarch);
            }
            if f.designations & 2 != 0 {
                designations.push(PlayerDesignation::Initiative);
            }
            if f.designations & 4 != 0 {
                designations.push(PlayerDesignation::CitysBlessing);
            }
            let status = if f.left {
                PlayerStatus::Lost {
                    reason: LossReasonTag::LifeZero,
                }
            } else {
                PlayerStatus::Active
            };
            let hand = if viewer == Some(SeatId(s)) {
                Some(Vec::new())
            } else {
                None
            };
            PlayerView {
                seat: SeatId(s),
                status,
                controlled_by: SeatId(s),
                life: f.life,
                starting_life,
                counters,
                designations,
                mana_pool: ManaPoolView {
                    white: u32::from(f.mana[0]),
                    blue: u32::from(f.mana[1]),
                    black: u32::from(f.mana[2]),
                    red: u32::from(f.mana[3]),
                    green: u32::from(f.mana[4]),
                    colorless: u32::from(f.mana[5]),
                    restricted_units: Vec::new(),
                },
                hand_count: u32::from(f.hand),
                library_count: u32::from(f.library),
                sideboard_count: 0,
                hand,
                known_hand_cards: Vec::new(),
                known_library: Vec::new(),
                battlefield: Vec::new(),
                graveyard: Vec::new(),
                exile: Vec::new(),
                command: Vec::new(),
                commander_damage_taken: BTreeMap::new(),
                turn_history: TurnHistoryFacts {
                    lands_played: u32::from(f.lands_played),
                    land_play_limit: 1,
                    cards_drawn: u32::from(th.draws),
                    spells_cast: u32::from(th.casts),
                    noncreature_spells_cast: 0,
                    creatures_died: u32::from(th.creatures_died),
                    nonland_permanents_entered: u32::from(th.nonland_entered),
                    life_gained: u32::from(th.life_gained),
                    life_lost: u32::from(th.life_lost),
                    combat_damage_taken: 0,
                    total_damage_taken: u32::from(th.damage_taken),
                    attackers_declared_count: 0,
                    descended: false,
                    committed_crime: false,
                },
            }
        })
        .collect();

    let mut stack: Vec<StackItemView> = Vec::new();
    let mut lki_objects: Vec<LkiObjectView> = Vec::new();

    for (obj, extra, slot_idx, handle) in &raw_objs {
        let Some(raw_slot) = regions.slots.get(usize::from(*slot_idx)) else {
            continue;
        };
        let owner = SeatId(sv.abs(obj.owner));
        let controller = SeatId(sv.abs(obj.controller));
        let face_down = obj.status & status::FACE_DOWN != 0;
        let viewer_sees = viewer_knows_slot(raw_slot, viewer, usize::from(num_seats), left_mask);
        let card = if viewer_sees && obj.card != 0 {
            card_for(obj.card)
        } else {
            None
        };

        let mut counters = BTreeMap::new();
        for &(ck, cnt) in &obj.counters {
            if ck != 0 && cnt != 0 {
                counters.insert(counter_name(ck), cnt);
            }
        }
        if obj.more_counters {
            sv.spill_counters(obj.at, |ck, cnt| {
                if ck != 0 && cnt != 0 {
                    counters.insert(counter_name(ck), cnt);
                }
            });
        }

        match obj.place {
            Place::Hand => {
                if let Some(p) = players.get_mut(usize::from(owner.0))
                    && let Some(hand) = p.hand.as_mut()
                {
                    hand.push(ZoneObjectView {
                        handle: *handle,
                        owner,
                        card,
                        face_down,
                        counters,
                        play_permissions: Vec::new(),
                        commander_cast_count: None,
                    });
                }
            }
            Place::Battlefield => {
                let derived_chars = decode_characteristics(obj);
                let attached_to = obj
                    .attached
                    .and_then(|at| at_to_handle.get(&at).copied())
                    .map(|h| TargetRef::Object { handle: h });
                let attacking = attacks_by_at.get(&obj.at).copied();
                let blocked_by = blocked_by_at.get(&obj.at).cloned().unwrap_or_default();
                let blocking = blocking_by_at.get(&obj.at).cloned().unwrap_or_default();
                let perm = PermanentView {
                    handle: *handle,
                    owner,
                    controller,
                    controlled_since_turn: 0,
                    card,
                    copiable_card: if extra.copy_card != 0 && viewer_sees {
                        card_for(extra.copy_card)
                    } else {
                        None
                    },
                    derived: derived_chars,
                    counters,
                    modifiers_summary: Vec::new(),
                    attached_to,
                    paired_with: None,
                    linked_objects: Vec::new(),
                    chosen_values: Vec::new(),
                    attacking,
                    became_blocked: !blocked_by.is_empty(),
                    blocked_by,
                    blocking,
                    dealt_first_strike_damage: false,
                    band_id: None,
                    tapped: obj.status & status::TAPPED != 0,
                    summoning_sick: obj.status & status::SICK != 0,
                    face_down,
                    is_token: obj.status & status::TOKEN != 0,
                    is_copy: obj.status & status::COPY != 0,
                    phased_out: obj.status & status::PHASED_OUT != 0,
                    transformed: obj.status & status::TRANSFORMED != 0,
                    flipped: obj.status & status::FLIPPED != 0,
                    damage_marked: u32::from(obj.damage),
                    deathtouch_damage_marked: obj.status & status::DEATHTOUCHED != 0,
                };
                if let Some(p) = players.get_mut(usize::from(controller.0)) {
                    p.battlefield.push(perm);
                }
            }
            Place::Graveyard => {
                if let Some(p) = players.get_mut(usize::from(owner.0)) {
                    p.graveyard.push(ZoneObjectView {
                        handle: *handle,
                        owner,
                        card,
                        face_down,
                        counters,
                        play_permissions: Vec::new(),
                        commander_cast_count: None,
                    });
                }
            }
            Place::Exile => {
                if let Some(p) = players.get_mut(usize::from(owner.0)) {
                    p.exile.push(ZoneObjectView {
                        handle: *handle,
                        owner,
                        card,
                        face_down,
                        counters,
                        play_permissions: Vec::new(),
                        commander_cast_count: None,
                    });
                }
            }
            Place::Command => {
                if let Some(p) = players.get_mut(usize::from(owner.0)) {
                    p.command.push(ZoneObjectView {
                        handle: *handle,
                        owner,
                        card,
                        face_down,
                        counters,
                        play_permissions: Vec::new(),
                        commander_cast_count: if obj.commander { Some(0) } else { None },
                    });
                }
            }
            Place::Stack => {
                let kind = match extra.stack_kind {
                    StackKind::Activated => StackItemKind::ActivatedAbility,
                    StackKind::Triggered => StackItemKind::TriggeredAbility,
                    StackKind::Spell | StackKind::None => StackItemKind::Spell,
                };
                let mut source_handle = extra
                    .stack_source
                    .and_then(|at| at_to_handle.get(&at).copied());
                if source_handle.is_none()
                    && kind != StackItemKind::Spell
                    && let Some(dep) = sv.departed_source(obj.at)
                {
                    let lki_h = viewer_state.handle_for(ObjKey {
                        slot: *slot_idx,
                        incarnation: raw_slot.incarnation.wrapping_add(0x8000),
                        zone_group: 99,
                        shuffle_epoch: 0,
                    });
                    source_handle = Some(lki_h);
                    lki_objects.push(LkiObjectView {
                        handle: lki_h,
                        last_zone: ZoneKind::Battlefield,
                        owner: SeatId(dep.owner),
                        controller: SeatId(dep.controller),
                        card: card_for(dep.card),
                        derived: CharacteristicsView::default(),
                        counters: BTreeMap::new(),
                    });
                }
                let targets = targets_by_src.get(&obj.at).cloned().unwrap_or_default();
                stack.push(StackItemView {
                    handle: *handle,
                    position_from_top: 0,
                    position_from_bottom: 0,
                    kind,
                    controller,
                    owner,
                    card,
                    source_handle,
                    ability_ordinal: if kind == StackItemKind::Spell {
                        None
                    } else {
                        Some(u32::from(extra.stack_ability))
                    },
                    ability_text: None,
                    cast_method: if kind == StackItemKind::Spell {
                        Some(CastMethodTag::Normal)
                    } else {
                        None
                    },
                    modes_chosen: Vec::new(),
                    x_value: if extra.cast_x > 0 {
                        Some(u32::from(extra.cast_x))
                    } else {
                        None
                    },
                    targets,
                    divisions: Vec::new(),
                    paid_choices: Vec::new(),
                });
            }
            Place::Library => {}
        }
    }

    // Ensure stack indices are populated TOP-FIRST (Gaussian stores stack top-first).
    let stack_len = stack.len();
    for (idx, item) in stack.iter_mut().enumerate() {
        item.position_from_top = idx as u32;
        item.position_from_bottom = (stack_len.saturating_sub(1 + idx)) as u32;
    }

    // Graveyard is bottom-to-top in magic-table/v1; Gaussian segments are top-first.
    for player in &mut players {
        player.graveyard.reverse();
    }

    SeatObservation {
        viewer,
        turn,
        active_seat,
        priority_seat,
        phase,
        step,
        passed_priority_seats: Vec::new(),
        day_night: DayNightState::Neither,
        extra_turns_queued: Vec::new(),
        in_flight,
        players,
        stack,
        lki_objects,
        global_effects: Vec::new(),
        extensions: BTreeMap::new(),
    }
}

fn is_pregame(frames: &[u8], used: u16) -> bool {
    let Some(root) = frame_at(frames, used, 0) else {
        return true;
    };
    root.kind == FrameKind::Game && root.pc != gx_core::control::game::pc::PLAYING
}

fn place_to_zone(place: Place) -> ZoneKind {
    match place {
        Place::Battlefield => ZoneKind::Battlefield,
        Place::Stack => ZoneKind::Stack,
        Place::Exile => ZoneKind::Exile,
        Place::Command => ZoneKind::Command,
        Place::Graveyard => ZoneKind::Graveyard,
        Place::Hand => ZoneKind::Hand,
        Place::Library => ZoneKind::Library,
    }
}

fn slot_for_listed(
    regions: gx_state::event::RegionsRef<'_>,
    viewer_seat: u8,
    place: Place,
    zone_seat: Option<u8>,
    at: u16,
    sv: &SeatView<'_>,
) -> Option<u16> {
    let n = regions.n;
    // Recompute listed-zone offset directly from Gaussian's deterministic zone listing order:
    // Battlefield, Stack, Exile, Command, Graveyards(0..n in rel order), Viewer Hand.
    let mut cursor = 0u16;
    let listed_zones: Vec<(Place, Option<u8>, u8)> = {
        let mut v = vec![
            (Place::Battlefield, None, zone::battlefield(n)),
            (Place::Stack, None, zone::stack(n)),
            (Place::Exile, None, zone::exile(n)),
            (Place::Command, None, zone::command(n)),
        ];
        for rel in 0..n as u8 {
            let abs = sv.abs(rel);
            v.push((
                Place::Graveyard,
                Some(rel),
                zone::graveyard(usize::from(abs)),
            ));
        }
        v.push((Place::Hand, Some(0), zone::hand(usize::from(viewer_seat))));
        v
    };
    for (p, zs, zid) in listed_zones {
        let seg = zone::segment(regions.order, regions.zones, regions.index, zid);
        let len = seg.len() as u16;
        if p == place && zs == zone_seat && at >= cursor && at < cursor.saturating_add(len) {
            return seg.get(usize::from(at - cursor)).copied();
        }
        cursor = cursor.saturating_add(len);
    }
    None
}

fn decode_type_bits(bits: u16) -> Vec<String> {
    TYPE_NAMES
        .iter()
        .enumerate()
        .filter(|&(bit, _)| bits & (1u16 << bit) != 0)
        .map(|(_, name)| (*name).to_owned())
        .collect()
}

fn decode_color_bits(bits: u8) -> Vec<String> {
    COLOR_SYMBOLS
        .iter()
        .enumerate()
        .filter(|&(bit, _)| bits & (1u8 << bit) != 0)
        .map(|(_, sym)| (*sym).to_owned())
        .collect()
}

fn decode_characteristics(obj: &GxObj) -> CharacteristicsView {
    let types = decode_type_bits(obj.types);
    let colors = decode_color_bits(obj.colours);
    let keywords: Vec<KeywordInstance> = KEYWORD_NAMES
        .iter()
        .enumerate()
        .filter(|&(bit, _)| bit < 64 && (obj.keywords & (1u64 << bit)) != 0)
        .map(|(_, name)| KeywordInstance::Simple {
            name: (*name).to_owned(),
        })
        .collect();
    let is_creature = obj.types & ty::CREATURE != 0;
    CharacteristicsView {
        supertypes: Vec::new(),
        types,
        subtypes: Vec::new(),
        colors,
        mana_cost: None,
        mana_value: u32::from(obj.mana_value),
        power: is_creature.then_some(i32::from(obj.power)),
        toughness: is_creature.then_some(i32::from(obj.toughness)),
        loyalty: None,
        defense: None,
        keywords,
    }
}

fn counter_name(kind: u8) -> String {
    match kind {
        1 => "+1/+1".to_owned(),
        2 => "-1/-1".to_owned(),
        3 => "loyalty".to_owned(),
        4 => "charge".to_owned(),
        5 => "time".to_owned(),
        6 => "oil".to_owned(),
        7 => "stun".to_owned(),
        8 => "defense".to_owned(),
        other => format!("counter_{other}"),
    }
}
