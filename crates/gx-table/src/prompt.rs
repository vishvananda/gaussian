#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! Translates Gaussian `Decision` + legal action codes into typed
//! `magic_table_proto::DecisionPrompt` payloads and maps submitted
//! `DecisionAnswer`s back to Gaussian code indices.

use std::collections::BTreeMap;

use gx_core::control::{Decision, DecisionKind as DK, FrameKind, Topic, cast, frame_at};
use gx_core::legal::operand::{self, Action};
use gx_core::legal::{class, class_of};
use gx_encode::view::{Board, Named, Pending, Place, SeatView};
use gx_state::event::EmitStore;
use gx_state::store::n4::{Derived, Store};
use gx_state::zone;
use gx_view::ce::part::Program;
use gx_view::derive::Buffer;
use magic_table_proto::{
    ActionCode, ActionOption, AttackTargetOption, AttackTargetRef, AttackerConstraint,
    AttackerSpec, BlockerSpec, CandidateSemantic, CardRef, ChoiceId, DecisionPrompt,
    DecisionPurpose, InteractionId, ManaSourceOption, NumberVarSpec, ObjHandle, ObjectOption,
    OrderConvention, OrderItem, PromptSlotKind, PromptSpec, SeatId, SelectionConstraint,
    TargetOption, TargetRef, TargetSlotSpec, ZoneKind,
};

use crate::events::zone_group;
use crate::handles::{ObjKey, ViewerStreamState};

/// Translation table pairing the active wire prompt with Gaussian legal code indices.
#[derive(Clone, Debug)]
pub struct ActivePromptMapping {
    pub prompt: DecisionPrompt,
    pub decision: Decision,
    pub raw_codes: Vec<u32>,
    pub kind: MappingKind,
}

/// Canonical sortable key for an `(attacker, AttackTargetRef)` pair.
#[must_use]
pub const fn attack_target_key(
    attacker: ObjHandle,
    target: AttackTargetRef,
) -> (ObjHandle, u8, u64) {
    match target {
        AttackTargetRef::Player { seat } => (attacker, 0, seat.0 as u64),
        AttackTargetRef::Planeswalker { handle } => (attacker, 1, handle.raw()),
        AttackTargetRef::Battle { handle } => (attacker, 2, handle.raw()),
    }
}

/// How a wire `AnswerSpec` resolves back to one or more Gaussian code applications.
#[derive(Clone, Debug)]
pub enum MappingKind {
    /// Single discrete choice (`ChoiceId -> code index`).
    SingleChoice(BTreeMap<ChoiceId, u16>),
    /// Single-slot target selection (`ChoiceId -> code index`, plus optional DONE code index).
    TargetChoice {
        by_choice: BTreeMap<ChoiceId, u16>,
        done_idx: Option<u16>,
    },
    /// Number selection (`value -> code index`).
    NumberChoice(BTreeMap<i32, u16>),
    /// Object selection (`ChoiceId -> code index`, plus optional DONE code index).
    ObjectChoice {
        by_choice: BTreeMap<ChoiceId, u16>,
        done_idx: Option<u16>,
    },
    /// Atomic batch attackers: maps `attack_target_key(attacker, target) -> raw action code` + `done_code`.
    BatchAttackers {
        pair_to_code: BTreeMap<(ObjHandle, u8, u64), u32>,
        done_code: u32,
    },
    /// Atomic batch blockers: maps `(blocker_handle, attacker_handle) -> raw action code` + `done_code`.
    BatchBlockers {
        pair_to_code: BTreeMap<(ObjHandle, ObjHandle), u32>,
        done_code: u32,
    },
    /// Trigger/object order (`ChoiceId -> code index`).
    OrderChoice(BTreeMap<ChoiceId, u16>),
    /// Mana payment window (`(source_handle, ability_ordinal) -> code index`, plus `done_idx`).
    ManaChoice {
        by_source: BTreeMap<(ObjHandle, u32), u16>,
        by_choice: BTreeMap<ChoiceId, u16>,
        done_idx: Option<u16>,
    },
}

/// Returns true iff Gaussian is currently mid-announcement inside an uncommitted
/// `Cast` or `Activate` frame (CR 601.2a-h).
#[must_use]
pub fn is_in_flight_announcement(store: &Store, decision: &Decision) -> bool {
    if decision.kind == DK::Priority || decision.kind == DK::Mulligan {
        return false;
    }
    let regions = store.regions_ref();
    let Some(f) = frame_at(regions.frames, regions.control.used, decision.frame) else {
        return false;
    };
    matches!(f.kind, FrameKind::Cast | FrameKind::Activate)
}

/// Builds a `DecisionPrompt` and its reverse `ActivePromptMapping` for the
/// current Gaussian `Decision`.
#[expect(
    clippy::too_many_arguments,
    reason = "prompt builder requires store, derived, program, card metadata, viewer handles, and fence IDs"
)]
pub fn build_prompt(
    store: &mut Store,
    derived: &Derived,
    chars_valid: bool,
    prog: &dyn Program,
    card_refs: &[CardRef],
    decision: Decision,
    codes: &[u32],
    decision_seq: u64,
    can_cancel: bool,
    viewer_state: &mut ViewerStreamState,
) -> ActivePromptMapping {
    let answerer = SeatId(decision.answerer);
    let interaction_id = InteractionId(format!("gx-d{decision_seq}-t{}", decision.tag));

    let asked = if decision.topic == Topic::Announce {
        cast::asked(store, prog, decision.frame)
    } else {
        None
    };

    let regions = store.regions_ref();
    let board = Board::from_ref(&*store, chars_valid.then(|| derived.view()));
    let sv = SeatView::new(board, decision.answerer);
    let pending = Pending::of(&decision, codes)
        .with_names(prog.choosable_names())
        .with_name_count(prog.name_count());

    let mut at_to_info: BTreeMap<u16, (ObjHandle, Option<CardRef>, ZoneKind)> = BTreeMap::new();
    sv.for_each_object_full(|obj, _extra| {
        let Some(slot_idx) = slot_for_listed_seat(
            regions,
            decision.answerer,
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
        let z = match obj.place {
            Place::Battlefield => ZoneKind::Battlefield,
            Place::Stack => ZoneKind::Stack,
            Place::Exile => ZoneKind::Exile,
            Place::Command => ZoneKind::Command,
            Place::Graveyard => ZoneKind::Graveyard,
            Place::Hand => ZoneKind::Hand,
            Place::Library => ZoneKind::Library,
        };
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
        let card = if obj.known && obj.card != 0 {
            obj.card
                .checked_sub(1)
                .and_then(|i| card_refs.get(usize::from(i)))
                .cloned()
        } else {
            None
        };
        at_to_info.insert(obj.at, (h, card, z));
    });

    let opts = sv.options(&pending).ok();
    let posing_ctx = sv.posing_context(&pending);
    let (source_handle, source_card) = posing_ctx
        .source_object
        .and_then(|at| at_to_info.get(&at).cloned())
        .map_or((None, None), |(h, c, _)| (Some(h), c));

    let resolve_named_obj = |n: Named| -> Option<(ObjHandle, Option<CardRef>, ZoneKind)> {
        if let Named::Object(at) = n {
            at_to_info.get(&at).cloned()
        } else {
            None
        }
    };

    let resolve_named_target = |n: Named| -> Option<TargetRef> {
        match n {
            Named::Seat(rel) => Some(TargetRef::Player {
                seat: SeatId(sv.abs(rel)),
            }),
            Named::Object(at) => at_to_info
                .get(&at)
                .map(|(h, _, _)| TargetRef::Object { handle: *h }),
            Named::None | Named::Unlisted | Named::Card { .. } | Named::NameRange { .. } => None,
        }
    };

    let resolve_attack_target = |n: Named| -> Option<AttackTargetRef> {
        match n {
            Named::Seat(rel) => Some(AttackTargetRef::Player {
                seat: SeatId(sv.abs(rel)),
            }),
            Named::Object(at) => at_to_info
                .get(&at)
                .map(|(h, _, _)| AttackTargetRef::Planeswalker { handle: *h }),
            Named::None | Named::Unlisted | Named::Card { .. } | Named::NameRange { .. } => None,
        }
    };

    // 1. Atomic DeclareAttackers
    if decision.kind == DK::DeclareAttackers {
        let mut by_attacker: BTreeMap<ObjHandle, Vec<AttackTargetOption>> = BTreeMap::new();
        let mut pair_to_code: BTreeMap<(ObjHandle, u8, u64), u32> = BTreeMap::new();
        let mut done_code = 0u32;
        for &c in codes {
            if class_of(c) == class::DONE {
                done_code = c;
                continue;
            }
            if class_of(c) == class::ATTACK
                && let Some(ref o) = opts
            {
                let a = o.decode_code(c);
                if let (Some((ah, _, _)), Some(tgt)) = (
                    resolve_named_obj(a.subject),
                    resolve_attack_target(a.target),
                ) {
                    pair_to_code.insert(attack_target_key(ah, tgt), c);
                    let list = by_attacker.entry(ah).or_default();
                    if !list.iter().any(|t| t.target == tgt) {
                        list.push(AttackTargetOption {
                            target: tgt,
                            must_attack_target: false,
                        });
                    }
                }
            }
        }
        let attackers = by_attacker
            .into_iter()
            .map(|(attacker, targets)| AttackerSpec {
                attacker,
                targets,
                must_attack: false,
                has_banding: false,
            })
            .collect();
        let prompt = DecisionPrompt {
            decision_seq,
            interaction_id,
            affected_seat: answerer,
            controller_seat: answerer,
            slot_kind: PromptSlotKind::Normal,
            purpose: DecisionPurpose::DeclareAttackers,
            source_handle,
            source_card,
            can_cancel: false,
            cancel_only: false,
            spec: PromptSpec::DeclareAttackers {
                attackers,
                allow_bands: false,
            },
            extensions: BTreeMap::new(),
        };
        return ActivePromptMapping {
            prompt,
            decision,
            raw_codes: codes.to_vec(),
            kind: MappingKind::BatchAttackers {
                pair_to_code,
                done_code,
            },
        };
    }

    // 2. Atomic DeclareBlockers
    if decision.kind == DK::DeclareBlockers {
        let mut by_blocker: BTreeMap<ObjHandle, Vec<ObjHandle>> = BTreeMap::new();
        let mut all_attackers: Vec<ObjHandle> = Vec::new();
        let mut pair_to_code: BTreeMap<(ObjHandle, ObjHandle), u32> = BTreeMap::new();
        let mut done_code = 0u32;
        for &c in codes {
            if class_of(c) == class::DONE {
                done_code = c;
                continue;
            }
            if class_of(c) == class::BLOCK
                && let Some(ref o) = opts
            {
                let a = o.decode_code(c);
                let atk_named = if matches!(a.attacker, Named::None | Named::Unlisted) {
                    a.target
                } else {
                    a.attacker
                };
                if let (Some((bh, _, _)), Some((ah, _, _))) =
                    (resolve_named_obj(a.subject), resolve_named_obj(atk_named))
                {
                    pair_to_code.insert((bh, ah), c);
                    let list = by_blocker.entry(bh).or_default();
                    if !list.contains(&ah) {
                        list.push(ah);
                    }
                    if !all_attackers.contains(&ah) {
                        all_attackers.push(ah);
                    }
                }
            }
        }
        let blockers = by_blocker
            .into_iter()
            .map(|(blocker, valid_attackers)| BlockerSpec {
                blocker,
                valid_attackers,
                max_attackers: 1,
                must_block: false,
            })
            .collect();
        let attacker_constraints = all_attackers
            .into_iter()
            .map(|attacker| AttackerConstraint {
                attacker,
                min_blockers_if_blocked: 1,
                max_blockers: None,
            })
            .collect();
        let prompt = DecisionPrompt {
            decision_seq,
            interaction_id,
            affected_seat: answerer,
            controller_seat: answerer,
            slot_kind: PromptSlotKind::Normal,
            purpose: DecisionPurpose::DeclareBlockers,
            source_handle,
            source_card,
            can_cancel: false,
            cancel_only: false,
            spec: PromptSpec::DeclareBlockers {
                blockers,
                attacker_constraints,
            },
            extensions: BTreeMap::new(),
        };
        return ActivePromptMapping {
            prompt,
            decision,
            raw_codes: codes.to_vec(),
            kind: MappingKind::BatchBlockers {
                pair_to_code,
                done_code,
            },
        };
    }

    // 3. Target Selection (`Topic::Target`)
    if decision.kind == DK::Choose && decision.topic == Topic::Target {
        let mut candidates = Vec::new();
        let mut by_choice = BTreeMap::new();
        let mut done_idx = None;
        for (idx, &c) in codes.iter().enumerate() {
            if class_of(c) == class::DONE {
                done_idx = Some(idx as u16);
                continue;
            }
            if let Some(ref o) = opts {
                let a = o.decode_code(c);
                let tgt =
                    resolve_named_target(a.subject).or_else(|| resolve_named_target(a.target));
                if let Some(target) = tgt {
                    let cid = ChoiceId(format!("t{idx}"));
                    by_choice.insert(cid.clone(), idx as u16);
                    candidates.push(TargetOption {
                        choice_id: cid,
                        target,
                    });
                }
            }
        }
        if !candidates.is_empty() {
            let min = if done_idx.is_some() { 0 } else { 1 };
            let prompt = DecisionPrompt {
                decision_seq,
                interaction_id,
                affected_seat: answerer,
                controller_seat: answerer,
                slot_kind: PromptSlotKind::Normal,
                purpose: DecisionPurpose::AnnounceTargets,
                source_handle,
                source_card,
                can_cancel,
                cancel_only: false,
                spec: PromptSpec::SelectTargets {
                    slots: vec![TargetSlotSpec {
                        slot_id: 0,
                        intent: None,
                        min,
                        max: 1,
                        candidates,
                    }],
                    relations: Vec::new(),
                },
                extensions: BTreeMap::new(),
            };
            return ActivePromptMapping {
                prompt,
                decision,
                raw_codes: codes.to_vec(),
                kind: MappingKind::TargetChoice {
                    by_choice,
                    done_idx,
                },
            };
        }
    }

    // 4. Interactive Mana (`Topic::Mana`)
    if decision.kind == DK::Choose && decision.topic == Topic::Mana {
        let mut sources = Vec::new();
        let mut by_source = BTreeMap::new();
        let mut by_choice = BTreeMap::new();
        let mut done_idx = None;
        for (idx, &c) in codes.iter().enumerate() {
            if class_of(c) == class::DONE {
                done_idx = Some(idx as u16);
                continue;
            }
            if let Some(ref o) = opts {
                let a = o.decode_code(c);
                if let Some((sh, _, _)) = resolve_named_obj(a.subject) {
                    let cid = ChoiceId(format!("m{idx}"));
                    by_source.insert((sh, u32::from(a.ability)), idx as u16);
                    by_choice.insert(cid.clone(), idx as u16);
                    sources.push(ManaSourceOption {
                        choice_id: cid,
                        source_handle: sh,
                        ability_ordinal: u32::from(a.ability),
                        produces: vec!["C".to_owned()],
                        sacrifices_source: false,
                        life_cost: 0,
                    });
                }
            }
        }
        if !sources.is_empty() || done_idx.is_some() {
            let prompt = DecisionPrompt {
                decision_seq,
                interaction_id,
                affected_seat: answerer,
                controller_seat: answerer,
                slot_kind: PromptSlotKind::Normal,
                purpose: DecisionPurpose::PayManaCost,
                source_handle,
                source_card,
                can_cancel,
                cancel_only: false,
                spec: PromptSpec::PayMana {
                    cost_remaining: String::new(),
                    suggested_plan: if done_idx.is_some() {
                        Some(Vec::new())
                    } else {
                        None
                    },
                    sources,
                    pool_units: Vec::new(),
                    pip_options: Vec::new(),
                    can_confirm_auto: done_idx.is_some(),
                },
                extensions: BTreeMap::new(),
            };
            return ActivePromptMapping {
                prompt,
                decision,
                raw_codes: codes.to_vec(),
                kind: MappingKind::ManaChoice {
                    by_source,
                    by_choice,
                    done_idx,
                },
            };
        }
    }

    // 5. TriggerOrder -> OrderObjects (`FirstResolvesFirst`)
    if decision.kind == DK::TriggerOrder {
        let mut items = Vec::new();
        let mut by_choice = BTreeMap::new();
        for (idx, &c) in codes.iter().enumerate() {
            let cid = ChoiceId(format!("o{idx}"));
            by_choice.insert(cid.clone(), idx as u16);
            let src = opts
                .as_ref()
                .and_then(|o| resolve_named_obj(o.decode_code(c).subject))
                .map(|(h, _, _)| h);
            items.push(OrderItem {
                choice_id: cid,
                handle: src,
                source_handle: src,
                intents: Vec::new(),
                debug_label: Some(format!("trigger_{idx}")),
            });
        }
        let prompt = DecisionPrompt {
            decision_seq,
            interaction_id,
            affected_seat: answerer,
            controller_seat: answerer,
            slot_kind: PromptSlotKind::Normal,
            purpose: DecisionPurpose::OrderSimultaneousTriggers,
            source_handle,
            source_card,
            can_cancel: false,
            cancel_only: false,
            spec: PromptSpec::OrderObjects {
                convention: OrderConvention::FirstResolvesFirst,
                items,
            },
            extensions: BTreeMap::new(),
        };
        return ActivePromptMapping {
            prompt,
            decision,
            raw_codes: codes.to_vec(),
            kind: MappingKind::OrderChoice(by_choice),
        };
    }

    // 6. Announce X number (`Topic::Announce` without Mode/Kick/Share)
    if decision.kind == DK::Choose
        && decision.topic == Topic::Announce
        && !matches!(
            asked,
            Some(cast::Asked::Mode | cast::Asked::Kick(..) | cast::Asked::Share)
        )
    {
        let mut by_val = BTreeMap::new();
        for (idx, &c) in codes.iter().enumerate() {
            if let Some(ref o) = opts {
                let v = o.decode_code(c).value;
                if v >= 0 {
                    by_val.insert(v, idx as u16);
                }
            }
        }
        if let (Some(&min), Some(&max)) = (by_val.keys().next(), by_val.keys().next_back()) {
            let prompt = DecisionPrompt {
                decision_seq,
                interaction_id,
                affected_seat: answerer,
                controller_seat: answerer,
                slot_kind: PromptSlotKind::Normal,
                purpose: DecisionPurpose::AnnounceX,
                source_handle,
                source_card,
                can_cancel,
                cancel_only: false,
                spec: PromptSpec::ChooseNumber {
                    variables: vec![NumberVarSpec {
                        var_id: 0,
                        role: "x_value".to_owned(),
                        min,
                        max,
                        suggested: Some(min),
                    }],
                },
                extensions: BTreeMap::new(),
            };
            return ActivePromptMapping {
                prompt,
                decision,
                raw_codes: codes.to_vec(),
                kind: MappingKind::NumberChoice(by_val),
            };
        }
    }

    // 7. Hand / Permanent / Library object choice -> SelectObjects when objects exist
    if decision.kind == DK::Choose
        && matches!(
            decision.topic,
            Topic::Hand | Topic::Permanent | Topic::Library
        )
    {
        let mut candidates = Vec::new();
        let mut by_choice = BTreeMap::new();
        let mut done_idx = None;
        for (idx, &c) in codes.iter().enumerate() {
            if class_of(c) == class::DONE {
                done_idx = Some(idx as u16);
                continue;
            }
            if let Some(ref o) = opts {
                let a = o.decode_code(c);
                let cid = ChoiceId(format!("obj{idx}"));
                if let Some((h, card, z)) = resolve_named_obj(a.subject) {
                    by_choice.insert(cid.clone(), idx as u16);
                    candidates.push(ObjectOption {
                        choice_id: cid,
                        handle: Some(h),
                        zone: z,
                        card,
                        role: None,
                    });
                } else if let Named::Card { card, .. } = a.subject {
                    let cref = card
                        .checked_sub(1)
                        .and_then(|i| card_refs.get(usize::from(i)))
                        .cloned();
                    by_choice.insert(cid.clone(), idx as u16);
                    candidates.push(ObjectOption {
                        choice_id: cid,
                        handle: None,
                        zone: ZoneKind::Library,
                        card: cref,
                        role: None,
                    });
                }
            }
        }
        if !candidates.is_empty() {
            let min = if done_idx.is_some() { 0 } else { 1 };
            let purpose = match decision.topic {
                Topic::Hand => {
                    if is_pregame_frame(regions.frames, regions.control.used) {
                        DecisionPurpose::OpeningHandBottom
                    } else {
                        DecisionPurpose::EffectDiscard
                    }
                }
                Topic::Library => DecisionPurpose::SearchLibrary,
                Topic::Permanent => DecisionPurpose::Sacrifice,
                Topic::Plain
                | Topic::Mana
                | Topic::Target
                | Topic::Announce
                | Topic::YesNo
                | Topic::Replacement
                | Topic::StateBased => DecisionPurpose::Other {
                    tag: "choose_object".to_owned(),
                },
            };
            let prompt = DecisionPrompt {
                decision_seq,
                interaction_id,
                affected_seat: answerer,
                controller_seat: answerer,
                slot_kind: PromptSlotKind::Normal,
                purpose,
                source_handle,
                source_card,
                can_cancel,
                cancel_only: false,
                spec: PromptSpec::SelectObjects {
                    candidates,
                    constraint: SelectionConstraint::Count { min, max: 1 },
                    fail_to_find_allowed: done_idx.is_some(),
                },
                extensions: BTreeMap::new(),
            };
            return ActivePromptMapping {
                prompt,
                decision,
                raw_codes: codes.to_vec(),
                kind: MappingKind::ObjectChoice {
                    by_choice,
                    done_idx,
                },
            };
        }
    }

    // 8. General discrete selection (`Priority`, `Mulligan`, `YesNo`, `Replacement`, etc.)
    let purpose = match decision.kind {
        DK::Priority => DecisionPurpose::Priority,
        DK::Mulligan => DecisionPurpose::MulliganKeepOrToss,
        DK::Choose => match decision.topic {
            Topic::Replacement => DecisionPurpose::ChooseReplacement,
            Topic::YesNo => DecisionPurpose::OptionalMay,
            Topic::Announce => DecisionPurpose::OptionalCost,
            Topic::StateBased => DecisionPurpose::KeepLegend,
            Topic::Target
            | Topic::Mana
            | Topic::Hand
            | Topic::Permanent
            | Topic::Library
            | Topic::Plain => DecisionPurpose::ChooseValue,
        },
        DK::TriggerOrder => DecisionPurpose::OrderSimultaneousTriggers,
        DK::DeclareAttackers => DecisionPurpose::DeclareAttackers,
        DK::DeclareBlockers => DecisionPurpose::DeclareBlockers,
    };

    let mut options = Vec::with_capacity(codes.len());
    let mut by_choice = BTreeMap::new();
    for (idx, &c) in codes.iter().enumerate() {
        let cid = ChoiceId(format!("a{idx}"));
        by_choice.insert(cid.clone(), idx as u16);

        let cls = class_of(c);
        let decoded_act = opts.as_ref().map(|o| o.decode_code(c));
        let is_play_land = matches!(operand::decode(c), Action::PlayLand { .. });
        let action = match cls {
            class::PASS => Some(ActionCode::PassPriority),
            class::KEEP => Some(ActionCode::Accept),
            class::MULLIGAN => Some(ActionCode::Decline),
            class::CAST => Some(ActionCode::CastSpell),
            class::ACTIVATE => Some(ActionCode::ActivateAbility),
            class::MANA => Some(ActionCode::ActivateManaAbility),
            class::SPECIAL => Some(if is_play_land {
                ActionCode::PlayLand
            } else {
                ActionCode::TakeSpecialAction
            }),
            class::CHOOSE if decision.topic == Topic::Replacement => {
                Some(ActionCode::ApplyReplacement)
            }
            class::CHOOSE if decision.topic == Topic::YesNo => {
                let v = decoded_act.map_or(idx as i32, |a| a.value);
                Some(if v != 0 {
                    ActionCode::Accept
                } else {
                    ActionCode::Decline
                })
            }
            _ => None,
        };
        let (sh, card) = decoded_act
            .and_then(|a| resolve_named_obj(a.subject))
            .map_or((None, None), |(h, c_ref, _)| (Some(h), c_ref));
        let target = decoded_act.and_then(|a| resolve_named_target(a.target));
        let boolean_value = match cls {
            class::KEEP => Some(true),
            class::MULLIGAN => Some(false),
            class::CHOOSE if decision.topic == Topic::YesNo => {
                Some(decoded_act.map_or(idx != 0, |a| a.value != 0))
            }
            _ => None,
        };
        let ability_ordinal = if matches!(cls, class::ACTIVATE | class::MANA) {
            decoded_act.map(|a| u32::from(a.ability))
        } else {
            None
        };
        let debug_label = match action {
            Some(ActionCode::PassPriority) => Some("pass".to_owned()),
            Some(ActionCode::Accept) => Some("accept".to_owned()),
            Some(ActionCode::Decline) => Some("decline".to_owned()),
            Some(ActionCode::PlayLand) => Some(format!(
                "play_land:{}",
                card.as_ref().map_or("land", |cr| cr.face_name.as_str())
            )),
            Some(ActionCode::CastSpell) => Some(format!(
                "cast:{}",
                card.as_ref().map_or("spell", |cr| cr.face_name.as_str())
            )),
            Some(ActionCode::ActivateAbility) => Some("activate".to_owned()),
            Some(ActionCode::ActivateManaAbility) => Some("activate_mana".to_owned()),
            _ => Some(format!("option_{idx}")),
        };

        options.push(ActionOption {
            choice_id: cid,
            semantic: CandidateSemantic {
                action,
                cast_method: if cls == class::CAST {
                    Some(magic_table_proto::CastMethodTag::Normal)
                } else {
                    None
                },
                source_handle: sh,
                card,
                ability_ordinal,
                target,
                intents: Vec::new(),
                boolean_value,
                destination: None,
                mana_cost_hint: None,
                life_cost_hint: None,
                debug_label,
            },
        });
    }

    let prompt = DecisionPrompt {
        decision_seq,
        interaction_id,
        affected_seat: answerer,
        controller_seat: answerer,
        slot_kind: PromptSlotKind::Normal,
        purpose,
        source_handle,
        source_card,
        can_cancel,
        cancel_only: false,
        spec: PromptSpec::SelectAction { options },
        extensions: BTreeMap::new(),
    };
    ActivePromptMapping {
        prompt,
        decision,
        raw_codes: codes.to_vec(),
        kind: MappingKind::SingleChoice(by_choice),
    }
}

fn is_pregame_frame(frames: &[u8], used: u16) -> bool {
    frame_at(frames, used, 0)
        .is_some_and(|f| f.kind == FrameKind::Game && f.pc != gx_core::control::game::pc::PLAYING)
}

fn slot_for_listed_seat(
    regions: gx_state::event::RegionsRef<'_>,
    viewer_seat: u8,
    place: Place,
    zone_seat: Option<u8>,
    at: u16,
    sv: &SeatView<'_>,
) -> Option<u16> {
    let n = regions.n;
    let mut cursor = 0u16;
    let mut listed = vec![
        (Place::Battlefield, None, zone::battlefield(n)),
        (Place::Stack, None, zone::stack(n)),
        (Place::Exile, None, zone::exile(n)),
        (Place::Command, None, zone::command(n)),
    ];
    for rel in 0..n as u8 {
        let abs = sv.abs(rel);
        listed.push((
            Place::Graveyard,
            Some(rel),
            zone::graveyard(usize::from(abs)),
        ));
    }
    listed.push((Place::Hand, Some(0), zone::hand(usize::from(viewer_seat))));
    for (p, zs, zid) in listed {
        let seg = zone::segment(regions.order, regions.zones, regions.index, zid);
        let len = seg.len() as u16;
        if p == place && zs == zone_seat && at >= cursor && at < cursor.saturating_add(len) {
            return seg.get(usize::from(at - cursor)).copied();
        }
        cursor = cursor.saturating_add(len);
    }
    None
}
