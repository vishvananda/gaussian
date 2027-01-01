#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! Bridges redacted `magic-table/v1` observations & prompts into Gaussian's
//! `gx_server::shadow::ShadowPolicy<SearchDecider>` PUCT tree search
//! (`strategy=tree`, `walk=hbot`, `leaf=played`, `leaf_mana=3`,
//! `leaf_settle=stack`, `opponent_nodes=true`, `max_n=true`, `cpuct=1.25`,
//! `stop_early=true`).
//!
//! Operates strictly on redacted `SeatObservation`, `GameStartInfo`, and
//! `BeliefTracker` (zero hidden-information access).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use gx_front::json::Value;
use gx_server::sbagent::msg::{
    Candidate, Choose, Clock, Context, Decision, Deck, DeckEntry, EngineProfile, GameStart, Group,
    KnownRec, ObjRec, Observation, PermanentRec, Player, Rules, Semantic, StackRec, TimeControl,
    WireTarget,
};
use gx_server::sbagent::policy::Policy as SbPolicy;
use gx_server::shadow::{
    LeafMode, SearchConfig, SearchDecider, ShadowCatalog, ShadowConfig, ShadowPolicy,
};
use magic_table_botkit::BeliefTracker;
use magic_table_botkit::client::{ChooseContext, GameStartInfo};
use magic_table_proto::decision::{AttackPick, BlockPick, TargetSlotPick};
use magic_table_proto::observation::KnownLibraryPlacement;
use magic_table_proto::{
    ActionCode, ActionOption, AnswerSpec, AttackTargetRef, AttackerConstraint, AttackerSpec,
    BlockerSpec, ChoiceId, DecisionPurpose, DeckSpec, DisclosedDeck, KeywordInstance, ObjHandle,
    ObjectOption, PermanentView, PhaseKind, PromptSpec, SeatId, SeatObservation,
    SelectionConstraint, StackItemKind, StepKind, TargetRef, TargetSlotSpec, ZoneObjectView,
};

use crate::pool::CardPool;

/// Default PUCT exploration constant `1.25` in Q16 fixed point (`1.25 * 65536`).
pub const CPUCT_1_25_Q16: u32 = 81_920;

/// Configuration for Gaussian's PUCT shadow tree search.
#[derive(Clone, Debug)]
pub struct TreeSearchOptions {
    /// Simulations per decision (defaults to 100 without `--net`, 400 with `--net`).
    pub sims: u32,
    /// Per-decision anytime wall-clock cap in milliseconds.
    pub deadline_ms: u64,
    /// Optional `.gxn` neural network weights path.
    pub net_path: Option<PathBuf>,
    /// Deterministic base seed.
    pub seed: u64,
}

impl Default for TreeSearchOptions {
    fn default() -> Self {
        Self {
            sims: 100,
            deadline_ms: 250,
            net_path: None,
            seed: 0x6a09_e667_f3bc_c908,
        }
    }
}

/// Stateful per-game Gaussian PUCT tree-search bridge.
pub struct ShadowTreeEngine {
    policy: ShadowPolicy<SearchDecider>,
    pool: Option<CardPool>,
    card_types: BTreeMap<String, Vec<String>>,
    active_two_player: bool,
    seat_step: u64,
    combat_group_id: u64,
    mulligans_taken: u8,
}

impl ShadowTreeEngine {
    /// Loads the real Oracle catalog and constructs `ShadowPolicy<SearchDecider>`.
    ///
    /// # Errors
    /// Returns an error if the Gaussian Oracle release or `--net` weights cannot be loaded.
    pub fn new(opts: &TreeSearchOptions) -> Result<Self, String> {
        let catalog = ShadowCatalog::load_real()?;
        let shadow_cfg = ShadowConfig {
            seed: opts.seed,
            belief_redeal: true,
            ..ShadowConfig::default()
        };
        let search_cfg = SearchConfig {
            sims: opts.sims,
            decision_ms: opts.deadline_ms,
            min_sims: 16.min(opts.sims),
            determinizations: 1,
            stop_early: true,
            cpuct: Some(CPUCT_1_25_Q16),
            leaf_mode: Some(if opts.net_path.is_some() {
                LeafMode::Mix
            } else {
                LeafMode::Played
            }),
            net_path: opts.net_path.clone(),
            choice_search: true,
            ..SearchConfig::default()
        };
        let policy = ShadowPolicy::new_search(shadow_cfg, catalog, search_cfg)?;
        let pool = CardPool::load().ok();
        Ok(Self {
            policy,
            pool,
            card_types: BTreeMap::new(),
            active_two_player: false,
            seat_step: 0,
            combat_group_id: 0,
            mulligans_taken: 0,
        })
    }

    pub fn on_game_start(&mut self, info: &GameStartInfo) {
        self.seat_step = 0;
        self.combat_group_id = 0;
        self.mulligans_taken = 0;
        self.card_types.clear();
        if let Some(pool) = self.pool.as_ref() {
            let mut cache_deck = |deck: &DeckSpec| {
                for entry in deck.main.iter().chain(deck.sideboard.iter()) {
                    if !self.card_types.contains_key(&entry.card.full_name) {
                        let types = pool.card_types_for_ref(&entry.card);
                        if !types.is_empty() {
                            self.card_types.insert(entry.card.full_name.clone(), types);
                        }
                    }
                }
            };
            if let Some(d) = info.own_deck.as_ref() {
                cache_deck(d);
            }
            for disclosed in info.other_decks.values() {
                if let DisclosedDeck::Exact { deck } = disclosed {
                    cache_deck(deck);
                }
            }
        }
        // `gx-server::shadow` currently stages 2-seat games (`p0`/`p1`); multiplayer
        // falls back cleanly to heuristic mode.
        self.active_two_player = info.num_seats == 2;
        if !self.active_two_player {
            return;
        }
        let Some(my_seat) = info.seat else {
            self.active_two_player = false;
            return;
        };
        let own_deck = info
            .own_deck
            .as_ref()
            .map_or_else(Deck::default, |d| deck_spec_to_sb(d, "own"));
        let opp_seat = SeatId(u8::from(my_seat.0 == 0));
        let (opponent_deck, opp_disc) = match info.other_decks.get(&opp_seat) {
            Some(DisclosedDeck::Exact { deck }) => {
                (Some(deck_spec_to_sb(deck, "opp")), "open".to_owned())
            }
            Some(DisclosedDeck::CountsOnly { .. }) | None => (None, "closed".to_owned()),
        };
        let gs = GameStart {
            game_id: info.game_id.clone(),
            seat: seat_str(my_seat),
            format: info.format.clone(),
            agent_seed: my_seat.0.into(),
            own_deck,
            opponent_deck,
            rules: Rules {
                opponent_decklist: opp_disc,
                starting_seat: Some("p0".to_owned()),
            },
            engine_profile: EngineProfile {
                mana_payment: Some("autopay".to_owned()),
                known_cards: true,
            },
            time_control: TimeControl {
                bank_ms: info.time_control.bank_ms,
                increment_ms: info.time_control.increment_ms,
                max_decision_ms: info.time_control.max_decision_ms,
            },
        };
        self.policy.game_start(&gs);
    }

    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active_two_player
    }

    /// Runs PUCT tree search for supported prompt kinds, returning `None` when
    /// the caller should fall back to heuristic / `first_legal_answer`.
    pub fn choose(
        &mut self,
        ctx: &ChooseContext<'_>,
        rejected: &BTreeSet<ChoiceId>,
    ) -> Option<AnswerSpec> {
        if !self.active_two_player {
            return None;
        }
        let obs = ctx.observation?;
        if obs.players.len() != 2 {
            return None;
        }
        let sb_obs = translate_observation(
            obs,
            ctx.belief,
            ctx.prompt.controller_seat,
            &self.card_types,
            self.pool.as_ref(),
        );
        let clock = Clock {
            remaining_ms: ctx.clock.remaining_bank_ms,
            max_decision_ms: ctx.clock.max_decision_ms,
        };
        let me = ctx.prompt.controller_seat;

        match &ctx.prompt.spec {
            PromptSpec::SelectAction { options } => {
                self.choose_action(ctx, &sb_obs, &clock, options, rejected)
            }
            PromptSpec::DeclareAttackers { attackers, .. } => {
                Some(self.choose_attackers(ctx, &sb_obs, &clock, attackers))
            }
            PromptSpec::DeclareBlockers {
                blockers,
                attacker_constraints,
            } => Some(self.choose_blockers(
                ctx,
                obs,
                &sb_obs,
                &clock,
                blockers,
                attacker_constraints,
            )),
            PromptSpec::SelectTargets { slots, .. } => {
                self.choose_targets(ctx, &sb_obs, &clock, slots)
            }
            PromptSpec::SelectObjects {
                candidates,
                constraint,
                ..
            } => self.choose_objects(ctx, &sb_obs, &clock, candidates, constraint, me),
            PromptSpec::SelectModes { .. }
            | PromptSpec::ChooseNumber { .. }
            | PromptSpec::AssignAmounts { .. }
            | PromptSpec::PayMana { .. }
            | PromptSpec::ArrangeCards { .. }
            | PromptSpec::OrderObjects { .. }
            | PromptSpec::AssignCombatDamage { .. }
            | PromptSpec::ChooseValue { .. }
            | PromptSpec::MatchControl { .. } => None,
        }
    }

    fn choose_action(
        &mut self,
        ctx: &ChooseContext<'_>,
        sb_obs: &Observation,
        clock: &Clock,
        options: &[ActionOption],
        rejected: &BTreeSet<ChoiceId>,
    ) -> Option<AnswerSpec> {
        let mut cands = Vec::with_capacity(options.len());
        let mut id_to_choice: BTreeMap<u64, ChoiceId> = BTreeMap::new();
        let is_mull = ctx.prompt.purpose == DecisionPurpose::MulliganKeepOrToss;

        for (idx, opt) in options.iter().enumerate() {
            if rejected.contains(&opt.choice_id) {
                continue;
            }
            let cid = idx as u64;
            id_to_choice.insert(cid, opt.choice_id.clone());
            cands.push(action_option_to_candidate(cid, opt, is_mull));
        }
        if cands.is_empty() {
            return None;
        }

        self.seat_step = self.seat_step.saturating_add(1);
        let ctx_kind = if ctx.prompt.purpose == DecisionPurpose::Priority {
            "priority"
        } else {
            "choice"
        };
        let req = Choose {
            game_id: ctx.game_id.to_owned(),
            clock: clock.clone(),
            decision: Decision {
                acting_seat: seat_str(ctx.prompt.controller_seat),
                seat_step: self.seat_step,
                group: None,
                context: Context {
                    kind: ctx_kind.to_owned(),
                    purpose: Some(format!("{:?}", ctx.prompt.purpose)),
                    text: None,
                    source_id: ctx.prompt.source_handle.map(|h| h.to_string()),
                    source_name: ctx.prompt.source_card.as_ref().map(|c| c.full_name.clone()),
                },
                observation: sb_obs.clone(),
                candidates: cands,
                public_history: Vec::new(),
            },
        };
        if is_mull && self.mulligans_taken >= 1 {
            let me_str = seat_str(ctx.prompt.controller_seat);
            let lands = sb_obs
                .players
                .iter()
                .find(|p| p.seat == me_str)
                .map_or(0, |p| {
                    p.hand
                        .iter()
                        .filter(|o| o.types.iter().any(|t| t.eq_ignore_ascii_case("land")))
                        .count()
                });
            let should_keep = self.mulligans_taken >= 2 || (1..=5).contains(&lands);
            if should_keep
                && let Some(keep_cand) = req
                    .decision
                    .candidates
                    .iter()
                    .find(|c| c.semantic.keep == Some(true))
                && let Some(cid) = id_to_choice.get(&keep_cand.candidate_id)
            {
                return Some(AnswerSpec::Choose {
                    choice_id: cid.clone(),
                });
            }
        }
        let picked = self.policy.choose(&req);
        if is_mull
            && req
                .decision
                .candidates
                .iter()
                .find(|c| c.candidate_id == picked)
                .is_some_and(|c| c.semantic.keep == Some(false))
        {
            self.mulligans_taken = self.mulligans_taken.saturating_add(1);
        }
        id_to_choice
            .get(&picked)
            .cloned()
            .map(|choice_id| AnswerSpec::Choose { choice_id })
    }

    fn choose_attackers(
        &mut self,
        ctx: &ChooseContext<'_>,
        sb_obs: &Observation,
        clock: &Clock,
        attackers: &[AttackerSpec],
    ) -> AnswerSpec {
        if attackers.is_empty() {
            return AnswerSpec::Attackers {
                attacks: Vec::new(),
                bands: Vec::new(),
            };
        }
        self.combat_group_id = self.combat_group_id.saturating_add(1);
        let gid = self.combat_group_id;
        let total = u32::try_from(attackers.len()).unwrap_or(u32::MAX);
        let mut attacks = Vec::new();

        for (idx, spec) in attackers.iter().enumerate() {
            let mut cands = Vec::with_capacity(spec.targets.len() + 1);
            let mut cid_to_target: BTreeMap<u64, AttackTargetRef> = BTreeMap::new();
            for (tidx, opt) in spec.targets.iter().enumerate() {
                let cid = (tidx as u64) + 1;
                cid_to_target.insert(cid, opt.target);
                let (tp, to) = match opt.target {
                    AttackTargetRef::Player { seat } => (Some(seat_str(seat)), None),
                    AttackTargetRef::Planeswalker { handle }
                    | AttackTargetRef::Battle { handle } => (None, Some(handle.to_string())),
                };
                cands.push(Candidate {
                    candidate_id: cid,
                    semantic: Semantic {
                        kind: "declare_attack".to_owned(),
                        source_id: Some(spec.attacker.to_string()),
                        defender_present: true,
                        target_player: tp,
                        target_object: to,
                        ..Semantic::default()
                    },
                    display_text: "attack".to_owned(),
                });
            }
            if !spec.must_attack {
                cands.push(Candidate {
                    candidate_id: 0,
                    semantic: Semantic {
                        kind: "declare_attack".to_owned(),
                        source_id: Some(spec.attacker.to_string()),
                        defender_present: false,
                        ..Semantic::default()
                    },
                    display_text: "do_not_attack".to_owned(),
                });
            }
            self.seat_step = self.seat_step.saturating_add(1);
            let req = Choose {
                game_id: ctx.game_id.to_owned(),
                clock: clock.clone(),
                decision: Decision {
                    acting_seat: seat_str(ctx.prompt.controller_seat),
                    seat_step: self.seat_step,
                    group: Some(Group {
                        group_id: gid,
                        substep_index: u32::try_from(idx).unwrap_or(0),
                        substep_count: total,
                    }),
                    context: Context {
                        kind: "combat".to_owned(),
                        ..Context::default()
                    },
                    observation: sb_obs.clone(),
                    candidates: cands,
                    public_history: Vec::new(),
                },
            };
            let picked = self.policy.choose(&req);
            if let Some(&target) = cid_to_target.get(&picked) {
                attacks.push(AttackPick {
                    attacker: spec.attacker,
                    target,
                });
            } else if spec.must_attack
                && let Some(first) = spec.targets.first()
            {
                attacks.push(AttackPick {
                    attacker: spec.attacker,
                    target: first.target,
                });
            }
        }
        AnswerSpec::Attackers {
            attacks,
            bands: Vec::new(),
        }
    }

    fn choose_blockers(
        &mut self,
        ctx: &ChooseContext<'_>,
        raw_obs: &SeatObservation,
        sb_obs: &Observation,
        clock: &Clock,
        blockers: &[BlockerSpec],
        constraints: &[AttackerConstraint],
    ) -> AnswerSpec {
        if blockers.is_empty() {
            return AnswerSpec::Blockers { blocks: Vec::new() };
        }
        self.combat_group_id = self.combat_group_id.saturating_add(1);
        let gid = self.combat_group_id;
        let total = u32::try_from(blockers.len()).unwrap_or(u32::MAX);
        let mut raw_blocks: Vec<BlockPick> = Vec::new();

        for (idx, spec) in blockers.iter().enumerate() {
            if spec.max_attackers == 0 || spec.valid_attackers.is_empty() {
                continue;
            }
            let mut cands = Vec::with_capacity(spec.valid_attackers.len() + 1);
            let mut cid_to_atk: BTreeMap<u64, ObjHandle> = BTreeMap::new();
            for (aidx, &atk_h) in spec.valid_attackers.iter().enumerate() {
                let cid = (aidx as u64) + 1;
                cid_to_atk.insert(cid, atk_h);
                cands.push(Candidate {
                    candidate_id: cid,
                    semantic: Semantic {
                        kind: "declare_block".to_owned(),
                        source_id: Some(spec.blocker.to_string()),
                        attacker_present: true,
                        target_object: Some(atk_h.to_string()),
                        ..Semantic::default()
                    },
                    display_text: "block".to_owned(),
                });
            }
            if !spec.must_block {
                cands.push(Candidate {
                    candidate_id: 0,
                    semantic: Semantic {
                        kind: "declare_block".to_owned(),
                        source_id: Some(spec.blocker.to_string()),
                        attacker_present: false,
                        ..Semantic::default()
                    },
                    display_text: "do_not_block".to_owned(),
                });
            }
            self.seat_step = self.seat_step.saturating_add(1);
            let req = Choose {
                game_id: ctx.game_id.to_owned(),
                clock: clock.clone(),
                decision: Decision {
                    acting_seat: seat_str(ctx.prompt.controller_seat),
                    seat_step: self.seat_step,
                    group: Some(Group {
                        group_id: gid,
                        substep_index: u32::try_from(idx).unwrap_or(0),
                        substep_count: total,
                    }),
                    context: Context {
                        kind: "combat".to_owned(),
                        ..Context::default()
                    },
                    observation: sb_obs.clone(),
                    candidates: cands,
                    public_history: Vec::new(),
                },
            };
            let picked = self.policy.choose(&req);
            if let Some(&atk_h) = cid_to_atk.get(&picked) {
                raw_blocks.push(BlockPick {
                    blocker: spec.blocker,
                    attackers: vec![atk_h],
                });
            }
        }

        // Post-validate Menace / min_blockers_if_blocked so we never submit an illegal single block.
        let mut counts: BTreeMap<ObjHandle, u32> = BTreeMap::new();
        for bp in &raw_blocks {
            for &ah in &bp.attackers {
                *counts.entry(ah).or_insert(0) += 1;
            }
        }
        let min_req = |ah: ObjHandle| -> u32 {
            let from_c = constraints
                .iter()
                .find(|c| c.attacker == ah)
                .map_or(1, |c| c.min_blockers_if_blocked.max(1));
            let has_menace = raw_obs
                .players
                .iter()
                .flat_map(|p| p.battlefield.iter())
                .find(|perm| perm.handle == ah)
                .is_some_and(|perm| {
                    perm.derived.keywords.iter().any(|k| match k {
                        KeywordInstance::Simple { name }
                        | KeywordInstance::WithCost { name, .. }
                        | KeywordInstance::WithQuality { name, .. }
                        | KeywordInstance::WithAmount { name, .. } => {
                            name.eq_ignore_ascii_case("menace")
                        }
                    })
                });
            if has_menace { from_c.max(2) } else { from_c }
        };
        let blocks: Vec<BlockPick> = raw_blocks
            .into_iter()
            .filter(|bp| {
                bp.attackers
                    .iter()
                    .all(|&ah| counts.get(&ah).copied().unwrap_or(0) >= min_req(ah))
            })
            .collect();

        AnswerSpec::Blockers { blocks }
    }

    fn choose_targets(
        &mut self,
        ctx: &ChooseContext<'_>,
        sb_obs: &Observation,
        clock: &Clock,
        slots: &[TargetSlotSpec],
    ) -> Option<AnswerSpec> {
        // Handle single-target slots via `ShadowPolicy` choice evaluation; multi-target
        // slots fall back to heuristic targeting cleanly.
        if slots.iter().any(|s| s.min > 1 || s.max == 0) {
            return None;
        }
        let mut out = Vec::with_capacity(slots.len());
        for slot in slots {
            if slot.candidates.is_empty() {
                out.push(TargetSlotPick {
                    slot_id: slot.slot_id,
                    picks: Vec::new(),
                });
                continue;
            }
            let mut cands = Vec::with_capacity(slot.candidates.len());
            let mut map = BTreeMap::new();
            for (idx, c) in slot.candidates.iter().enumerate() {
                let cid = idx as u64;
                map.insert(cid, c.choice_id.clone());
                let (tp, to) = match c.target {
                    TargetRef::Player { seat } => (Some(seat_str(seat)), None),
                    TargetRef::Object { handle } => (None, Some(handle.to_string())),
                };
                cands.push(Candidate {
                    candidate_id: cid,
                    semantic: Semantic {
                        kind: "choose_target".to_owned(),
                        target_player: tp,
                        target_object: to,
                        ..Semantic::default()
                    },
                    display_text: c.choice_id.0.clone(),
                });
            }
            self.seat_step = self.seat_step.saturating_add(1);
            let req = Choose {
                game_id: ctx.game_id.to_owned(),
                clock: clock.clone(),
                decision: Decision {
                    acting_seat: seat_str(ctx.prompt.controller_seat),
                    seat_step: self.seat_step,
                    group: None,
                    context: Context {
                        kind: "choice".to_owned(),
                        purpose: Some("SelectTargets".to_owned()),
                        text: None,
                        source_id: ctx.prompt.source_handle.map(|h| h.to_string()),
                        source_name: ctx.prompt.source_card.as_ref().map(|c| c.full_name.clone()),
                    },
                    observation: sb_obs.clone(),
                    candidates: cands,
                    public_history: Vec::new(),
                },
            };
            let picked = self.policy.choose(&req);
            let chosen = map.get(&picked)?.clone();
            out.push(TargetSlotPick {
                slot_id: slot.slot_id,
                picks: vec![chosen],
            });
        }
        Some(AnswerSpec::Targets { slots: out })
    }

    fn choose_objects(
        &mut self,
        ctx: &ChooseContext<'_>,
        sb_obs: &Observation,
        clock: &Clock,
        candidates: &[ObjectOption],
        constraint: &SelectionConstraint,
        _me: SeatId,
    ) -> Option<AnswerSpec> {
        let SelectionConstraint::Count { min: 1, max: 1 } = *constraint else {
            return None;
        };
        if candidates.is_empty() {
            return None;
        }
        let mut cands = Vec::with_capacity(candidates.len());
        let mut map = BTreeMap::new();
        for (idx, opt) in candidates.iter().enumerate() {
            let cid = idx as u64;
            map.insert(cid, opt.choice_id.clone());
            cands.push(Candidate {
                candidate_id: cid,
                semantic: Semantic {
                    kind: "select_object".to_owned(),
                    source_id: opt.handle.map(|h| h.to_string()),
                    target_object: opt.handle.map(|h| h.to_string()),
                    ..Semantic::default()
                },
                display_text: opt
                    .card
                    .as_ref()
                    .map_or_else(|| opt.choice_id.0.clone(), |c| c.full_name.clone()),
            });
        }
        self.seat_step = self.seat_step.saturating_add(1);
        let req = Choose {
            game_id: ctx.game_id.to_owned(),
            clock: clock.clone(),
            decision: Decision {
                acting_seat: seat_str(ctx.prompt.controller_seat),
                seat_step: self.seat_step,
                group: None,
                context: Context {
                    kind: "choice".to_owned(),
                    purpose: Some(format!("{:?}", ctx.prompt.purpose)),
                    text: None,
                    source_id: ctx.prompt.source_handle.map(|h| h.to_string()),
                    source_name: ctx.prompt.source_card.as_ref().map(|c| c.full_name.clone()),
                },
                observation: sb_obs.clone(),
                candidates: cands,
                public_history: Vec::new(),
            },
        };
        let picked = self.policy.choose(&req);
        let chosen = map.get(&picked)?.clone();
        Some(AnswerSpec::Objects {
            choice_ids: vec![chosen],
        })
    }
}

fn seat_str(seat: SeatId) -> String {
    format!("p{}", seat.0)
}

fn deck_spec_to_sb(deck: &DeckSpec, id: &str) -> Deck {
    Deck {
        deck_id: id.to_owned(),
        name: id.to_owned(),
        decklist: deck
            .main
            .iter()
            .map(|e| DeckEntry {
                name: e.card.full_name.clone(),
                count: e.count,
            })
            .collect(),
    }
}

fn action_option_to_candidate(cid: u64, opt: &ActionOption, is_mull: bool) -> Candidate {
    let sem = &opt.semantic;
    if is_mull {
        let keep = sem.boolean_value.or(match sem.action {
            Some(ActionCode::Accept) => Some(true),
            Some(ActionCode::Decline) => Some(false),
            Some(
                ActionCode::PassPriority
                | ActionCode::PlayLand
                | ActionCode::CastSpell
                | ActionCode::ActivateAbility
                | ActionCode::ActivateManaAbility
                | ActionCode::TakeSpecialAction
                | ActionCode::KeywordBoardAction
                | ActionCode::PlayFirst
                | ActionCode::DrawFirst
                | ActionCode::ApplyReplacement,
            )
            | None => None,
        });
        return Candidate {
            candidate_id: cid,
            semantic: Semantic {
                kind: "mulligan".to_owned(),
                keep,
                ..Semantic::default()
            },
            display_text: if keep == Some(true) {
                "keep".to_owned()
            } else {
                "mulligan".to_owned()
            },
        };
    }

    let kind = match sem.action {
        Some(ActionCode::PassPriority) => "pass",
        Some(ActionCode::PlayLand) => "play_land",
        Some(ActionCode::CastSpell) => "cast_spell",
        Some(ActionCode::ActivateAbility | ActionCode::KeywordBoardAction) => "activate_ability",
        Some(ActionCode::ActivateManaAbility) => "activate_mana_ability",
        Some(ActionCode::TakeSpecialAction) => "special_action",
        Some(ActionCode::Accept | ActionCode::Decline) => "choose_boolean",
        Some(ActionCode::PlayFirst | ActionCode::DrawFirst) => "choose_starting_player",
        Some(ActionCode::ApplyReplacement) | None => "other",
    };

    let mut raw_fields: Vec<(String, Value)> = Vec::new();
    raw_fields.push(("kind".to_owned(), Value::Str(kind.to_owned())));
    if let Some(ab) = sem.ability_ordinal {
        raw_fields.push(("ability_index".to_owned(), Value::Uint(u64::from(ab))));
    }
    let (tp, to) = match sem.target {
        Some(TargetRef::Player { seat }) => (Some(seat_str(seat)), None),
        Some(TargetRef::Object { handle }) => (None, Some(handle.to_string())),
        None => (None, None),
    };

    Candidate {
        candidate_id: cid,
        semantic: Semantic {
            kind: kind.to_owned(),
            source_id: sem.source_handle.map(|h| h.to_string()),
            value: sem.boolean_value,
            target_player: tp,
            target_object: to,
            raw_semantic: Value::Obj(raw_fields),
            ..Semantic::default()
        },
        display_text: sem
            .debug_label
            .clone()
            .unwrap_or_else(|| opt.choice_id.0.clone()),
    }
}

fn translate_observation(
    obs: &SeatObservation,
    belief: &BeliefTracker,
    viewer: SeatId,
    card_types: &BTreeMap<String, Vec<String>>,
    pool: Option<&CardPool>,
) -> Observation {
    let phase_step = match (obs.phase, obs.step) {
        (PhaseKind::Pregame, _) | (PhaseKind::Beginning, StepKind::Untap | StepKind::Upkeep) => {
            "upkeep"
        }
        (PhaseKind::Beginning, StepKind::Draw) => "draw",
        (PhaseKind::PrecombatMain, _) => "precombat_main",
        (PhaseKind::Combat, StepKind::BeginCombat) => "begin_combat",
        (PhaseKind::Combat, StepKind::DeclareAttackers) => "declare_attackers",
        (PhaseKind::Combat, StepKind::DeclareBlockers) => "declare_blockers",
        (PhaseKind::Combat, StepKind::FirstStrikeCombatDamage) => "first_strike_damage",
        (PhaseKind::Combat, StepKind::CombatDamage) => "combat_damage",
        (PhaseKind::Combat, StepKind::EndCombat) => "end_combat",
        (PhaseKind::PostcombatMain, _) => "postcombat_main",
        (PhaseKind::Ending, StepKind::Cleanup) => "cleanup",
        (PhaseKind::Ending, _) => "end",
        (PhaseKind::Beginning | PhaseKind::Combat, _) => "precombat_main",
    };

    let mut players = Vec::with_capacity(obs.players.len());
    for pv in &obs.players {
        let mut mana_pool = BTreeMap::new();
        if pv.mana_pool.white > 0 {
            mana_pool.insert("W".to_owned(), pv.mana_pool.white);
        }
        if pv.mana_pool.blue > 0 {
            mana_pool.insert("U".to_owned(), pv.mana_pool.blue);
        }
        if pv.mana_pool.black > 0 {
            mana_pool.insert("B".to_owned(), pv.mana_pool.black);
        }
        if pv.mana_pool.red > 0 {
            mana_pool.insert("R".to_owned(), pv.mana_pool.red);
        }
        if pv.mana_pool.green > 0 {
            mana_pool.insert("G".to_owned(), pv.mana_pool.green);
        }
        if pv.mana_pool.colorless > 0 {
            mana_pool.insert("C".to_owned(), pv.mana_pool.colorless);
        }

        let hand = pv
            .hand
            .as_ref()
            .map(|h| {
                h.iter()
                    .map(|z| zone_obj_to_sb(z, "hand", card_types, pool))
                    .collect()
            })
            .unwrap_or_default();
        let battlefield = pv.battlefield.iter().map(perm_to_sb).collect();
        let graveyard = pv
            .graveyard
            .iter()
            .map(|z| zone_obj_to_sb(z, "graveyard", card_types, pool))
            .collect();
        let exile = pv
            .exile
            .iter()
            .map(|z| zone_obj_to_sb(z, "exile", card_types, pool))
            .collect();

        players.push(Player {
            seat: seat_str(pv.seat),
            life: pv.life,
            poison: pv.counters.get("poison").copied().unwrap_or(0),
            energy: pv.counters.get("energy").copied().unwrap_or(0),
            rad: pv.counters.get("rad").copied().unwrap_or(0),
            experience: pv.counters.get("experience").copied().unwrap_or(0),
            counters: pv.counters.clone(),
            designations: Vec::new(),
            speed: None,
            lands_played: pv.turn_history.lands_played,
            mana_pool,
            hand_count: pv.hand_count,
            library_count: pv.library_count,
            hand,
            battlefield,
            graveyard,
            exile,
        });
    }

    let stack = obs
        .stack
        .iter()
        .map(|st| {
            let stack_kind = match st.kind {
                StackItemKind::Spell => "spell",
                StackItemKind::ActivatedAbility => "activated_ability",
                StackItemKind::TriggeredAbility => "triggered_ability",
            };
            let targets = st
                .targets
                .iter()
                .map(|tb| match tb.target {
                    TargetRef::Player { seat } => WireTarget::Player(seat_str(seat)),
                    TargetRef::Object { handle } => WireTarget::Object(handle.to_string()),
                })
                .collect();
            StackRec {
                object_id: st.handle.to_string(),
                card_name: st.card.as_ref().map(|c| c.full_name.clone()),
                owner_seat: seat_str(st.owner),
                controller_seat: seat_str(st.controller),
                stack_kind: stack_kind.to_owned(),
                face_down: false,
                copy: false,
                types: Vec::new(),
                mana_value: 0,
                source_id: st.source_handle.map(|h| h.to_string()),
                targets,
                divided: Vec::new(),
                modes: st.modes_chosen.clone(),
                x_value: st.x_value,
                text: st.ability_text.clone(),
                ability_index: st.ability_ordinal,
            }
        })
        .collect();

    // Feed redacted belief facts (revealed opponent hand cards & library pins) to `ShadowSession`.
    let mut known = Vec::new();
    for pv in &obs.players {
        if let Some(sb) = belief.seat_belief(pv.seat) {
            if pv.seat != viewer {
                for kc in &sb.known_hand_cards {
                    known.push(KnownRec {
                        owner_seat: seat_str(pv.seat),
                        zone: "hand".to_owned(),
                        card_name: kc.full_name.clone(),
                        object_id: None,
                        position_from_top: None,
                        position_from_bottom: None,
                        how: "revealed".to_owned(),
                    });
                }
            }
            for lp in &sb.known_library {
                let (pt, pb) = match lp.placement {
                    KnownLibraryPlacement::ExactFromTop { index } => (Some(index), None),
                    KnownLibraryPlacement::ExactFromBottom { index } => (None, Some(index)),
                    KnownLibraryPlacement::InTopRange {
                        start_inclusive, ..
                    } => (Some(start_inclusive), None),
                };
                known.push(KnownRec {
                    owner_seat: seat_str(pv.seat),
                    zone: "library".to_owned(),
                    card_name: lp.card.full_name.clone(),
                    object_id: lp.active_handle.map(|h| h.to_string()),
                    position_from_top: pt,
                    position_from_bottom: pb,
                    how: "known".to_owned(),
                });
            }
        }
    }

    Observation {
        viewer: seat_str(viewer),
        turn: obs.turn,
        phase_step: phase_step.to_owned(),
        active_seat: seat_str(obs.active_seat),
        priority_seat: obs.priority_seat.map(seat_str),
        passed_seats: Vec::new(),
        players,
        stack,
        known,
    }
}

fn zone_obj_to_sb(
    z: &ZoneObjectView,
    zone_name: &str,
    card_types: &BTreeMap<String, Vec<String>>,
    pool: Option<&CardPool>,
) -> ObjRec {
    let types = z.card.as_ref().map_or_else(Vec::new, |c| {
        card_types
            .get(&c.full_name)
            .cloned()
            .or_else(|| pool.map(|p| p.card_types_for_ref(c)))
            .unwrap_or_default()
    });
    ObjRec {
        object_id: z.handle.to_string(),
        card_name: z.card.as_ref().map(|c| c.full_name.clone()),
        full_name: z.card.as_ref().map(|c| c.full_name.clone()),
        owner_seat: seat_str(z.owner),
        controller_seat: seat_str(z.owner),
        zone: zone_name.to_owned(),
        types,
        subtypes: Vec::new(),
        supertypes: Vec::new(),
        colors: Vec::new(),
        keywords: Vec::new(),
        mana_cost: None,
        mana_value: 0,
        power: None,
        toughness: None,
        face_down: z.face_down,
        is_token: false,
        copy: false,
    }
}

fn perm_to_sb(p: &PermanentView) -> PermanentRec {
    let obj = ObjRec {
        object_id: p.handle.to_string(),
        card_name: p.card.as_ref().map(|c| c.full_name.clone()),
        full_name: p.card.as_ref().map(|c| c.full_name.clone()),
        owner_seat: seat_str(p.owner),
        controller_seat: seat_str(p.controller),
        zone: "battlefield".to_owned(),
        types: p.derived.types.clone(),
        subtypes: p.derived.subtypes.clone(),
        supertypes: p.derived.supertypes.clone(),
        colors: p.derived.colors.clone(),
        keywords: kw_strings(&p.derived.keywords),
        mana_cost: p.derived.mana_cost.clone(),
        mana_value: p.derived.mana_value,
        power: p.derived.power,
        toughness: p.derived.toughness,
        face_down: p.face_down,
        is_token: p.is_token,
        copy: false,
    };
    PermanentRec {
        obj,
        tapped: p.tapped,
        summoning_sick: p.summoning_sick,
        damage: p.damage_marked,
        attacking: p.attacking.is_some(),
        blocking: !p.blocking.is_empty(),
        blocked_attackers: p.blocking.iter().map(ToString::to_string).collect(),
        phased_out: false,
        statuses: Vec::new(),
        class_level: None,
        chosen: Vec::new(),
        counters: p.counters.clone(),
        attached_to: p.attached_to.and_then(|t| match t {
            TargetRef::Object { handle } => Some(handle.to_string()),
            TargetRef::Player { .. } => None,
        }),
    }
}

fn kw_strings(kws: &[KeywordInstance]) -> Vec<String> {
    kws.iter()
        .map(|k| match k {
            KeywordInstance::Simple { name }
            | KeywordInstance::WithCost { name, .. }
            | KeywordInstance::WithQuality { name, .. }
            | KeywordInstance::WithAmount { name, .. } => name.clone(),
        })
        .collect()
}
