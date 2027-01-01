#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! `GxBot`: Gaussian tactical Guest Bot for `magic-table/v1` supporting both
//! local stdio NDJSON and remote WebSocket play across 2..=8 seats.

use std::collections::BTreeSet;
use std::path::PathBuf;

use magic_table_botkit::client::{
    BotHandler, ChooseContext, GameStartInfo, RejectedContext, first_legal_answer,
};
use magic_table_botkit::{CastPlanCache, DeckPosterior};
use magic_table_proto::decision::{AttackPick, BlockPick};
use magic_table_proto::{
    ActionCode, AnswerSpec, AttackTargetRef, BotCapabilities, BotTier, ChoiceId, DecisionAnswer,
    DecisionPurpose, KeywordInstance, ManaMode, ObjHandle, PermanentView, PhaseKind, PromptSpec,
    SeatId, SeatObservation, TargetRef,
};

use crate::shadow::{ShadowTreeEngine, TreeSearchOptions};

/// Operating mode for [`GxBot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GxBotMode {
    /// Gaussian PUCT shadow tree search (`gx-server::shadow` + `gx-search`, default).
    #[default]
    Tree,
    /// Lightweight baseline heuristic fallback.
    Heuristic,
}

/// Configuration for [`GxBot`].
#[derive(Clone, Debug)]
pub struct GxBotConfig {
    pub name: String,
    pub mode: GxBotMode,
    /// PUCT simulations per decision (default 100 without `--net`, 400 with `--net`).
    pub sims: Option<u32>,
    /// Per-decision wall-clock deadline in milliseconds (default 250 ms).
    pub deadline_ms: u64,
    /// Optional `.gxn` neural network weights path.
    pub net_path: Option<PathBuf>,
}

impl Default for GxBotConfig {
    fn default() -> Self {
        Self {
            name: "gaussian-bot".to_owned(),
            mode: GxBotMode::Tree,
            sims: None,
            deadline_ms: 250,
            net_path: None,
        }
    }
}

/// Gaussian Guest Bot combining `gx-server::shadow` + `gx-search` PUCT tree
/// search over redacted `SeatObservation` + `DeckPosterior` (with fast
/// heuristic fallback for 3+ player multiplayer or `--mode heuristic`).
pub struct GxBot {
    name: String,
    mode: GxBotMode,
    tree: Option<ShadowTreeEngine>,
    plan_cache: CastPlanCache,
    posteriors: std::collections::BTreeMap<SeatId, DeckPosterior>,
    rejected_choices: BTreeSet<ChoiceId>,
    spent_abilities: std::collections::BTreeMap<(Option<ObjHandle>, Option<u32>), u8>,
    last_turn: u32,
    last_decision_seq: u64,
    last_cursor_seq: u64,
    last_priority_cursor_seq: u64,
    last_priority_choice: Option<ChoiceId>,
}

impl GxBot {
    /// Creates a new Gaussian Guest Bot with default PUCT tree search (falling
    /// back to heuristic if the Oracle release is unavailable).
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let cfg = GxBotConfig {
            name: name.into(),
            ..GxBotConfig::default()
        };
        Self::with_config(cfg.clone()).unwrap_or_else(|_| Self {
            name: cfg.name,
            mode: GxBotMode::Heuristic,
            tree: None,
            plan_cache: CastPlanCache::new(),
            posteriors: std::collections::BTreeMap::new(),
            rejected_choices: BTreeSet::new(),
            spent_abilities: std::collections::BTreeMap::new(),
            last_turn: 0,
            last_decision_seq: 0,
            last_cursor_seq: 0,
            last_priority_cursor_seq: 0,
            last_priority_choice: None,
        })
    }

    /// Creates a Gaussian Guest Bot from an explicit [`GxBotConfig`].
    ///
    /// # Errors
    /// Returns an error if `GxBotMode::Tree` is selected and the Oracle pool
    /// or `--net` weights cannot be loaded.
    pub fn with_config(cfg: GxBotConfig) -> Result<Self, String> {
        let tree = match cfg.mode {
            GxBotMode::Tree => {
                let default_sims = if cfg.net_path.is_some() { 400 } else { 100 };
                let opts = TreeSearchOptions {
                    sims: cfg.sims.unwrap_or(default_sims),
                    deadline_ms: cfg.deadline_ms,
                    net_path: cfg.net_path,
                    seed: 0x6a09_e667_f3bc_c908,
                };
                Some(ShadowTreeEngine::new(&opts)?)
            }
            GxBotMode::Heuristic => None,
        };
        Ok(Self {
            name: cfg.name,
            mode: cfg.mode,
            tree,
            plan_cache: CastPlanCache::new(),
            posteriors: std::collections::BTreeMap::new(),
            rejected_choices: BTreeSet::new(),
            spent_abilities: std::collections::BTreeMap::new(),
            last_turn: 0,
            last_decision_seq: 0,
            last_cursor_seq: 0,
            last_priority_cursor_seq: 0,
            last_priority_choice: None,
        })
    }

    fn choose_action(
        &self,
        obs: Option<&SeatObservation>,
        purpose: &DecisionPurpose,
        options: &[magic_table_proto::ActionOption],
        me: SeatId,
    ) -> Option<ChoiceId> {
        // Mulligan heuristic: keep hands with 2..=5 lands (or <= 5 cards left).
        if *purpose == DecisionPurpose::MulliganKeepOrToss {
            let keep_opt = options.iter().find(|o| {
                o.semantic.action == Some(ActionCode::Accept)
                    || o.semantic.boolean_value == Some(true)
            });
            let mull_opt = options.iter().find(|o| {
                o.semantic.action == Some(ActionCode::Decline)
                    || o.semantic.boolean_value == Some(false)
            });
            if let (Some(obs), Some(keep), Some(mull)) = (obs, keep_opt, mull_opt)
                && let Some(p) = obs.players.iter().find(|p| p.seat == me)
                && let Some(hand) = &p.hand
            {
                let lands = hand
                    .iter()
                    .filter(|c| is_basic_or_land_name(c.card.as_ref()))
                    .count();
                let should_keep = hand.len() <= 5 || (2..=5).contains(&lands);
                return Some(if should_keep {
                    keep.choice_id.clone()
                } else {
                    mull.choice_id.clone()
                });
            }
            return keep_opt
                .or_else(|| options.first())
                .map(|o| o.choice_id.clone());
        }

        // Score all legal options tactically; avoid passing if productive plays exist.
        let mut best: Option<(i32, ChoiceId)> = None;
        for opt in options {
            if self.rejected_choices.contains(&opt.choice_id) {
                continue;
            }
            if self
                .plan_cache
                .is_blacklisted(self.last_cursor_seq, &opt.choice_id)
                || self.is_ability_exhausted(opt)
            {
                continue;
            }
            let mut score = match opt.semantic.action {
                Some(ActionCode::PlayLand) => 120,
                Some(ActionCode::CastSpell) => {
                    let is_my_main = obs.is_some_and(|o| {
                        o.active_seat == me
                            && matches!(
                                o.phase,
                                PhaseKind::PrecombatMain | PhaseKind::PostcombatMain
                            )
                    });
                    let card_name = opt
                        .semantic
                        .card
                        .as_ref()
                        .map_or("", |c| c.face_name.as_str());
                    if is_burn_or_removal(card_name) {
                        95
                    } else if is_my_main {
                        105
                    } else {
                        85
                    }
                }
                Some(ActionCode::ActivateAbility | ActionCode::KeywordBoardAction) => 70,
                Some(ActionCode::TakeSpecialAction) => 75,
                Some(ActionCode::Accept | ActionCode::PlayFirst | ActionCode::ApplyReplacement) => {
                    60
                }
                Some(ActionCode::ActivateManaAbility) => -10,
                Some(ActionCode::PassPriority) => 0,
                Some(ActionCode::Decline | ActionCode::DrawFirst) => -5,
                None => 10,
            };
            // Don't pump/burn on an empty board if no targets matter; slight preference for higher-impact spells.
            if let Some(o) = obs
                && opt.semantic.action == Some(ActionCode::CastSpell)
                && !o.stack.is_empty()
            {
                score -= 10;
            }
            if best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, opt.choice_id.clone()));
            }
        }
        best.map(|(_, cid)| cid)
    }

    fn is_ability_exhausted(&self, opt: &magic_table_proto::ActionOption) -> bool {
        matches!(
            opt.semantic.action,
            Some(ActionCode::ActivateAbility | ActionCode::KeywordBoardAction)
        ) && self
            .spent_abilities
            .get(&(opt.semantic.source_handle, opt.semantic.ability_ordinal))
            .copied()
            .unwrap_or(0)
            >= 2
    }

    fn record_ability_use(&mut self, spec: &PromptSpec, cid: &ChoiceId) {
        if let PromptSpec::SelectAction { options } = spec
            && let Some(opt) = options.iter().find(|o| &o.choice_id == cid)
            && matches!(
                opt.semantic.action,
                Some(ActionCode::ActivateAbility | ActionCode::KeywordBoardAction)
            )
        {
            let count = self
                .spent_abilities
                .entry((opt.semantic.source_handle, opt.semantic.ability_ordinal))
                .or_insert(0);
            *count = count.saturating_add(1);
        }
    }

    fn choose_targets(
        obs: Option<&SeatObservation>,
        slots: &[magic_table_proto::TargetSlotSpec],
        me: SeatId,
    ) -> AnswerSpec {
        let mut out = Vec::with_capacity(slots.len());
        for slot in slots {
            let mut ranked: Vec<(i32, ChoiceId)> = slot
                .candidates
                .iter()
                .map(|c| {
                    let score = match c.target {
                        TargetRef::Player { seat } => {
                            if seat != me {
                                100
                            } else {
                                -100
                            }
                        }
                        TargetRef::Object { handle } => {
                            if let Some(o) = obs {
                                score_object_target(o, handle, me)
                            } else {
                                10
                            }
                        }
                    };
                    (score, c.choice_id.clone())
                })
                .collect();
            ranked.sort_by_key(|a| std::cmp::Reverse(a.0));
            let take_n = usize::try_from(slot.min.max(1).min(slot.max)).unwrap_or(1);
            let picks = ranked
                .into_iter()
                .take(take_n)
                .map(|(_, cid)| cid)
                .collect();
            out.push(magic_table_proto::TargetSlotPick {
                slot_id: slot.slot_id,
                picks,
            });
        }
        AnswerSpec::Targets { slots: out }
    }

    fn choose_attackers(
        obs: Option<&SeatObservation>,
        eligible: &[magic_table_proto::AttackerSpec],
        me: SeatId,
    ) -> AnswerSpec {
        let mut attacks = Vec::new();
        let opp_max_blocker_power = obs.map_or(0, |o| max_untapped_opponent_blocker_power(o, me));
        for spec in eligible {
            let Some(target_opt) =
                spec.targets
                    .iter()
                    .find(|t| t.must_attack_target)
                    .or_else(|| {
                        // Prefer attacking the opponent with lowest life!
                        spec.targets.iter().min_by_key(|t| match t.target {
                            AttackTargetRef::Player { seat } => obs
                                .and_then(|o| o.players.iter().find(|p| p.seat == seat))
                                .map_or(20, |p| p.life),
                            AttackTargetRef::Planeswalker { .. }
                            | AttackTargetRef::Battle { .. } => 15,
                        })
                    })
            else {
                continue;
            };
            let should_attack = if spec.must_attack {
                true
            } else if let Some(o) = obs
                && let Some(perm) = find_permanent(o, spec.attacker)
            {
                let power = perm.derived.power.unwrap_or(0);
                let toughness = perm.derived.toughness.unwrap_or(0);
                let has_flying = has_keyword(perm, "flying");
                let has_evasion =
                    has_flying || has_keyword(perm, "menace") || has_keyword(perm, "trample");
                let has_vigilance = has_keyword(perm, "vigilance");
                power > 0
                    && (has_evasion
                        || has_vigilance
                        || toughness > opp_max_blocker_power
                        || power >= opp_max_blocker_power)
            } else {
                true
            };
            if should_attack {
                attacks.push(AttackPick {
                    attacker: spec.attacker,
                    target: target_opt.target,
                });
            }
        }
        AnswerSpec::Attackers {
            attacks,
            bands: Vec::new(),
        }
    }

    fn choose_blockers(
        obs: Option<&SeatObservation>,
        eligible: &[magic_table_proto::BlockerSpec],
        constraints: &[magic_table_proto::AttackerConstraint],
    ) -> AnswerSpec {
        let mut blocks = Vec::new();
        let mut blocked_counts: std::collections::BTreeMap<ObjHandle, u32> =
            std::collections::BTreeMap::new();
        let menace_min = |atk: ObjHandle| -> u32 {
            constraints
                .iter()
                .find(|c| c.attacker == atk)
                .map_or(1, |c| c.min_blockers_if_blocked.max(1))
        };

        for spec in eligible {
            if spec.max_attackers == 0 {
                continue;
            }
            let Some(o) = obs else {
                continue;
            };
            let Some(blocker) = find_permanent(o, spec.blocker) else {
                continue;
            };
            let bp = blocker.derived.power.unwrap_or(0);
            let bt = blocker.derived.toughness.unwrap_or(0);
            // Pick best favorable block (kills attacker or survives without dying, or blocks big threat).
            let mut best_atk: Option<(i32, ObjHandle)> = None;
            for &atk_h in &spec.valid_attackers {
                if menace_min(atk_h) > 1 {
                    continue;
                }
                let Some(atk) = find_permanent(o, atk_h) else {
                    continue;
                };
                if has_keyword(atk, "menace") {
                    continue;
                }
                let ap = atk.derived.power.unwrap_or(0);
                let at = atk.derived.toughness.unwrap_or(0);
                let kills_atk = bp >= at || has_keyword(blocker, "deathtouch");
                let survives = bt > ap && !has_keyword(atk, "deathtouch");
                let score = if kills_atk && survives {
                    200 + ap * 10
                } else if survives {
                    100 + ap * 8
                } else if kills_atk && ap >= bp {
                    60 + ap * 5
                } else if spec.must_block || ap >= 4 {
                    20 + ap * 3
                } else {
                    -10
                };
                if score > 0 && best_atk.as_ref().is_none_or(|(b, _)| score > *b) {
                    best_atk = Some((score, atk_h));
                }
            }
            if let Some((_, atk_h)) = best_atk {
                *blocked_counts.entry(atk_h).or_insert(0) += 1;
                blocks.push(BlockPick {
                    blocker: spec.blocker,
                    attackers: vec![atk_h],
                });
            }
        }
        AnswerSpec::Blockers { blocks }
    }
}

impl BotHandler for GxBot {
    fn capabilities(&self) -> BotCapabilities {
        BotCapabilities {
            bot_name: self.name.clone(),
            engine_family: "gaussian".to_owned(),
            bot_tier: if self.mode == GxBotMode::Tree && self.tree.is_some() {
                BotTier::Tier1SnapshotSearch
            } else {
                BotTier::Tier0RedactedPolicy
            },
            requires_open_decklist: false,
            max_seats: 8,
            preferred_mana_mode: ManaMode::EngineAutopay,
        }
    }

    fn on_game_start(&mut self, info: &GameStartInfo) {
        self.plan_cache.clear_plan();
        self.rejected_choices.clear();
        self.spent_abilities.clear();
        self.last_turn = 0;
        self.last_decision_seq = 0;
        self.last_cursor_seq = 0;
        self.last_priority_cursor_seq = 0;
        self.last_priority_choice = None;
        self.posteriors.clear();
        for (&seat, disclosed) in &info.other_decks {
            self.posteriors
                .insert(seat, DeckPosterior::from_disclosed(seat, disclosed, None));
        }
        if let Some(tree) = self.tree.as_mut() {
            tree.on_game_start(info);
        }
    }

    fn choose(&mut self, ctx: &ChooseContext<'_>) -> DecisionAnswer {
        if ctx.prompt.decision_seq != self.last_decision_seq {
            self.rejected_choices.clear();
            self.last_decision_seq = ctx.prompt.decision_seq;
        }
        if ctx.cursor.seq != self.last_cursor_seq {
            self.last_cursor_seq = ctx.cursor.seq;
            self.plan_cache.prune_blacklist_before(ctx.cursor.seq);
        }
        if let Some(o) = ctx.observation
            && o.turn != self.last_turn
        {
            self.last_turn = o.turn;
            self.spent_abilities.clear();
        }
        if ctx.prompt.cancel_only && ctx.prompt.can_cancel {
            if let Some(cid) = self.last_priority_choice.clone() {
                self.plan_cache
                    .blacklist_choice(self.last_priority_cursor_seq, cid);
            }
            return DecisionAnswer::Cancel {
                interaction_id: ctx.prompt.interaction_id.clone(),
            };
        }
        let mut blocked = self.rejected_choices.clone();
        if let Some(set) = self.plan_cache.blacklisted_for_seq(ctx.cursor.seq) {
            blocked.extend(set.iter().cloned());
        }
        if let PromptSpec::SelectAction { options } = &ctx.prompt.spec {
            for opt in options {
                if self.is_ability_exhausted(opt) {
                    blocked.insert(opt.choice_id.clone());
                }
            }
        }
        if let Some(tree) = self.tree.as_mut()
            && tree.is_active()
            && let Some(payload) = tree.choose(ctx, &blocked)
        {
            if ctx.prompt.purpose == DecisionPurpose::Priority
                && let AnswerSpec::Choose { ref choice_id } = payload
            {
                self.last_priority_cursor_seq = ctx.cursor.seq;
                self.last_priority_choice = Some(choice_id.clone());
                self.record_ability_use(&ctx.prompt.spec, choice_id);
            }
            return DecisionAnswer::Submit {
                interaction_id: ctx.prompt.interaction_id.clone(),
                payload,
            };
        }
        let me = ctx.prompt.controller_seat;
        let obs = ctx.observation;

        let payload = match &ctx.prompt.spec {
            PromptSpec::SelectAction { options } => {
                if let Some(cid) = self.choose_action(obs, &ctx.prompt.purpose, options, me) {
                    if ctx.prompt.purpose == DecisionPurpose::Priority {
                        self.last_priority_cursor_seq = ctx.cursor.seq;
                        self.last_priority_choice = Some(cid.clone());
                        self.record_ability_use(&ctx.prompt.spec, &cid);
                    }
                    AnswerSpec::Choose { choice_id: cid }
                } else {
                    return first_legal_answer(ctx.prompt, &blocked);
                }
            }
            PromptSpec::SelectTargets { slots, .. } => Self::choose_targets(obs, slots, me),
            PromptSpec::DeclareAttackers {
                attackers,
                allow_bands: _,
            } => Self::choose_attackers(obs, attackers, me),
            PromptSpec::DeclareBlockers {
                blockers,
                attacker_constraints,
            } => Self::choose_blockers(obs, blockers, attacker_constraints),
            PromptSpec::PayMana {
                can_confirm_auto, ..
            } => {
                if *can_confirm_auto {
                    AnswerSpec::Mana(magic_table_proto::ManaAnswer::ConfirmAuto)
                } else if ctx.prompt.can_cancel {
                    if let Some(cid) = self.last_priority_choice.clone() {
                        self.plan_cache
                            .blacklist_choice(self.last_priority_cursor_seq, cid);
                    }
                    return DecisionAnswer::Cancel {
                        interaction_id: ctx.prompt.interaction_id.clone(),
                    };
                } else {
                    return first_legal_answer(ctx.prompt, &blocked);
                }
            }
            PromptSpec::SelectModes { .. }
            | PromptSpec::ChooseNumber { .. }
            | PromptSpec::AssignAmounts { .. }
            | PromptSpec::SelectObjects { .. }
            | PromptSpec::ArrangeCards { .. }
            | PromptSpec::OrderObjects { .. }
            | PromptSpec::AssignCombatDamage { .. }
            | PromptSpec::ChooseValue { .. }
            | PromptSpec::MatchControl { .. } => {
                return first_legal_answer(ctx.prompt, &blocked);
            }
        };

        DecisionAnswer::Submit {
            interaction_id: ctx.prompt.interaction_id.clone(),
            payload,
        }
    }

    fn on_action_rejected(&mut self, ctx: &RejectedContext<'_>) -> DecisionAnswer {
        if ctx.prompt.can_cancel {
            if let Some(cid) = self.last_priority_choice.clone() {
                self.plan_cache
                    .blacklist_choice(self.last_priority_cursor_seq, cid);
            }
            return DecisionAnswer::Cancel {
                interaction_id: ctx.prompt.interaction_id.clone(),
            };
        }
        if matches!(ctx.prompt.spec, PromptSpec::DeclareAttackers { .. }) {
            return DecisionAnswer::Submit {
                interaction_id: ctx.prompt.interaction_id.clone(),
                payload: AnswerSpec::Attackers {
                    attacks: Vec::new(),
                    bands: Vec::new(),
                },
            };
        }
        if matches!(ctx.prompt.spec, PromptSpec::DeclareBlockers { .. }) {
            return DecisionAnswer::Submit {
                interaction_id: ctx.prompt.interaction_id.clone(),
                payload: AnswerSpec::Blockers { blocks: Vec::new() },
            };
        }
        first_legal_answer(ctx.prompt, &self.rejected_choices)
    }
}

fn find_permanent(obs: &SeatObservation, handle: ObjHandle) -> Option<&PermanentView> {
    obs.players
        .iter()
        .flat_map(|p| p.battlefield.iter())
        .find(|perm| perm.handle == handle)
}

fn has_keyword(perm: &PermanentView, kw: &str) -> bool {
    perm.derived.keywords.iter().any(|k| match k {
        KeywordInstance::Simple { name }
        | KeywordInstance::WithCost { name, .. }
        | KeywordInstance::WithQuality { name, .. }
        | KeywordInstance::WithAmount { name, .. } => name == kw,
    })
}

fn max_untapped_opponent_blocker_power(obs: &SeatObservation, me: SeatId) -> i32 {
    obs.players
        .iter()
        .filter(|p| p.seat != me)
        .flat_map(|p| p.battlefield.iter())
        .filter(|perm| !perm.tapped && perm.derived.types.iter().any(|t| t == "Creature"))
        .map(|perm| perm.derived.power.unwrap_or(0))
        .max()
        .unwrap_or(0)
}

fn score_object_target(obs: &SeatObservation, handle: ObjHandle, me: SeatId) -> i32 {
    if let Some(perm) = find_permanent(obs, handle) {
        let power = perm.derived.power.unwrap_or(1);
        let toughness = perm.derived.toughness.unwrap_or(1);
        if perm.controller != me {
            80 + power * 10 + toughness * 2
        } else {
            // Friendly creature (might be a pump spell like Giant Growth if opponent has none, else avoid damaging own)
            -20 + power * 2
        }
    } else {
        5
    }
}

fn is_basic_or_land_name(card: Option<&magic_table_proto::CardRef>) -> bool {
    let Some(c) = card else {
        return false;
    };
    matches!(
        c.face_name.as_str(),
        "Plains"
            | "Island"
            | "Swamp"
            | "Mountain"
            | "Forest"
            | "Wastes"
            | "Snow-Covered Plains"
            | "Snow-Covered Island"
            | "Snow-Covered Swamp"
            | "Snow-Covered Mountain"
            | "Snow-Covered Forest"
    )
}

fn is_burn_or_removal(name: &str) -> bool {
    matches!(
        name,
        "Lightning Bolt" | "Shock" | "Swords to Plowshares" | "Doom Blade" | "Murder" | "Terror"
    )
}
