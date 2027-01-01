#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! `GxHost`: `magic-table/v1` Host Engine over Gaussian's `n4::Store` (2..=4 seats).

use std::collections::BTreeMap;
use std::sync::Arc;

use gx_core::control::{self, Ctx, Decision, DecisionKind as DK, Env, Outcome, commander, game};
use gx_core::legal::{self, Sink, class, class_of};
use gx_policy::mode::PlayMode;
use gx_prog::format::FormatId;
use gx_state::event::{Purpose, SourceFlag};
use gx_state::journal::{Full, NoJournal};
use gx_state::rng::{ChanceError, ChanceSource, Rng, Xoshiro256};
use gx_state::scratch::n4::Scratch;
use gx_state::store::n4::{Derived, Store};
use magic_table_proto::messages::ViewerProjectionBundle;
use magic_table_proto::{
    AnswerSpec, CastMethodTag, CombatDamageMode, DecisionAnswer, DeckDisclosure, HostCapabilities,
    HostToRunnerMessage, InFlightAnnouncement, ManaAnswer, ManaMode, PROTOCOL_MINOR,
    PROTOCOL_VERSION, RejectionReasonCode, RunnerToHostMessage, SeatId, TerminalReason,
};
use magic_table_transport::{FrameLimits, StdioNdjsonTransport, SyncTransport, TransportError};

use crate::events::{EventCollector, RecordedEvent, project_events};
use crate::handles::ViewerStreamState;
use crate::pool::{CardPool, LinkedProgram};
use crate::project::project_observation;
use crate::prompt::{
    ActivePromptMapping, MappingKind, attack_target_key, build_prompt, is_in_flight_announcement,
};

type FullCx<'a, 'b, C> = Ctx<'a, 'b, Full, EventCollector, Store, C>;
type ReadCx<'a, 'b, C> = Ctx<'a, 'b, NoJournal, (), Store, C>;

/// Deterministic chance source using `Xoshiro256::from_seed(host_seed)` for all
/// shuffles and gameplay rolls, while fixing `Purpose::Seating` to Seat 0 so
/// pregame starting order is deterministic and Hidden-Twin-invariant.
#[derive(Clone, Copy)]
struct FixedSeatingChance {
    rng: Rng,
}

impl FixedSeatingChance {
    fn from_seed(seed: u64) -> Self {
        Self {
            rng: Rng::new(Xoshiro256::from_seed(seed)),
        }
    }
}

impl ChanceSource for FixedSeatingChance {
    const FLAG: SourceFlag = SourceFlag::Tape;

    fn chance(&mut self, purpose: Purpose, bound: u32) -> Result<u32, ChanceError> {
        if purpose == Purpose::Seating && bound > 0 {
            return Ok(0);
        }
        self.rng.chance(purpose, bound)
    }

    fn shuffle(&mut self, order: &mut [u16]) -> Result<(), ChanceError> {
        self.rng.shuffle(order)
    }
}

/// Pre-announcement CR 601.2i rollback checkpoint.
#[derive(Clone)]
struct AnnouncementCheckpoint {
    actor: SeatId,
    store: Box<Store>,
    derived: Box<Derived>,
    chance: FixedSeatingChance,
    decision: Option<Decision>,
    raw_codes: Vec<u32>,
    viewer_states: Vec<ViewerStreamState>,
    public_state: Option<ViewerStreamState>,
    cached_seat_bundles: BTreeMap<SeatId, ViewerProjectionBundle>,
    cached_public_bundle: Option<ViewerProjectionBundle>,
    pending_rows: Vec<RecordedEvent>,
    announcement: InFlightAnnouncement,
}

/// Live game instance hosted by [`GxHost`].
struct GxGame {
    game_id: String,
    num_seats: u8,
    starting_life: i32,
    emit_public_view: bool,
    play_mode: PlayMode,
    linked: Arc<LinkedProgram>,
    store: Box<Store>,
    derived: Box<Derived>,
    scratch: Box<Scratch>,
    chance: FixedSeatingChance,
    collector: EventCollector,
    posed: Option<(Decision, Vec<u32>)>,
    active_prompt: Option<ActivePromptMapping>,
    decision_seq: u64,
    viewer_states: Vec<ViewerStreamState>,
    public_state: Option<ViewerStreamState>,
    last_seat_bundles: BTreeMap<SeatId, ViewerProjectionBundle>,
    last_public_bundle: Option<ViewerProjectionBundle>,
    checkpoint: Option<AnnouncementCheckpoint>,
    finished: bool,
    winners: Vec<SeatId>,
    terminal_reason: Option<TerminalReason>,
}

/// Gaussian Host implementing the `magic-table/v1` Host protocol over stdio NDJSON.
pub struct GxHost {
    pool: CardPool,
    linked_cache: BTreeMap<String, Arc<LinkedProgram>>,
    games: BTreeMap<String, GxGame>,
}

impl GxHost {
    /// Loads the Gaussian oracle pool and creates a new host instance.
    pub fn new() -> Result<Self, String> {
        let pool = CardPool::load()?;
        Ok(Self {
            pool,
            linked_cache: BTreeMap::new(),
            games: BTreeMap::new(),
        })
    }

    /// Advertised host capabilities.
    #[must_use]
    pub fn capabilities(&self) -> HostCapabilities {
        HostCapabilities {
            engine_name: "gaussian".to_owned(),
            engine_version: env!("CARGO_PKG_VERSION").to_owned(),
            rules_edition: "2026-04-cr".to_owned(),
            card_catalog_digest: self.pool.catalog_digest().to_owned(),
            min_seats: 2,
            max_seats: 4,
            supported_formats: vec![
                "freeform".to_owned(),
                "standard".to_owned(),
                "modern".to_owned(),
                "legacy".to_owned(),
                "vintage".to_owned(),
                "pauper".to_owned(),
                "commander".to_owned(),
            ],
            deck_disclosures: vec![DeckDisclosure::Open, DeckDisclosure::Closed],
            mana_modes: vec![ManaMode::EngineAutopay, ManaMode::InteractiveTap],
            combat_damage_modes: vec![
                CombatDamageMode::Manual,
                CombatDamageMode::AutoDefaultLethal,
            ],
            supports_modifier_facts: false,
            supports_loop_shortcuts: false,
            legacy_blocker_order: false,
        }
    }

    /// Runs the Host NDJSON loop on stdin/stdout until EOF.
    pub fn serve_stdio(&mut self) -> Result<(), TransportError> {
        let mut transport = StdioNdjsonTransport::from_process_stdio(FrameLimits::host_to_runner());
        loop {
            let req: RunnerToHostMessage = match transport.recv_json() {
                Ok(msg) => msg,
                Err(TransportError::Eof) => return Ok(()),
                Err(err) => return Err(err),
            };
            let reply = self.handle(req);
            transport.send_json(&reply)?;
        }
    }

    /// Handles a single `RunnerToHostMessage`.
    pub fn handle(&mut self, msg: RunnerToHostMessage) -> HostToRunnerMessage {
        match msg {
            RunnerToHostMessage::Hello { .. } => HostToRunnerMessage::HelloHostAck {
                protocol: PROTOCOL_VERSION.to_owned(),
                minor: PROTOCOL_MINOR,
                capabilities: self.capabilities(),
            },
            RunnerToHostMessage::ValidateDeck {
                request_id,
                format: _,
                deck,
            } => {
                let (valid, card_statuses) = self.pool.validate_deck(&deck);
                HostToRunnerMessage::ValidateDeckResult {
                    request_id,
                    valid,
                    card_statuses,
                }
            }
            RunnerToHostMessage::NewGame {
                game_id,
                format,
                host_seed,
                decks,
                starting_life,
                mana_mode,
                combat_damage_mode,
                emit_public_view,
            } => self.handle_new_game(
                game_id,
                &format,
                host_seed,
                &decks,
                starting_life,
                mana_mode,
                combat_damage_mode,
                emit_public_view,
            ),
            RunnerToHostMessage::Step {
                game_id,
                actor_seat,
                answer,
            } => self.handle_step(&game_id, actor_seat, answer),
            RunnerToHostMessage::ForceForfeit {
                game_id,
                seat,
                cause: _,
            } => self.handle_forfeit(&game_id, seat),
            RunnerToHostMessage::CloseGame { game_id } => {
                self.games.remove(&game_id);
                HostToRunnerMessage::GameClosed { game_id }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors NewGame wire message fields directly"
    )]
    fn handle_new_game(
        &mut self,
        game_id: String,
        format: &str,
        host_seed: u64,
        decks: &[magic_table_proto::DeckSpec],
        starting_life: i32,
        mana_mode: ManaMode,
        combat_damage_mode: CombatDamageMode,
        emit_public_view: bool,
    ) -> HostToRunnerMessage {
        if !(2..=4).contains(&decks.len()) {
            return HostToRunnerMessage::StepRejected {
                game_id,
                decision_seq: 0,
                interaction_id: magic_table_proto::InteractionId("init".to_owned()),
                reason_code: RejectionReasonCode::ConstraintUnsatisfied,
                detail: format!("gaussian supports 2..=4 seats, got {}", decks.len()),
            };
        }

        let cache_key = serde_json::to_string(decks).unwrap_or_default();
        let linked = if let Some(cached) = self.linked_cache.get(&cache_key) {
            Arc::clone(cached)
        } else {
            match self.pool.link_decks(decks) {
                Ok(lp) => {
                    self.linked_cache.insert(cache_key, Arc::clone(&lp));
                    lp
                }
                Err(err) => {
                    return HostToRunnerMessage::StepRejected {
                        game_id,
                        decision_seq: 0,
                        interaction_id: magic_table_proto::InteractionId("init".to_owned()),
                        reason_code: RejectionReasonCode::ConstraintUnsatisfied,
                        detail: format!("failed to link decks: {err}"),
                    };
                }
            }
        };

        let mut store = Box::new(Store::EMPTY);
        store.set_rng(&Xoshiro256::from_seed(host_seed));
        let mut derived = Box::new(Derived::ZERO);
        let mut scratch = Box::new(Scratch::ZERO);
        let mut chance = FixedSeatingChance::from_seed(host_seed);
        let mut collector = EventCollector::default();

        let autopay = mana_mode == ManaMode::EngineAutopay;
        let is_commander = format.eq_ignore_ascii_case("commander")
            && linked.commanders.iter().all(|c| !c.is_empty());
        let gx_format = if is_commander {
            FormatId::Commander as u8
        } else {
            FormatId::Vintage as u8
        };
        let deck_slices: Vec<&[u16]> = linked.decks.iter().map(Vec::as_slice).collect();
        let setup = game::Setup {
            decks: &deck_slices,
            life: u32::try_from(starting_life.max(1)).unwrap_or(20),
            format: gx_format,
        };
        let opts = game::Options { autopay };

        let start_res = {
            let mut env = Env::new(&mut chance, &linked.book, &mut *scratch);
            let mut cx = FullCx::new(&mut *store, &mut *derived, &mut collector, &mut env);
            if is_commander {
                let cmdr_slices: Vec<&[u16]> =
                    linked.commanders.iter().map(Vec::as_slice).collect();
                commander::start_with(&mut cx, &setup, &cmdr_slices, opts)
            } else {
                game::start_with(&mut cx, &setup, opts)
            }
        };

        if let Err(err) = start_res {
            return HostToRunnerMessage::StepRejected {
                game_id,
                decision_seq: 0,
                interaction_id: magic_table_proto::InteractionId("init".to_owned()),
                reason_code: RejectionReasonCode::ConstraintUnsatisfied,
                detail: format!("gaussian start_with failed: {err:?}"),
            };
        }

        let mut play_mode = if autopay {
            PlayMode::RL_AUTOPAY
        } else {
            PlayMode::MANUAL
        };
        // Never silently skip prompts when Manual combat damage is requested,
        // and keep forced decisions clean.
        if combat_damage_mode == CombatDamageMode::Manual {
            play_mode.combat_damage = gx_policy::mode::CombatDamageMode::Manual;
        } else {
            play_mode.combat_damage = gx_policy::mode::CombatDamageMode::DefaultLethal;
        }

        let num_seats = decks.len() as u8;
        let viewer_states = (0..num_seats)
            .map(|s| ViewerStreamState::new(Some(SeatId(s))))
            .collect();
        let public_state = emit_public_view.then(|| ViewerStreamState::new(None));

        let mut game = GxGame {
            game_id: game_id.clone(),
            num_seats,
            starting_life,
            emit_public_view,
            play_mode,
            linked,
            store,
            derived,
            scratch,
            chance,
            collector,
            posed: None,
            active_prompt: None,
            decision_seq: 0,
            viewer_states,
            public_state,
            last_seat_bundles: BTreeMap::new(),
            last_public_bundle: None,
            checkpoint: None,
            finished: false,
            winners: Vec::new(),
            terminal_reason: None,
        };

        if let Err(err) = game.step_and_advance(None) {
            return HostToRunnerMessage::StepRejected {
                game_id,
                decision_seq: 0,
                interaction_id: magic_table_proto::InteractionId("init".to_owned()),
                reason_code: RejectionReasonCode::ConstraintUnsatisfied,
                detail: format!("initial step failed: {err}"),
            };
        }

        // Discard raw setup rows so Hidden-Twin pregame projection starts cleanly from initial snapshot.
        let _ = game.collector.drain_rows();
        let reply = game.build_step_result(true, &[]);
        self.games.insert(game_id, game);
        reply
    }

    fn handle_step(
        &mut self,
        game_id: &str,
        actor_seat: SeatId,
        answer: DecisionAnswer,
    ) -> HostToRunnerMessage {
        let Some(game) = self.games.get_mut(game_id) else {
            return HostToRunnerMessage::StepRejected {
                game_id: game_id.to_owned(),
                decision_seq: 0,
                interaction_id: magic_table_proto::InteractionId("missing".to_owned()),
                reason_code: RejectionReasonCode::StaleInteractionId,
                detail: format!("unknown game_id '{game_id}'"),
            };
        };
        game.apply_wire_answer(actor_seat, answer)
    }

    fn handle_forfeit(&mut self, game_id: &str, seat: SeatId) -> HostToRunnerMessage {
        let Some(game) = self.games.get_mut(game_id) else {
            return HostToRunnerMessage::StepRejected {
                game_id: game_id.to_owned(),
                decision_seq: 0,
                interaction_id: magic_table_proto::InteractionId("missing".to_owned()),
                reason_code: RejectionReasonCode::StaleInteractionId,
                detail: format!("unknown game_id '{game_id}'"),
            };
        };
        game.concede_seat(seat)
    }
}

impl GxGame {
    fn step_one(&mut self, ans: Option<(u32, u16)>) -> Result<(), String> {
        let out = {
            let mut env = Env::new(&mut self.chance, &self.linked.book, &mut *self.scratch);
            match ans {
                Some((tag, idx)) => control::apply::<Full, _, _, _>(
                    &mut *self.store,
                    &mut *self.derived,
                    &mut self.collector,
                    &mut env,
                    tag,
                    idx,
                ),
                None => control::step::<Full, _, _, _>(
                    &mut *self.store,
                    &mut *self.derived,
                    &mut self.collector,
                    &mut env,
                ),
            }
        }
        .map_err(|e| format!("engine error: {e:?}"))?;

        match out {
            Outcome::Decision(d) => {
                let codes = self.collect_legal_codes(&d);
                self.posed = Some((d, codes));
                Ok(())
            }
            Outcome::Over => {
                self.posed = None;
                self.active_prompt = None;
                self.finished = true;
                self.winners = self.read_winners();
                self.terminal_reason = Some(if self.winners.is_empty() {
                    TerminalReason::Draw
                } else {
                    TerminalReason::RulesOutcome
                });
                Ok(())
            }
            Outcome::Halt(fk) => Err(format!("engine halted at frame {fk:?}")),
        }
    }

    fn collect_legal_codes(&mut self, d: &Decision) -> Vec<u32> {
        let mut cs =
            legal::posed(&*self.scratch, &*self.store, d).map_or_else(Vec::new, <[u32]>::to_vec);
        if cs.is_empty() && d.count > 0 {
            cs.resize(usize::from(d.count), 0);
            let n = {
                let mut log = ();
                let mut sink = Sink::all(&mut cs);
                let mut env = Env::new(&mut self.chance, &self.linked.book, &mut *self.scratch);
                let mut cx = ReadCx::new(&mut *self.store, &mut *self.derived, &mut log, &mut env);
                if let Some(f) = cx.frame(d.frame) {
                    legal::enumerate(&mut cx, f, d.kind, &mut sink);
                }
                sink.count() as usize
            };
            cs.truncate(n);
        }
        cs
    }

    fn step_and_advance(&mut self, ans: Option<(u32, u16)>) -> Result<(), String> {
        self.step_one(ans)?;
        for _ in 0..512 {
            let Some((d, ref codes)) = self.posed else {
                return Ok(());
            };
            // Always surface interactive combat, priority, mulligan, target, and announcement prompts.
            if matches!(
                d.kind,
                DK::Priority | DK::Mulligan | DK::DeclareAttackers | DK::DeclareBlockers
            ) {
                return Ok(());
            }
            // Surface target & announcement choices directly so bots can exercise CR 601.2i Cancel!
            if d.kind == DK::Choose
                && matches!(
                    d.topic,
                    gx_core::control::Topic::Target
                        | gx_core::control::Topic::Announce
                        | gx_core::control::Topic::Hand
                        | gx_core::control::Topic::Permanent
                        | gx_core::control::Topic::Library
                        | gx_core::control::Topic::YesNo
                        | gx_core::control::Topic::Replacement
                )
            {
                return Ok(());
            }
            // Auto-elide trivial single-option forced choices (e.g. mandatory single trigger order or combat auto-damage).
            if codes.len() == 1 {
                self.step_one(Some((d.tag, 0)))?;
                continue;
            }
            // Use PlayMode auto-decision for autopay mana / default lethal damage when configured.
            let mut log = ();
            let mut env = Env::new(&mut self.chance, &self.linked.book, &mut *self.scratch);
            let mut cx = ReadCx::new(&mut *self.store, &mut *self.derived, &mut log, &mut env);
            match self
                .play_mode
                .auto_decision(&mut cx, d, codes, codes.len(), 0)
            {
                gx_policy::mode::AutoDecision::Ask => return Ok(()),
                gx_policy::mode::AutoDecision::Answer { index, .. } => {
                    self.step_one(Some((d.tag, index)))?;
                }
            }
        }
        Ok(())
    }

    fn read_winners(&self) -> Vec<SeatId> {
        let mask = self.store.header.seat_fields[5];
        (0..self.num_seats)
            .filter(|&s| mask & (1u8 << s) != 0)
            .map(SeatId)
            .collect()
    }

    fn concede_seat(&mut self, seat: SeatId) -> HostToRunnerMessage {
        if self.finished {
            return self.build_step_result(false, &[]);
        }
        // Clear any uncommitted announcement first.
        self.checkpoint = None;
        let _ = {
            let mut env = Env::new(&mut self.chance, &self.linked.book, &mut *self.scratch);
            let mut cx = FullCx::new(
                &mut *self.store,
                &mut *self.derived,
                &mut self.collector,
                &mut env,
            );
            game::leave(&mut cx, 1u8 << seat.0)
        };
        let _ = self.step_and_advance(None);
        if !self.finished && self.num_seats == 2 {
            // Ensure forced forfeit / concession always terminates a 2-seat game even mid-combat.
            self.posed = None;
            self.active_prompt = None;
            self.finished = true;
            self.winners = (0..self.num_seats)
                .filter(|&s| s != seat.0)
                .map(SeatId)
                .collect();
        }
        if self.finished {
            self.terminal_reason = Some(TerminalReason::Conceded);
        }
        let rows = self.collector.drain_rows();
        self.build_step_result(false, &rows)
    }

    fn reject(&self, code: RejectionReasonCode, detail: String) -> HostToRunnerMessage {
        let (decision_seq, interaction_id) = self.active_prompt.as_ref().map_or_else(
            || {
                (
                    self.decision_seq,
                    magic_table_proto::InteractionId("none".to_owned()),
                )
            },
            |m| (m.prompt.decision_seq, m.prompt.interaction_id.clone()),
        );
        HostToRunnerMessage::StepRejected {
            game_id: self.game_id.clone(),
            decision_seq,
            interaction_id,
            reason_code: code,
            detail,
        }
    }

    fn apply_wire_answer(
        &mut self,
        actor_seat: SeatId,
        answer: DecisionAnswer,
    ) -> HostToRunnerMessage {
        if self.finished {
            return self.reject(
                RejectionReasonCode::StaleInteractionId,
                "game is already finished".to_owned(),
            );
        }
        let Some(mapping) = self.active_prompt.clone() else {
            return self.reject(
                RejectionReasonCode::StaleInteractionId,
                "no active prompt".to_owned(),
            );
        };
        if mapping.prompt.controller_seat != actor_seat {
            return self.reject(
                RejectionReasonCode::UnauthorizedSeat,
                format!(
                    "expected seat {}, got seat {}",
                    mapping.prompt.controller_seat.0, actor_seat.0
                ),
            );
        }

        match answer {
            DecisionAnswer::Concede => self.concede_seat(actor_seat),
            DecisionAnswer::Cancel { interaction_id } => {
                if interaction_id != mapping.prompt.interaction_id {
                    return self.reject(
                        RejectionReasonCode::StaleInteractionId,
                        "stale interaction_id on Cancel".to_owned(),
                    );
                }
                if !mapping.prompt.can_cancel {
                    return self.reject(
                        RejectionReasonCode::NotCancelable,
                        "current prompt is not cancelable".to_owned(),
                    );
                }
                let Some(cp) = self.checkpoint.take() else {
                    return self.reject(
                        RejectionReasonCode::NotCancelable,
                        "no active announcement checkpoint".to_owned(),
                    );
                };
                // Restore pre-announcement Gaussian state cleanly -> zero opponent events/cursor bump!
                self.store = cp.store;
                self.derived = cp.derived;
                self.chance = cp.chance;
                self.collector.clear();
                self.viewer_states = cp.viewer_states;
                self.public_state = cp.public_state;
                self.last_seat_bundles = cp.cached_seat_bundles;
                self.last_public_bundle = cp.cached_public_bundle;
                self.posed = cp.decision.map(|d| (d, cp.raw_codes));
                self.build_step_result_with_rollback(cp.actor)
            }
            DecisionAnswer::Submit {
                interaction_id,
                payload,
            } => {
                if interaction_id != mapping.prompt.interaction_id {
                    return self.reject(
                        RejectionReasonCode::StaleInteractionId,
                        format!(
                            "expected interaction_id '{}', got '{}'",
                            mapping.prompt.interaction_id.0, interaction_id.0
                        ),
                    );
                }
                self.apply_submit(&mapping, actor_seat, payload)
            }
        }
    }

    fn apply_submit(
        &mut self,
        mapping: &ActivePromptMapping,
        actor_seat: SeatId,
        payload: AnswerSpec,
    ) -> HostToRunnerMessage {
        // Snapshot before applying in case validation/engine fails (non-mutating reject!)
        // OR in case a Priority Cast/Activate enters an uncommitted CR 601.2 announcement!
        let saved_store = self.store.clone();
        let saved_derived = self.derived.clone();
        let saved_chance = self.chance;
        let saved_posed = self.posed.clone();
        let saved_viewers = self.viewer_states.clone();
        let saved_public = self.public_state.clone();
        let was_priority = mapping.decision.kind == DK::Priority;

        let chosen_info = match (&mapping.kind, payload) {
            (MappingKind::SingleChoice(map), AnswerSpec::Choose { choice_id }) => {
                let Some(&idx) = map.get(&choice_id) else {
                    return self.reject(
                        RejectionReasonCode::UnknownChoiceOrHandle,
                        format!("unknown choice_id '{}'", choice_id.0),
                    );
                };
                let code = mapping
                    .raw_codes
                    .get(usize::from(idx))
                    .copied()
                    .unwrap_or(0);
                let is_cast_or_act = matches!(class_of(code), class::CAST | class::ACTIVATE);
                if let Err(err) = self.step_and_advance(Some((mapping.decision.tag, idx))) {
                    self.store = saved_store;
                    self.derived = saved_derived;
                    self.chance = saved_chance;
                    self.posed = saved_posed;
                    self.collector.clear();
                    return self.reject(RejectionReasonCode::ConstraintUnsatisfied, err);
                }
                Some((is_cast_or_act, choice_id))
            }
            (
                MappingKind::TargetChoice {
                    by_choice,
                    done_idx,
                },
                AnswerSpec::Targets { slots },
            ) => {
                let pick_idx = if let Some(first_slot) = slots.first()
                    && let Some(cid) = first_slot.picks.first()
                {
                    let Some(&idx) = by_choice.get(cid) else {
                        return self.reject(
                            RejectionReasonCode::UnknownChoiceOrHandle,
                            format!("unknown target choice_id '{}'", cid.0),
                        );
                    };
                    idx
                } else if let Some(done) = done_idx {
                    *done
                } else {
                    return self.reject(
                        RejectionReasonCode::ConstraintUnsatisfied,
                        "at least one target is required".to_owned(),
                    );
                };
                if let Err(err) = self.step_and_advance(Some((mapping.decision.tag, pick_idx))) {
                    self.store = saved_store;
                    self.derived = saved_derived;
                    self.chance = saved_chance;
                    self.posed = saved_posed;
                    self.collector.clear();
                    return self.reject(RejectionReasonCode::ConstraintUnsatisfied, err);
                }
                None
            }
            (MappingKind::NumberChoice(by_val), AnswerSpec::Numbers { values }) => {
                let Some(&val) = values.first() else {
                    return self.reject(
                        RejectionReasonCode::ConstraintUnsatisfied,
                        "missing number value".to_owned(),
                    );
                };
                let Some(&idx) = by_val.get(&val) else {
                    return self.reject(
                        RejectionReasonCode::ConstraintUnsatisfied,
                        format!("value {val} is out of legal range"),
                    );
                };
                if let Err(err) = self.step_and_advance(Some((mapping.decision.tag, idx))) {
                    self.store = saved_store;
                    self.derived = saved_derived;
                    self.chance = saved_chance;
                    self.posed = saved_posed;
                    self.collector.clear();
                    return self.reject(RejectionReasonCode::ConstraintUnsatisfied, err);
                }
                None
            }
            (
                MappingKind::ObjectChoice {
                    by_choice,
                    done_idx,
                },
                AnswerSpec::Objects { choice_ids },
            ) => {
                let idx = if let Some(cid) = choice_ids.first() {
                    let Some(&i) = by_choice.get(cid) else {
                        return self.reject(
                            RejectionReasonCode::UnknownChoiceOrHandle,
                            format!("unknown object choice_id '{}'", cid.0),
                        );
                    };
                    i
                } else if let Some(done) = done_idx {
                    *done
                } else {
                    return self.reject(
                        RejectionReasonCode::ConstraintUnsatisfied,
                        "missing required object selection".to_owned(),
                    );
                };
                if let Err(err) = self.step_and_advance(Some((mapping.decision.tag, idx))) {
                    self.store = saved_store;
                    self.derived = saved_derived;
                    self.chance = saved_chance;
                    self.posed = saved_posed;
                    self.collector.clear();
                    return self.reject(RejectionReasonCode::ConstraintUnsatisfied, err);
                }
                None
            }
            (MappingKind::OrderChoice(by_choice), AnswerSpec::Order { choice_ids }) => {
                let Some(first) = choice_ids.first() else {
                    return self.reject(
                        RejectionReasonCode::ConstraintUnsatisfied,
                        "empty order list".to_owned(),
                    );
                };
                let Some(&idx) = by_choice.get(first) else {
                    return self.reject(
                        RejectionReasonCode::UnknownChoiceOrHandle,
                        format!("unknown order choice_id '{}'", first.0),
                    );
                };
                if let Err(err) = self.step_and_advance(Some((mapping.decision.tag, idx))) {
                    self.store = saved_store;
                    self.derived = saved_derived;
                    self.chance = saved_chance;
                    self.posed = saved_posed;
                    self.collector.clear();
                    return self.reject(RejectionReasonCode::ConstraintUnsatisfied, err);
                }
                None
            }
            (
                MappingKind::ManaChoice {
                    by_source,
                    by_choice,
                    done_idx,
                },
                AnswerSpec::Mana(mana_ans),
            ) => {
                let idx = match mana_ans {
                    ManaAnswer::ConfirmAuto => {
                        let Some(d) = done_idx else {
                            return self.reject(
                                RejectionReasonCode::ConstraintUnsatisfied,
                                "mana payment cannot confirm yet".to_owned(),
                            );
                        };
                        *d
                    }
                    ManaAnswer::ActivateSources { steps } => {
                        if let Some(step) = steps.first() {
                            let Some(&i) =
                                by_source.get(&(step.source_handle, step.ability_ordinal))
                            else {
                                return self.reject(
                                    RejectionReasonCode::UnknownChoiceOrHandle,
                                    "unknown mana source handle or ability".to_owned(),
                                );
                            };
                            i
                        } else {
                            let Some(d) = done_idx else {
                                return self.reject(
                                    RejectionReasonCode::ConstraintUnsatisfied,
                                    "empty mana step list".to_owned(),
                                );
                            };
                            *d
                        }
                    }
                    ManaAnswer::ChoosePip { choice_id } => {
                        let Some(&i) = by_choice.get(&choice_id) else {
                            return self.reject(
                                RejectionReasonCode::UnknownChoiceOrHandle,
                                format!("unknown pip choice '{}'", choice_id.0),
                            );
                        };
                        i
                    }
                };
                if let Err(err) = self.step_and_advance(Some((mapping.decision.tag, idx))) {
                    self.store = saved_store;
                    self.derived = saved_derived;
                    self.chance = saved_chance;
                    self.posed = saved_posed;
                    self.collector.clear();
                    return self.reject(RejectionReasonCode::ConstraintUnsatisfied, err);
                }
                None
            }
            (
                MappingKind::BatchAttackers {
                    pair_to_code,
                    done_code,
                },
                AnswerSpec::Attackers { attacks, bands: _ },
            ) => {
                // Sort requested attacker codes into Gaussian's canonical raw_codes order
                // so multi-attacker declarations never fail canonical ascending slot ordering.
                let mut ordered_codes: Vec<(usize, u32)> = Vec::with_capacity(attacks.len());
                let mut res = Ok(());
                for pick in &attacks {
                    let Some(&want_code) =
                        pair_to_code.get(&attack_target_key(pick.attacker, pick.target))
                    else {
                        res = Err(format!(
                            "illegal attacker/target pair ({}, {:?})",
                            pick.attacker, pick.target
                        ));
                        break;
                    };
                    let ord = mapping
                        .raw_codes
                        .iter()
                        .position(|&c| c == want_code)
                        .unwrap_or(usize::MAX);
                    ordered_codes.push((ord, want_code));
                }
                if res.is_ok() {
                    ordered_codes.sort_unstable_by_key(|&(ord, _)| ord);
                    for (_, want_code) in ordered_codes {
                        if let Err(e) = self.apply_combat_code(DK::DeclareAttackers, want_code) {
                            res = Err(e);
                            break;
                        }
                    }
                }
                if res.is_ok() {
                    res = self.apply_combat_done(DK::DeclareAttackers, *done_code);
                }
                if let Err(err) = res {
                    self.store = saved_store;
                    self.derived = saved_derived;
                    self.chance = saved_chance;
                    self.posed = saved_posed;
                    self.collector.clear();
                    return self.reject(RejectionReasonCode::ConstraintUnsatisfied, err);
                }
                None
            }
            (
                MappingKind::BatchBlockers {
                    pair_to_code,
                    done_code,
                },
                AnswerSpec::Blockers { blocks },
            ) => {
                let mut ordered_codes: Vec<(usize, u32)> = Vec::new();
                let mut res = Ok(());
                for pick in &blocks {
                    for &atk in &pick.attackers {
                        let Some(&want_code) = pair_to_code.get(&(pick.blocker, atk)) else {
                            res = Err(format!("illegal block ({} -> {})", pick.blocker, atk));
                            break;
                        };
                        let ord = mapping
                            .raw_codes
                            .iter()
                            .position(|&c| c == want_code)
                            .unwrap_or(usize::MAX);
                        ordered_codes.push((ord, want_code));
                    }
                    if res.is_err() {
                        break;
                    }
                }
                if res.is_ok() {
                    ordered_codes.sort_unstable_by_key(|&(ord, _)| ord);
                    for (_, want_code) in ordered_codes {
                        if let Err(e) = self.apply_combat_code(DK::DeclareBlockers, want_code) {
                            res = Err(e);
                            break;
                        }
                    }
                }
                if res.is_ok() {
                    res = self.apply_combat_done(DK::DeclareBlockers, *done_code);
                }
                if let Err(err) = res {
                    self.store = saved_store;
                    self.derived = saved_derived;
                    self.chance = saved_chance;
                    self.posed = saved_posed;
                    self.collector.clear();
                    return self.reject(RejectionReasonCode::ConstraintUnsatisfied, err);
                }
                None
            }
            _ => {
                return self.reject(
                    RejectionReasonCode::MismatchedPayloadKind,
                    "answer payload does not match prompt spec".to_owned(),
                );
            }
        };

        let new_rows = self.collector.drain_rows();

        // Check whether we are now inside an uncommitted CR 601.2 announcement.
        let now_in_flight = self
            .posed
            .as_ref()
            .is_some_and(|(d, _)| is_in_flight_announcement(&self.store, d));

        if now_in_flight {
            if self.checkpoint.is_none() && was_priority {
                let (source_handle, card) = chosen_info
                    .as_ref()
                    .and_then(|(_, cid)| {
                        if let magic_table_proto::PromptSpec::SelectAction { options } =
                            &mapping.prompt.spec
                        {
                            options
                                .iter()
                                .find(|o| &o.choice_id == cid)
                                .map(|o| (o.semantic.source_handle, o.semantic.card.clone()))
                        } else {
                            None
                        }
                    })
                    .unwrap_or((None, None));
                self.checkpoint = Some(AnnouncementCheckpoint {
                    actor: actor_seat,
                    store: saved_store,
                    derived: saved_derived,
                    chance: saved_chance,
                    decision: saved_posed.as_ref().map(|(d, _)| *d),
                    raw_codes: saved_posed.map_or_else(Vec::new, |(_, c)| c),
                    viewer_states: saved_viewers,
                    public_state: saved_public,
                    cached_seat_bundles: self.last_seat_bundles.clone(),
                    cached_public_bundle: self.last_public_bundle.clone(),
                    pending_rows: new_rows,
                    announcement: InFlightAnnouncement {
                        announcement_id: format!("gx-ann-{}", self.decision_seq + 1),
                        source_handle,
                        card,
                        cast_method: Some(CastMethodTag::Normal),
                    },
                });
            } else if let Some(cp) = self.checkpoint.as_mut() {
                cp.pending_rows.extend(new_rows);
            }
            return self.build_step_result_in_flight();
        }

        // Announcement committed or normal step completed: flush all buffered rows!
        let mut all_rows = Vec::new();
        if let Some(cp) = self.checkpoint.take() {
            all_rows.extend(cp.pending_rows);
        }
        all_rows.extend(new_rows);
        self.build_step_result(false, &all_rows)
    }

    fn apply_combat_code(&mut self, expected_kind: DK, want_code: u32) -> Result<(), String> {
        let Some((d, ref codes)) = self.posed else {
            return Err("combat prompt ended early".to_owned());
        };
        if d.kind != expected_kind {
            return Err(format!("expected {expected_kind:?}, got {:?}", d.kind));
        }
        let Some(pos) = codes.iter().position(|&c| c == want_code) else {
            return Err("requested combat declaration is no longer legal".to_owned());
        };
        self.step_one(Some((d.tag, pos as u16)))
    }

    fn apply_combat_done(&mut self, expected_kind: DK, fallback_done: u32) -> Result<(), String> {
        if let Some((d, ref codes)) = self.posed
            && d.kind == expected_kind
        {
            let pos = codes
                .iter()
                .position(|&c| class_of(c) == class::DONE || c == fallback_done)
                .ok_or_else(|| {
                    "cannot finish combat declaration (mandatory combat requirement unsatisfied)"
                        .to_owned()
                })?;
            return self.step_and_advance(Some((d.tag, pos as u16)));
        }
        self.step_and_advance(None)
    }

    fn build_step_result(
        &mut self,
        is_initial: bool,
        rows: &[RecordedEvent],
    ) -> HostToRunnerMessage {
        let chars_valid = gx_view::chars::pull(
            &*self.store,
            &mut *self.derived,
            &self.linked.book,
            &mut *self.scratch,
        )
        .is_ok();

        let mut seat_views = BTreeMap::new();
        for s in 0..self.num_seats {
            let vstate = &mut self.viewer_states[usize::from(s)];
            let events = project_events(
                rows,
                vstate,
                usize::from(self.num_seats),
                &self.linked.card_refs,
            );
            let obs = project_observation(
                &self.store,
                &self.derived,
                chars_valid,
                self.num_seats,
                self.starting_life,
                &self.linked.card_refs,
                vstate,
                None,
            );
            let cursor = vstate.advance_cursor(&events, is_initial);
            seat_views.insert(
                SeatId(s),
                ViewerProjectionBundle {
                    cursor,
                    events,
                    observation: obs,
                },
            );
        }

        let public_view = if self.emit_public_view
            && let Some(pstate) = self.public_state.as_mut()
        {
            let events = project_events(
                rows,
                pstate,
                usize::from(self.num_seats),
                &self.linked.card_refs,
            );
            let obs = project_observation(
                &self.store,
                &self.derived,
                chars_valid,
                self.num_seats,
                self.starting_life,
                &self.linked.card_refs,
                pstate,
                None,
            );
            let cursor = pstate.advance_cursor(&events, is_initial);
            Some(Box::new(ViewerProjectionBundle {
                cursor,
                events,
                observation: obs,
            }))
        } else {
            None
        };

        self.last_seat_bundles = seat_views.clone();
        self.last_public_bundle = public_view.as_deref().cloned();

        let prompts = self.build_active_prompts(chars_valid, false);

        HostToRunnerMessage::StepResult {
            game_id: self.game_id.clone(),
            seat_views,
            public_view,
            prompts,
            silent_seats: Vec::new(),
            finished: self.finished,
            winners: self.winners.clone(),
            terminal_reason: self.terminal_reason,
        }
    }

    /// Emits a CR 601.2i mid-announcement `StepResult`:
    /// - Acting seat receives `in_flight = Some(...)` and `can_cancel = true`.
    /// - All other seats & `public_view` remain completely silent with frozen
    ///   cursors, zero events, and pre-announcement observations.
    fn build_step_result_in_flight(&mut self) -> HostToRunnerMessage {
        let chars_valid = gx_view::chars::pull(
            &*self.store,
            &mut *self.derived,
            &self.linked.book,
            &mut *self.scratch,
        )
        .is_ok();

        let (actor, announcement, cached_seats, cached_pub) = match &self.checkpoint {
            Some(cp) => (
                cp.actor,
                cp.announcement.clone(),
                cp.cached_seat_bundles.clone(),
                cp.cached_public_bundle.clone(),
            ),
            None => return self.build_step_result(false, &[]),
        };

        let mut seat_views = BTreeMap::new();
        let mut silent_seats = Vec::new();
        for s in 0..self.num_seats {
            let sid = SeatId(s);
            if sid == actor {
                let vstate = &mut self.viewer_states[usize::from(s)];
                let obs = project_observation(
                    &self.store,
                    &self.derived,
                    chars_valid,
                    self.num_seats,
                    self.starting_life,
                    &self.linked.card_refs,
                    vstate,
                    Some(announcement.clone()),
                );
                let cursor = vstate.current_cursor();
                seat_views.insert(
                    sid,
                    ViewerProjectionBundle {
                        cursor,
                        events: Vec::new(),
                        observation: obs,
                    },
                );
            } else {
                silent_seats.push(sid);
                if let Some(prev) = cached_seats.get(&sid) {
                    let mut frozen = prev.clone();
                    frozen.events.clear();
                    frozen.cursor.prev_seq = frozen.cursor.seq;
                    seat_views.insert(sid, frozen);
                }
            }
        }

        let public_view = cached_pub.map(|mut prev| {
            prev.events.clear();
            prev.cursor.prev_seq = prev.cursor.seq;
            Box::new(prev)
        });

        let prompts = self.build_active_prompts(chars_valid, true);

        HostToRunnerMessage::StepResult {
            game_id: self.game_id.clone(),
            seat_views,
            public_view,
            prompts,
            silent_seats,
            finished: false,
            winners: Vec::new(),
            terminal_reason: None,
        }
    }

    /// Emits the post-`Cancel` rollback `StepResult`:
    /// - Opponents receive ZERO events and identical pre-announcement cursors.
    /// - Actor returns to exact pre-announcement Priority observation & options.
    fn build_step_result_with_rollback(&mut self, actor: SeatId) -> HostToRunnerMessage {
        let chars_valid = gx_view::chars::pull(
            &*self.store,
            &mut *self.derived,
            &self.linked.book,
            &mut *self.scratch,
        )
        .is_ok();

        let mut seat_views = BTreeMap::new();
        let mut silent_seats = Vec::new();
        for s in 0..self.num_seats {
            let sid = SeatId(s);
            if sid == actor {
                let vstate = &mut self.viewer_states[usize::from(s)];
                let obs = project_observation(
                    &self.store,
                    &self.derived,
                    chars_valid,
                    self.num_seats,
                    self.starting_life,
                    &self.linked.card_refs,
                    vstate,
                    None,
                );
                let cursor = vstate.current_cursor();
                seat_views.insert(
                    sid,
                    ViewerProjectionBundle {
                        cursor,
                        events: Vec::new(),
                        observation: obs,
                    },
                );
            } else {
                silent_seats.push(sid);
                if let Some(prev) = self.last_seat_bundles.get(&sid) {
                    let mut frozen = prev.clone();
                    frozen.events.clear();
                    frozen.cursor.prev_seq = frozen.cursor.seq;
                    seat_views.insert(sid, frozen);
                }
            }
        }
        let public_view = self.last_public_bundle.clone().map(|mut prev| {
            prev.events.clear();
            prev.cursor.prev_seq = prev.cursor.seq;
            Box::new(prev)
        });

        let prompts = self.build_active_prompts(chars_valid, false);
        HostToRunnerMessage::StepResult {
            game_id: self.game_id.clone(),
            seat_views,
            public_view,
            prompts,
            silent_seats,
            finished: false,
            winners: Vec::new(),
            terminal_reason: None,
        }
    }

    fn build_active_prompts(
        &mut self,
        chars_valid: bool,
        can_cancel: bool,
    ) -> Vec<magic_table_proto::DecisionPrompt> {
        let Some((decision, codes)) = self.posed.clone() else {
            self.active_prompt = None;
            return Vec::new();
        };
        self.decision_seq = self.decision_seq.saturating_add(1);
        let viewer_idx = usize::from(decision.answerer).min(self.viewer_states.len() - 1);
        let mapping = build_prompt(
            &mut self.store,
            &self.derived,
            chars_valid,
            &self.linked.book,
            &self.linked.card_refs,
            decision,
            &codes,
            self.decision_seq,
            can_cancel,
            &mut self.viewer_states[viewer_idx],
        );
        let prompt = mapping.prompt.clone();
        self.active_prompt = Some(mapping);
        vec![prompt]
    }
}
