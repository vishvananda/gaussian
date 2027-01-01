#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! Oracle-grammar card pool loading, per-deck validation, and linked-program
//! compilation with caching across games.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use gx_bench::real::{RealBook, compile_lowered};
use gx_front::lower::index::Index;
use gx_front::{lower, ogram};
use magic_table_catalog::CardCatalog;
use magic_table_proto::messages::{CardSupportStatus, CardValidationEntry};
use magic_table_proto::{CardRef, DeckSpec};

const NAMED_KIND: &str = "ObjectFilter::Name";
const NAMED_TOKEN_KIND: &str = "TokenRecipe::Named";

/// Compiled per-game program and canonical card-id tables.
pub struct LinkedProgram {
    pub book: RealBook,
    pub card_refs: Vec<CardRef>,
    pub names: Vec<String>,
    pub oracle_ids: Vec<String>,
    pub decks: Vec<Vec<u16>>,
    pub commanders: Vec<Vec<u16>>,
}

/// Process-wide lazily-lowered Gaussian oracle pool.
pub struct CardPool {
    index: Index,
    slots: Vec<OnceLock<Option<lower::Lowered>>>,
    reasons_cache: Vec<OnceLock<Vec<String>>>,
    verdicts: BTreeMap<String, Vec<String>>,
    dir: PathBuf,
    catalog: CardCatalog,
    catalog_digest: String,
}

impl CardPool {
    /// Opens the pinned oracle release from `GX_ORACLE_DIR` or workspace defaults.
    pub fn load() -> Result<Self, String> {
        let dir = locate_oracle_dir()?;
        Self::load_from(&dir)
    }

    /// Opens an explicit oracle release directory.
    pub fn load_from(dir: &Path) -> Result<Self, String> {
        let rel = ogram::Release::open(dir)
            .map_err(|e| format!("open gaussian oracle release {}: {e:?}", dir.display()))?;
        let index = Index::open(&rel).map_err(|e| format!("open lowered index: {e:?}"))?;
        let verdicts = lower::verdicts(&rel).map_err(|e| format!("read verdicts: {e:?}"))?;
        let n = index.len();
        let slots = (0..n).map(|_| OnceLock::new()).collect();
        let reasons_cache = (0..n).map(|_| OnceLock::new()).collect();
        let catalog = CardCatalog::builtin();
        let catalog_digest = format!("sha256:{}", ogram::FACES_SHA256);
        Ok(Self {
            index,
            slots,
            reasons_cache,
            verdicts,
            dir: dir.to_path_buf(),
            catalog,
            catalog_digest,
        })
    }

    /// Canonical catalog digest advertised in `HelloHostAck`.
    #[must_use]
    pub fn catalog_digest(&self) -> &str {
        &self.catalog_digest
    }

    /// Built-in fallback catalog used for `CardRef` metadata enrichment.
    #[must_use]
    pub const fn builtin_catalog(&self) -> &CardCatalog {
        &self.catalog
    }

    /// Returns the printed card type names (e.g., `["Land"]`, `["Creature"]`)
    /// for a card reference using the lowered Oracle release.
    #[must_use]
    pub fn card_types_for_ref(&self, card: &CardRef) -> Vec<String> {
        let Some(oid) = self.resolve_card_ref(card) else {
            return Vec::new();
        };
        let Some(i) = self.index.position(&oid) else {
            return Vec::new();
        };
        let Some(lowered) = self.lowered(i) else {
            return Vec::new();
        };
        lowered
            .card
            .types
            .iter()
            .map(|t| format!("{t:?}"))
            .collect()
    }

    fn lowered(&self, i: usize) -> Option<&lower::Lowered> {
        self.slots
            .get(i)?
            .get_or_init(|| self.index.lower_at(i).ok().flatten())
            .as_ref()
    }

    fn fill(&self, positions: impl IntoIterator<Item = usize>) {
        let pending: Vec<usize> = positions
            .into_iter()
            .filter(|&i| self.slots.get(i).is_some_and(|s| s.get().is_none()))
            .collect();
        if pending.is_empty() {
            return;
        }
        let ids = pending.iter().filter_map(|&i| self.index.id_at(i));
        if let Ok(cards) = self.index.lower(ids) {
            for (i, card) in pending.into_iter().zip(cards) {
                if let Some(slot) = self.slots.get(i) {
                    let _ = slot.set(Some(card));
                }
            }
        }
    }

    /// Resolves a `CardRef` to its Gaussian oracle ID if present in the release.
    #[must_use]
    pub fn resolve_card_ref(&self, card: &CardRef) -> Option<String> {
        if let Some(oid) = card.oracle_id.as_deref()
            && self.verdicts.contains_key(oid)
        {
            return Some(oid.to_owned());
        }
        if let Some(id) = self.index.id_by_name(&card.full_name) {
            return Some(id.to_owned());
        }
        if let Some(id) = self.index.id_by_name(&card.face_name) {
            return Some(id.to_owned());
        }
        // Fallback: look up via built-in catalog to canonicalize oracle_id/name.
        if let Some((entry, _face_idx)) = self
            .catalog
            .lookup_by_name(&card.full_name)
            .or_else(|| self.catalog.lookup_by_name(&card.face_name))
        {
            if !entry.oracle_id.is_empty() && self.verdicts.contains_key(&entry.oracle_id) {
                return Some(entry.oracle_id.clone());
            }
            if let Some(id) = self.index.id_by_name(&entry.full_name) {
                return Some(id.to_owned());
            }
        }
        None
    }

    fn census_refusal(&self, lowered: &lower::Lowered) -> Option<String> {
        let st = gx_compile::filter::Subtypes::default();
        match compile_lowered(lowered, &st) {
            Err(_)
                if lowered.kinds.contains(NAMED_KIND)
                    || lowered.kinds.contains(NAMED_TOKEN_KIND) =>
            {
                let st2 = gx_compile::filter::Subtypes::default();
                st2.set_card_names(
                    (0..self.index.len())
                        .filter_map(|i| Some((self.index.name_at(i)?, (i + 1) as u16))),
                );
                compile_lowered(lowered, &st2).err()
            }
            other => other.err(),
        }
    }

    /// Refusal reasons for an oracle ID (empty iff supported and linkable).
    #[must_use]
    pub fn reasons(&self, oracle_id: &str) -> Vec<String> {
        if let Some(i) = self.index.position(oracle_id) {
            return self.reasons_cache[i]
                .get_or_init(|| {
                    let Some(l) = self.lowered(i) else {
                        return vec!["pool:unreadable".to_owned()];
                    };
                    if l.is_meld_result() {
                        return vec!["pool:meld_result".to_owned()];
                    }
                    self.census_refusal(l).into_iter().collect()
                })
                .clone();
        }
        match self.verdicts.get(oracle_id) {
            Some(ks) if !ks.is_empty() => ks.clone(),
            _ => vec!["pool:absent".to_owned()],
        }
    }

    /// Validates every card in a `DeckSpec`.
    #[must_use]
    pub fn validate_deck(&self, deck: &DeckSpec) -> (bool, Vec<CardValidationEntry>) {
        let mut valid = true;
        let mut out = Vec::new();
        for card in deck
            .main
            .iter()
            .map(|e| &e.card)
            .chain(deck.sideboard.iter().map(|e| &e.card))
            .chain(deck.commanders.iter())
            .chain(deck.companion.iter())
        {
            let support = match self.resolve_card_ref(card) {
                None => {
                    valid = false;
                    CardSupportStatus::UnknownCard
                }
                Some(oid) => {
                    let reasons = self.reasons(&oid);
                    if reasons.is_empty() {
                        CardSupportStatus::Ok
                    } else {
                        valid = false;
                        CardSupportStatus::UnsupportedMechanics { mechanics: reasons }
                    }
                }
            };
            out.push(CardValidationEntry {
                card: card.clone(),
                support,
            });
        }
        (valid, out)
    }

    /// Compiles and links a `RealBook` for the given seat decks.
    pub fn link_decks(&self, decks: &[DeckSpec]) -> Result<Arc<LinkedProgram>, String> {
        let mut resolved_oids: BTreeMap<String, usize> = BTreeMap::new();
        let mut deck_oids: Vec<Vec<(String, u32)>> = Vec::with_capacity(decks.len());
        let mut cmdr_oids: Vec<Vec<String>> = Vec::with_capacity(decks.len());

        for deck in decks {
            let mut main_list = Vec::with_capacity(deck.main.len());
            for entry in &deck.main {
                let oid = self
                    .resolve_card_ref(&entry.card)
                    .ok_or_else(|| format!("unknown card '{}'", entry.card.full_name))?;
                let pos = self.index.position(&oid).ok_or_else(|| {
                    format!("card '{}' ({oid}) did not lower", entry.card.full_name)
                })?;
                resolved_oids.insert(oid.clone(), pos);
                main_list.push((oid, entry.count));
            }
            let mut cmdrs = Vec::with_capacity(deck.commanders.len());
            for cmdr in &deck.commanders {
                let oid = self
                    .resolve_card_ref(cmdr)
                    .ok_or_else(|| format!("unknown commander '{}'", cmdr.full_name))?;
                let pos = self.index.position(&oid).ok_or_else(|| {
                    format!("commander '{}' ({oid}) did not lower", cmdr.full_name)
                })?;
                resolved_oids.insert(oid.clone(), pos);
                cmdrs.push(oid);
            }
            deck_oids.push(main_list);
            cmdr_oids.push(cmdrs);
        }

        let mut chosen: Vec<usize> = resolved_oids.values().copied().collect();
        chosen.sort_unstable();
        chosen.dedup();
        self.fill(chosen.iter().copied());

        for oid in resolved_oids.keys() {
            let reasons = self.reasons(oid);
            if !reasons.is_empty() {
                return Err(format!("card {oid} unsupported: {}", reasons.join(", ")));
            }
        }

        let mut cards: Vec<&lower::Lowered> =
            chosen.iter().filter_map(|&i| self.lowered(i)).collect();
        let dungeons = lower::dungeon::outside(&cards, &self.dir)
            .map_err(|e| format!("dungeon load error: {e}"))?;
        cards.extend(dungeons.cards.iter());

        let book = RealBook::of(&cards).map_err(|e| format!("RealBook::of failed: {e}"))?;

        let mut pos_to_card_id: BTreeMap<usize, u16> = BTreeMap::new();
        for (idx, &pos) in chosen.iter().enumerate() {
            pos_to_card_id.insert(pos, (idx + 1) as u16);
        }

        let id_for_oid = |oid: &str| -> Result<u16, String> {
            let pos = resolved_oids
                .get(oid)
                .copied()
                .ok_or_else(|| format!("missing resolved oid {oid}"))?;
            pos_to_card_id
                .get(&pos)
                .copied()
                .ok_or_else(|| format!("missing card id for {oid}"))
        };

        let mut compiled_decks = Vec::with_capacity(deck_oids.len());
        for list in &deck_oids {
            let mut ids = Vec::new();
            for (oid, count) in list {
                let cid = id_for_oid(oid)?;
                for _ in 0..*count {
                    ids.push(cid);
                }
            }
            compiled_decks.push(ids);
        }

        let mut compiled_cmdrs = Vec::with_capacity(cmdr_oids.len());
        for list in &cmdr_oids {
            let mut ids = Vec::with_capacity(list.len());
            for oid in list {
                ids.push(id_for_oid(oid)?);
            }
            compiled_cmdrs.push(ids);
        }

        let names: Vec<String> = cards.iter().map(|c| c.name.clone()).collect();
        let oracle_ids: Vec<String> = cards.iter().map(|c| c.oracle_id.clone()).collect();
        let card_refs: Vec<CardRef> = cards
            .iter()
            .map(|c| {
                if let Some(mut cr) = self.catalog.resolve_card_ref(&c.name) {
                    if cr.oracle_id.is_none() {
                        cr.oracle_id = Some(c.oracle_id.clone());
                    }
                    cr
                } else {
                    CardRef::normal(c.name.clone(), Some(c.oracle_id.clone()))
                }
            })
            .collect();

        Ok(Arc::new(LinkedProgram {
            book,
            card_refs,
            names,
            oracle_ids,
            decks: compiled_decks,
            commanders: compiled_cmdrs,
        }))
    }
}

fn locate_oracle_dir() -> Result<PathBuf, String> {
    ogram::default_dir().ok_or_else(|| {
        "Gaussian oracle release not found (set GX_ORACLE_DIR or fetch the pinned oracle release)"
            .to_string()
    })
}
