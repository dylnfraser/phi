use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, RwLock},
};

use chrono::{Local, TimeZone};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    BoxFuture,
    context::Ambient,
    error::FernError,
    tools::{
        Tool, ToolOutput, ToolSchema, Undo, UndoSlot, productivity::parse_datetime_input,
        semantic::Embed,
    },
};

/// Default number of days without access before a non-core memory is considered stale.
pub const DEFAULT_STALE_DAYS: i64 = 90;
/// Half-life (in days) for recency decay of non-core memories during retrieval.
const RECENCY_HALF_LIFE_DAYS: f64 = 30.0;

/// Retention tier for a persisted memory entry.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryTier {
    /// Permanent identity/preference facts pinned in the leading KV-cached system prompt.
    Core,
    /// Standard long-tail facts retrieved on-demand per query with recency decay.
    Normal,
    /// Short-lived situational facts (typically paired with `expires_at`).
    Ephemeral,
}

/// Persisted memory record with retention metadata and optional TTL expiration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub value: String,
    pub tier: MemoryTier,
    pub created_at: i64,
    pub updated_at: i64,
    pub last_accessed_at: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<i64>,
    #[serde(default)]
    pub access_count: u32,
    /// For memories Fern saved without being asked: what the user said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learned_from: Option<String>,
}

impl MemoryEntry {
    pub fn new(value: impl Into<String>, tier: MemoryTier, expires_at: Option<i64>) -> Self {
        let now = now_unix();
        Self {
            value: value.into(),
            tier,
            created_at: now,
            updated_at: now,
            last_accessed_at: now,
            expires_at,
            access_count: 0,
            learned_from: None,
        }
    }

    pub fn is_expired_at(&self, now: i64) -> bool {
        self.expires_at.is_some_and(|exp| exp <= now)
    }

    pub fn is_stale_at(&self, now: i64, stale_after_days: i64) -> bool {
        self.tier != MemoryTier::Core && (now - self.last_accessed_at) >= stale_after_days * 86_400
    }
}

/// Backward-compatible deserialization wrapper so legacy `"key": "value"` JSON
/// files load seamlessly alongside rich [`MemoryEntry`] records.
#[derive(Deserialize)]
#[serde(untagged)]
enum RawMemoryValue {
    Rich(MemoryEntry),
    Legacy(String),
}

/// Persistent, thread-safe, tiered ambient memory store backed by atomic JSON
/// persistence (default `~/.config/fern/memory.json`).
///
/// - `Core` memories stay pinned in the static leading system prompt (KV-cache friendly).
/// - `Normal` and `Ephemeral` memories are retrieved on-demand via zero-LLM
///   relevance + recency-decay scoring, and auto-pruned once expired.
#[derive(Clone)]
pub struct MemoryStore {
    path: PathBuf,
    entries: Arc<RwLock<BTreeMap<String, MemoryEntry>>>,
}

impl MemoryStore {
    /// Loads persisted memories from `path` (supporting both legacy flat JSON and
    /// rich `MemoryEntry` JSON) and automatically prunes any expired entries.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FernError> {
        let path = path.as_ref().to_path_buf();
        let now = now_unix();
        let mut pruned = false;

        let entries = if path.exists() {
            let raw = fs::read_to_string(&path)?;
            let parsed = serde_json::from_str::<BTreeMap<String, RawMemoryValue>>(&raw)?;
            let mut map = BTreeMap::new();
            for (k, v) in parsed {
                let entry = match v {
                    RawMemoryValue::Rich(e) => e,
                    RawMemoryValue::Legacy(s) => MemoryEntry::new(s, MemoryTier::Core, None),
                };
                if entry.is_expired_at(now) {
                    pruned = true;
                } else {
                    map.insert(k, entry);
                }
            }
            map
        } else {
            BTreeMap::new()
        };

        let store = Self {
            path,
            entries: Arc::new(RwLock::new(entries)),
        };

        if pruned {
            store.save()?;
        }
        Ok(store)
    }

    /// Returns the backing file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Saves or updates a fact using `MemoryTier::Normal` (or preserving its existing
    /// tier if already present) and persists to disk.
    pub fn set(&self, alias: impl Into<String>, value: impl Into<String>) -> Result<(), FernError> {
        let key = alias.into();
        let existing_tier = self
            .entries
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)
            .map(|e| e.tier)
            .unwrap_or(MemoryTier::Normal);
        self.set_with_options(key, value, existing_tier, None)
    }

    /// Saves or updates a fact with explicit retention `tier` and optional Unix `expires_at`.
    pub fn set_with_options(
        &self,
        alias: impl Into<String>,
        value: impl Into<String>,
        tier: MemoryTier,
        expires_at: Option<i64>,
    ) -> Result<(), FernError> {
        let key = alias.into();
        let val = value.into();
        let now = now_unix();
        {
            let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
            if let Some(existing) = guard.get_mut(&key) {
                existing.value = val;
                existing.tier = tier;
                existing.updated_at = now;
                existing.last_accessed_at = now;
                existing.expires_at = expires_at;
            } else {
                guard.insert(key, MemoryEntry::new(val, tier, expires_at));
            }
        }
        self.save()
    }

    /// Deletes a fact by alias and persists to disk.
    pub fn remove(&self, alias: &str) -> Result<Option<String>, FernError> {
        let removed = {
            let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
            guard.remove(alias).map(|e| e.value)
        };
        if removed.is_some() {
            self.save()?;
        }
        Ok(removed)
    }

    /// Reads a single non-expired fact's value by alias.
    pub fn get(&self, alias: &str) -> Option<String> {
        let now = now_unix();
        self.entries
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(alias)
            .filter(|e| !e.is_expired_at(now))
            .map(|e| e.value.clone())
    }

    /// Returns a deterministic snapshot of all non-expired `key -> value` pairs.
    pub fn snapshot(&self) -> BTreeMap<String, String> {
        let now = now_unix();
        self.entries
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|(_, e)| !e.is_expired_at(now))
            .map(|(k, e)| (k.clone(), e.value.clone()))
            .collect()
    }

    /// Returns a full snapshot of all [`MemoryEntry`] records (including metadata).
    pub fn entries_snapshot(&self) -> BTreeMap<String, MemoryEntry> {
        self.entries
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Notes that `key` was saved without being asked, from `message`.
    pub fn mark_learned(&self, key: &str, message: &str) -> Result<(), FernError> {
        {
            let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
            match guard.get_mut(key) {
                Some(entry) => entry.learned_from = Some(message.to_owned()),
                None => return Ok(()),
            }
        }
        self.save()
    }

    /// Memories Fern saved without being asked, with what the user said.
    pub fn learned(&self) -> Vec<(String, MemoryEntry)> {
        self.entries_snapshot()
            .into_iter()
            .filter(|(_, e)| e.learned_from.is_some())
            .collect()
    }

    /// Marks `keys` as just used (for recency and frequency in retrieval).
    pub fn touch(&self, keys: &[String]) {
        let now = now_unix();
        let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
        for key in keys {
            if let Some(entry) = guard.get_mut(key) {
                entry.last_accessed_at = now;
                entry.access_count = entry.access_count.saturating_add(1);
            }
        }
    }

    /// Removes all expired entries and persists if any were removed.
    pub fn prune_expired(&self) -> Result<usize, FernError> {
        let now = now_unix();
        let removed = {
            let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
            let before = guard.len();
            guard.retain(|_, e| !e.is_expired_at(now));
            before - guard.len()
        };
        if removed > 0 {
            self.save()?;
        }
        Ok(removed)
    }

    /// Returns non-`Core` entries that have not been accessed for at least `stale_after_days`.
    pub fn stale_entries(&self, stale_after_days: i64) -> Vec<(String, MemoryEntry)> {
        let now = now_unix();
        self.entries
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|(_, e)| !e.is_expired_at(now) && e.is_stale_at(now, stale_after_days))
            .map(|(k, e)| (k.clone(), e.clone()))
            .collect()
    }

    /// Deletes all expired entries AND all stale non-`Core` entries older than `stale_after_days`.
    pub fn prune_stale(&self, stale_after_days: i64) -> Result<usize, FernError> {
        let now = now_unix();
        let removed = {
            let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
            let before = guard.len();
            guard.retain(|_, e| !e.is_expired_at(now) && !e.is_stale_at(now, stale_after_days));
            before - guard.len()
        };
        if removed > 0 {
            self.save()?;
        }
        Ok(removed)
    }

    /// Converts all non-expired facts into [`Ambient`] handles.
    pub fn to_ambient(&self) -> Vec<Ambient> {
        self.snapshot()
            .into_iter()
            .map(|(k, v)| Ambient::new(k, v))
            .collect()
    }

    /// Returns up to `max_core` `Core`-tier facts as [`Ambient`] handles to pin in
    /// the static KV-cached system prompt.
    pub fn core_ambient(&self, max_core: usize) -> Vec<Ambient> {
        let now = now_unix();
        self.entries
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|(_, e)| e.tier == MemoryTier::Core && !e.is_expired_at(now))
            .take(max_core)
            .map(|(k, e)| Ambient::new(k.clone(), e.value.clone()))
            .collect()
    }

    /// Zero-LLM relevance + recency-decay retrieval over non-`Core`, non-expired
    /// memories. Updates `last_accessed_at` and `access_count` for returned hits.
    pub fn retrieve_relevant(&self, query: &str, top_k: usize) -> Vec<(String, String)> {
        self.retrieve_relevant_at(query, top_k, now_unix())
    }

    /// Deterministic variant of [`MemoryStore::retrieve_relevant`] anchored at `now` (for tests).
    pub fn retrieve_relevant_at(
        &self,
        query: &str,
        top_k: usize,
        now: i64,
    ) -> Vec<(String, String)> {
        if top_k == 0 {
            return Vec::new();
        }
        let q_tokens = tokenize(query);
        if q_tokens.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(String, String, f64)> = {
            let guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
            guard
                .iter()
                .filter(|(_, e)| e.tier != MemoryTier::Core && !e.is_expired_at(now))
                .filter_map(|(k, e)| {
                    let score = score_entry(&q_tokens, k, e, now);
                    (score > 0.05).then(|| (k.clone(), e.value.clone(), score))
                })
                .collect()
        };

        scored.sort_by(|a, b| b.2.total_cmp(&a.2));
        scored.truncate(top_k);

        if !scored.is_empty() {
            let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
            for (k, _, _) in &scored {
                if let Some(entry) = guard.get_mut(k) {
                    entry.last_accessed_at = now;
                    entry.access_count = entry.access_count.saturating_add(1);
                }
            }
        }

        scored.into_iter().map(|(k, v, _)| (k, v)).collect()
    }

    /// Atomically writes all entries to disk.
    pub fn save(&self) -> Result<(), FernError> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let snapshot = self.entries_snapshot();
        let json = serde_json::to_string_pretty(&snapshot)?;

        let tmp_path = self.path.with_extension("json.tmp");
        fs::write(&tmp_path, json)?;
        fs::rename(&tmp_path, &self.path)?;
        Ok(())
    }
}

fn now_unix() -> i64 {
    Local::now().timestamp()
}

fn tokenize(text: &str) -> Vec<String> {
    const STOPWORDS: &[&str] = &[
        "the", "is", "at", "in", "on", "to", "a", "an", "of", "for", "my", "me", "i", "what",
        "when", "where", "who", "do", "does", "did", "are", "was", "about", "with",
    ];
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2 && !STOPWORDS.contains(t))
        .map(str::to_owned)
        .collect()
}

fn score_entry(q_tokens: &[String], key: &str, entry: &MemoryEntry, now: i64) -> f64 {
    let mut doc_tokens = tokenize(key);
    doc_tokens.extend(tokenize(&entry.value));
    if doc_tokens.is_empty() {
        return 0.0;
    }

    let hits = q_tokens
        .iter()
        .filter(|qt| {
            doc_tokens
                .iter()
                .any(|dt| dt == *qt || dt.starts_with(qt.as_str()))
        })
        .count();
    if hits == 0 {
        return 0.0;
    }

    let relevance = hits as f64 / q_tokens.len() as f64;
    let age_days = ((now - entry.last_accessed_at).max(0) as f64) / 86_400.0;
    let recency = 0.5_f64.powf(age_days / RECENCY_HALF_LIFE_DAYS);
    let freq_boost = 1.0 + (1.0 + f64::from(entry.access_count)).ln() * 0.25;
    relevance * recency * freq_boost
}

/// Finds memories by meaning rather than shared words: "what's the wifi
/// password" finds `router password: hunter2`. Each memory is embedded once
/// (cached by its text), so a lookup costs one embedding of the request.
pub struct MemoryIndex {
    embedder: Arc<dyn Embed>,
    cache: Mutex<HashMap<String, Vec<f32>>>,
}

/// How close a memory must be to a request to be recalled. Tuned on the
/// memory bench (`tests/memory_bench.rs`).
pub const RECALL_MIN_SIMILARITY: f32 = 0.25;
/// How close a memory's name must be to a reference ("home", "my sister")
/// to stand in for it.
pub const RESOLVE_MIN_SIMILARITY: f32 = 0.75;

impl MemoryIndex {
    pub fn new(embedder: Arc<dyn Embed>) -> Self {
        Self {
            embedder,
            cache: Mutex::new(HashMap::new()),
        }
    }

    fn vector(&self, text: &str) -> Vec<f32> {
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(v) = cache.get(text) {
            return v.clone();
        }
        let v = self.embedder.embed(text);
        // Memories change rarely; a bound keeps a long session's cache small.
        if cache.len() > 2_000 {
            cache.clear();
        }
        cache.insert(text.to_owned(), v.clone());
        v
    }

    fn embed_query(&self, query: &str) -> Vec<f32> {
        self.embedder.embed(&crate::tools::semantic::prepare(query))
    }

    /// Non-core, unexpired memories at least `min_similarity` close to
    /// `query`, best first, with their similarity. Marks them as used.
    pub fn recall(
        &self,
        store: &MemoryStore,
        query: &str,
        top_k: usize,
        min_similarity: f32,
    ) -> Vec<(String, String, f32)> {
        if top_k == 0 || query.trim().is_empty() {
            return Vec::new();
        }
        let now = now_unix();
        let q = self.embed_query(query);
        let mut scored: Vec<(String, String, f32)> = store
            .entries_snapshot()
            .into_iter()
            .filter(|(_, e)| e.tier != MemoryTier::Core && !e.is_expired_at(now))
            .map(|(k, e)| {
                let text = crate::tools::semantic::prepare(&format!(
                    "{}: {}",
                    k.replace('_', " "),
                    e.value
                ));
                let sim = dot(&q, &self.vector(&text));
                (k, e.value, sim)
            })
            .filter(|(_, _, sim)| *sim >= min_similarity)
            .collect();
        scored.sort_by(|a, b| b.2.total_cmp(&a.2));
        scored.truncate(top_k);
        let keys: Vec<String> = scored.iter().map(|(k, _, _)| k.clone()).collect();
        store.touch(&keys);
        scored
    }

    /// The memory a reference means ("home" -> `home city: denver`, "my
    /// sister" -> `sister: maya`), matched by the memory's name. Only
    /// references count: "my ..."/"our ..." phrases and a few words that
    /// name the user's own places, so "paris" stays "paris" even with a
    /// memory called "paris trip".
    pub fn resolve(&self, store: &MemoryStore, phrase: &str) -> Option<(String, String)> {
        const OWN_PLACES: &[&str] = &["home", "work", "school", "the office", "office"];
        let phrase = phrase.trim().to_lowercase();
        let reference = phrase
            .strip_prefix("my ")
            .or_else(|| phrase.strip_prefix("our "))
            .or_else(|| {
                OWN_PLACES
                    .contains(&phrase.as_str())
                    .then_some(phrase.as_str())
            })?
            .trim_start_matches("the ")
            .trim();
        if reference.is_empty() {
            return None;
        }
        let now = now_unix();
        let entries: Vec<(String, String)> = store
            .entries_snapshot()
            .into_iter()
            .filter(|(_, e)| !e.is_expired_at(now))
            // Never a secret, whatever it's called.
            .filter(|(k, _)| {
                let k = k.to_lowercase();
                ![
                    "password", "passcode", "pin", "code", "secret", "ssn", "card", "account",
                ]
                .iter()
                .any(|s| k.contains(s))
            })
            .map(|(k, e)| (k, e.value))
            .collect();
        let name = |k: &str| k.replace('_', " ").to_lowercase();
        // By name: "home" -> "home city", "sister" -> "sister". After the
        // reference, only a word for a place may follow ("home city", not
        // "home wifi password").
        const PLACE_PARTS: &[&str] = &[
            "city",
            "town",
            "address",
            "location",
            "place",
            "area",
            "neighborhood",
            "zip",
        ];
        if let Some(found) = entries.iter().find(|(k, _)| {
            let n = name(k);
            n == reference
                || n.strip_prefix(&format!("{reference} "))
                    .is_some_and(|rest| PLACE_PARTS.contains(&rest.trim()))
        }) {
            return Some(found.clone());
        }
        // By meaning, for other wordings ("my physician" -> "doctor").
        let q = self.embed_query(reference);
        entries
            .into_iter()
            .map(|(k, v)| {
                let sim = dot(
                    &q,
                    &self.vector(&crate::tools::semantic::prepare(&name(&k))),
                );
                (k, v, sim)
            })
            .filter(|(_, _, sim)| *sim >= RESOLVE_MIN_SIMILARITY)
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(k, v, _)| (k, v))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Built-in tool that lets Fern dynamically save, list, delete, or prune
/// A memory's name as saved: "my name" and "user's name" are "name".
pub fn canonical_key(key: &str) -> String {
    let k = key.trim();
    let lower = k.to_lowercase();
    for lead in ["my ", "my_", "the user's ", "user's ", "users ", "user_"] {
        if lower.starts_with(lead) && k.len() > lead.len() {
            return k[lead.len()..].trim().to_owned();
        }
    }
    k.to_owned()
}

/// persistent memories (supports `core`, `normal`, and `ephemeral` tiers + TTL expiry).
pub struct MemoryTool {
    schema: ToolSchema,
    store: MemoryStore,
    undo: UndoSlot,
}

impl MemoryTool {
    pub fn new(store: MemoryStore) -> Self {
        let schema = ToolSchema::new(
            "memory",
            "Save, list, delete, or prune persistent personal facts about the user, like preferences or birthdays (supports permanent 'core' facts, 'normal' facts, or expiring 'ephemeral' facts with 'expires'). Not for things to do: those are reminders.",
            json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["save", "delete", "list", "stale", "prune"],
                        "description": "Operation to perform on persistent memory"
                    },
                    "key": {
                        "type": "string",
                        "description": "Short snake_case identifier for the fact (required for save/delete)"
                    },
                    "value": {
                        "type": "string",
                        "description": "The fact to remember (required for save)"
                    },
                    "tier": {
                        "type": "string",
                        "enum": ["core", "normal", "ephemeral"],
                        "description": "Retention tier (core=permanent, normal=recency-decayed, ephemeral=auto-expiring)"
                    },
                    "expires": {
                        "type": "string",
                        "description": "Optional expiration date/time ('tomorrow at 9pm', 'in 6 hours', '2026-12-20')"
                    }
                },
                "required": ["action"]
            }),
        );

        Self {
            schema,
            store,
            undo: UndoSlot::default(),
        }
    }
}

fn tier_name(tier: MemoryTier) -> &'static str {
    match tier {
        MemoryTier::Core => "core",
        MemoryTier::Normal => "normal",
        MemoryTier::Ephemeral => "ephemeral",
    }
}

impl Tool for MemoryTool {
    fn id(&self) -> &str {
        "memory"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn take_undo(&self) -> Option<Undo> {
        self.undo.take()
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let key = args
            .get("key")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let value = args
            .get("value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let tier_str = args
            .get("tier")
            .and_then(Value::as_str)
            .map(str::trim)
            .map(str::to_ascii_lowercase);
        let expires_raw = args
            .get("expires")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        Box::pin(async move {
            self.undo.clear();
            match action.as_str() {
                "save" => {
                    // "my name" is saved as "name", replacing an older "my name".
                    let said_key = key.clone();
                    let key = canonical_key(&key);
                    let repeats_key =
                        value.eq_ignore_ascii_case(&key) || value.eq_ignore_ascii_case(&said_key);
                    if key.is_empty() || value.is_empty() {
                        Err("save requires both 'key' and 'value'".to_owned())
                    } else if repeats_key {
                        Err(format!("no value was given for '{key}' (ask what it is)"))
                    } else {
                        if said_key != key && self.store.get(&key).is_none() {
                            let _ = self.store.remove(&said_key);
                        }
                        let older = format!("my {key}");
                        if self.store.get(&key).is_none()
                            && let Some(old) = self.store.get(&older)
                            && old != value
                        {
                            let _ = self.store.remove(&older);
                        }
                        let expires_at = match &expires_raw {
                            Some(raw) => {
                                let dt = parse_datetime_input(raw)?;
                                let ts = Local
                                    .from_local_datetime(&dt)
                                    .earliest()
                                    .map(|d| d.timestamp())
                                    .unwrap_or_else(|| dt.and_utc().timestamp());
                                Some(ts)
                            }
                            None => None,
                        };

                        let tier = match tier_str.as_deref() {
                            Some("core") => MemoryTier::Core,
                            Some("ephemeral") => MemoryTier::Ephemeral,
                            Some("normal") => MemoryTier::Normal,
                            _ if expires_at.is_some() => MemoryTier::Ephemeral,
                            _ => MemoryTier::Normal,
                        };

                        let previous = self.store.entries_snapshot().remove(&key);
                        match &previous {
                            Some(old) => self.undo.set(
                                format!("put {} back to '{}'", key.replace('_', " "), old.value),
                                "memory",
                                json!({ "action": "save", "key": key, "value": old.value, "tier": tier_name(old.tier) }),
                            ),
                            None => self.undo.set(
                                format!("forgot {}", key.replace('_', " ")),
                                "memory",
                                json!({ "action": "delete", "key": key }),
                            ),
                        }
                        self.store
                            .set_with_options(&key, &value, tier, expires_at)
                            .map_err(|e| e.to_string())?;
                        // Read it back: only report what is actually stored.
                        if self.store.get(&key).as_deref() != Some(value.as_str()) {
                            return Err(format!("tried to save '{key}', but it didn't stick"));
                        }
                        let exp_note = expires_raw
                            .as_deref()
                            .map(|e| format!(" (expires {e})"))
                            .unwrap_or_default();
                        Ok(ToolOutput::Direct(format!(
                            "saved memory '{key}': {value}{exp_note}"
                        )))
                    }
                }
                "delete" => {
                    if key.is_empty() {
                        Err("delete requires 'key'".to_owned())
                    } else {
                        // Accept "favorite color" for `favorite_color`, and near matches.
                        let keys: Vec<String> = self.store.entries_snapshot().into_keys().collect();
                        let spaced: Vec<String> =
                            keys.iter().map(|k| k.replace('_', " ")).collect();
                        let wanted = key.replace('_', " ");
                        let resolved = keys.iter().find(|k| **k == key).cloned().or_else(|| {
                            crate::tools::fuzzy_match_title(&wanted, &spaced)
                                .and_then(|m| spaced.iter().position(|s| s == m))
                                .map(|i| keys[i].clone())
                        });
                        if let Some(found) = &resolved
                            && let Some(old) = self.store.entries_snapshot().remove(found)
                        {
                            self.undo.set(
                                format!("remembered {} again", found.replace('_', " ")),
                                "memory",
                                json!({ "action": "save", "key": found, "value": old.value, "tier": tier_name(old.tier) }),
                            );
                        }
                        match resolved {
                            Some(found) => self
                                .store
                                .remove(&found)
                                .map(|_| {
                                    ToolOutput::Direct(format!(
                                        "forgot {}",
                                        found.replace('_', " ")
                                    ))
                                })
                                .map_err(|e| e.to_string()),
                            None => Ok(ToolOutput::Direct(format!("nothing saved about {wanted}"))),
                        }
                    }
                }
                "list" => {
                    let facts = self.store.snapshot();
                    if facts.is_empty() {
                        Ok(ToolOutput::Direct("no saved memories".to_owned()))
                    } else {
                        let formatted = facts
                            .into_iter()
                            .map(|(k, v)| format!("{k}: {v}"))
                            .collect::<Vec<_>>()
                            .join("; ");
                        Ok(ToolOutput::Direct(formatted))
                    }
                }
                "stale" => {
                    let stale = self.store.stale_entries(DEFAULT_STALE_DAYS);
                    if stale.is_empty() {
                        Ok(ToolOutput::Direct("no stale memories".to_owned()))
                    } else {
                        let formatted = stale
                            .into_iter()
                            .map(|(k, e)| format!("{k}: {}", e.value))
                            .collect::<Vec<_>>()
                            .join("; ");
                        Ok(ToolOutput::Direct(format!("stale memories: {formatted}")))
                    }
                }
                "prune" => self
                    .store
                    .prune_stale(DEFAULT_STALE_DAYS)
                    .map(|n| ToolOutput::Direct(format!("pruned {n} expired/stale memories")))
                    .map_err(|e| e.to_string()),
                other => Err(format!("unsupported memory action '{other}'")),
            }
        })
    }
}
