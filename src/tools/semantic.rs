//! Routing by meaning: tools are found by comparing a request with each
//! tool's example requests and description (from its [manifest]), instead of
//! by shared keywords. "it's way too loud" reaches `volume` without either
//! word being in a list.
//!
//! The index is plain vector math over any [`Embed`] implementation; the
//! default embedder is a Model2Vec static model (the `semantic` feature),
//! which embeds a request in well under a millisecond.
//!
//! [manifest]: super::manifest

use std::{collections::BTreeMap, path::Path, sync::Arc};

use super::{
    Tool,
    heads::{Head, Training},
    manifest::{self, Effect},
};

/// Turns text into a vector. Vectors are compared by dot product, so
/// implementations should return unit-length vectors.
pub trait Embed: Send + Sync {
    fn embed(&self, text: &str) -> Vec<f32>;

    /// Whether `word` (lowercase) is a word the model knows whole; unknown
    /// words may be misspellings. Default: every word is known.
    fn knows_word(&self, _word: &str) -> bool {
        true
    }

    /// Embeds several texts at once (implementations may batch).
    fn embed_many(&self, texts: &[String]) -> Vec<Vec<f32>> {
        texts.iter().map(|t| self.embed(t)).collect()
    }
}

/// A Model2Vec static embedding model loaded from a local folder holding
/// `model.safetensors`, `tokenizer.json`, and `config.json`.
#[cfg(feature = "semantic")]
pub struct StaticEmbedder {
    model: model2vec_rs::model::StaticModel,
    /// Whole words in the tokenizer's vocabulary.
    words: std::collections::HashSet<String>,
}

#[cfg(feature = "semantic")]
impl StaticEmbedder {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let model = model2vec_rs::model::StaticModel::from_pretrained(dir, None, Some(true), None)
            .map_err(|e| {
                format!(
                    "couldn't load the embedding model from {}: {e}",
                    dir.display()
                )
            })?;
        // Whole-word tokens ("open", "quite"): a word that isn't one may be a typo.
        let words = std::fs::read_to_string(dir.join("tokenizer.json"))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|t| {
                t["model"]["vocab"].as_object().map(|v| {
                    v.keys()
                        .filter(|k| {
                            !k.starts_with("##") && k.chars().all(|c| c.is_ascii_alphabetic())
                        })
                        .cloned()
                        .collect()
                })
            })
            .unwrap_or_default();
        Ok(Self { model, words })
    }
}

#[cfg(feature = "semantic")]
impl Embed for StaticEmbedder {
    fn embed(&self, text: &str) -> Vec<f32> {
        self.model.encode_single(text)
    }

    fn embed_many(&self, texts: &[String]) -> Vec<Vec<f32>> {
        self.model.encode(texts)
    }

    fn knows_word(&self, word: &str) -> bool {
        self.words.is_empty() || self.words.contains(word)
    }
}

/// Spelling fixes for requests, from the words tools are asked with: a word
/// neither the model nor the tools' examples know ("opne", "timr", "volumn")
/// becomes the most common example word one edit away (two for long words).
/// Only the text used to find tools is corrected; arguments keep the user's
/// words.
#[derive(Debug, Default, Clone)]
pub struct Vocabulary {
    counts: std::collections::HashMap<String, u32>,
}

impl Vocabulary {
    pub fn from_texts<'a>(texts: impl IntoIterator<Item = &'a str>) -> Self {
        let mut counts = std::collections::HashMap::new();
        for text in texts {
            for word in text
                .to_lowercase()
                .split(|c: char| !c.is_ascii_alphabetic())
            {
                if word.len() >= 3 {
                    *counts.entry(word.to_owned()).or_insert(0) += 1;
                }
            }
        }
        Self { counts }
    }

    /// `text` with unknown words corrected (see [`Vocabulary`]).
    pub fn correct(&self, text: &str, embedder: &dyn Embed) -> String {
        text.split(' ')
            .map(|word| {
                let lower = word.to_lowercase();
                let plain = lower.chars().all(|c| c.is_ascii_alphabetic());
                if !plain
                    || lower.len() < 4
                    || self.counts.contains_key(&lower)
                    || embedder.knows_word(&lower)
                {
                    return word.to_owned();
                }
                let max = if lower.len() >= 7 { 2 } else { 1 };
                self.counts
                    .iter()
                    .filter(|(w, _)| w.len().abs_diff(lower.len()) <= max)
                    .filter_map(|(w, n)| {
                        let d = super::fast_router::edit_distance(&lower, w);
                        (d <= max).then_some((d, std::cmp::Reverse(*n), w))
                    })
                    .min()
                    .map_or_else(|| word.to_owned(), |(_, _, w)| w.clone())
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Loads the default embedder from `dir`, or explains why it can't.
pub fn load_embedder(dir: impl AsRef<Path>) -> Result<Arc<dyn Embed>, String> {
    #[cfg(feature = "semantic")]
    {
        StaticEmbedder::load(dir).map(|e| Arc::new(e) as Arc<dyn Embed>)
    }
    #[cfg(not(feature = "semantic"))]
    {
        let _ = dir;
        Err("built without the `semantic` feature".to_owned())
    }
}

/// The embedder Fern loaded, for anything else that compares meanings
/// (passages of a page against a question). Set by `Needle::with_embedder`.
static SHARED: std::sync::OnceLock<Arc<dyn Embed>> = std::sync::OnceLock::new();

/// Makes `embedder` the one [`shared`] returns (the first one set stays).
pub fn share(embedder: &Arc<dyn Embed>) {
    let _ = SHARED.set(Arc::clone(embedder));
}

/// The embedder Fern loaded, if any.
pub fn shared() -> Option<Arc<dyn Embed>> {
    SHARED.get().cloned()
}

/// How alike `a` and `b` are (cosine similarity, 0 for empty vectors).
pub fn similarity(a: &[f32], b: &[f32]) -> f32 {
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let (na, nb) = (norm(a), norm(b));
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot(a, b) / (na * nb)
    }
}

/// Text as it's embedded: lowercased, with texting shorthand and common
/// misspellings expanded ("tmr" → "tomorrow"), the same way routing reads it.
pub fn prepare(text: &str) -> String {
    super::fast_router::expand_shorthand(&text.trim().to_lowercase())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

struct Entry {
    tool: String,
    action: Option<String>,
    prev_tool: Option<String>,
    effect: Effect,
    vector: Vec<f32>,
}

/// Requests that need no tool (small talk, opinions, writing, general
/// knowledge), for learning when to leave the tools alone.
fn chat_examples() -> Vec<String> {
    #[derive(serde::Deserialize)]
    struct Intents {
        chat: Vec<String>,
    }
    serde_json::from_str::<Intents>(include_str!("intents.json"))
        .map(|i| i.chat)
        .unwrap_or_default()
}

/// How well one tool fits a request.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolMatch {
    pub tool: String,
    /// Higher is better; comparable across tools for the same request.
    pub score: f32,
    /// The action of the closest example, when it has one.
    pub action: Option<String>,
    /// How much closer the closest example of `action` is than the closest
    /// example of any other action of the tool (1 when there's no other).
    pub action_margin: f32,
}

/// Example requests and descriptions of every tool, embedded once.
pub struct ToolIndex {
    embedder: Arc<dyn Embed>,
    examples: Vec<Entry>,
    counters: Vec<Entry>,
    descriptions: BTreeMap<String, Vec<f32>>,
    /// "read" or "change": does the request ask to change something.
    effect: Option<Head>,
    /// Requests that need no tool.
    chat: Vec<Vec<f32>>,
    /// Words of all of the above, for fixing misspelled requests.
    vocabulary: Vocabulary,
}

/// How much the description counts next to the closest example.
const DESCRIPTION_WEIGHT: f32 = 0.25;
/// Follow-up examples count only after their tool; elsewhere, this much.
const OFF_CONTEXT_FOLLOW_UP: f32 = 0.6;
/// Score taken off when a counter-example is closer than any example.
const COUNTER_PENALTY: f32 = 0.15;
/// [`ToolIndex::tool_margin`] above which a request counts as a tool
/// request. Tuned on the routing bench's training split (`tests/routing_bench.rs`):
/// a little below 0, because missing a tool request costs more than asking the
/// tool picker about small talk.
const TOOL_MARGIN: f32 = -0.05;
/// [`ToolIndex::tool_margin`] below which a request is small talk even if it
/// shares words with a tool. Tuned on the routing bench's training split.
const SMALL_TALK_MARGIN: f32 = -0.35;

/// Trains the "read or change" head from the examples and their actions' effects.
fn train_effect_head(examples: &[Entry]) -> Option<Head> {
    let samples: Vec<(&[f32], usize)> = examples
        .iter()
        .map(|e| (e.vector.as_slice(), usize::from(e.effect.changes())))
        .collect();
    Head::train(&["read", "change"], &samples, Training::default())
}

impl ToolIndex {
    /// Embeds the examples and description of every tool in `tools`.
    pub fn build<'a>(
        embedder: Arc<dyn Embed>,
        tools: impl IntoIterator<Item = &'a Arc<dyn Tool>>,
    ) -> Self {
        Self::build_with(embedder, tools, &super::learned::Learned::default())
    }

    /// [`build`](Self::build), adding examples learned from use.
    pub fn build_with<'a>(
        embedder: Arc<dyn Embed>,
        tools: impl IntoIterator<Item = &'a Arc<dyn Tool>>,
        learned: &super::learned::Learned,
    ) -> Self {
        let mut example_meta = Vec::new();
        let mut counter_meta = Vec::new();
        let mut desc_meta = Vec::new();
        // Kept apart so the vectors come back in the order of the metadata:
        // all examples, then all counter-examples, then all descriptions.
        let (mut example_texts, mut counter_texts, mut desc_texts) =
            (Vec::new(), Vec::new(), Vec::new());
        for tool in tools {
            let id = tool.id().to_owned();
            let m = manifest::for_tool(tool.as_ref());
            for ex in &m.examples {
                example_texts.push(prepare(&ex.text));
                let effect = m.effect_of_action(ex.action.as_deref());
                example_meta.push((id.clone(), ex.action.clone(), ex.prev_tool.clone(), effect));
            }
            for ex in learned.examples.iter().filter(|e| e.tool == id) {
                example_texts.push(prepare(&ex.text));
                let effect = m.effect_of_action(ex.action.as_deref());
                example_meta.push((id.clone(), ex.action.clone(), None, effect));
            }
            for text in &m.counter_examples {
                counter_texts.push(prepare(text));
                counter_meta.push(id.clone());
            }
            for ex in learned.counters.iter().filter(|e| e.tool == id) {
                counter_texts.push(prepare(&ex.text));
                counter_meta.push(id.clone());
            }
            let desc = tool.schema().description();
            // The first sentence says what the tool is for; the rest is usage notes.
            let first = desc.split(". ").next().unwrap_or(desc);
            desc_texts.push(prepare(&format!("{} {first}", id.replace('_', " "))));
            desc_meta.push(id);
        }
        let chat_texts: Vec<String> = chat_examples().iter().map(|t| prepare(t)).collect();
        let chat_count = chat_texts.len();
        let texts: Vec<String> = [example_texts, counter_texts, chat_texts, desc_texts].concat();
        let vocabulary = Vocabulary::from_texts(texts.iter().map(String::as_str));
        let mut vectors = embedder.embed_many(&texts).into_iter();
        let examples = example_meta
            .into_iter()
            .zip(vectors.by_ref())
            .map(|((tool, action, prev_tool, effect), vector)| Entry {
                tool,
                action,
                prev_tool,
                effect,
                vector,
            })
            .collect::<Vec<_>>();
        let counters = counter_meta
            .into_iter()
            .zip(vectors.by_ref())
            .map(|(tool, vector)| Entry {
                tool,
                action: None,
                prev_tool: None,
                effect: Effect::Read,
                vector,
            })
            .collect::<Vec<_>>();
        let chat: Vec<Vec<f32>> = vectors.by_ref().take(chat_count).collect();
        let descriptions = desc_meta.into_iter().zip(vectors).collect();
        let effect = train_effect_head(&examples);
        Self {
            embedder,
            examples,
            counters,
            descriptions,
            effect,
            chat,
            vocabulary,
        }
    }

    /// How close `query` is to the nearest tool example (other than
    /// follow-ups of other tools) minus how close it is to the nearest
    /// small-talk example: above 0, it reads more like a tool request.
    pub fn tool_margin(&self, query: &[f32], prev_tool: Option<&str>) -> f32 {
        let tool = self
            .examples
            .iter()
            .filter(|e| e.prev_tool.is_none() || e.prev_tool.as_deref() == prev_tool)
            .map(|e| dot(query, &e.vector))
            .fold(f32::MIN, f32::max);
        let chat = self
            .chat
            .iter()
            .chain(self.counters.iter().map(|c| &c.vector))
            .map(|v| dot(query, v))
            .fold(f32::MIN, f32::max);
        tool - chat
    }

    /// Embeds `request` once, for the scoring methods below.
    pub fn embed(&self, request: &str) -> Vec<f32> {
        let text = self
            .vocabulary
            .correct(&prepare(request), self.embedder.as_ref());
        self.embedder.embed(&text)
    }

    /// `request` as it's read for finding tools: lowercased, shorthand spelled
    /// out, misspellings fixed ("opne safari" -> "open safari").
    pub fn corrected(&self, request: &str) -> String {
        self.vocabulary
            .correct(&prepare(request), self.embedder.as_ref())
    }

    /// Whether `query` reads more like a tool request than small talk (see
    /// [`tool_margin`](Self::tool_margin)).
    pub fn looks_like_tool_request(&self, query: &[f32], prev_tool: Option<&str>) -> bool {
        self.tool_margin(query, prev_tool) > TOOL_MARGIN
    }

    /// Whether `query` is much closer to small talk than to any tool example
    /// ("ugh, long day"): then words that a tool also uses ("day") don't make
    /// it a tool request.
    pub fn reads_as_small_talk(&self, query: &[f32], prev_tool: Option<&str>) -> bool {
        self.tool_margin(query, prev_tool) < SMALL_TALK_MARGIN
    }

    /// The probability that `request` asks to change something rather than
    /// look something up.
    pub fn change_probability(&self, query: &[f32]) -> Option<f32> {
        Some(self.effect.as_ref()?.probability(query, "change"))
    }

    /// Number of embedded example requests.
    pub fn len(&self) -> usize {
        self.examples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    /// Every tool, best fit for `request` first. `prev_tool` is the tool the
    /// previous turn used, so follow-ups ("make it 7") count toward it.
    pub fn rank(&self, request: &str, prev_tool: Option<&str>) -> Vec<ToolMatch> {
        self.rank_embedded(&self.embed(request), prev_tool)
    }

    /// [`rank`](Self::rank) for a request already embedded with [`embed`](Self::embed).
    pub fn rank_embedded(&self, query: &[f32], prev_tool: Option<&str>) -> Vec<ToolMatch> {
        let mut best: BTreeMap<&str, (f32, Option<&str>)> = BTreeMap::new();
        // Per tool, the closest example of each action.
        let mut by_action: BTreeMap<&str, BTreeMap<Option<&str>, f32>> = BTreeMap::new();
        for e in &self.examples {
            let mut sim = dot(query, &e.vector);
            if let Some(after) = e.prev_tool.as_deref()
                && prev_tool != Some(after)
            {
                sim *= OFF_CONTEXT_FOLLOW_UP;
            }
            let slot = best.entry(e.tool.as_str()).or_insert((f32::MIN, None));
            if sim > slot.0 {
                *slot = (sim, e.action.as_deref());
            }
            let per = by_action
                .entry(e.tool.as_str())
                .or_default()
                .entry(e.action.as_deref())
                .or_insert(f32::MIN);
            *per = per.max(sim);
        }
        let mut counter: BTreeMap<&str, f32> = BTreeMap::new();
        for c in &self.counters {
            let sim = dot(query, &c.vector);
            let slot = counter.entry(c.tool.as_str()).or_insert(f32::MIN);
            *slot = slot.max(sim);
        }
        let mut ranked: Vec<ToolMatch> = self
            .descriptions
            .iter()
            .map(|(tool, desc)| {
                let (example, action) = best.get(tool.as_str()).copied().unwrap_or((0.0, None));
                let example = example.max(0.0);
                let mut score =
                    (1.0 - DESCRIPTION_WEIGHT) * example + DESCRIPTION_WEIGHT * dot(query, desc);
                if counter.get(tool.as_str()).is_some_and(|&c| c > example) {
                    score -= COUNTER_PENALTY;
                }
                let action_margin = by_action
                    .get(tool.as_str())
                    .and_then(|per| {
                        per.iter()
                            .filter(|(a, _)| **a != action)
                            .map(|(_, sim)| *sim)
                            .fold(None, |m: Option<f32>, s| Some(m.map_or(s, |m| m.max(s))))
                    })
                    .map_or(1.0, |other| example - other.max(0.0));
                ToolMatch {
                    tool: tool.clone(),
                    score,
                    action: action.map(str::to_owned),
                    action_margin,
                }
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.tool.cmp(&b.tool))
        });
        ranked
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BoxFuture,
        tools::{
            ToolOutput, ToolSchema,
            manifest::{Example, Manifest},
        },
    };
    use serde_json::{Value, json};

    /// Bag-of-words vectors over a tiny vocabulary: enough to test the scoring.
    struct Words;
    const VOCAB: &[&str] = &[
        "loud", "quiet", "song", "skip", "rain", "weather", "it", "later", "ok",
    ];
    impl Embed for Words {
        fn embed(&self, text: &str) -> Vec<f32> {
            let mut v: Vec<f32> = VOCAB
                .iter()
                .map(|w| text.split_whitespace().filter(|t| t.starts_with(w)).count() as f32)
                .collect();
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            v.iter_mut().for_each(|x| *x /= n);
            v
        }
    }

    struct Stub(String, ToolSchema);
    impl Tool for Stub {
        fn id(&self) -> &str {
            &self.0
        }
        fn schema(&self) -> &ToolSchema {
            &self.1
        }
        fn execute(&self, _: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
            Box::pin(async { Ok(ToolOutput::Direct(String::new())) })
        }
    }

    fn tool(id: &str, examples: &[(&str, Option<&str>, Option<&str>)]) -> Arc<dyn Tool> {
        let manifest = Manifest {
            examples: examples
                .iter()
                .map(|(t, a, p)| Example {
                    text: (*t).into(),
                    action: a.map(Into::into),
                    prev_tool: p.map(Into::into),
                })
                .collect(),
            ..Manifest::default()
        };
        // Ids that aren't built-in tools, so only these examples count.
        Arc::new(Stub(
            id.into(),
            ToolSchema::new(id, "", json!({})).with_manifest(manifest),
        ))
    }

    #[test]
    fn ranks_by_closest_example_and_carries_its_action() {
        let tools = [
            tool(
                "sound",
                &[("too loud", Some("down")), ("too quiet", Some("up"))].map(|(t, a)| (t, a, None)),
            ),
            tool("forecast", &[("rain later", None, None)]),
        ];
        let index = ToolIndex::build(Arc::new(Words), tools.iter());
        let ranked = index.rank("it is so loud", None);
        assert_eq!(ranked[0].tool, "sound");
        assert_eq!(ranked[0].action.as_deref(), Some("down"));
        assert_eq!(index.rank("will it rain", None)[0].tool, "forecast");
    }

    #[test]
    fn follow_up_examples_count_after_their_tool() {
        let tools = [
            tool("sound", &[("ok later", None, Some("sound"))]),
            tool("forecast", &[("ok", None, None), ("weather", None, None)]),
        ];
        let index = ToolIndex::build(Arc::new(Words), tools.iter());
        assert_eq!(index.rank("ok later", Some("sound"))[0].tool, "sound");
        assert_eq!(index.rank("ok later", Some("forecast"))[0].tool, "forecast");
    }
}
