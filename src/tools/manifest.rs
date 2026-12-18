//! Tool manifests: how people ask for a tool (example requests), what each
//! action does (reads, changes, or destroys something), and what kind of value
//! each parameter holds. Routing learns from these instead of per-tool keyword
//! lists, so a new tool needs a schema and examples, not router code.
//!
//! Built-in tools get their manifests from `manifests.json`; any tool can set
//! its own with [`ToolSchema::with_manifest`](super::ToolSchema::with_manifest),
//! which takes precedence.

use std::{borrow::Cow, collections::BTreeMap, sync::OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::Tool;

/// What a call does to the user's world.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    /// Only looks something up.
    #[default]
    Read,
    /// Changes something the user can undo or redo easily.
    Change,
    /// Removes something or runs arbitrary actions (delete, shell).
    Destructive,
}

impl Effect {
    /// Whether a call with this effect changes anything.
    pub fn changes(self) -> bool {
        self != Self::Read
    }
}

/// What kind of value a parameter holds, so arguments can be filled and
/// checked generically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamKind {
    Date,
    Datetime,
    Duration,
    Number,
    /// One of the schema's `enum` values.
    Enum,
    /// Text that must come from the user's own words (titles, note bodies).
    FreeText,
    /// Words to search or look up.
    Query,
    /// A math expression or unit conversion.
    Expression,
    Person,
    Place,
    Song,
    App,
    CalendarName,
    Id,
}

/// One way a user might ask for the tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Example {
    pub text: String,
    /// The `action` this request should get, for tools with actions.
    pub action: Option<String>,
    /// The tool used in the previous turn, when the example is a follow-up.
    pub prev_tool: Option<String>,
}

impl<'de> Deserialize<'de> for Example {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        // "text", ["text", "action"], or {"text", "action", "prev_tool"}.
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Text(String),
            Pair(String, String),
            Full {
                text: String,
                #[serde(default)]
                action: Option<String>,
                #[serde(default)]
                prev_tool: Option<String>,
            },
        }
        Ok(match Raw::deserialize(d)? {
            Raw::Text(text) => Example {
                text,
                action: None,
                prev_tool: None,
            },
            Raw::Pair(text, action) => Example {
                text,
                action: Some(action),
                prev_tool: None,
            },
            Raw::Full {
                text,
                action,
                prev_tool,
            } => Example {
                text,
                action,
                prev_tool,
            },
        })
    }
}

/// Everything routing needs to know about a tool besides its JSON schema.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// Requests this tool should handle.
    #[serde(default)]
    pub examples: Vec<Example>,
    /// Requests that look like this tool but aren't for it.
    #[serde(default, rename = "counter")]
    pub counter_examples: Vec<String>,
    /// Effect of calls without an action, or with an action not in `actions`.
    #[serde(default)]
    pub effect: Effect,
    /// Effect of each action that differs from `effect`.
    #[serde(default, rename = "actions")]
    pub action_effects: BTreeMap<String, Effect>,
    /// Kind of value each parameter holds.
    #[serde(default)]
    pub kinds: BTreeMap<String, ParamKind>,
    /// The tool's results contain text from outside (web pages, search
    /// results, the screen, files, command output), which may try to give
    /// instructions. It's shown to the model as reference material only.
    #[serde(default)]
    pub external: bool,
    /// Requests that clearly match the tool's examples, with every required
    /// argument found, may run without asking the LLM (see
    /// [`Needle::confident_call`](super::Needle::confident_call)). Turned on
    /// per tool once the routing bench shows it makes no wrong calls.
    #[serde(default)]
    pub direct: bool,
    /// The parameters each action uses, most important first; `!` marks a
    /// required one ("title!"). Tools without actions use the key "".
    #[serde(default)]
    pub params: BTreeMap<String, Vec<String>>,
    /// Words or phrases that clearly mean one action ("launch" for open,
    /// "skip" for next). The static embedding model often can't tell short
    /// verbs apart ("open spotify" ranks quit first), so a request whose
    /// words point to one action gets that action (see
    /// [`Manifest::cued_action`]).
    #[serde(default)]
    pub cues: BTreeMap<String, Vec<String>>,
}

impl Manifest {
    /// The action `request`'s words clearly ask for: the action with the
    /// longest cue found as whole words ("play next track" -> next, by "next
    /// track"; "unpause" isn't "pause"). `None` when no cue is found, or two
    /// actions' cues tie.
    pub fn cued_action(&self, request: &str) -> Option<&str> {
        let words: Vec<String> = request
            .to_lowercase()
            .replace('\u{2019}', "'")
            .split(|c: char| !(c.is_alphanumeric() || c == '\''))
            .filter(|w| !w.is_empty())
            .map(str::to_owned)
            .collect();
        let found = |cue: &str| {
            let cue: Vec<&str> = cue.split_whitespace().collect();
            !cue.is_empty()
                && words
                    .windows(cue.len())
                    .any(|w| w.iter().zip(&cue).all(|(a, b)| a == b))
        };
        let mut best: Option<(&str, usize)> = None;
        let mut tie = false;
        for (action, cues) in &self.cues {
            let Some(len) = cues
                .iter()
                .filter(|c| found(c))
                .map(|c| c.split_whitespace().count())
                .max()
            else {
                continue;
            };
            match best {
                Some((_, l)) if l > len => {}
                Some((_, l)) if l == len => tie = true,
                _ => {
                    best = Some((action.as_str(), len));
                    tie = false;
                }
            }
        }
        if tie { None } else { best.map(|(a, _)| a) }
    }

    /// The effect of calling the tool with `args`.
    pub fn effect_of(&self, args: &Value) -> Effect {
        args.get("action")
            .and_then(Value::as_str)
            .and_then(|a| self.action_effects.get(a).copied())
            .unwrap_or(self.effect)
    }

    /// The effect of `action` (or of a call without one).
    pub fn effect_of_action(&self, action: Option<&str>) -> Effect {
        action
            .and_then(|a| self.action_effects.get(a).copied())
            .unwrap_or(self.effect)
    }

    /// The parameters `action` uses, with whether each is required. Empty
    /// when the manifest doesn't say.
    pub fn params_for(&self, action: Option<&str>) -> Vec<(&str, bool)> {
        self.params
            .get(action.unwrap_or(""))
            .into_iter()
            .flatten()
            .map(|p| match p.strip_suffix('!') {
                Some(name) => (name, true),
                None => (p.as_str(), false),
            })
            .collect()
    }

    /// The kind of value parameter `name` holds, if declared.
    pub fn kind(&self, name: &str) -> Option<ParamKind> {
        self.kinds.get(name).copied()
    }

    /// Whether nothing has been declared.
    pub fn is_empty(&self) -> bool {
        self == &Self::default()
    }

    /// `self`, with anything it leaves out taken from `base`.
    fn over(&self, base: &Manifest) -> Manifest {
        let mut merged = base.clone();
        if !self.examples.is_empty() {
            merged.examples = self.examples.clone();
        }
        if !self.counter_examples.is_empty() {
            merged.counter_examples = self.counter_examples.clone();
        }
        if self.effect != Effect::default() || !self.action_effects.is_empty() {
            merged.effect = self.effect;
            merged.action_effects = self.action_effects.clone();
        }
        merged.kinds.extend(self.kinds.clone());
        merged.params.extend(self.params.clone());
        merged.cues.extend(self.cues.clone());
        merged.direct |= self.direct;
        merged.external |= self.external;
        merged
    }
}

fn builtins() -> &'static BTreeMap<String, Manifest> {
    static BUILTINS: OnceLock<BTreeMap<String, Manifest>> = OnceLock::new();
    BUILTINS.get_or_init(|| {
        serde_json::from_str(include_str!("manifests.json"))
            .expect("src/tools/manifests.json is valid (checked by tests)")
    })
}

/// The built-in manifest for tool `id`, if it has one.
pub fn builtin(id: &str) -> Option<&'static Manifest> {
    builtins().get(id)
}

/// Ids of every tool with a built-in manifest.
pub fn builtin_ids() -> impl Iterator<Item = &'static str> {
    builtins().keys().map(String::as_str)
}

/// The manifest routing uses for `tool`: the tool's own, filled in from the
/// built-in one for its id.
pub fn for_tool(tool: &dyn Tool) -> Cow<'static, Manifest> {
    let own = tool.schema().manifest();
    match (builtin(tool.id()), own.is_empty()) {
        (Some(base), true) => Cow::Borrowed(base),
        (Some(base), false) => Cow::Owned(own.over(base)),
        (None, _) => Cow::Owned(own.clone()),
    }
}

/// The effect of calling `tool` with `args`.
pub fn effect_of(tool: &dyn Tool, args: &Value) -> Effect {
    for_tool(tool).effect_of(args)
}

/// What a call does, in a few words: its action and main argument, e.g.
/// `delete "piano"`, `set 30`, `"chicago"`. The main argument is picked by its
/// [`ParamKind`] (names and titles before times, times before numbers), so
/// any tool with a manifest gets a sensible summary. Empty when there are no
/// arguments.
pub fn call_summary(tool: &str, args: &Value) -> String {
    let kinds = builtin(tool).map(|m| &m.kinds);
    let rank = |key: &str| match kinds.and_then(|k| k.get(key)) {
        Some(
            ParamKind::FreeText
            | ParamKind::Query
            | ParamKind::Expression
            | ParamKind::Song
            | ParamKind::Place
            | ParamKind::App
            | ParamKind::Person,
        ) => 0,
        Some(ParamKind::Datetime | ParamKind::Date) => 1,
        Some(ParamKind::Duration | ParamKind::Number) => 2,
        Some(ParamKind::CalendarName | ParamKind::Enum) => 3,
        None => 4,
        Some(ParamKind::Id) => 5,
    };
    let mut parts: Vec<String> = Vec::new();
    if let Some(action) = args.get("action").and_then(Value::as_str) {
        parts.push(action.to_owned());
    }
    let mut fields: Vec<(&String, &Value)> = args
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(k, v)| {
            *k != "action"
                && !v.is_null()
                && v.as_str().is_none_or(|s| {
                    // A default that just repeats the tool ("timer" for a timer).
                    !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case(tool)
                })
        })
        .collect();
    fields.sort_by_key(|(k, _)| rank(k));
    // The main argument, plus a time when there is one ("piano" 6 tomorrow).
    let mut shown = 0;
    for (key, value) in fields {
        let r = rank(key);
        if shown == 1 && !matches!(r, 1 | 2) || shown == 2 || r == 5 {
            continue;
        }
        let text = match value {
            Value::String(s) if r == 0 => format!("\"{}\"", shorten(s, 32)),
            // Seconds as said ("30 minutes", not 1800).
            Value::Number(n) if key.as_str() == "seconds" => {
                crate::tools::productivity::long_duration(n.as_u64().unwrap_or(0))
            }
            Value::String(s) => shorten(s, 24),
            other => shorten(&other.to_string(), 24),
        };
        parts.push(text);
        shown += 1;
    }
    parts.join(" ")
}

fn shorten(text: &str, max: usize) -> String {
    let text = text.trim();
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let cut: String = text.chars().take(max.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_manifests_parse() {
        let calendar = builtin("calendar").unwrap();
        assert!(calendar.examples.len() >= 10);
        assert_eq!(calendar.effect_of_action(Some("today")), Effect::Read);
        assert_eq!(calendar.effect_of_action(Some("create")), Effect::Change);
        assert_eq!(
            calendar.effect_of_action(Some("delete")),
            Effect::Destructive
        );
        assert_eq!(builtin("weather").unwrap().effect, Effect::Read);
        assert_eq!(calendar.kind("start"), Some(ParamKind::Datetime));
    }

    #[test]
    fn cues_settle_which_action() {
        let media = builtin("media_control").unwrap();
        let cued = |q| media.cued_action(q);
        assert_eq!(cued("skip this song"), Some("next"));
        assert_eq!(cued("play next track on spotify"), Some("next"));
        assert_eq!(cued("go back a song"), Some("previous"));
        assert_eq!(cued("unpause"), Some("play"));
        assert_eq!(cued("who sings this"), Some("current"));
        assert_eq!(cued("turn it up"), None);
        let apps = builtin("app_control").unwrap();
        assert_eq!(apps.cued_action("open spotify"), Some("open"));
        assert_eq!(apps.cued_action("close chrome"), Some("quit"));
    }

    #[test]
    fn cues_name_actions_the_tool_has() {
        for (tool, manifest) in builtins() {
            let actions: Vec<&str> = manifest
                .examples
                .iter()
                .filter_map(|e| e.action.as_deref())
                .collect();
            for action in manifest.cues.keys() {
                assert!(
                    actions.contains(&action.as_str()),
                    "{tool}: cue for unknown action {action:?}"
                );
            }
        }
    }

    #[test]
    fn summarizes_calls_by_parameter_kind() {
        use serde_json::json;
        assert_eq!(
            call_summary("calendar", &json!({"action": "delete", "title": "piano"})),
            "delete \"piano\""
        );
        assert_eq!(
            call_summary(
                "calendar",
                &json!({"action": "create", "calendar": "work", "start": "6 tomorrow", "title": "piano"})
            ),
            "create \"piano\" 6 tomorrow"
        );
        assert_eq!(
            call_summary("volume", &json!({"action": "set", "level": 30})),
            "set 30"
        );
        assert_eq!(
            call_summary("weather", &json!({"location": "chicago"})),
            "\"chicago\""
        );
        assert_eq!(call_summary("weather", &json!({})), "");
        assert_eq!(call_summary("weather", &Value::Null), "");
        assert_eq!(
            call_summary("timer", &json!({"action": "cancel", "id": "t1"})),
            "cancel"
        );
    }

    #[test]
    fn example_forms() {
        let ex: Vec<Example> = serde_json::from_str(
            r#"["louder", ["mute it", "mute"], {"text": "more", "action": "up", "prev_tool": "volume"}]"#,
        )
        .unwrap();
        assert_eq!(ex[0].action, None);
        assert_eq!(ex[1].action.as_deref(), Some("mute"));
        assert_eq!(ex[2].prev_tool.as_deref(), Some("volume"));
    }

    #[test]
    fn own_manifest_overrides_builtin() {
        let own = Manifest {
            examples: vec![Example {
                text: "roll it".into(),
                action: None,
                prev_tool: None,
            }],
            ..Manifest::default()
        };
        let merged = own.over(builtin("volume").unwrap());
        assert_eq!(merged.examples.len(), 1);
        // Effects weren't given, so the built-in ones stay.
        assert_eq!(merged.effect_of_action(Some("get")), Effect::Read);
    }
}
