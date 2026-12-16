//! Typed descriptions of every Fern setting. One registry drives the `/config`
//! editor, `/config set` validation and completion, `fern --config-schema`
//! (JSON Schema for editor autocomplete), and the docs.

use serde_json::{Map, Value, json};

use crate::FernConfig;

/// How a setting's value is edited and validated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingKind {
    Bool,
    Choice(&'static [&'static str]),
    Text,
    Number,
    /// Comma-separated or TOML array of strings.
    List,
    /// Text that is never displayed.
    Secret,
}

/// One configurable setting.
#[derive(Clone, Copy, Debug)]
pub struct SettingSpec {
    pub key: &'static str,
    pub category: &'static str,
    pub kind: SettingKind,
    pub description: &'static str,
    /// Takes effect immediately; otherwise on the next start.
    pub live: bool,
}

const fn spec(
    key: &'static str,
    category: &'static str,
    kind: SettingKind,
    live: bool,
    description: &'static str,
) -> SettingSpec {
    SettingSpec {
        key,
        category,
        kind,
        description,
        live,
    }
}

use SettingKind::{Bool, Choice, List, Number, Secret, Text};

/// Every setting, grouped by category in display order.
pub const SETTINGS: &[SettingSpec] = &[
    // Conversation
    spec(
        "conversational_replies",
        "Conversation",
        Bool,
        true,
        "Have the LLM phrase instant answers from data-heavy tools (calendar, reminders, ...) as natural replies. Off: raw, zero-LLM answers.",
    ),
    spec(
        "conversational_tools",
        "Conversation",
        List,
        true,
        "Which tools' instant answers get phrased (or \"all\"). Math, timers, and volume stay exact by default.",
    ),
    spec(
        "emoji",
        "Conversation",
        Choice(&["mirror", "never", "allow"]),
        true,
        "When replies may contain emoji. mirror: only if your message has one.",
    ),
    spec(
        "context_providers",
        "Conversation",
        List,
        false,
        "Live context available to the model: time, battery, network, clipboard, active_app. Only time is always sent; the rest only when you ask about them.",
    ),
    spec(
        "clipboard_context",
        "Conversation",
        Bool,
        false,
        "Let the model read your clipboard when you mention it.",
    ),
    spec(
        "max_history_tokens",
        "Conversation",
        Number,
        false,
        "Approximate token budget for conversation history sent to the model.",
    ),
    // Model
    spec(
        "endpoint",
        "Model",
        Text,
        false,
        "OpenAI-compatible chat completions URL (llama-server, Ollama, LM Studio, hosted APIs).",
    ),
    spec(
        "model",
        "Model",
        Text,
        false,
        "Model name sent with each request.",
    ),
    spec(
        "api_key",
        "Model",
        Secret,
        false,
        "Bearer token for the LLM server, if it needs one.",
    ),
    spec(
        "tool_endpoint",
        "Model",
        Text,
        false,
        "Optional separate server for picking tools, e.g. a small fast model while `endpoint` runs a larger one. Empty: use `endpoint`.",
    ),
    spec(
        "tool_model",
        "Model",
        Text,
        false,
        "Model name for the tool server (empty: same as `model`).",
    ),
    spec(
        "tool_api_key",
        "Model",
        Secret,
        false,
        "Bearer token for the tool server (empty: same as `api_key`).",
    ),
    spec(
        "max_tokens",
        "Model",
        Number,
        false,
        "Cap on reply length in tokens (empty or 0: no cap).",
    ),
    spec(
        "loading_wait_secs",
        "Model",
        Number,
        false,
        "How long to keep retrying while the server is still loading its model.",
    ),
    spec(
        "action_router",
        "Routing",
        Choice(&["auto", "llm", "needle"]),
        true,
        "Who picks tools for requests to do something. auto: the LLM for follow-ups (\"move it to 7\"); Needle and the LLM race on self-contained requests; Needle alone when offline.",
    ),
    spec(
        "llm_tool_calls",
        "Routing",
        Bool,
        true,
        "When instant routing and Needle find no tool for a request to do something, let the LLM pick one (its calls get the same argument checks).",
    ),
    spec(
        "needle_validate_calls",
        "Routing",
        Bool,
        false,
        "Check Needle's calls by their arguments (required fields, dates, words you used) instead of its confidence score.",
    ),
    spec(
        "needle_compact_schemas",
        "Routing",
        Bool,
        false,
        "Send Needle shorter tool descriptions for faster routing (keeps details for calendar, reminders, timers, memory).",
    ),
    spec(
        "tool_result_cache",
        "Routing",
        Bool,
        false,
        "Reuse recent read-only results: weather and search 10 min, Wikipedia 1 day, calendar and reminder lists 1 min.",
    ),
    // Routing
    spec(
        "weights_path",
        "Routing",
        Text,
        false,
        "Needle router weights (.cact).",
    ),
    spec(
        "semantic_routing",
        "Routing",
        Bool,
        false,
        "Rank tools by meaning with a small embedding model (off: by keywords).",
    ),
    spec(
        "semantic_model",
        "Routing",
        Text,
        false,
        "Folder of the embedding model used to rank tools by meaning.",
    ),
    spec(
        "needle_confidence_threshold",
        "Routing",
        Number,
        false,
        "Needle v3: drop tool calls that change things when confidence is below this (0-1).",
    ),
    spec(
        "needle_top_k_tools",
        "Routing",
        Number,
        false,
        "How many of the most relevant tools Needle sees per query (0: all).",
    ),
    // Tools
    spec(
        "toolsets",
        "Tools",
        List,
        false,
        "Toolsets to load: core, web, dev, system, apple, caldav.",
    ),
    spec(
        "disabled_tools",
        "Tools",
        List,
        false,
        "Tool ids to leave out (e.g. shell, screen_ocr).",
    ),
    spec(
        "news_feeds",
        "Tools",
        List,
        false,
        "News feeds (RSS, Atom, or JSON Feed addresses) for headlines; empty: BBC, NPR, and the Guardian.",
    ),
    spec(
        "learn_from_log",
        "Routing",
        Bool,
        false,
        "Learn from use: requests the tool model had to work out become examples (kept next to the memory file), and ones you undo right away become counter-examples. Takes effect on the next start.",
    ),
    spec(
        "screen_context",
        "Tools",
        Bool,
        false,
        "Let \"this\" (\"summarize this\", \"remind me about this\") mean the page open in your browser. Read only when you refer to it; incognito windows are skipped.",
    ),
    spec(
        "memory_autosave",
        "Memory",
        Choice(&["ask", "quiet", "off"]),
        false,
        "Facts you mention in passing (\"i live in denver\"): ask: offer to remember them; quiet: save them and say so; off: only when you ask. Passwords, money, and health details are never saved this way.",
    ),
    spec(
        "search_backend",
        "Tools",
        Choice(&["duckduckgo", "searxng"]),
        false,
        "Where web_search gets results.",
    ),
    spec(
        "searxng_url",
        "Tools",
        Text,
        false,
        "SearXNG instance URL (JSON output enabled).",
    ),
    spec(
        "media_player",
        "Tools",
        Text,
        false,
        "Default player for media control (Music, Spotify, or an MPRIS name on Linux).",
    ),
    spec(
        "ocr_backend",
        "Tools",
        Choice(&["auto", "vision", "windows", "tesseract"]),
        false,
        "OCR engine for reading the screen.",
    ),
    spec(
        "calendar_backend",
        "Tools",
        Choice(&["auto", "native", "applescript"]),
        false,
        "macOS calendar access: EventKit (native) or AppleScript.",
    ),
    spec(
        "reminders_backend",
        "Tools",
        Choice(&["auto", "native", "applescript"]),
        false,
        "macOS reminders access: EventKit (native) or AppleScript.",
    ),
    spec(
        "caldav_server",
        "Tools",
        Text,
        false,
        "CalDAV server (e.g. caldav.fastmail.com): your calendar and task list are found on it.",
    ),
    spec(
        "caldav_calendar_url",
        "Tools",
        Text,
        false,
        "CalDAV calendar collection URL.",
    ),
    spec(
        "caldav_tasks_url",
        "Tools",
        Text,
        false,
        "CalDAV task-list collection URL.",
    ),
    spec("caldav_username", "Tools", Text, false, "CalDAV username."),
    spec(
        "caldav_password",
        "Tools",
        Secret,
        false,
        "CalDAV password or app password (FERN_CALDAV_PASSWORD keeps it out of the file).",
    ),
    // Voice
    spec("tts_enabled", "Voice", Bool, false, "Speak replies aloud."),
    spec(
        "tts_voice",
        "Voice",
        Text,
        false,
        "Voice name for speech output.",
    ),
    spec(
        "tts_engine",
        "Voice",
        Choice(&["system", "caramel"]),
        false,
        "Speech voice: the system's, or Caramel-2 (natural, local; needs installing, Apple Silicon).",
    ),
    spec(
        "caramel_voice",
        "Voice",
        Choice(&["caramel-2-female", "caramel-2-male"]),
        false,
        "Caramel-2 voice.",
    ),
    spec(
        "caramel_quality",
        "Voice",
        Choice(&["fast", "balanced", "high", "best"]),
        false,
        "Caramel-2 quality: higher sounds smoother but takes longer to start speaking (best waits for each whole sentence).",
    ),
    spec(
        "caramel_dir",
        "Voice",
        Text,
        false,
        "Where Caramel-2 is installed.",
    ),
    spec(
        "hotkey",
        "Voice",
        Text,
        false,
        "Voice daemon shortcut (option+space, ctrl+alt+space, ..., or enter).",
    ),
    spec(
        "whisper_server_url",
        "Voice",
        Text,
        false,
        "Running whisper-server for speech-to-text.",
    ),
    spec(
        "whisper_model_path",
        "Voice",
        Text,
        false,
        "Model for whisper-cli speech-to-text.",
    ),
    // Storage
    spec(
        "memory_path",
        "Storage",
        Text,
        false,
        "Where memories are saved.",
    ),
    spec(
        "tool_log",
        "Storage",
        Bool,
        false,
        "Log every tool call (your request, the tool, its arguments, the result) to tool_log.jsonl next to your memory file, to see exactly what ran.",
    ),
    spec(
        "chat_only",
        "Interface",
        Bool,
        true,
        "Just the chat: hide the model and context gauge, and the timing line under replies. Server problems still show.",
    ),
    spec(
        "theme",
        "Interface",
        Choice(crate::cli::theme::ThemeMode::NAMES),
        true,
        "Colors for a dark or light terminal. auto: follow the terminal's background where it can tell.",
    ),
];

/// Looks up a setting by key.
pub fn find(key: &str) -> Option<&'static SettingSpec> {
    SETTINGS.iter().find(|s| s.key == key)
}

impl FernConfig {
    /// The value of `key` as you would type it into `/config set` (secrets empty).
    pub fn raw_value(&self, key: &str) -> Option<String> {
        let opt = |v: &Option<String>| v.clone().unwrap_or_default();
        let list = |v: &[String]| v.join(", ");
        let lower = |v: String| v.to_lowercase();
        Some(match key {
            "conversational_replies" => self.conversational_replies.to_string(),
            "chat_only" => self.chat_only.to_string(),
            "theme" => self.theme.name().to_owned(),
            "llm_tool_calls" => self.llm_tool_calls.to_string(),
            "tool_log" => self.tool_log.to_string(),
            "action_router" => self.action_router.name().to_owned(),
            "conversational_tools" => list(&self.conversational_tools),
            "tool_result_cache" => self.tool_result_cache.to_string(),
            "needle_compact_schemas" => self.needle_compact_schemas.to_string(),
            "needle_validate_calls" => self.needle_validate_calls.to_string(),
            "emoji" => lower(format!("{:?}", self.emoji)),
            "context_providers" => list(&self.context_providers),
            "clipboard_context" => self.clipboard_context.to_string(),
            "max_history_tokens" => self.max_history_tokens.to_string(),
            "endpoint" => self.endpoint.clone(),
            "model" => self.model.clone(),
            "api_key" | "caldav_password" | "tool_api_key" => String::new(),
            "tool_endpoint" => opt(&self.tool_endpoint),
            "tool_model" => opt(&self.tool_model),
            "max_tokens" => self.max_tokens.map(|n| n.to_string()).unwrap_or_default(),
            "loading_wait_secs" => self.loading_wait_secs.to_string(),
            "weights_path" => self.weights_path.display().to_string(),
            "semantic_routing" => self.semantic_routing.to_string(),
            "semantic_model" => self.semantic_model.display().to_string(),
            "needle_confidence_threshold" => self
                .needle_confidence_threshold
                .map(|v| v.to_string())
                .unwrap_or_default(),
            "needle_top_k_tools" => self
                .needle_top_k_tools
                .map(|v| v.to_string())
                .unwrap_or_default(),
            "toolsets" => list(&self.toolsets),
            "disabled_tools" => list(&self.disabled_tools),
            "news_feeds" => list(&self.news_feeds),
            "screen_context" => self.screen_context.to_string(),
            "learn_from_log" => self.learn_from_log.to_string(),
            "memory_autosave" => self.memory_autosave.name().to_owned(),
            "search_backend" => self.search_backend.clone(),
            "searxng_url" => opt(&self.searxng_url),
            "media_player" => opt(&self.media_player),
            "ocr_backend" => lower(format!("{:?}", self.ocr_backend)),
            "calendar_backend" => lower(format!("{:?}", self.calendar_backend)),
            "reminders_backend" => lower(format!("{:?}", self.reminders_backend)),
            "caldav_server" => opt(&self.caldav_server),
            "caldav_calendar_url" => opt(&self.caldav_calendar_url),
            "caldav_tasks_url" => opt(&self.caldav_tasks_url),
            "caldav_username" => self.caldav_username.clone(),
            "tts_enabled" => self.tts_enabled.to_string(),
            "tts_voice" => opt(&self.tts_voice),
            "tts_engine" => self.tts_engine.clone(),
            "caramel_voice" => self.caramel_voice.clone(),
            "caramel_quality" => self.caramel_quality.clone(),
            "caramel_dir" => self.caramel_dir.display().to_string(),
            "hotkey" => opt(&self.hotkey),
            "whisper_server_url" => opt(&self.whisper_server_url),
            "whisper_model_path" => self.whisper_model_path.display().to_string(),
            "memory_path" => self.memory_path.display().to_string(),
            _ => return None,
        })
    }

    /// The value of `key` for display (secrets shown as set/unset).
    pub fn display_value(&self, key: &str) -> String {
        match key {
            "tool_api_key" => if self.tool_api_key.is_some() {
                "(set)"
            } else {
                "(unset)"
            }
            .to_owned(),
            "api_key" => if self.api_key.is_some() {
                "(set)"
            } else {
                "(unset)"
            }
            .to_owned(),
            "caldav_password" => if self.caldav_password.is_empty() {
                "(unset)"
            } else {
                "(set)"
            }
            .to_owned(),
            _ => match self.raw_value(key) {
                Some(v) if v.is_empty() => "(unset)".to_owned(),
                Some(v) => v,
                None => String::new(),
            },
        }
    }
}

/// Checks a value against a setting's kind before it is saved.
pub fn validate(spec: &SettingSpec, value: &str) -> Result<(), String> {
    let value = value.trim();
    match spec.kind {
        Bool if !matches!(value, "true" | "false") => {
            Err(format!("{} must be true or false", spec.key))
        }
        Choice(options) if !options.contains(&value) => Err(format!(
            "{} must be one of: {}",
            spec.key,
            options.join(", ")
        )),
        Number if !value.is_empty() && value.parse::<f64>().is_err() => {
            Err(format!("{} must be a number", spec.key))
        }
        _ => Ok(()),
    }
}

/// JSON Schema for the settings file, for editor autocomplete and validation
/// (e.g. Taplo/Even Better TOML via a `#:schema` comment).
pub fn json_schema() -> Value {
    let mut properties = Map::new();
    for s in SETTINGS {
        let mut prop = match s.kind {
            Bool => json!({ "type": "boolean" }),
            Choice(options) => json!({ "type": "string", "enum": options }),
            Text | Secret => json!({ "type": "string" }),
            Number => json!({ "type": "number" }),
            List => json!({
                "oneOf": [
                    { "type": "array", "items": { "type": "string" } },
                    { "type": "string" }
                ]
            }),
        };
        prop["description"] = json!(format!("[{}] {}", s.category, s.description));
        properties.insert(s.key.to_owned(), prop);
    }
    json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "Fern configuration",
        "type": "object",
        "additionalProperties": true,
        "properties": properties,
    })
}
