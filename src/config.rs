use std::{
    env, fs,
    path::{Path, PathBuf},
    time::Duration,
};

use crate::{
    apple::AppleBackend, error::FernError, model::BackendConfig, system::ocr::OcrBackend,
    tools::NeedleConfig,
};

/// Top-level runtime configuration for Fern, loadable from `fern.toml` /
/// `~/.config/fern/config.toml` with environment variable overrides.
#[derive(Clone, Debug, PartialEq)]
pub struct FernConfig {
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    /// Optional separate server for picking tools (e.g. a small, fast model
    /// while `endpoint` serves a larger one). Defaults to `endpoint`.
    pub tool_endpoint: Option<String>,
    /// Model name for `tool_endpoint` (defaults to `model`).
    pub tool_model: Option<String>,
    /// Bearer token for `tool_endpoint` (defaults to `api_key`).
    pub tool_api_key: Option<String>,
    pub weights_path: PathBuf,
    /// Folder of the static embedding model that ranks tools by meaning.
    pub semantic_model: PathBuf,
    /// Rank tools by meaning (needs `semantic_model`); off: by keywords.
    pub semantic_routing: bool,
    pub memory_path: PathBuf,
    pub connect_timeout_secs: u64,
    pub request_timeout_secs: u64,
    /// Seconds to keep retrying while the LLM server reports it is loading (503).
    pub loading_wait_secs: u64,
    pub max_tokens: Option<u32>,
    pub cache_prompt: bool,
    pub max_history_messages: usize,
    pub max_history_tokens: usize,
    pub needle_max_new_tokens: usize,
    pub needle_top_k_tools: Option<usize>,
    pub needle_confidence_threshold: Option<f32>,
    pub tts_enabled: bool,
    pub tts_voice: Option<String>,
    /// `system` (the OS voice) or `caramel` (Caramel-2, if installed).
    pub tts_engine: String,
    /// Where Caramel-2 is installed.
    pub caramel_dir: PathBuf,
    /// `caramel-2-female` or `caramel-2-male`.
    pub caramel_voice: String,
    /// `fast`, `balanced`, `high`, or `best` (see [`crate::voice::caramel::QUALITIES`]).
    pub caramel_quality: String,
    pub whisper_model_path: PathBuf,
    pub whisper_server_url: Option<String>,
    pub hotkey: Option<String>,
    pub clipboard_context: bool,
    /// Calendar backend: `auto` (EventKit if compiled in), `native`, or `applescript`.
    pub calendar_backend: AppleBackend,
    /// Reminders backend: `auto` (EventKit if compiled in), `native`, or `applescript`.
    pub reminders_backend: AppleBackend,
    /// OCR engine for `screen_ocr`: `auto` (Vision if compiled in, else Tesseract), `vision`, or `tesseract`.
    pub ocr_backend: OcrBackend,
    /// Web search provider: `duckduckgo` (default) or `searxng` (needs `searxng_url`).
    pub search_backend: String,
    /// Base URL of a SearXNG instance with JSON output enabled.
    pub searxng_url: Option<String>,
    /// CalDAV calendar collection URL (enables the `caldav` toolset's `calendar` tool).
    pub caldav_calendar_url: Option<String>,
    /// CalDAV task-list (VTODO) collection URL (enables the `caldav` `reminders` tool).
    pub caldav_tasks_url: Option<String>,
    /// CalDAV server to find the collections on, when their URLs aren't set.
    pub caldav_server: Option<String>,
    pub caldav_username: String,
    /// CalDAV password or app password. Prefer `FERN_CALDAV_PASSWORD` over the config file.
    pub caldav_password: String,
    /// Default media player for `media_control` (e.g. `Spotify`, `Music`, an MPRIS name like `vlc`).
    pub media_player: Option<String>,
    /// When replies may use emoji: `mirror` (only if the user did), `never`, or `allow`.
    pub emoji: crate::model::EmojiPolicy,
    /// Have the LLM phrase instant tool answers (calendar, timers, math, ...)
    /// as natural replies instead of returning raw data.
    pub conversational_replies: bool,
    /// Hide the model/status bar and per-reply timings: just the chat.
    pub chat_only: bool,
    /// Terminal color theme: `auto` (follow the terminal), `dark`, or `light`.
    pub theme: crate::cli::theme::ThemeMode,
    /// Let the LLM call tools for requests fast routing and Needle missed.
    pub llm_tool_calls: bool,
    /// Log every tool call (request, tool, arguments, result) to tool_log.jsonl.
    pub tool_log: bool,
    /// Who picks tools for requests to do something: auto, llm, or needle.
    pub action_router: crate::model::ActionRouter,
    /// Reuse recent results of read-only tools (weather, search, calendar lists).
    pub tool_result_cache: bool,
    /// Send Needle compact tool schemas (faster routing).
    pub needle_compact_schemas: bool,
    /// Validate Needle's calls by their arguments instead of its confidence score.
    pub needle_validate_calls: bool,
    /// Tools whose instant answers get phrased (`all` for every tool).
    pub conversational_tools: Vec<String>,
    /// Live context providers: any of `time`, `battery`, `network`, `clipboard`, `active_app`.
    /// `clipboard` is also added when `clipboard_context = true`.
    pub context_providers: Vec<String>,
    /// Toolsets to load (`core`, `web`, `dev`, `system`, `apple`); defaults to all available.
    pub toolsets: Vec<String>,
    /// Tool ids to skip registering (e.g. `["shell", "screen_ocr"]`).
    pub disabled_tools: Vec<String>,
    /// News feeds (RSS, Atom, or JSON Feed) for the `news` tool; empty: a few general ones.
    pub news_feeds: Vec<String>,
    /// Let "this" mean the page open in the browser (read only when asked about).
    pub screen_context: bool,
    /// Apps "this" never reads from (e.g. `["1Password", "Messages"]`).
    pub screen_context_exclude: Vec<String>,
    /// Learn tool examples from requests the tool model worked out.
    pub learn_from_log: bool,
    /// Facts said in passing: offer to remember them, save them, or neither.
    pub memory_autosave: crate::context::facts::Autosave,
}

impl Default for FernConfig {
    fn default() -> Self {
        let base_dir = default_config_dir();
        Self {
            endpoint: "http://localhost:9931/v1/chat/completions".to_owned(),
            model: "ggml-org/gemma-4-E2B-it-GGUF:Q8_0".to_owned(),
            api_key: None,
            tool_endpoint: None,
            tool_model: None,
            tool_api_key: None,
            weights_path: default_weights_path(),
            semantic_model: PathBuf::from("weights/potion-base-8M"),
            semantic_routing: true,
            memory_path: base_dir.join("memory.json"),
            connect_timeout_secs: 5,
            request_timeout_secs: 60,
            loading_wait_secs: 120,
            max_tokens: Some(384),
            cache_prompt: true,
            max_history_messages: 40,
            max_history_tokens: 1200,
            needle_max_new_tokens: 96,
            needle_top_k_tools: Some(5),
            needle_confidence_threshold: Some(0.55),
            tts_enabled: false,
            tts_voice: None,
            tts_engine: "system".to_owned(),
            caramel_dir: crate::voice::caramel::default_dir(),
            caramel_voice: "caramel-2-female".to_owned(),
            caramel_quality: "best".to_owned(),
            whisper_model_path: PathBuf::from("weights/ggml-base.en.bin"),
            whisper_server_url: None,
            hotkey: None,
            clipboard_context: false,
            calendar_backend: AppleBackend::Auto,
            reminders_backend: AppleBackend::Auto,
            ocr_backend: OcrBackend::Auto,
            search_backend: "duckduckgo".to_owned(),
            searxng_url: None,
            caldav_calendar_url: None,
            caldav_tasks_url: None,
            caldav_server: None,
            caldav_username: String::new(),
            caldav_password: String::new(),
            media_player: None,
            conversational_replies: true,
            chat_only: false,
            theme: crate::cli::theme::ThemeMode::Auto,
            llm_tool_calls: true,
            tool_log: true,
            action_router: crate::model::ActionRouter::Auto,
            tool_result_cache: true,
            needle_compact_schemas: true,
            needle_validate_calls: true,
            conversational_tools: crate::model::engine::default_conversational_tools(),
            emoji: crate::model::EmojiPolicy::Mirror,
            context_providers: vec![
                "time".to_owned(),
                "battery".to_owned(),
                "network".to_owned(),
            ],
            toolsets: crate::toolsets::Toolset::available_names(),
            disabled_tools: Vec::new(),
            news_feeds: Vec::new(),
            screen_context_exclude: Vec::new(),
            screen_context: true,
            learn_from_log: false,
            memory_autosave: crate::context::facts::Autosave::Ask,
        }
    }
}

impl FernConfig {
    /// Where tool calls are logged (next to the memory file).
    pub fn tool_log_path(&self) -> PathBuf {
        self.memory_path.parent().map_or_else(
            || PathBuf::from("tool_log.jsonl"),
            |dir| dir.join("tool_log.jsonl"),
        )
    }

    /// Where running timers are saved (next to the memory file).
    pub fn timers_path(&self) -> PathBuf {
        self.memory_path.parent().map_or_else(
            || PathBuf::from("timers.json"),
            |dir| dir.join("timers.json"),
        )
    }

    /// Loads configuration by checking `./fern.toml`, then `~/.config/fern/config.toml`,
    /// falling back to defaults, and finally applying `FERN_*` environment overrides.
    pub fn load() -> Result<Self, FernError> {
        let local_path = PathBuf::from("fern.toml");
        let user_path = default_config_dir().join("config.toml");

        let mut cfg = if local_path.exists() {
            Self::from_toml_file(&local_path)?
        } else if user_path.exists() {
            Self::from_toml_file(&user_path)?
        } else {
            Self::default()
        };

        cfg.apply_env();
        Ok(cfg)
    }

    /// The file `load` reads and `/config set` writes: `./fern.toml` if it
    /// exists, otherwise the user config file (created on first save).
    pub fn file_path() -> PathBuf {
        let local = PathBuf::from("fern.toml");
        if local.exists() {
            local
        } else {
            default_config_dir().join("config.toml")
        }
    }

    /// Current settings as `(key, value)` pairs for display (secrets redacted),
    /// in the registry's category order.
    pub fn display_entries(&self) -> Vec<(&'static str, String)> {
        crate::settings::SETTINGS
            .iter()
            .map(|s| (s.key, self.display_value(s.key)))
            .collect()
    }

    /// Applies `key = value` to this config and saves it to `path`, replacing an
    /// existing line for `key` or appending one. Other lines and comments are kept.
    pub fn set_and_save(&mut self, path: &Path, key: &str, value: &str) -> Result<(), FernError> {
        if let Some(spec) = crate::settings::find(key) {
            crate::settings::validate(spec, value).map_err(|msg| {
                FernError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg))
            })?;
        }
        let mut probe = self.clone();
        if !probe.apply_pair(key, value) {
            return Err(FernError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("unknown config key '{key}' (see /config)"),
            )));
        }
        let rendered = format!("{key} = {}", toml_value(value));
        let existing = fs::read_to_string(path).unwrap_or_default();
        let mut replaced = false;
        let mut lines: Vec<String> = existing
            .lines()
            .map(|line| {
                let is_key = strip_toml_comment(line)
                    .split_once('=')
                    .is_some_and(|(k, _)| k.trim() == key);
                if is_key && !replaced {
                    replaced = true;
                    rendered.clone()
                } else {
                    line.to_owned()
                }
            })
            .collect();
        if !replaced {
            lines.push(rendered);
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::create_dir_all(dir)?;
        }
        fs::write(path, lines.join("\n") + "\n")?;
        *self = probe;
        Ok(())
    }

    /// Parses a TOML configuration file on disk.
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self, FernError> {
        let content = fs::read_to_string(path)?;
        Ok(Self::from_toml_str(&content))
    }

    /// Parses a minimal TOML configuration string (supports comments, `[sections]`,
    /// quoted strings, booleans, and integers).
    pub fn from_toml_str(input: &str) -> Self {
        let mut cfg = Self::default();

        for raw_line in input.lines() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() || line.starts_with('[') {
                continue;
            }
            let Some((raw_key, raw_val)) = line.split_once('=') else {
                continue;
            };
            cfg.apply_pair(raw_key.trim(), raw_val.trim());
        }

        cfg
    }

    /// Applies one `key = value` setting (value as written in TOML, quotes
    /// optional). Returns `false` for unknown keys.
    pub fn apply_pair(&mut self, key: &str, raw_val: &str) -> bool {
        let raw_val = raw_val.trim();
        let val = unquote_toml_value(raw_val);
        match key {
            "endpoint" => self.endpoint = val,
            "model" => self.model = val,
            "api_key" => self.api_key = (!val.is_empty()).then_some(val),
            "tool_endpoint" => self.tool_endpoint = (!val.is_empty()).then_some(val),
            "tool_model" => self.tool_model = (!val.is_empty()).then_some(val),
            "tool_api_key" => self.tool_api_key = (!val.is_empty()).then_some(val),
            "weights_path" => self.weights_path = PathBuf::from(val),
            "semantic_model" => self.semantic_model = PathBuf::from(val),
            "semantic_routing" => {
                if let Ok(v) = val.parse() {
                    self.semantic_routing = v;
                }
            }
            "memory_path" => self.memory_path = PathBuf::from(val),
            "connect_timeout_secs" => {
                if let Ok(v) = val.parse() {
                    self.connect_timeout_secs = v;
                }
            }
            "request_timeout_secs" => {
                if let Ok(v) = val.parse() {
                    self.request_timeout_secs = v;
                }
            }
            "loading_wait_secs" => {
                if let Ok(v) = val.parse() {
                    self.loading_wait_secs = v;
                }
            }
            "max_tokens" => {
                self.max_tokens = val.parse::<u32>().ok().filter(|&n| n > 0);
            }
            "cache_prompt" => {
                if let Ok(v) = val.parse() {
                    self.cache_prompt = v;
                }
            }
            "max_history_messages" => {
                if let Ok(v) = val.parse() {
                    self.max_history_messages = v;
                }
            }
            "max_history_tokens" => {
                if let Ok(v) = val.parse() {
                    self.max_history_tokens = v;
                }
            }
            "needle_max_new_tokens" => {
                if let Ok(v) = val.parse() {
                    self.needle_max_new_tokens = v;
                }
            }
            "needle_top_k_tools" => {
                self.needle_top_k_tools = val.parse::<usize>().ok().filter(|&n| n > 0);
            }
            "needle_confidence_threshold" => {
                self.needle_confidence_threshold =
                    val.parse::<f32>().ok().filter(|&v| v > 0.0 && v <= 1.0);
            }
            "tts_enabled" => {
                if let Ok(v) = val.parse() {
                    self.tts_enabled = v;
                }
            }
            "tts_voice" => self.tts_voice = (!val.is_empty()).then_some(val),
            "tts_engine" => {
                if matches!(val.as_str(), "system" | "caramel") {
                    self.tts_engine = val;
                }
            }
            "caramel_dir" if !val.is_empty() => self.caramel_dir = expand_home(&val),
            "caramel_quality" => {
                if crate::voice::caramel::QUALITIES.contains(&val.as_str()) {
                    self.caramel_quality = val;
                }
            }
            "caramel_voice" => {
                if crate::voice::caramel::VOICES.contains(&val.as_str()) {
                    self.caramel_voice = val;
                }
            }
            "whisper_model_path" => self.whisper_model_path = PathBuf::from(val),
            "whisper_server_url" => {
                self.whisper_server_url = (!val.is_empty()).then_some(val);
            }
            "hotkey" => self.hotkey = (!val.is_empty()).then_some(val),
            "clipboard_context" => {
                if let Ok(v) = val.parse() {
                    self.clipboard_context = v;
                }
            }
            "calendar_backend" => {
                if let Some(b) = AppleBackend::parse(&val) {
                    self.calendar_backend = b;
                }
            }
            "reminders_backend" => {
                if let Some(b) = AppleBackend::parse(&val) {
                    self.reminders_backend = b;
                }
            }
            "ocr_backend" => {
                if let Some(b) = OcrBackend::parse(&val) {
                    self.ocr_backend = b;
                }
            }
            "search_backend" => self.search_backend = val,
            "searxng_url" => self.searxng_url = (!val.is_empty()).then_some(val),
            "caldav_calendar_url" => self.caldav_calendar_url = (!val.is_empty()).then_some(val),
            "caldav_tasks_url" => self.caldav_tasks_url = (!val.is_empty()).then_some(val),
            "caldav_server" => self.caldav_server = (!val.is_empty()).then_some(val),
            "caldav_username" => self.caldav_username = val,
            "caldav_password" => self.caldav_password = val,
            "media_player" => self.media_player = (!val.is_empty()).then_some(val),
            "emoji" => {
                if let Some(p) = crate::model::EmojiPolicy::parse(&val) {
                    self.emoji = p;
                }
            }
            "conversational_tools" => self.conversational_tools = parse_list(raw_val),
            "needle_compact_schemas" => {
                if let Ok(v) = val.parse() {
                    self.needle_compact_schemas = v;
                }
            }
            "needle_validate_calls" => {
                if let Ok(v) = val.parse() {
                    self.needle_validate_calls = v;
                }
            }
            "tool_result_cache" => {
                if let Ok(v) = val.parse() {
                    self.tool_result_cache = v;
                }
            }
            "action_router" => {
                if let Some(r) = crate::model::ActionRouter::parse(&val) {
                    self.action_router = r;
                }
            }
            "tool_log" => {
                if let Ok(v) = val.parse() {
                    self.tool_log = v;
                }
            }
            "llm_tool_calls" => {
                if let Ok(v) = val.parse() {
                    self.llm_tool_calls = v;
                }
            }
            "chat_only" => {
                if let Ok(v) = val.parse() {
                    self.chat_only = v;
                }
            }
            "theme" => {
                if let Some(t) = crate::cli::theme::ThemeMode::parse(&val) {
                    self.theme = t;
                }
            }
            "conversational_replies" => {
                if let Ok(v) = val.parse() {
                    self.conversational_replies = v;
                }
            }
            "context_providers" => self.context_providers = parse_list(raw_val.trim()),
            "toolsets" => self.toolsets = parse_list(raw_val.trim()),
            "disabled_tools" => self.disabled_tools = parse_list(raw_val.trim()),
            "news_feeds" => self.news_feeds = parse_list(raw_val.trim()),
            "screen_context_exclude" => self.screen_context_exclude = parse_list(raw_val.trim()),
            "learn_from_log" => {
                if let Ok(v) = val.parse() {
                    self.learn_from_log = v;
                }
            }
            "screen_context" => {
                if let Ok(v) = val.parse() {
                    self.screen_context = v;
                }
            }
            "memory_autosave" => {
                if let Some(mode) = crate::context::facts::Autosave::parse(&val) {
                    self.memory_autosave = mode;
                }
            }
            _ => return false,
        }
        true
    }

    /// Resolves the configured web search provider (falls back to DuckDuckGo
    /// if the name is unknown or `searxng` has no URL).
    pub fn search_backend(&self) -> crate::tools::SearchBackend {
        crate::tools::SearchBackend::parse(&self.search_backend, self.searxng_url.as_deref())
            .unwrap_or_default()
    }

    /// CalDAV settings, if a calendar or task-list URL, or a server to find
    /// them on, is configured.
    pub fn caldav_config(&self) -> Option<crate::tools::CalDavConfig> {
        (self.caldav_calendar_url.is_some()
            || self.caldav_tasks_url.is_some()
            || self.caldav_server.is_some())
        .then(|| crate::tools::CalDavConfig {
            calendar_url: self.caldav_calendar_url.clone(),
            tasks_url: self.caldav_tasks_url.clone(),
            server: self.caldav_server.clone(),
            username: self.caldav_username.clone(),
            password: self.caldav_password.clone(),
        })
    }

    /// Context provider names to register, adding `clipboard` when `clipboard_context` is on.
    pub fn effective_context_providers(&self) -> Vec<String> {
        let mut names = self.context_providers.clone();
        if self.clipboard_context && !names.iter().any(|n| n == "clipboard") {
            names.push("clipboard".to_owned());
        }
        names
    }

    /// Whether the tool with this id should be registered.
    pub fn tool_enabled(&self, id: &str) -> bool {
        !self.disabled_tools.iter().any(|t| t == id)
    }

    /// Applies `FERN_*` environment variable overrides.
    pub fn apply_env(&mut self) {
        if let Ok(v) = env::var("FERN_ENDPOINT")
            && !v.trim().is_empty()
        {
            self.endpoint = v;
        }
        if let Ok(v) = env::var("FERN_MODEL")
            && !v.trim().is_empty()
        {
            self.model = v;
        }
        if let Ok(v) = env::var("FERN_API_KEY") {
            self.api_key = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_TOOL_ENDPOINT") {
            self.tool_endpoint = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_TOOL_MODEL") {
            self.tool_model = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_TOOL_API_KEY") {
            self.tool_api_key = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_WEIGHTS")
            && !v.trim().is_empty()
        {
            self.weights_path = PathBuf::from(v);
        }
        if let Ok(v) = env::var("FERN_SEMANTIC_MODEL")
            && !v.trim().is_empty()
        {
            self.semantic_model = PathBuf::from(v);
        }
        if let Ok(v) = env::var("FERN_SEMANTIC_ROUTING")
            && let Ok(on) = v.trim().parse()
        {
            self.semantic_routing = on;
        }
        if let Ok(v) = env::var("FERN_MEMORY_PATH")
            && !v.trim().is_empty()
        {
            self.memory_path = PathBuf::from(v);
        }
        if let Ok(v) = env::var("FERN_MAX_TOKENS")
            && let Ok(n) = v.parse::<u32>()
        {
            self.max_tokens = (n > 0).then_some(n);
        }
        if let Ok(v) = env::var("FERN_TTS")
            && let Ok(b) = v.parse::<bool>()
        {
            self.tts_enabled = b;
        }
        if let Ok(v) = env::var("FERN_VOICE") {
            self.tts_voice = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_WHISPER_MODEL")
            && !v.trim().is_empty()
        {
            self.whisper_model_path = PathBuf::from(v);
        }
        if let Ok(v) = env::var("FERN_WHISPER_URL") {
            self.whisper_server_url = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_HOTKEY") {
            self.hotkey = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_CLIPBOARD_CONTEXT")
            && let Ok(b) = v.parse::<bool>()
        {
            self.clipboard_context = b;
        }
        if let Ok(v) = env::var("FERN_CALENDAR_BACKEND")
            && let Some(b) = AppleBackend::parse(&v)
        {
            self.calendar_backend = b;
        }
        if let Ok(v) = env::var("FERN_REMINDERS_BACKEND")
            && let Some(b) = AppleBackend::parse(&v)
        {
            self.reminders_backend = b;
        }
        if let Ok(v) = env::var("FERN_OCR_BACKEND")
            && let Some(b) = OcrBackend::parse(&v)
        {
            self.ocr_backend = b;
        }
        if let Ok(v) = env::var("FERN_SEARCH_BACKEND")
            && !v.trim().is_empty()
        {
            self.search_backend = v;
        }
        if let Ok(v) = env::var("FERN_SEARXNG_URL") {
            self.searxng_url = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_CALDAV_CALENDAR_URL") {
            self.caldav_calendar_url = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_CALDAV_SERVER") {
            self.caldav_server = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_CALDAV_TASKS_URL") {
            self.caldav_tasks_url = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_CALDAV_USERNAME") {
            self.caldav_username = v;
        }
        if let Ok(v) = env::var("FERN_CALDAV_PASSWORD") {
            self.caldav_password = v;
        }
        if let Ok(v) = env::var("FERN_MEDIA_PLAYER") {
            self.media_player = (!v.trim().is_empty()).then_some(v);
        }
        if let Ok(v) = env::var("FERN_EMOJI")
            && let Some(p) = crate::model::EmojiPolicy::parse(&v)
        {
            self.emoji = p;
        }
        if let Ok(v) = env::var("FERN_CONVERSATIONAL_TOOLS") {
            self.conversational_tools = parse_list(&v);
        }
        if let Ok(v) = env::var("FERN_CONVERSATIONAL_REPLIES")
            && let Ok(b) = v.parse::<bool>()
        {
            self.conversational_replies = b;
        }
        if let Ok(v) = env::var("FERN_ACTION_ROUTER")
            && let Some(r) = crate::model::ActionRouter::parse(&v)
        {
            self.action_router = r;
        }
        if let Ok(v) = env::var("FERN_LLM_TOOL_CALLS")
            && let Ok(b) = v.parse::<bool>()
        {
            self.llm_tool_calls = b;
        }
        if let Ok(v) = env::var("FERN_CHAT_ONLY")
            && let Ok(b) = v.parse::<bool>()
        {
            self.chat_only = b;
        }
        if let Ok(v) = env::var("FERN_THEME")
            && let Some(t) = crate::cli::theme::ThemeMode::parse(&v)
        {
            self.theme = t;
        }
        if let Ok(v) = env::var("FERN_CONTEXT_PROVIDERS") {
            self.context_providers = parse_list(&v);
        }
        if let Ok(v) = env::var("FERN_TOOLSETS") {
            self.toolsets = parse_list(&v);
        }
        if let Ok(v) = env::var("FERN_DISABLED_TOOLS") {
            self.disabled_tools = parse_list(&v);
        }
    }

    /// Converts backend settings into a [`BackendConfig`].
    pub fn to_backend_config(&self) -> BackendConfig {
        let mut cfg = BackendConfig::local(&self.model)
            .with_endpoint(&self.endpoint)
            .with_timeouts(
                Duration::from_secs(self.connect_timeout_secs),
                Duration::from_secs(self.request_timeout_secs),
            )
            .with_max_tokens(self.max_tokens)
            .with_loading_wait(Duration::from_secs(self.loading_wait_secs))
            .with_cache_prompt(self.cache_prompt);

        if let Some(key) = &self.api_key {
            cfg = cfg.with_api_key(key);
        }
        cfg
    }

    /// The separate tool-picking server, when `tool_endpoint` is set. Shares
    /// timeouts and options with the main server.
    pub fn to_tool_backend_config(&self) -> Option<BackendConfig> {
        let endpoint = self.tool_endpoint.as_deref()?.trim();
        if endpoint.is_empty() || endpoint == self.endpoint {
            return None;
        }
        let mut cfg = BackendConfig::local(self.tool_model.as_deref().unwrap_or(&self.model))
            .with_endpoint(endpoint)
            .with_timeouts(
                Duration::from_secs(self.connect_timeout_secs),
                Duration::from_secs(self.request_timeout_secs),
            )
            .with_loading_wait(Duration::from_secs(self.loading_wait_secs))
            .with_cache_prompt(self.cache_prompt);
        if let Some(key) = self.tool_api_key.as_ref().or(self.api_key.as_ref()) {
            cfg = cfg.with_api_key(key);
        }
        Some(cfg)
    }

    /// The embedding model that ranks tools by meaning: `None` when
    /// `semantic_routing` is off, else the model or why it couldn't load.
    pub fn semantic_embedder(
        &self,
    ) -> Option<Result<std::sync::Arc<dyn crate::tools::semantic::Embed>, String>> {
        self.semantic_routing
            .then(|| crate::tools::semantic::load_embedder(&self.semantic_model))
    }

    /// Converts Needle settings into a [`NeedleConfig`].
    pub fn to_needle_config(&self) -> NeedleConfig {
        NeedleConfig {
            max_new_tokens: self.needle_max_new_tokens,
            top_k_tools: self.needle_top_k_tools,
            confidence_threshold: self.needle_confidence_threshold,
            cache_tool_results: self.tool_result_cache,
            compact_schemas: self.needle_compact_schemas,
            validate_calls: self.needle_validate_calls,
            ..NeedleConfig::default()
        }
    }
}

/// Prefers `weights/needle3.cact` when present, falling back to `weights/needle2.cact`
/// if only v2 weights exist on disk.
fn default_weights_path() -> PathBuf {
    let v3 = PathBuf::from("weights/needle3.cact");
    let v2 = PathBuf::from("weights/needle2.cact");
    if v3.exists() || !v2.exists() { v3 } else { v2 }
}

/// Returns Fern's config directory:
/// - Windows: `%APPDATA%\fern`
/// - elsewhere: `$XDG_CONFIG_HOME/fern`, else `~/.config/fern`
/// - `.fern` in the current directory if none of those are set.
pub fn default_config_dir() -> PathBuf {
    let non_empty = |key: &str| {
        env::var_os(key)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if cfg!(windows)
        && let Some(appdata) = non_empty("APPDATA")
    {
        return appdata.join("fern");
    }
    if let Some(xdg) = non_empty("XDG_CONFIG_HOME") {
        return xdg.join("fern");
    }
    non_empty("HOME")
        .or_else(|| non_empty("USERPROFILE"))
        .map(|h| h.join(".config").join("fern"))
        .unwrap_or_else(|| PathBuf::from(".fern"))
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn unquote_toml_value(raw: &str) -> String {
    if raw.len() >= 2
        && ((raw.starts_with('"') && raw.ends_with('"'))
            || (raw.starts_with('\'') && raw.ends_with('\'')))
    {
        raw[1..raw.len() - 1].to_owned()
    } else {
        raw.to_owned()
    }
}

/// Parses a TOML string array (`["a", "b"]`) or a comma-separated string (`"a, b"`).
fn parse_list(raw: &str) -> Vec<String> {
    let inner = unquote_toml_value(raw.trim());
    inner
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|item| unquote_toml_value(item.trim()).trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Renders a user-typed value as TOML: booleans, numbers, and arrays stay bare;
/// everything else is quoted.
fn toml_value(raw: &str) -> String {
    let raw = raw.trim();
    let bare = raw == "true"
        || raw == "false"
        || raw.parse::<f64>().is_ok()
        || (raw.starts_with('[') && raw.ends_with(']'))
        || (raw.starts_with('"') && raw.ends_with('"') && raw.len() >= 2);
    if bare {
        raw.to_owned()
    } else {
        format!("\"{}\"", raw.replace('\\', "\\\\").replace('"', "\\\""))
    }
}

/// `~/x` as a path in the home folder.
fn expand_home(path: &str) -> PathBuf {
    match path.strip_prefix("~/") {
        Some(rest) => std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_default()
            .join(rest),
        None => PathBuf::from(path),
    }
}
