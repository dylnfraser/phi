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
    pub weights_path: PathBuf,
    pub memory_path: PathBuf,
    pub connect_timeout_secs: u64,
    pub request_timeout_secs: u64,
    pub max_tokens: Option<u32>,
    pub cache_prompt: bool,
    pub max_history_messages: usize,
    pub max_history_tokens: usize,
    pub needle_max_new_tokens: usize,
    pub needle_top_k_tools: Option<usize>,
    pub needle_confidence_threshold: Option<f32>,
    pub tts_enabled: bool,
    pub tts_voice: Option<String>,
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
    /// Default media player for `media_control` (e.g. `Spotify`, `Music`, an MPRIS name like `vlc`).
    pub media_player: Option<String>,
    /// Toolsets to load (`core`, `web`, `dev`, `system`, `apple`); defaults to all available.
    pub toolsets: Vec<String>,
    /// Tool ids to skip registering (e.g. `["shell", "screen_ocr"]`).
    pub disabled_tools: Vec<String>,
}

impl Default for FernConfig {
    fn default() -> Self {
        let base_dir = default_config_dir();
        Self {
            endpoint: "http://localhost:9931/v1/chat/completions".to_owned(),
            model: "ggml-org/gemma-4-E2B-it-GGUF:Q8_0".to_owned(),
            api_key: None,
            weights_path: default_weights_path(),
            memory_path: base_dir.join("memory.json"),
            connect_timeout_secs: 5,
            request_timeout_secs: 60,
            max_tokens: Some(384),
            cache_prompt: true,
            max_history_messages: 40,
            max_history_tokens: 1200,
            needle_max_new_tokens: 96,
            needle_top_k_tools: Some(5),
            needle_confidence_threshold: Some(0.55),
            tts_enabled: false,
            tts_voice: None,
            whisper_model_path: PathBuf::from("weights/ggml-base.en.bin"),
            whisper_server_url: None,
            hotkey: None,
            clipboard_context: false,
            calendar_backend: AppleBackend::Auto,
            reminders_backend: AppleBackend::Auto,
            ocr_backend: OcrBackend::Auto,
            media_player: None,
            toolsets: crate::toolsets::Toolset::available_names(),
            disabled_tools: Vec::new(),
        }
    }
}

impl FernConfig {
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
            let key = raw_key.trim();
            let val = unquote_toml_value(raw_val.trim());

            match key {
                "endpoint" => cfg.endpoint = val,
                "model" => cfg.model = val,
                "api_key" => cfg.api_key = (!val.is_empty()).then_some(val),
                "weights_path" => cfg.weights_path = PathBuf::from(val),
                "memory_path" => cfg.memory_path = PathBuf::from(val),
                "connect_timeout_secs" => {
                    if let Ok(v) = val.parse() {
                        cfg.connect_timeout_secs = v;
                    }
                }
                "request_timeout_secs" => {
                    if let Ok(v) = val.parse() {
                        cfg.request_timeout_secs = v;
                    }
                }
                "max_tokens" => {
                    cfg.max_tokens = val.parse::<u32>().ok().filter(|&n| n > 0);
                }
                "cache_prompt" => {
                    if let Ok(v) = val.parse() {
                        cfg.cache_prompt = v;
                    }
                }
                "max_history_messages" => {
                    if let Ok(v) = val.parse() {
                        cfg.max_history_messages = v;
                    }
                }
                "max_history_tokens" => {
                    if let Ok(v) = val.parse() {
                        cfg.max_history_tokens = v;
                    }
                }
                "needle_max_new_tokens" => {
                    if let Ok(v) = val.parse() {
                        cfg.needle_max_new_tokens = v;
                    }
                }
                "needle_top_k_tools" => {
                    cfg.needle_top_k_tools = val.parse::<usize>().ok().filter(|&n| n > 0);
                }
                "needle_confidence_threshold" => {
                    cfg.needle_confidence_threshold =
                        val.parse::<f32>().ok().filter(|&v| v > 0.0 && v <= 1.0);
                }
                "tts_enabled" => {
                    if let Ok(v) = val.parse() {
                        cfg.tts_enabled = v;
                    }
                }
                "tts_voice" => cfg.tts_voice = (!val.is_empty()).then_some(val),
                "whisper_model_path" => cfg.whisper_model_path = PathBuf::from(val),
                "whisper_server_url" => {
                    cfg.whisper_server_url = (!val.is_empty()).then_some(val);
                }
                "hotkey" => cfg.hotkey = (!val.is_empty()).then_some(val),
                "clipboard_context" => {
                    if let Ok(v) = val.parse() {
                        cfg.clipboard_context = v;
                    }
                }
                "calendar_backend" => {
                    if let Some(b) = AppleBackend::parse(&val) {
                        cfg.calendar_backend = b;
                    }
                }
                "reminders_backend" => {
                    if let Some(b) = AppleBackend::parse(&val) {
                        cfg.reminders_backend = b;
                    }
                }
                "ocr_backend" => {
                    if let Some(b) = OcrBackend::parse(&val) {
                        cfg.ocr_backend = b;
                    }
                }
                "media_player" => cfg.media_player = (!val.is_empty()).then_some(val),
                "toolsets" => cfg.toolsets = parse_list(raw_val.trim()),
                "disabled_tools" => cfg.disabled_tools = parse_list(raw_val.trim()),
                _ => {}
            }
        }

        cfg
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
        if let Ok(v) = env::var("FERN_WEIGHTS")
            && !v.trim().is_empty()
        {
            self.weights_path = PathBuf::from(v);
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
        if let Ok(v) = env::var("FERN_MEDIA_PLAYER") {
            self.media_player = (!v.trim().is_empty()).then_some(v);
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
            .with_cache_prompt(self.cache_prompt);

        if let Some(key) = &self.api_key {
            cfg = cfg.with_api_key(key);
        }
        cfg
    }

    /// Converts Needle settings into a [`NeedleConfig`].
    pub fn to_needle_config(&self) -> NeedleConfig {
        NeedleConfig {
            max_new_tokens: self.needle_max_new_tokens,
            top_k_tools: self.needle_top_k_tools,
            confidence_threshold: self.needle_confidence_threshold,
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
