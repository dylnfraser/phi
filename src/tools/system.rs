//! Cross-platform OS control tools (the `system` toolset). Each tool delegates to
//! a [`SystemBackend`], so the same tool ids and schemas work on every OS.

use std::{env, sync::Arc};

use serde_json::{Value, json};

use crate::{
    BoxFuture,
    system::{
        MediaAction, PowerAction, SystemBackend, default_backend,
        ocr::{self, OcrBackend},
    },
    tools::{Tool, ToolOutput, ToolSchema, Undo, UndoSlot},
};

fn wrap(direct: bool, text: String) -> ToolOutput {
    if direct {
        ToolOutput::Direct(text)
    } else {
        ToolOutput::Context(text)
    }
}

fn str_arg(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

macro_rules! backend_builders {
    ($ty:ident) => {
        impl $ty {
            /// Uses a custom [`SystemBackend`] instead of the OS default.
            pub fn with_backend(mut self, backend: Arc<dyn SystemBackend>) -> Self {
                self.backend = backend;
                self
            }

            /// Returns replies as LLM context instead of directly to the user.
            pub fn with_direct_response(mut self, direct: bool) -> Self {
                self.direct = direct;
                self
            }
        }

        impl Default for $ty {
            fn default() -> Self {
                Self::new()
            }
        }
    };
}

/// Gets or sets the system output volume, or mutes/unmutes audio.
pub struct VolumeTool {
    schema: ToolSchema,
    backend: Arc<dyn SystemBackend>,
    direct: bool,
    undo: UndoSlot,
}

impl VolumeTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "volume",
                "Get, set, raise, or lower the system output volume (0-100), or mute/unmute audio.",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["get", "set", "up", "down", "mute", "unmute"],
                            "description": "Volume action to perform ('up'/'down' step by 10)"
                        },
                        "level": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 100,
                            "description": "Target volume percentage (0-100) for 'set'"
                        }
                    },
                    "required": ["action"]
                }),
            ),
            backend: default_backend(),
            direct: true,
            undo: UndoSlot::default(),
        }
    }

    /// Reads the volume back and reports what it really is now. Fails when it
    /// isn't what was asked for, so Fern never reports a change that didn't happen.
    async fn confirm(&self, wanted: u8, verb: &str) -> Result<String, String> {
        let Ok(actual) = self.backend.get_volume().await else {
            return Ok(format!("volume {verb} {wanted}%"));
        };
        if actual.abs_diff(wanted) > 2 {
            return Err(format!(
                "tried to set the volume to {wanted}%, but it's at {actual}%"
            ));
        }
        let muted = self.backend.get_muted().await.unwrap_or(false);
        Ok(if muted && actual > 0 {
            format!("volume {verb} {actual}% (but output is muted)")
        } else {
            format!("volume {verb} {actual}%")
        })
    }
}

backend_builders!(VolumeTool);

impl Tool for VolumeTool {
    fn id(&self) -> &str {
        "volume"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn take_undo(&self) -> Option<Undo> {
        self.undo.take()
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = str_arg(&args, "action")
            .unwrap_or_else(|| "get".to_owned())
            .to_ascii_lowercase();
        let level = args.get("level").and_then(Value::as_u64);
        // Undo calls restore the mute state too (not part of the public schema).
        let restore_muted = args.get("muted").and_then(Value::as_bool);

        Box::pin(async move {
            self.undo.clear();
            if action == "get" {
                let level = self.backend.get_volume().await?;
                let muted = self.backend.get_muted().await.unwrap_or(false);
                let note = if muted { " (muted)" } else { "" };
                return Ok(wrap(self.direct, format!("volume is {level}%{note}")));
            }
            // Remember how it was, for "change it back".
            let before = self.backend.get_volume().await.ok();
            let was_muted = self.backend.get_muted().await.ok();
            let msg = match action.as_str() {
                "set" | "restore" => {
                    let lvl = level.ok_or("missing 'level' (0-100)")?.min(100) as u8;
                    self.backend.set_volume(lvl).await?;
                    match restore_muted {
                        Some(muted) => {
                            let _ = self.backend.set_muted(muted).await;
                        }
                        // Turning it up from 0 should be audible: setting 0
                        // mutes the output on some systems (macOS).
                        None if lvl > 0 && was_muted != Some(false) => {
                            let _ = self.backend.set_muted(false).await;
                        }
                        None => {}
                    }
                    let verb = if action == "restore" {
                        "back to"
                    } else {
                        "set to"
                    };
                    self.confirm(lvl, verb).await?
                }
                "up" | "down" => {
                    let current = i16::from(before.ok_or("can't read the current volume")?);
                    let step = level.map_or(10, |l| l.min(100) as i16);
                    let target = if action == "up" {
                        current + step
                    } else {
                        current - step
                    }
                    .clamp(0, 100) as u8;
                    self.backend.set_volume(target).await?;
                    if action == "up" && was_muted != Some(false) {
                        let _ = self.backend.set_muted(false).await;
                    }
                    self.confirm(target, &format!("{action} to")).await?
                }
                "mute" | "unmute" => {
                    let mute = action == "mute";
                    self.backend.set_muted(mute).await?;
                    match self.backend.get_muted().await {
                        Ok(now) if now != mute => {
                            return Err(format!("tried to {action}, but it didn't take"));
                        }
                        _ => if mute { "muted" } else { "unmuted" }.to_owned(),
                    }
                }
                other => return Err(format!("unknown volume action '{other}'")),
            };
            if let Some(prev) = before {
                let muted_note = if was_muted == Some(true) {
                    ", muted"
                } else {
                    ""
                };
                let mut undo = json!({ "action": "restore", "level": prev });
                if let Some(m) = was_muted {
                    undo["muted"] = json!(m);
                }
                self.undo.set(
                    format!("put the volume back to {prev}%{muted_note}"),
                    "volume",
                    undo,
                );
            }
            Ok(wrap(self.direct, msg))
        })
    }
}

/// Controls media playback (play/pause, next, previous, current track).
pub struct MediaControlTool {
    schema: ToolSchema,
    backend: Arc<dyn SystemBackend>,
    direct: bool,
    default_player: Option<String>,
}

impl MediaControlTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "media_control",
                "Play music (or a playlist, artist, album, or song by name), pause, skip, go back, or check the current song (e.g. in Spotify or Apple Music).",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["play", "pause", "play_pause", "next", "previous", "current"],
                            "description": "play starts or resumes (never pauses); play_pause toggles"
                        },
                        "query": {
                            "type": "string",
                            "description": "With play: what to play, as the user said it (a playlist, artist, album, or song); leave out to just play"
                        },
                        "app": {
                            "type": "string",
                            "description": "Optional player app (e.g. Spotify, Music, vlc); defaults to the configured player"
                        }
                    },
                    "required": ["action"]
                }),
            ),
            backend: default_backend(),
            direct: true,
            default_player: None,
        }
    }

    /// Player used when the request doesn't name one (`media_player` in config).
    pub fn with_default_player(mut self, player: Option<String>) -> Self {
        self.default_player = player;
        self
    }
}

backend_builders!(MediaControlTool);

impl Tool for MediaControlTool {
    fn id(&self) -> &str {
        "media_control"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = str_arg(&args, "action")
            .unwrap_or_else(|| "play_pause".to_owned())
            .to_ascii_lowercase();
        let player = str_arg(&args, "app").or_else(|| self.default_player.clone());
        let query = str_arg(&args, "query").filter(|q| !q.trim().is_empty());

        Box::pin(async move {
            if action == "play"
                && let Some(query) = query
            {
                let msg = self.backend.media_play(query, player).await?;
                return Ok(wrap(self.direct, msg));
            }
            let action = match action.as_str() {
                "play" => MediaAction::Play,
                "pause" => MediaAction::Pause,
                "play_pause" => MediaAction::PlayPause,
                "next" => MediaAction::Next,
                "previous" => MediaAction::Previous,
                "current" => MediaAction::Current,
                other => return Err(format!("unknown media action '{other}'")),
            };
            let msg = self.backend.media(action, player).await?;
            Ok(wrap(self.direct, msg))
        })
    }
}

/// Locks the screen or puts the display to sleep.
pub struct SystemStateTool {
    schema: ToolSchema,
    backend: Arc<dyn SystemBackend>,
    direct: bool,
}

impl SystemStateTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "system_state",
                "Lock the screen or put the display to sleep.",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["sleep_display", "lock_screen"],
                            "description": "System state action"
                        }
                    },
                    "required": ["action"]
                }),
            ),
            backend: default_backend(),
            direct: true,
        }
    }
}

backend_builders!(SystemStateTool);

impl Tool for SystemStateTool {
    fn id(&self) -> &str {
        "system_state"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = str_arg(&args, "action")
            .unwrap_or_default()
            .to_ascii_lowercase();

        Box::pin(async move {
            let (power, msg) = match action.as_str() {
                "sleep_display" => (PowerAction::SleepDisplay, "putting display to sleep"),
                "lock_screen" => (PowerAction::LockScreen, "locking screen"),
                other => return Err(format!("unknown system_state action '{other}'")),
            };
            self.backend.power(power).await?;
            Ok(wrap(self.direct, msg.to_owned()))
        })
    }
}

/// Opens or quits applications and switches dark mode.
pub struct AppLauncherTool {
    schema: ToolSchema,
    backend: Arc<dyn SystemBackend>,
    direct: bool,
}

impl AppLauncherTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "app_control",
                "Open or quit applications (e.g. Firefox, Spotify, Slack) or toggle dark mode.",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["open", "quit", "dark_mode"],
                            "description": "App or appearance action"
                        },
                        "app": {
                            "type": "string",
                            "description": "Application name (required for open/quit)"
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["toggle", "on", "off"],
                            "description": "Dark mode setting (for 'dark_mode', defaults to 'toggle')"
                        }
                    },
                    "required": ["action"]
                }),
            ),
            backend: default_backend(),
            direct: true,
        }
    }
}

backend_builders!(AppLauncherTool);

impl Tool for AppLauncherTool {
    fn id(&self) -> &str {
        "app_control"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = str_arg(&args, "action")
            .unwrap_or_else(|| "open".to_owned())
            .to_ascii_lowercase();
        let app = str_arg(&args, "app");
        let mode = str_arg(&args, "mode")
            .unwrap_or_else(|| "toggle".to_owned())
            .to_ascii_lowercase();

        Box::pin(async move {
            let msg = match action.as_str() {
                "open" | "quit" => {
                    let app = app.ok_or_else(|| format!("app_control {action} requires 'app'"))?;
                    let open = action == "open";
                    if open {
                        self.backend.open_app(app.clone()).await?;
                    } else {
                        self.backend.quit_app(app.clone()).await?;
                    }
                    // Confirm it really happened (apps can take a moment, or
                    // refuse to quit while asking to save).
                    let mut state = self.backend.is_app_running(app.clone()).await;
                    for _ in 0..12 {
                        if !matches!(state, Ok(running) if running != open) {
                            break;
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                        state = self.backend.is_app_running(app.clone()).await;
                    }
                    match (open, state) {
                        (true, Ok(false)) => {
                            return Err(format!("asked to open {app}, but it isn't running"));
                        }
                        (false, Ok(true)) => {
                            return Err(format!(
                                "asked {app} to quit, but it's still running (it may be asking to save)"
                            ));
                        }
                        _ if open => format!("opened {app}"),
                        _ => format!("quit {app}"),
                    }
                }
                "dark_mode" => {
                    let dark = match mode.as_str() {
                        "on" => Some(true),
                        "off" => Some(false),
                        _ => None,
                    };
                    let before = self.backend.get_dark_mode().await.ok();
                    self.backend.set_dark_mode(dark).await?;
                    match (self.backend.get_dark_mode().await, dark, before) {
                        (Ok(now), Some(want), _) if now != want => {
                            return Err(
                                "tried to switch dark mode, but it didn't change".to_owned()
                            );
                        }
                        (Ok(now), None, Some(was)) if now == was => {
                            return Err(
                                "tried to toggle dark mode, but it didn't change".to_owned()
                            );
                        }
                        (Ok(now), _, _) => {
                            format!("dark mode is {}", if now { "on" } else { "off" })
                        }
                        (Err(_), _, _) => format!("dark mode: {mode}"),
                    }
                }
                other => return Err(format!("unknown app_control action '{other}'")),
            };
            Ok(wrap(self.direct, msg))
        })
    }
}

/// Finds local files by name using the OS index (Spotlight, locate, Windows Search)
/// or a bounded home-directory walk.
pub struct FileSearchTool {
    schema: ToolSchema,
    backend: Arc<dyn SystemBackend>,
    direct: bool,
}

impl FileSearchTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "file_search",
                "Search local files by name, e.g. 'find my tax pdf'.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Filename or part of a filename"
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "description": "Maximum matching file paths to return (defaults to 5)"
                        }
                    },
                    "required": ["query"]
                }),
            ),
            backend: default_backend(),
            direct: true,
        }
    }
}

backend_builders!(FileSearchTool);

impl Tool for FileSearchTool {
    fn id(&self) -> &str {
        "file_search"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let query = str_arg(&args, "query");
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .unwrap_or(5)
            .clamp(1, 20) as usize;

        Box::pin(async move {
            let query = query.ok_or("file_search requires 'query'")?;
            let matches = self.backend.search_files(query.clone(), limit).await?;
            let msg = if matches.is_empty() {
                format!("no local files found matching '{query}'")
            } else {
                matches
                    .iter()
                    .take(limit)
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            Ok(wrap(self.direct, msg))
        })
    }
}

/// Reads text on screen: captures a screenshot, then runs OCR (Apple Vision or
/// Tesseract). Returns `ToolOutput::Context` so the LLM can summarize or explain it.
pub struct ScreenOcrTool {
    schema: ToolSchema,
    backend: Arc<dyn SystemBackend>,
    ocr: OcrBackend,
    max_chars: usize,
}

impl ScreenOcrTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "screen_ocr",
                "Read text currently visible on screen with local OCR (e.g. 'what error is on my screen', 'summarize what I am looking at').",
                json!({
                    "type": "object",
                    "properties": {}
                }),
            ),
            backend: default_backend(),
            ocr: OcrBackend::Auto,
            max_chars: 3000,
        }
    }

    /// Uses a custom [`SystemBackend`] for screenshots.
    pub fn with_backend(mut self, backend: Arc<dyn SystemBackend>) -> Self {
        self.backend = backend;
        self
    }

    /// Selects the OCR engine (`auto`, `vision`, `tesseract`).
    pub fn with_ocr_backend(mut self, ocr: OcrBackend) -> Self {
        self.ocr = ocr;
        self
    }

    /// Caps how much recognized text is passed to the LLM (default 3000 chars).
    pub fn with_max_chars(mut self, max_chars: usize) -> Self {
        self.max_chars = max_chars;
        self
    }
}

impl Default for ScreenOcrTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for ScreenOcrTool {
    fn id(&self) -> &str {
        "screen_ocr"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, _args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        Box::pin(async move {
            let path = env::temp_dir().join(format!("fern_ocr_{}.png", std::process::id()));
            self.backend.capture_screen(path.clone()).await?;
            let result = ocr::recognize(path.clone(), self.ocr).await;
            let _ = std::fs::remove_file(&path);

            let text = result?.trim().to_owned();
            if text.is_empty() {
                return Ok(ToolOutput::Context(
                    "no readable text detected on screen".to_owned(),
                ));
            }
            let clipped: String = text.chars().take(self.max_chars).collect();
            Ok(ToolOutput::Context(format!("screen text:\n{clipped}")))
        })
    }
}
