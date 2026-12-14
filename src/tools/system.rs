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
    tools::{Tool, ToolOutput, ToolSchema},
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
        }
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

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = str_arg(&args, "action")
            .unwrap_or_else(|| "get".to_owned())
            .to_ascii_lowercase();
        let level = args.get("level").and_then(Value::as_u64);

        Box::pin(async move {
            let msg = match action.as_str() {
                "get" => format!("volume is {}%", self.backend.get_volume().await?),
                "set" => {
                    let lvl = level.ok_or("missing 'level' (0-100)")?.min(100) as u8;
                    self.backend.set_volume(lvl).await?;
                    format!("volume set to {lvl}%")
                }
                "up" | "down" => {
                    let current = i16::from(self.backend.get_volume().await?);
                    let step = level.map_or(10, |l| l.min(100) as i16);
                    let target = if action == "up" {
                        current + step
                    } else {
                        current - step
                    }
                    .clamp(0, 100) as u8;
                    self.backend.set_volume(target).await?;
                    format!("volume {action} to {target}%")
                }
                "mute" => {
                    self.backend.set_muted(true).await?;
                    "muted".to_owned()
                }
                "unmute" => {
                    self.backend.set_muted(false).await?;
                    "unmuted".to_owned()
                }
                other => return Err(format!("unknown volume action '{other}'")),
            };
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
                "Control media playback: play/pause, next track, previous track, or check the current song (e.g. in Spotify or Apple Music).",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["play_pause", "next", "previous", "current"],
                            "description": "Playback action"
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

        Box::pin(async move {
            let action = match action.as_str() {
                "play_pause" | "play" | "pause" => MediaAction::PlayPause,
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
                "open" => {
                    let app = app.ok_or("app_control open requires 'app'")?;
                    self.backend.open_app(app.clone()).await?;
                    format!("opened {app}")
                }
                "quit" => {
                    let app = app.ok_or("app_control quit requires 'app'")?;
                    self.backend.quit_app(app.clone()).await?;
                    format!("quit {app}")
                }
                "dark_mode" => {
                    let dark = match mode.as_str() {
                        "on" => Some(true),
                        "off" => Some(false),
                        _ => None,
                    };
                    self.backend.set_dark_mode(dark).await?;
                    format!("dark mode: {mode}")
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
