//! Fern: a lightweight, local-first personal intelligence engine.

use std::{future::Future, pin::Pin};

pub mod apple;
pub mod cli;
pub mod config;
pub mod context;
pub mod error;
pub mod model;
pub mod platform;
pub mod settings;
pub mod system;
pub mod tools;
pub mod toolsets;
pub mod voice;

/// Boxed, `Send` future type alias used by dyn-compatible async traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub use apple::AppleBackend;
#[cfg(fern_macos)]
pub use apple::{CalendarTool, NotesTool, RemindersTool, ShortcutsTool};
pub use cli::{
    SlashCommand, dispatch_http_request, doctor_report, parse_slash_command, probe_endpoint,
    run_http_server, run_repl,
};
pub use config::FernConfig;
pub use context::{
    Ambient, ContextProvider, DEFAULT_STALE_DAYS, Dynamic, MemoryEntry, MemoryIndex, MemoryStore,
    MemoryTier, MemoryTool,
};
pub use error::FernError;
pub use model::{
    BackendConfig, BackendHealth, EmojiPolicy, LlmBackend, Message, MessageRef, Model,
    OpenAiCompatBackend, Role, SessionStats, TokenUsage, ToolUse, TurnMetrics,
};
pub use platform::Os;
pub use system::{MediaAction, PowerAction, SystemBackend, default_backend, ocr::OcrBackend};
pub use tools::{
    AppLauncherTool, CalDavCalendarTool, CalDavConfig, CalDavRemindersTool, CalculatorTool,
    FastRoute, FileSearchTool, FnTool, GitStatusTool, MediaControlTool, Needle, NeedleConfig,
    ScreenOcrTool, SearchBackend, ShellTool, SystemStateTool, TimerTool, Tool, ToolCall,
    ToolExecution, ToolOutput, ToolSchema, VolumeTool, WeatherTool, WebSearchTool, WikipediaTool,
    fuzzy_match_title, try_fast_route,
};
pub use toolsets::{Toolset, build_tools};
pub use voice::{
    EnterKeyTrigger, GlobalHotkeyTrigger, HotkeyCombo, HotkeyEvent, HotkeyTrigger,
    MacOsHotkeyTrigger, ModifierFlags, SentenceChunker, SttProvider, TtsEngine, VadConfig,
    VadDetector, VadEvent, WakeWordDetector, WhisperCliStt, WhisperServerStt,
    build_whisper_multipart_body, clean_whisper_transcript, sanitize_for_speech, start_trigger,
    write_wav_i16,
};
