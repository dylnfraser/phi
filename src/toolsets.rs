//! Named, composable groups of tools. Pick them with `toolsets = [...]` in
//! `fern.toml` (or `FERN_TOOLSETS`), and drop single tools with `disabled_tools`.
//!
//! | toolset  | tools                                                                       | platforms |
//! |----------|-----------------------------------------------------------------------------|-----------|
//! | `core`   | calculator, memory, timer                                                   | all |
//! | `web`    | weather, wikipedia, web_search                                              | all |
//! | `dev`    | git_status, shell                                                           | all |
//! | `system` | volume, media_control, system_state, app_control, file_search, screen_ocr  | macOS, Linux, Windows |
//! | `apple`  | shortcuts, calendar, reminders, notes                                       | macOS (`macos` feature) |
//! | `caldav` | calendar, reminders (any CalDAV server; needs `caldav_*` config)           | all |
//!
//! When two loaded toolsets provide the same tool id, the one listed later wins
//! (by default `caldav` comes after `apple`, so a configured CalDAV account
//! replaces the Apple calendar and reminders tools).

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::{
    AppLauncherTool, CalDavCalendarTool, CalDavRemindersTool, CalculatorTool, FernConfig,
    FileSearchTool, GitStatusTool, MediaControlTool, MemoryStore, MemoryTool, ScreenOcrTool,
    ShellTool, SystemStateTool, TimerTool, Tool, VolumeTool, WeatherTool, WebSearchTool,
    WikipediaTool, system::default_backend,
};

/// A named group of related tools.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Toolset {
    Core,
    Web,
    Dev,
    System,
    Apple,
    CalDav,
}

impl Toolset {
    pub const ALL: [Toolset; 6] = [
        Self::Core,
        Self::Web,
        Self::Dev,
        Self::System,
        Self::Apple,
        Self::CalDav,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Web => "web",
            Self::Dev => "dev",
            Self::System => "system",
            Self::Apple => "apple",
            Self::CalDav => "caldav",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::Core => "calculator, memory, timers",
            Self::Web => "weather, Wikipedia, web search",
            Self::Dev => "git status, shell commands",
            Self::System => "volume, media, lock/sleep, apps, dark mode, file search, screen OCR",
            Self::Apple => "Shortcuts, Calendar, Reminders, Notes",
            Self::CalDav => {
                "calendar & reminders on any CalDAV server (Fastmail, Nextcloud, iCloud, ...)"
            }
        }
    }

    /// Parses a toolset name (`macos` is accepted as an alias for `apple`).
    pub fn parse(raw: &str) -> Option<Self> {
        let raw = raw.trim().to_ascii_lowercase();
        if raw == "macos" {
            return Some(Self::Apple);
        }
        Self::ALL.into_iter().find(|t| t.name() == raw)
    }

    /// Whether this toolset was compiled in for the current platform.
    pub const fn available(self) -> bool {
        cfg!(fern_macos) || !matches!(self, Self::Apple)
    }

    /// Names of every toolset compiled in for this platform.
    pub fn available_names() -> Vec<String> {
        Self::ALL
            .into_iter()
            .filter(|t| t.available())
            .map(|t| t.name().to_owned())
            .collect()
    }
}

/// Instantiates the tools in `config.toolsets`, minus any in `config.disabled_tools`.
///
/// Unknown or unavailable toolset names are returned in the second element so
/// the caller can warn about them.
pub fn build_tools(
    config: &FernConfig,
    memory: &MemoryStore,
    workdir: PathBuf,
) -> (Vec<Arc<dyn Tool>>, Vec<String>) {
    let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
    let mut skipped = Vec::new();
    let mut loaded = Vec::new();

    for name in &config.toolsets {
        match Toolset::parse(name) {
            Some(set) if set.available() => {
                if !loaded.contains(&set) {
                    loaded.push(set);
                    tools.extend(toolset_tools(set, config, memory, &workdir));
                }
            }
            _ => skipped.push(name.clone()),
        }
    }

    // Later toolsets override earlier ones that provide the same tool id.
    let mut deduped: Vec<Arc<dyn Tool>> = Vec::with_capacity(tools.len());
    for tool in tools {
        deduped.retain(|t| t.id() != tool.id());
        deduped.push(tool);
    }
    deduped.retain(|t| config.tool_enabled(t.id()));
    (deduped, skipped)
}

fn toolset_tools(
    set: Toolset,
    config: &FernConfig,
    memory: &MemoryStore,
    workdir: &Path,
) -> Vec<Arc<dyn Tool>> {
    match set {
        Toolset::Core => vec![
            Arc::new(CalculatorTool::new().with_direct_response(true)),
            Arc::new(MemoryTool::new(memory.clone())),
            Arc::new(TimerTool::new().with_persistence(config.timers_path())),
        ],
        Toolset::Web => vec![
            Arc::new(WeatherTool::new()),
            Arc::new(WikipediaTool::new()),
            Arc::new(WebSearchTool::new().with_backend(config.search_backend())),
            Arc::new(crate::tools::ReadPageTool::new()),
            Arc::new(crate::tools::NewsTool::new(config.news_feeds.clone())),
            Arc::new(crate::tools::ResearchTool::new(
                WebSearchTool::new().with_backend(config.search_backend()),
            )),
        ],
        Toolset::Dev => vec![
            Arc::new(GitStatusTool::new(workdir.to_path_buf())),
            Arc::new(ShellTool::interactive()),
        ],
        Toolset::System => {
            let backend = default_backend();
            vec![
                Arc::new(VolumeTool::new().with_backend(backend.clone())),
                Arc::new(
                    MediaControlTool::new()
                        .with_backend(backend.clone())
                        .with_default_player(config.media_player.clone()),
                ),
                Arc::new(SystemStateTool::new().with_backend(backend.clone())),
                Arc::new(AppLauncherTool::new().with_backend(backend.clone())),
                Arc::new(FileSearchTool::new().with_backend(backend.clone())),
                Arc::new(
                    ScreenOcrTool::new()
                        .with_backend(backend)
                        .with_ocr_backend(config.ocr_backend),
                ),
            ]
        }
        Toolset::Apple => apple_tools(config),
        Toolset::CalDav => {
            let Some(caldav) = config.caldav_config() else {
                return Vec::new();
            };
            let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
            // With just a server, both: their collections are found on it.
            let server = caldav.server.is_some();
            if caldav.calendar_url.is_some() || server {
                tools.push(Arc::new(CalDavCalendarTool::new(caldav.clone())));
            }
            if caldav.tasks_url.is_some() || server {
                tools.push(Arc::new(CalDavRemindersTool::new(caldav)));
            }
            tools
        }
    }
}

#[cfg(fern_macos)]
fn apple_tools(config: &FernConfig) -> Vec<Arc<dyn Tool>> {
    use crate::apple::{CalendarTool, NotesTool, RemindersTool, ShortcutsTool};
    vec![
        Arc::new(ShortcutsTool::new()),
        Arc::new(RemindersTool::new().with_backend(config.reminders_backend)),
        Arc::new(CalendarTool::new().with_backend(config.calendar_backend)),
        Arc::new(NotesTool::new()),
    ]
}

#[cfg(not(fern_macos))]
fn apple_tools(_: &FernConfig) -> Vec<Arc<dyn Tool>> {
    Vec::new()
}
