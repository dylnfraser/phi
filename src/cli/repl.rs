use std::io::{self, BufRead, Write};

use crate::{
    Ambient, DEFAULT_STALE_DAYS, FernConfig, FernError, MemoryTier, Model,
    cli::{
        history,
        theme::{self, accent, accent_alt, muted},
    },
    context::MemoryStore,
    voice::{SentenceChunker, SttProvider, TtsEngine},
};

/// Parsed interactive REPL slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Reset,
    Context,
    Tools,
    Remember { key: String, value: String },
    Forget { key: String },
    MemoryList,
    MemorySet { key: String, value: String },
    MemoryStale,
    MemoryPrune,
    MemoryReview,
    Config,
    ConfigSet { key: String, value: String },
    Stats,
    Speak,
    Listen,
    Help,
    Exit,
    Unknown(String),
}

/// Parses a leading-slash REPL command. Returns `None` for normal chat prompts.
pub fn parse_slash_command(input: &str) -> Option<SlashCommand> {
    let trimmed = input.trim();
    if !trimmed.starts_with('/') {
        return None;
    }

    let mut parts = trimmed.splitn(3, char::is_whitespace);
    let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
    let arg1 = parts.next().unwrap_or("").trim();
    let arg2 = parts.next().unwrap_or("").trim();

    Some(match cmd.as_str() {
        "/reset" | "/clear" => SlashCommand::Reset,
        "/context" => SlashCommand::Context,
        "/tools" => SlashCommand::Tools,
        "/remember" if !arg1.is_empty() && !arg2.is_empty() => SlashCommand::Remember {
            key: arg1.to_owned(),
            value: arg2.to_owned(),
        },
        "/forget" if !arg1.is_empty() => SlashCommand::Forget {
            key: arg1.to_owned(),
        },
        "/memory" | "/memories" => match arg1.to_ascii_lowercase().as_str() {
            "" | "list" | "ls" => SlashCommand::MemoryList,
            "stale" => SlashCommand::MemoryStale,
            "review" | "learned" => SlashCommand::MemoryReview,
            "prune" => SlashCommand::MemoryPrune,
            "set" | "edit" | "add" => match arg2.split_once(char::is_whitespace) {
                Some((key, value)) if !value.trim().is_empty() => SlashCommand::MemorySet {
                    key: key.to_owned(),
                    value: value.trim().to_owned(),
                },
                _ => SlashCommand::Unknown(trimmed.to_owned()),
            },
            "delete" | "forget" | "rm" | "remove" if !arg2.is_empty() => SlashCommand::Forget {
                key: arg2.to_owned(),
            },
            _ => SlashCommand::Unknown(trimmed.to_owned()),
        },
        "/config" | "/settings" => match arg1.to_ascii_lowercase().as_str() {
            "" | "show" | "list" => SlashCommand::Config,
            "set" => match arg2.split_once(char::is_whitespace) {
                Some((key, value)) if !value.trim().is_empty() => SlashCommand::ConfigSet {
                    key: key.to_owned(),
                    value: value.trim().to_owned(),
                },
                _ => SlashCommand::Unknown(trimmed.to_owned()),
            },
            _ => SlashCommand::Unknown(trimmed.to_owned()),
        },
        "/stats" | "/metrics" => SlashCommand::Stats,
        "/speak" | "/tts" => SlashCommand::Speak,
        "/listen" | "/mic" => SlashCommand::Listen,
        "/help" | "/?" => SlashCommand::Help,
        "/exit" | "/quit" | "/q" => SlashCommand::Exit,
        _ => SlashCommand::Unknown(trimmed.to_owned()),
    })
}

fn human_duration(secs: i64) -> String {
    match secs {
        s if s <= 0 => "now".to_owned(),
        s if s < 3600 => format!("{}m", s / 60),
        s if s < 86_400 => format!("{}h", s / 3600),
        s => format!("{}d", s / 86_400),
    }
}

/// A `/command` with its argument hint, category, alias, and subcommands; drives
/// `/help` and the command menu.
#[derive(Clone, Copy, Debug)]
pub struct CommandSpec {
    pub name: &'static str,
    pub args: &'static str,
    pub category: &'static str,
    pub alias: Option<&'static str>,
    pub description: &'static str,
    pub subcommands: &'static [SubcommandSpec],
}

/// An inline subcommand such as `/memory set <key> <value>`.
#[derive(Clone, Copy, Debug)]
pub struct SubcommandSpec {
    pub name: &'static str,
    pub args: &'static str,
    pub description: &'static str,
}

const fn cmd(
    name: &'static str,
    args: &'static str,
    category: &'static str,
    alias: Option<&'static str>,
    description: &'static str,
    subcommands: &'static [SubcommandSpec],
) -> CommandSpec {
    CommandSpec {
        name,
        args,
        category,
        alias,
        description,
        subcommands,
    }
}

const fn sub(name: &'static str, args: &'static str, description: &'static str) -> SubcommandSpec {
    SubcommandSpec {
        name,
        args,
        description,
    }
}

/// Every slash command, in menu order.
pub const COMMANDS: &[CommandSpec] = &[
    cmd(
        "/config",
        "[set <key> <value>]",
        "settings",
        Some("/settings"),
        "view and change settings",
        &[sub("set", "<key> <value>", "change a setting and save it")],
    ),
    cmd(
        "/memory",
        "[list|set|delete|review|stale|prune]",
        "memory",
        Some("/memories"),
        "list saved memories",
        &[
            sub("list", "", "list saved memories"),
            sub("set", "<key> <value>", "add or edit a memory"),
            sub("delete", "<key>", "delete a memory"),
            sub("review", "", "show what fern saved without being asked"),
            sub("stale", "", "show memories unused for 90 days"),
            sub("prune", "", "delete expired and stale memories"),
        ],
    ),
    cmd(
        "/remember",
        "<key> <fact>",
        "memory",
        None,
        "save a core fact, always in context",
        &[],
    ),
    cmd("/forget", "<key>", "memory", None, "delete a memory", &[]),
    cmd(
        "/reset",
        "",
        "conversation",
        Some("/clear"),
        "start a fresh conversation",
        &[],
    ),
    cmd(
        "/context",
        "",
        "conversation",
        None,
        "show pinned facts and history size",
        &[],
    ),
    cmd(
        "/stats",
        "",
        "conversation",
        Some("/metrics"),
        "latency and zero-llm stats",
        &[],
    ),
    cmd("/tools", "", "tools", None, "list loaded tools", &[]),
    cmd(
        "/speak",
        "",
        "voice",
        Some("/tts"),
        "toggle spoken replies",
        &[],
    ),
    cmd(
        "/listen",
        "",
        "voice",
        Some("/mic"),
        "talk instead of typing",
        &[],
    ),
    cmd(
        "/help",
        "",
        "session",
        Some("/?"),
        "show commands and keys",
        &[],
    ),
    cmd("/exit", "", "session", Some("/quit"), "quit fern", &[]),
];

/// `/help` output: one line per command and subcommand.
pub fn help_lines() -> Vec<String> {
    let mut lines = Vec::new();
    for c in COMMANDS {
        let head = if c.args.is_empty() {
            c.name.to_owned()
        } else {
            format!("{} {}", c.name, c.args)
        };
        lines.push(format!("{head:<34}{}", c.description));
        for s in c.subcommands {
            let sub = format!("  {} {} {}", c.name, s.name, s.args);
            lines.push(format!("{:<34}{}", sub.trim_end(), s.description));
        }
    }
    lines
}

/// What to show while `call` runs: "checking your calendar", "searching the web".
pub fn activity_label(call: &crate::tools::ToolCall) -> String {
    let action = call
        .arguments
        .get("action")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let writes = [
        "add",
        "create",
        "move",
        "delete",
        "remove",
        "update",
        "complete",
        "set",
        "edit",
        "rename",
        "append",
        "reschedule",
        "restore",
    ]
    .iter()
    .any(|w| action.starts_with(w));
    let read_write = |thing: &str| {
        if writes {
            format!("updating your {thing}")
        } else {
            format!("checking your {thing}")
        }
    };
    match call.name.as_str() {
        "calendar" => read_write("calendar"),
        "reminders" => read_write("reminders"),
        "notes" => read_write("notes"),
        "memory" if writes => "saving that".to_owned(),
        "memory" => "remembering".to_owned(),
        "weather" => "checking the weather".to_owned(),
        "web_search" => "searching the web".to_owned(),
        "wikipedia" => "looking it up".to_owned(),
        "file_search" => "searching your files".to_owned(),
        "screen_ocr" => "reading your screen".to_owned(),
        "shell" => "running a command".to_owned(),
        "git_status" => "checking git".to_owned(),
        "system_state" => "checking your system".to_owned(),
        "shortcuts" => "running a shortcut".to_owned(),
        "timer" => "setting a timer".to_owned(),
        "volume" => "adjusting the volume".to_owned(),
        "media_control" => "controlling playback".to_owned(),
        "app_control" => "working on it".to_owned(),
        "calculator" => "calculating".to_owned(),
        other => format!("using {}", other.replace('_', " ")),
    }
}

/// Runs the commands that only touch the model and memory store, returning
/// the output lines. `/speak`, `/listen`, `/help`, and `/exit` are front-end
/// specific and return `None`.
pub fn apply_command(
    model: &mut Model,
    memory: &MemoryStore,
    config: &mut FernConfig,
    cmd: &SlashCommand,
) -> Option<Result<Vec<String>, FernError>> {
    let lines = match cmd {
        SlashCommand::Reset => {
            model.clear_history();
            vec!["conversation history cleared".to_owned()]
        }
        SlashCommand::Context => {
            let ambient = model.ambient_snapshot();
            let mut lines: Vec<String> = if ambient.is_empty() {
                vec!["no ambient context loaded".to_owned()]
            } else {
                ambient
                    .into_iter()
                    .map(|(k, v)| format!("  {k}: {v}"))
                    .collect()
            };
            lines.push(format!("  history messages: {}", model.history().len()));
            lines
        }
        SlashCommand::Tools => {
            let names = model.tool_names();
            if names.is_empty() {
                vec!["no tools registered".to_owned()]
            } else {
                vec![format!("{} tools: {}", names.len(), names.join(", "))]
            }
        }
        SlashCommand::Remember { key, value } => {
            if let Err(err) = memory.set_with_options(key, value, MemoryTier::Core, None) {
                return Some(Err(err));
            }
            model.add_ambient(Ambient::new(key, value));
            vec![format!("remembered (core) {key}: {value}")]
        }
        SlashCommand::Forget { key } => {
            if let Err(err) = memory.remove(key) {
                return Some(Err(err));
            }
            model.remove_ambient(key);
            vec![format!("forgot {key}")]
        }
        SlashCommand::MemoryList => {
            let entries = memory.entries_snapshot();
            if entries.is_empty() {
                vec!["no memories saved (add one with /memory set <key> <value>)".to_owned()]
            } else {
                let now = chrono::Utc::now().timestamp();
                let width = entries.keys().map(String::len).max().unwrap_or(0);
                entries
                    .iter()
                    .map(|(key, e)| {
                        let tier = format!("{:?}", e.tier).to_lowercase();
                        let expiry = e
                            .expires_at
                            .map(|t| format!(" (expires in {})", human_duration(t - now)))
                            .unwrap_or_default();
                        let learned = if e.learned_from.is_some() {
                            "  (learned)"
                        } else {
                            ""
                        };
                        format!("  {key:<width$}  {tier:<9}  {}{expiry}{learned}", e.value)
                    })
                    .collect()
            }
        }
        SlashCommand::MemorySet { key, value } => {
            let existing = memory.entries_snapshot().remove(key);
            let tier = existing.as_ref().map_or(MemoryTier::Normal, |e| e.tier);
            let expires = existing.and_then(|e| e.expires_at);
            if let Err(err) = memory.set_with_options(key, value, tier, expires) {
                return Some(Err(err));
            }
            if tier == MemoryTier::Core {
                model.add_ambient(Ambient::new(key, value));
            }
            vec![format!("saved {key}: {value}")]
        }
        SlashCommand::Config => {
            let width = crate::settings::SETTINGS
                .iter()
                .map(|s| s.key.len())
                .max()
                .unwrap_or(0);
            let mut lines = vec![format!("saving to {}", FernConfig::file_path().display())];
            let mut category = "";
            for spec in crate::settings::SETTINGS {
                if spec.category != category {
                    category = spec.category;
                    lines.push(category.to_lowercase());
                }
                lines.push(format!(
                    "  {:<width$}  {}",
                    spec.key,
                    config.display_value(spec.key)
                ));
            }
            lines.push("change one with /config set <key> <value>".to_owned());
            lines
        }
        SlashCommand::ConfigSet { key, value } => {
            let path = FernConfig::file_path();
            if let Err(err) = config.set_and_save(&path, key, value) {
                return Some(Err(err));
            }
            let live = crate::settings::find(key).is_some_and(|s| s.live);
            match key.as_str() {
                "conversational_replies" => {
                    model.set_conversational_replies(config.conversational_replies);
                }
                "conversational_tools" => {
                    model.set_conversational_tools(config.conversational_tools.clone());
                }
                "emoji" => model.set_emoji_policy(config.emoji),
                "llm_tool_calls" => model.set_llm_tool_calls(config.llm_tool_calls),
                "action_router" => model.set_action_router(config.action_router),
                "theme" => theme::set_mode(config.theme),
                _ => {}
            }
            let shown = config.display_value(key);
            let when = if live {
                "applied now"
            } else {
                "restart fern to apply"
            };
            vec![format!("{key} = {shown} ({when})")]
        }
        SlashCommand::MemoryReview => {
            let learned = memory.learned();
            if learned.is_empty() {
                vec!["nothing saved without asking yet".to_owned()]
            } else {
                let mut lines = vec![
                    "saved from things you said (delete one with /memory delete <key>):".to_owned(),
                ];
                lines.extend(learned.into_iter().map(|(k, e)| {
                    format!(
                        "  {k}: {}  (from \"{}\")",
                        e.value,
                        e.learned_from.unwrap_or_default()
                    )
                }));
                lines
            }
        }
        SlashCommand::MemoryStale => {
            let stale = memory.stale_entries(DEFAULT_STALE_DAYS);
            if stale.is_empty() {
                vec![format!(
                    "no stale memories (older than {DEFAULT_STALE_DAYS}d)"
                )]
            } else {
                stale
                    .into_iter()
                    .map(|(k, e)| format!("  {k}: {}", e.value))
                    .collect()
            }
        }
        SlashCommand::MemoryPrune => match memory.prune_stale(DEFAULT_STALE_DAYS) {
            Ok(n) => vec![format!("pruned {n} expired/stale memories")],
            Err(err) => return Some(Err(err)),
        },
        SlashCommand::Stats => {
            let s = model.stats();
            let mut lines = vec![format!(
                "turns: {} | zero-LLM: {} ({:.1}%) | avg: {}ms",
                s.total_turns,
                s.zero_llm_turns,
                s.zero_llm_pct(),
                s.avg_turn_ms()
            )];
            if let Some(last) = &s.last_turn {
                lines.push(format!(
                    "last turn: {}ms (tools={}ms, llm={:?}ms, ttft={:?}ms, tools={:?}, tokens={:?})",
                    last.total_ms,
                    last.tool_ms,
                    last.llm_total_ms,
                    last.llm_ttft_ms,
                    last.tools_invoked,
                    last.usage.map(|u| u.total())
                ));
            }
            lines
        }
        SlashCommand::Unknown(raw) => {
            vec![format!("unknown or incomplete command: {raw} (try /help)")]
        }
        SlashCommand::Speak | SlashCommand::Listen | SlashCommand::Help | SlashCommand::Exit => {
            return None;
        }
    };
    Some(Ok(lines))
}

/// Where REPL input comes from: in a terminal, a line editor (↑/↓ history,
/// Ctrl+R search, cursor movement) sharing the full-screen UI's saved
/// history; otherwise (pipes, scripts) plain lines, which aren't saved.
enum LineReader {
    Editor {
        editor: Box<rustyline::DefaultEditor>,
        history: std::path::PathBuf,
    },
    Plain(io::StdinLock<'static>),
}

impl LineReader {
    fn new(config: &FernConfig) -> Self {
        use std::io::IsTerminal;
        if io::stdin().is_terminal()
            && io::stdout().is_terminal()
            && let Ok(mut editor) = rustyline::DefaultEditor::new()
        {
            let path = history::history_path(config);
            for entry in history::load(&path) {
                let _ = editor.add_history_entry(entry);
            }
            return Self::Editor {
                editor: Box::new(editor),
                history: path,
            };
        }
        Self::Plain(io::stdin().lock())
    }

    /// The next line, without its newline; `None` at the end of input
    /// (Ctrl+D). Ctrl+C at the prompt clears the line.
    fn read(&mut self) -> io::Result<Option<String>> {
        use rustyline::error::ReadlineError;
        match self {
            Self::Plain(reader) => {
                print!("\n{}", theme::paint_bold("❯ ", accent_alt()));
                io::stdout().flush()?;
                let mut line = String::new();
                Ok((reader.read_line(&mut line)? > 0).then_some(line))
            }
            Self::Editor { editor, .. } => {
                println!();
                let styled = theme::paint_bold("❯ ", accent_alt());
                // Reading blocks; let the runtime move other tasks off this thread.
                match tokio::task::block_in_place(|| editor.readline(&("❯ ", styled.as_str()))) {
                    Ok(line) => Ok(Some(line)),
                    Err(ReadlineError::Interrupted) => Ok(Some(String::new())),
                    Err(ReadlineError::Eof) => Ok(None),
                    Err(err) => Err(io::Error::other(err)),
                }
            }
        }
    }

    /// Adds a submitted line to the history (in memory and on disk), unless
    /// it repeats the previous one.
    fn remember(&mut self, entry: &str) {
        if let Self::Editor { editor, history } = self
            && editor.add_history_entry(entry).unwrap_or(false)
        {
            history::append(history, entry);
        }
    }
}

/// Runs the interactive Fern terminal REPL with streaming output, slash commands,
/// persistent memory controls, optional voice input (`/listen`), and TTS playback.
/// Used when stdin isn't a terminal, with `--plain`, or without the `tui` feature.
pub async fn run_repl(
    model: &mut Model,
    memory: &MemoryStore,
    config: &mut FernConfig,
    tts: &TtsEngine,
    stt: Option<&dyn SttProvider>,
    mut speak_enabled: bool,
) -> Result<(), FernError> {
    if speak_enabled {
        tts.prepare();
    }
    println!(
        "{}{}",
        theme::paint_bold("✦ fern", accent()),
        theme::paint("  ·  /help for commands  ·  /exit to quit", muted())
    );

    // While a tool runs, say what it's doing on the reply's line; the first
    // token of the reply erases it. Only in a terminal (not when piped).
    let status_shown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    if theme::color_stdout() {
        let shown = std::sync::Arc::clone(&status_shown);
        crate::tools::needle::set_activity_handler(Some(std::sync::Arc::new(move |call| {
            print!(
                "\r\x1b[2K{}",
                theme::paint(&format!("{}…", activity_label(call)), muted())
            );
            let _ = io::stdout().flush();
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        })));
    }
    let clear_status = || {
        if status_shown.swap(false, std::sync::atomic::Ordering::Relaxed) {
            print!("\r\x1b[2K");
        }
    };

    let mut input = LineReader::new(config);
    loop {
        let Some(line) = input.read()? else {
            println!();
            break;
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        input.remember(trimmed);

        if let Some(cmd) = parse_slash_command(trimmed) {
            // Anything worth recalling is noted before the conversation ends.
            if matches!(cmd, SlashCommand::Reset | SlashCommand::Exit) {
                let _ = model.summarize_session().await;
            }
            if let Some(result) = apply_command(model, memory, config, &cmd) {
                for line in result? {
                    println!("{line}");
                }
                continue;
            }
            match cmd {
                SlashCommand::Speak => {
                    speak_enabled = !speak_enabled;
                    if !speak_enabled {
                        tts.stop();
                    }
                    println!(
                        "speech output: {}",
                        if speak_enabled { "on" } else { "off" }
                    );
                }
                SlashCommand::Listen => {
                    let Some(provider) = stt else {
                        println!("no STT provider configured");
                        continue;
                    };
                    println!("{}", theme::paint("listening…", muted()));
                    match provider.listen_once().await {
                        Ok(transcript) if transcript.is_empty() => {
                            println!("{}", theme::paint("heard nothing", muted()));
                        }
                        Ok(transcript) => {
                            println!("{} {transcript}", theme::paint("heard", muted()));
                            let mut chunker = SentenceChunker::new();
                            if speak_enabled {
                                tts.stop();
                            }
                            match model
                                .prompt_stream(&transcript, |delta| {
                                    clear_status();
                                    print!("{delta}");
                                    let _ = io::stdout().flush();
                                    if speak_enabled {
                                        for sentence in chunker.push(delta) {
                                            tts.enqueue(&sentence);
                                        }
                                    }
                                })
                                .await
                            {
                                Ok(_) => {
                                    println!();
                                    if speak_enabled && let Some(tail) = chunker.finish() {
                                        tts.enqueue(&tail);
                                    }
                                }
                                Err(err) => {
                                    clear_status();
                                    eprintln!("{}{err}", theme::error_prefix());
                                }
                            }
                        }
                        Err(err) => eprintln!("{}stt: {err}", theme::error_prefix()),
                    }
                }
                SlashCommand::Help => {
                    for line in help_lines() {
                        println!("  {}", theme::paint(&line, muted()));
                    }
                }
                SlashCommand::Exit => {
                    tts.stop();
                    break;
                }
                _ => {}
            }
            continue;
        }

        let mut chunker = SentenceChunker::new();
        if speak_enabled {
            tts.stop();
        }
        match model
            .prompt_stream(trimmed, |delta| {
                clear_status();
                print!("{delta}");
                let _ = io::stdout().flush();
                if speak_enabled {
                    for sentence in chunker.push(delta) {
                        tts.enqueue(&sentence);
                    }
                }
            })
            .await
        {
            Ok(_) => {
                println!();
                if speak_enabled && let Some(tail) = chunker.finish() {
                    tts.enqueue(&tail);
                }
            }
            Err(err) => {
                clear_status();
                eprintln!("{}{err}", theme::error_prefix());
            }
        }
    }

    crate::tools::needle::set_activity_handler(None);
    Ok(())
}
