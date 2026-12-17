//! Terminal chat UI. The conversation is printed into the terminal's normal
//! scrollback (so native scrolling and selection work), while a small pinned
//! area at the bottom holds the live reply line and the input box, whose
//! bottom border doubles as a minimal status line (server, model, context).
//!
//! Typing `/` opens a command menu (with subcommands and `/config set` keys),
//! and `/config` opens a settings editor; the pinned area grows to fit them.
//! The [`Model`] runs on a background task so the UI stays responsive while a
//! reply streams in; Ctrl+C cancels the reply in progress.

use std::{
    collections::VecDeque,
    io,
    sync::Arc,
    time::{Duration, Instant},
};

use ratatui::{
    DefaultTerminal, Frame, Terminal, TerminalOptions, Viewport,
    backend::{Backend, CrosstermBackend},
    crossterm::{
        cursor::MoveTo,
        event::{
            self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent,
            KeyEventKind, KeyModifiers,
        },
        execute,
        terminal::{BeginSynchronizedUpdate, Clear, ClearType, EndSynchronizedUpdate},
    },
    layout::{Constraint, Layout, Position, Rect},
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Borders, Paragraph, Widget},
};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::{
    BackendHealth, FernConfig, FernError, LlmBackend, Model, TokenUsage, TurnMetrics,
    cli::{
        history,
        repl::{COMMANDS, SlashCommand, activity_label, apply_command, parse_slash_command},
        theme::{self, accent, accent_alt, dim, error, muted, subtle, surface, text, warn},
    },
    context::MemoryStore,
    settings::{self, SETTINGS, SettingKind},
    voice::{SentenceChunker, SttProvider, TtsEngine},
};

/// Pinned area: the live row + spacer + input box (3). The status line lives
/// in the input box's bottom border. It's the same height idle or busy, so the
/// input box never moves when a reply starts or ends: when idle, the live row
/// holds the transcript's last line (see [`App::held`]).
const CHAT_HEIGHT: u16 = 5;
/// Kept for readability where the idle state is meant; same as [`CHAT_HEIGHT`].
const IDLE_HEIGHT: u16 = CHAT_HEIGHT;
/// Most command-menu rows shown at once.
const MENU_ROWS: usize = 8;
/// Tallest the settings editor gets.
const EDITOR_MAX_HEIGHT: u16 = 24;

/// Whether this terminal supports the inline UI (it must answer a cursor
/// position query). Call before [`run_tui`]; fall back to the line REPL if not.
pub fn terminal_supported() -> bool {
    use ratatui::crossterm::{cursor, terminal};
    if terminal::enable_raw_mode().is_err() {
        return false;
    }
    // Before crossterm starts reading input, ask what the background is.
    theme::probe_background();
    let ok = cursor::position().is_ok();
    let _ = terminal::disable_raw_mode();
    ok
}

/// Runs the chat UI until the user quits.
pub async fn run_tui(
    model: Model,
    memory: MemoryStore,
    config: FernConfig,
    tts: TtsEngine,
    stt: Option<Box<dyn SttProvider>>,
    speak: bool,
) -> Result<(), FernError> {
    // `terminal_supported` may have learned the real background color.
    theme::set_mode(config.theme);
    let backend = Arc::clone(model.backend());
    let warmer = model.tool_warmer();
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (cancel_tx, cancel_rx) = mpsc::unbounded_channel();
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();

    // Shell approvals can't read stdin while the UI owns the terminal: ask in
    // the input area instead. Runs on a blocking thread, so waiting is fine.
    let confirm_tx = ev_tx.clone();
    // Say which tool is running ("checking your calendar") instead of "thinking".
    let activity_tx = ev_tx.clone();
    crate::tools::needle::set_activity_handler(Some(Arc::new(move |call| {
        let _ = activity_tx.send(Ev::Activity(activity_label(call)));
    })));
    crate::tools::dev::set_confirm_handler(Some(Arc::new(move |cmd: &str| {
        let (reply, answer) = std::sync::mpsc::channel();
        if confirm_tx.send(Ev::Confirm(cmd.to_owned(), reply)).is_err() {
            return false;
        }
        answer
            .recv_timeout(Duration::from_secs(120))
            .unwrap_or(false)
    })));

    let history_path = history::history_path(&config);
    let worker = tokio::spawn(worker(
        Session {
            model,
            memory,
            config,
            tts: Arc::new(tts),
            stt,
            speak,
        },
        cmd_rx,
        cancel_rx,
        ev_tx.clone(),
    ));
    tokio::spawn(health_poller(backend, ev_tx.clone()));

    // Initialize before starting the input thread: inline mode queries the
    // cursor position, and the input thread shares crossterm's input lock.
    let mut terminal = ratatui::try_init_with_options(TerminalOptions {
        viewport: Viewport::Inline(IDLE_HEIGHT),
    })?;
    let input_rx = spawn_input_thread();
    let _ = execute!(io::stdout(), EnableBracketedPaste);
    let mut app = App::new();
    app.smooth = true;
    app.warmer = Some(warmer);
    app.load_history(history_path);
    let shutdown = cmd_tx.clone();
    let result = app
        .run(&mut terminal, input_rx, ev_rx, cmd_tx, cancel_tx)
        .await;
    // Leave the whole transcript in scrollback; remove the pinned area.
    let _ = app.flush_all(&mut terminal);
    let _ = terminal.clear();
    let _ = execute!(io::stdout(), DisableBracketedPaste);
    ratatui::restore();
    // A moment to note anything worth recalling from the conversation.
    let mut worker = worker;
    let _ = shutdown.send(Cmd::Shutdown);
    let _ = tokio::time::timeout(Duration::from_secs(8), &mut worker).await;
    worker.abort();
    crate::tools::dev::set_confirm_handler(None);
    crate::tools::needle::set_activity_handler(None);
    result
}

// ---------------------------------------------------------------------------
// Worker: owns the model; everything that can block lives here.
// ---------------------------------------------------------------------------

struct Session {
    model: Model,
    memory: MemoryStore,
    config: FernConfig,
    tts: Arc<TtsEngine>,
    stt: Option<Box<dyn SttProvider>>,
    speak: bool,
}

enum Cmd {
    Prompt(String),
    Slash(SlashCommand),
    /// Fern is closing: note anything worth recalling, then stop.
    Shutdown,
}

enum Ev {
    Delta(String),
    TurnDone(Option<TurnMetrics>),
    TurnCancelled,
    TurnError(String),
    Notice(Vec<String>),
    Listening,
    Heard(String),
    Status(Box<Status>),
    Health(BackendHealth),
    ContextWindow(u32),
    /// A shell command waiting for the user's yes/no.
    Confirm(String, std::sync::mpsc::Sender<bool>),
    /// A tool started running: what to show while waiting.
    Activity(String),
    /// The Caramel-2 voice is loading ("loading voice 3s"), or done (`None`).
    VoiceLoading(Option<String>),
}

#[derive(Clone, Debug, Default)]
struct Status {
    model: String,
    history_msgs: usize,
    est_tokens: usize,
    last_usage: Option<TokenUsage>,
    speak: bool,
    /// Saved memory keys (for `/memory delete` completion).
    memory_keys: Vec<String>,
    /// Current settings (for the editor and `/config set` completion).
    config: Option<Box<FernConfig>>,
}

fn snapshot(s: &Session) -> Box<Status> {
    let last_usage = s.model.stats().last_turn.as_ref().and_then(|t| t.usage);
    Box::new(Status {
        model: s.model.backend().model_name().to_owned(),
        history_msgs: s.model.history().len(),
        est_tokens: s.model.estimated_history_tokens(),
        last_usage,
        speak: s.speak,
        memory_keys: s.memory.entries_snapshot().into_keys().collect(),
        config: Some(Box::new(s.config.clone())),
    })
}

async fn worker(
    mut s: Session,
    mut cmds: UnboundedReceiver<Cmd>,
    mut cancel: UnboundedReceiver<()>,
    ev: UnboundedSender<Ev>,
) {
    let _ = ev.send(Ev::Status(snapshot(&s)));
    // Speech on from the start: the Caramel-2 voice (if chosen) loads now.
    if s.speak {
        s.tts.prepare();
        watch_voice_loading(Arc::clone(&s.tts), ev.clone());
    }
    while let Some(cmd) = cmds.recv().await {
        match cmd {
            Cmd::Prompt(text) => {
                run_turn(&mut s.model, &text, &s.tts, s.speak, &mut cancel, &ev).await;
            }
            Cmd::Shutdown => {
                let _ = s.model.summarize_session().await;
                break;
            }
            Cmd::Slash(SlashCommand::Reset) => {
                // Anything worth recalling is noted before it's cleared.
                let _ = s.model.summarize_session().await;
                s.model.clear_history();
                let _ = ev.send(Ev::Notice(vec!["conversation history cleared".to_owned()]));
            }
            Cmd::Slash(SlashCommand::Speak) => {
                s.speak = !s.speak;
                if s.speak {
                    s.tts.prepare();
                    watch_voice_loading(Arc::clone(&s.tts), ev.clone());
                } else {
                    s.tts.stop();
                }
                let state = if s.speak { "on" } else { "off" };
                let mut notice = vec![format!("speech output: {state}")];
                if s.speak
                    && let Some(why) = s.tts.caramel_problem()
                {
                    notice.push(format!("using the system voice: {why}"));
                }
                let _ = ev.send(Ev::Notice(notice));
            }
            Cmd::Slash(SlashCommand::Listen) => match &s.stt {
                None => {
                    let _ = ev.send(Ev::Notice(vec!["no speech-to-text configured".to_owned()]));
                }
                Some(stt) => {
                    let _ = ev.send(Ev::Listening);
                    match stt.listen_once().await {
                        Ok(text) if text.trim().is_empty() => {
                            let _ = ev.send(Ev::Notice(vec!["(heard nothing)".to_owned()]));
                        }
                        Ok(text) => {
                            let _ = ev.send(Ev::Heard(text.clone()));
                            run_turn(&mut s.model, &text, &s.tts, s.speak, &mut cancel, &ev).await;
                        }
                        Err(err) => {
                            let _ = ev.send(Ev::TurnError(format!("stt error: {err}")));
                        }
                    }
                }
            },
            Cmd::Slash(other) => {
                match apply_command(&mut s.model, &s.memory, &mut s.config, &other) {
                    Some(Ok(lines)) => {
                        let _ = ev.send(Ev::Notice(lines));
                    }
                    Some(Err(err)) => {
                        let _ = ev.send(Ev::TurnError(err.to_string()));
                    }
                    None => {}
                }
            }
        }
        let _ = ev.send(Ev::Status(snapshot(&s)));
    }
}

/// Shows the Caramel-2 voice's loading progress in the status bar until
/// it's ready, and says so if it can't load.
fn watch_voice_loading(tts: Arc<TtsEngine>, ev: UnboundedSender<Ev>) {
    use crate::voice::VoiceState;
    if !matches!(tts.caramel_state(), Some(VoiceState::Loading(..))) {
        return;
    }
    tokio::spawn(async move {
        loop {
            let shown = match tts.caramel_state() {
                Some(VoiceState::Loading(what, elapsed)) => {
                    Ev::VoiceLoading(Some(format!("{what} {}s", elapsed.as_secs())))
                }
                Some(VoiceState::Failed(why)) => {
                    let _ = ev.send(Ev::VoiceLoading(None));
                    let _ = ev.send(Ev::Notice(vec![format!(
                        "the Caramel-2 voice couldn't load ({why}): using the system voice"
                    )]));
                    return;
                }
                _ => {
                    let _ = ev.send(Ev::VoiceLoading(None));
                    return;
                }
            };
            if ev.send(shown).is_err() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    });
}

async fn run_turn(
    model: &mut Model,
    text: &str,
    tts: &TtsEngine,
    speak: bool,
    cancel: &mut UnboundedReceiver<()>,
    ev: &UnboundedSender<Ev>,
) {
    while cancel.try_recv().is_ok() {}
    if speak {
        tts.stop();
    }
    let mut chunker = SentenceChunker::new();
    let outcome = {
        let tx = ev.clone();
        let chunker = &mut chunker;
        let turn = model.prompt_stream(text, move |delta| {
            let _ = tx.send(Ev::Delta(delta.to_owned()));
            if speak {
                for sentence in chunker.push(delta) {
                    tts.enqueue(&sentence);
                }
            }
        });
        tokio::select! {
            result = turn => Some(result),
            _ = cancel.recv() => None,
        }
    };
    let _ = ev.send(match outcome {
        None => {
            tts.stop();
            Ev::TurnCancelled
        }
        Some(Ok(_)) => {
            if speak && let Some(tail) = chunker.finish() {
                tts.enqueue(&tail);
            }
            Ev::TurnDone(model.stats().last_turn.clone())
        }
        Some(Err(err)) => Ev::TurnError(err.to_string()),
    });
}

/// Polls server health every few seconds; fetches the context window once online.
async fn health_poller(backend: Arc<dyn LlmBackend>, ev: UnboundedSender<Ev>) {
    let mut last = BackendHealth::Unknown;
    let mut have_window = false;
    loop {
        let health = backend.health().await;
        if health != last {
            last = health;
            if ev.send(Ev::Health(health)).is_err() {
                return;
            }
        }
        if !have_window
            && health == BackendHealth::Online
            && let Some(n) = backend.context_window().await
        {
            have_window = true;
            let _ = ev.send(Ev::ContextWindow(n));
        }
        // Check often while loading or offline; rarely once online.
        let wait = if health == BackendHealth::Online {
            15
        } else {
            3
        };
        tokio::time::sleep(Duration::from_secs(wait)).await;
    }
}

/// How long the input thread waits for an event at a time. It holds
/// crossterm's input lock while waiting, so this bounds how long a cursor
/// position query (made on every viewport resize) can stall the UI.
const INPUT_POLL: Duration = Duration::from_millis(15);

/// Reads terminal events on a dedicated thread. It polls with a short timeout
/// instead of blocking in `read`, because a blocked read holds crossterm's input
/// lock and would starve the cursor-position queries inline mode makes.
fn spawn_input_thread() -> UnboundedReceiver<Event> {
    let (tx, rx) = mpsc::unbounded_channel();
    std::thread::spawn(move || {
        loop {
            match event::poll(INPUT_POLL) {
                Ok(true) => match event::read() {
                    Ok(event) => {
                        if tx.send(event).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                },
                Ok(false) => {
                    if tx.is_closed() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    rx
}

/// Re-creates the inline viewport at `height` rows, keeping its top where it was
/// (ratatui can't resize an inline viewport in place).
fn resize_viewport(terminal: &mut DefaultTerminal, height: u16) -> io::Result<()> {
    let top = terminal.get_frame().area().y;
    terminal.clear()?;
    execute!(io::stdout(), MoveTo(0, top))?;
    *terminal = Terminal::with_options(
        CrosstermBackend::new(io::stdout()),
        TerminalOptions {
            viewport: Viewport::Inline(height),
        },
    )?;
    Ok(())
}

/// How to fix up the screen once a resize has settled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResizeAction {
    /// Only the height changed. Terminals don't reflow text for that, so the
    /// transcript is intact: just find the pinned area again and redraw it.
    Reanchor,
    /// The width changed and the terminal may have reflowed everything:
    /// reprint the transcript at the new width, purging scrollback if Fern had
    /// printed anything into it.
    Rebuild { purge: bool },
}

/// Decides how to handle a resize from `from` to `to` (width, height).
/// `width_moved` is set if the width changed at any point during the drag,
/// even if it ended up back where it started.
fn resize_action(
    from: (u16, u16),
    to: (u16, u16),
    width_moved: bool,
    has_transcript: bool,
) -> ResizeAction {
    if width_moved || from.0 != to.0 {
        ResizeAction::Rebuild {
            purge: has_transcript,
        }
    } else {
        ResizeAction::Reanchor
    }
}

/// Moves the inline viewport to where the pinned area is after a height-only
/// resize, without touching the transcript above it. The terminal keeps the
/// cursor on the same line of text when its height changes (whether it
/// pushes lines into scrollback, pulls them back, or adds blank rows), so the
/// viewport's new top is the cursor's current row minus its old offset within
/// the viewport. Ratatui's inline `resize` does exactly that: it queries the
/// cursor, makes room at the bottom if needed, then clears from the new
/// viewport top down, so no fragments of the old box are left behind.
fn reanchor<B: Backend>(terminal: &mut Terminal<B>) -> Result<(), B::Error> {
    let size = terminal.size()?;
    terminal.resize(Rect::new(0, 0, size.width, size.height))
}

// ---------------------------------------------------------------------------
// Command menu.
// ---------------------------------------------------------------------------

/// One row of the `/` menu.
#[derive(Clone, Debug, PartialEq)]
struct MenuItem {
    /// Input text after accepting this item.
    insert: String,
    label: String,
    /// Argument hint or current value.
    hint: String,
    description: String,
    /// Category and alias, shown on the right.
    tag: String,
    /// Enter runs it directly (no required arguments).
    runnable: bool,
}

/// Menu entries for `input`: commands, then subcommands (`/memory s`), then
/// setting keys (`/config set e`) or memory keys (`/memory delete c`).
fn menu_items(input: &str, status: &Status) -> Vec<MenuItem> {
    let Some(rest) = input.strip_prefix('/') else {
        return Vec::new();
    };
    let lower = rest.to_lowercase();

    // Stage 1: the command word.
    let Some((word, args)) = lower.split_once(' ') else {
        // Rank: name prefix, then alias prefix, then a description word (3+ chars).
        let rank = |c: &crate::cli::repl::CommandSpec| -> Option<u8> {
            if c.name[1..].starts_with(&lower) {
                Some(0)
            } else if c.alias.is_some_and(|a| a[1..].starts_with(&lower)) {
                Some(1)
            } else if lower.len() >= 3
                && c.description
                    .split(' ')
                    .any(|w| w.starts_with(lower.as_str()))
            {
                Some(2)
            } else {
                None
            }
        };
        let mut ranked: Vec<(u8, usize)> = COMMANDS
            .iter()
            .enumerate()
            .filter_map(|(i, c)| rank(c).map(|r| (r, i)))
            .collect();
        ranked.sort();
        return ranked
            .into_iter()
            .map(|(_, i)| &COMMANDS[i])
            .map(|c| MenuItem {
                insert: if c.args.is_empty() {
                    c.name.to_owned()
                } else {
                    format!("{} ", c.name)
                },
                label: c.name.to_owned(),
                hint: c.args.to_owned(),
                description: c.description.to_owned(),
                tag: match c.alias {
                    Some(alias) => format!("{} · {alias}", c.category),
                    None => c.category.to_owned(),
                },
                runnable: c.args.is_empty() || c.args.starts_with('['),
            })
            .collect();
    };
    let Some(command) = COMMANDS
        .iter()
        .find(|c| c.name[1..] == *word || c.alias.is_some_and(|a| a[1..] == *word))
    else {
        return Vec::new();
    };

    // Stage 3: keys after `/config set`, `/memory set|delete`, `/forget`.
    let key_prefix = match (command.name, args.split_once(' ')) {
        ("/config", Some(("set", key))) if !key.contains(' ') => Some(("config", key)),
        ("/memory", Some(("set" | "delete", key))) if !key.contains(' ') => Some(("memory", key)),
        ("/forget", None) => Some(("memory", args)),
        _ => None,
    };
    if let Some((kind, prefix)) = key_prefix {
        let base = input[..input.len() - prefix.len()].to_owned();
        if kind == "config" {
            let Some(config) = status.config.as_deref() else {
                return Vec::new();
            };
            let mut keys: Vec<&settings::SettingSpec> = SETTINGS
                .iter()
                .filter(|s| {
                    s.key.starts_with(prefix) || (prefix.len() >= 2 && s.key.contains(prefix))
                })
                .collect();
            // Prefix matches first ("emo" -> emoji before memory_path).
            keys.sort_by_key(|s| !s.key.starts_with(prefix));
            return keys
                .into_iter()
                .map(|s| MenuItem {
                    insert: format!("{base}{} ", s.key),
                    label: s.key.to_owned(),
                    hint: config.display_value(s.key),
                    description: s.description.to_owned(),
                    tag: s.category.to_lowercase(),
                    runnable: false,
                })
                .collect();
        }
        let deleting = !args.starts_with("set");
        return status
            .memory_keys
            .iter()
            .filter(|k| k.to_lowercase().starts_with(prefix))
            .map(|k| MenuItem {
                insert: if deleting {
                    format!("{base}{k}")
                } else {
                    format!("{base}{k} ")
                },
                label: k.clone(),
                hint: String::new(),
                description: if deleting { "delete" } else { "edit" }.to_owned(),
                tag: "memory".to_owned(),
                runnable: deleting,
            })
            .collect();
    }

    // Stage 2: subcommands. Commands that work without arguments (`/config`
    // opens the editor, `/memory` lists) are offered first, so Enter after
    // `/config ` still runs the command rather than picking a subcommand.
    if command.subcommands.is_empty() || args.contains(' ') {
        return Vec::new();
    }
    let bare = (args.is_empty() && command.args.starts_with('[')).then(|| MenuItem {
        insert: command.name.to_owned(),
        label: command.name.to_owned(),
        hint: String::new(),
        description: command.description.to_owned(),
        tag: command.category.to_owned(),
        runnable: true,
    });
    bare.into_iter()
        .chain(
            command
                .subcommands
                .iter()
                .filter(|s| s.name.starts_with(args) && s.name != args)
                .map(|s| MenuItem {
                    insert: if s.args.is_empty() {
                        format!("{} {}", command.name, s.name)
                    } else {
                        format!("{} {} ", command.name, s.name)
                    },
                    label: format!("{} {}", command.name, s.name),
                    hint: s.args.to_owned(),
                    description: s.description.to_owned(),
                    tag: command.category.to_owned(),
                    runnable: s.args.is_empty(),
                }),
        )
        .collect()
}

// ---------------------------------------------------------------------------
// Settings editor.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Editor {
    selected: usize,
    filter: String,
    /// Text being typed for the selected setting.
    editing: Option<Vec<char>>,
    message: Option<(String, bool)>,
}

impl Editor {
    /// Indices into [`SETTINGS`] matching the filter, best matches first
    /// (key prefix, then key, category, description); registry order when empty.
    fn visible(&self) -> Vec<usize> {
        let filter = self.filter.to_lowercase();
        if filter.is_empty() {
            return (0..SETTINGS.len()).collect();
        }
        let mut scored: Vec<(u8, usize)> = SETTINGS
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let rank = if s.key.starts_with(&filter) {
                    0
                } else if s.key.contains(&filter) {
                    1
                } else if s.category.to_lowercase().contains(&filter) {
                    2
                } else if s.description.to_lowercase().contains(&filter) {
                    3
                } else {
                    return None;
                };
                Some((rank, i))
            })
            .collect();
        scored.sort();
        scored.into_iter().map(|(_, i)| i).collect()
    }

    fn current(&self) -> Option<&'static settings::SettingSpec> {
        self.visible().get(self.selected).map(|&i| &SETTINGS[i])
    }
}

// ---------------------------------------------------------------------------
// UI state and rendering.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Who {
    User,
    Fern,
    System,
    Error,
}

/// One finished transcript item, kept so it can be re-wrapped after a resize.
#[derive(Clone)]
enum Entry {
    Message(Who, String),
    /// The muted line under a reply (timings, "stopped").
    Meta(String),
    /// The `/help` table.
    Help,
}

/// How long the size must stay unchanged before the screen is rebuilt, so a
/// window drag causes one rebuild, not dozens.
const RESIZE_SETTLE: Duration = Duration::from_millis(120);
/// Most queued events applied before drawing a frame.
const COALESCE_LIMIT: usize = 512;
/// Transcript items kept for rebuilding after a resize.
const LOG_LIMIT: usize = 2000;

/// A reply being streamed: its full text and how many wrapped rows have
/// already been pushed into scrollback.
struct Reply {
    text: String,
    flushed: usize,
}

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
/// Message markers, drawn in the gutter of each message's first row.
const USER_MARK: &str = "❯";
/// Brand mark for the settings title (replies have none).
const FERN_MARK: &str = "✦";
const SYSTEM_MARK: &str = "·";
const ERROR_MARK: &str = "✕";
/// The gutter: continuation rows (and metadata) line up with the text after a marker.
const INDENT: &str = "  ";
/// Most lines of text the input box grows to before scrolling.
const INPUT_MAX_ROWS: u16 = 5;
/// Cells in the context gauge on the input box's bottom border.
const GAUGE_CELLS: usize = 10;

/// A palette color, in 24-bit where the terminal supports it.
fn c(rgb: theme::Rgb) -> Color {
    if theme::truecolor() {
        Color::Rgb(rgb.0, rgb.1, rgb.2)
    } else {
        Color::Indexed(theme::nearest_256(rgb))
    }
}

fn fg(rgb: theme::Rgb) -> Style {
    Style::new().fg(c(rgb))
}

struct App {
    input: Vec<char>,
    cursor: usize,
    history: Vec<String>,
    history_pos: Option<usize>,
    busy: bool,
    listening: bool,
    turn_started: Instant,
    frame: usize,
    status: Status,
    health: BackendHealth,
    context_window: Option<u32>,
    quit: bool,
    /// Terminal size, for wrapping and sizing the pinned area.
    width: u16,
    height: u16,
    /// Transcript lines waiting to be pushed into terminal scrollback.
    pending: Vec<Line<'static>>,
    /// Links on those lines, by index into `pending`.
    pending_links: Vec<(usize, Vec<Link>)>,
    /// The transcript's last line, shown in the live row while idle instead of
    /// in scrollback, so the pinned area keeps one height (and the input box
    /// stays put). It moves to scrollback as soon as anything follows it.
    held: Option<(Line<'static>, Option<Vec<Link>>)>,
    reply: Option<Reply>,
    menu_selected: usize,
    /// Input text the menu was dismissed for (Esc); reopens when it changes.
    menu_dismissed: Option<String>,
    editor: Option<Editor>,
    /// Shell command awaiting approval, and where to send the answer.
    confirm: Option<(String, std::sync::mpsc::Sender<bool>)>,
    /// Whether anything has been printed yet (messages are separated by one
    /// blank line placed *before* each new message, never after the last).
    printed_any: bool,
    /// Everything printed so far, for re-wrapping after a resize.
    log: Vec<Entry>,
    /// What the running turn is doing ("checking your calendar"), if a tool said.
    activity: Option<String>,
    /// The Caramel-2 voice's loading progress, while it loads.
    voice_loading: Option<String>,
    /// The blank line before the next message is already printed.
    separated: bool,
    /// Warms the connections a message being typed will likely need.
    warmer: Option<crate::tools::needle::ToolWarmer>,
    /// Where input history is saved between sessions (JSON string per line).
    history_path: Option<std::path::PathBuf>,
    /// Ctrl+R history search in progress.
    search: Option<Search>,
    /// Reveal streamed text at a steady pace instead of in bursts.
    smooth: bool,
    /// Streamed text received but not shown yet.
    backlog: String,
    /// A finished turn waiting for its backlog to be shown.
    deferred: Option<Ev>,
    /// Messages sent while a turn was running, sent in order once it ends.
    queued: VecDeque<String>,
    /// What the spinner says this turn, until a tool says what it's doing.
    thinking: &'static str,
}

/// What the spinner says while Fern works, one picked at random per turn.
const THINKING: &[&str] = &[
    "thinking",
    "pondering",
    "mulling it over",
    "photosynthesizing",
    "unfurling",
    "sprouting ideas",
    "putting down roots",
    "soaking up the sun",
    "rustling",
    "consulting the moss",
    "rummaging",
    "noodling",
    "percolating",
    "simmering",
    "tinkering",
    "untangling",
    "connecting the dots",
    "chewing on it",
    "doing the math",
    "foraging",
];

/// Queued messages shown above the input before the rest are summarized.
const QUEUED_ROWS: usize = 3;

/// A spinner phrase other than `previous`, picked at random.
fn pick_thinking(previous: &str) -> &'static str {
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos() as usize);
    let mut i = seed % THINKING.len();
    if THINKING[i] == previous {
        i = (i + 1) % THINKING.len();
    }
    THINKING[i]
}

/// Ctrl+R reverse history search.
#[derive(Clone, Debug, Default)]
struct Search {
    query: String,
    /// Index into the history of the current match.
    found: Option<usize>,
    /// The input before searching, restored on cancel.
    saved: String,
}

impl App {
    fn new() -> Self {
        Self {
            input: Vec::new(),
            cursor: 0,
            history: Vec::new(),
            history_pos: None,
            busy: false,
            listening: false,
            turn_started: Instant::now(),
            frame: 0,
            status: Status::default(),
            health: BackendHealth::Unknown,
            context_window: None,
            quit: false,
            width: 80,
            height: 24,
            pending: Vec::new(),
            pending_links: Vec::new(),
            held: None,
            reply: None,
            menu_selected: 0,
            menu_dismissed: None,
            editor: None,
            confirm: None,
            printed_any: false,
            log: Vec::new(),
            activity: None,
            voice_loading: None,
            separated: false,
            warmer: None,
            history_path: None,
            search: None,
            smooth: false,
            backlog: String::new(),
            deferred: None,
            queued: VecDeque::new(),
            thinking: THINKING[0],
        }
    }

    async fn run(
        &mut self,
        terminal: &mut DefaultTerminal,
        mut input: UnboundedReceiver<Event>,
        mut events: UnboundedReceiver<Ev>,
        cmds: UnboundedSender<Cmd>,
        cancel: UnboundedSender<()>,
    ) -> Result<(), FernError> {
        let mut tick = tokio::time::interval(Duration::from_millis(100));
        // The tick only runs while a reply is live; don't replay the ticks
        // missed while idle as a burst of frames when the next one starts.
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Paces the reveal of streamed text (about one frame at 60 Hz).
        let mut reveal = tokio::time::interval(Duration::from_millis(16));
        reveal.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut viewport_height = IDLE_HEIGHT;
        let mut menu_was_open = false;
        let start = terminal.size()?;
        let mut last_size = (start.width, start.height);
        // The size the screen was last laid out for, and whether the width moved
        // away from it at any point during the current drag (the terminal may
        // have reflowed the text even if the width ended up where it started).
        let mut settled_size = last_size;
        let mut width_moved = false;
        // Set when the window size changes; the screen is fixed up once it settles.
        let mut resized_at: Option<Instant> = None;
        // Redraw only when something changed, so an idle UI does no work.
        let mut dirty = true;
        loop {
            let size = terminal.size()?;
            (self.width, self.height) = (size.width, size.height);
            if (size.width, size.height) != last_size {
                last_size = (size.width, size.height);
                width_moved |= size.width != settled_size.0;
                resized_at = Some(Instant::now());
            }
            if let Some(at) = resized_at {
                let waited = at.elapsed();
                if waited < RESIZE_SETTLE {
                    // Still resizing: keep handling input and events, but don't
                    // draw into a terminal that is mid-reflow.
                    tokio::select! {
                        Some(event) = input.recv() => self.on_input(event, &cmds, &cancel),
                        Some(ev) = events.recv() => self.on_event(ev),
                        _ = tokio::time::sleep(RESIZE_SETTLE - waited) => {}
                    }
                    if self.quit {
                        return Ok(());
                    }
                    continue;
                }
                resized_at = None;
                let action =
                    resize_action(settled_size, last_size, width_moved, self.has_transcript());
                settled_size = last_size;
                width_moved = false;
                execute!(io::stdout(), BeginSynchronizedUpdate)?;
                match action {
                    ResizeAction::Reanchor => reanchor(terminal)?,
                    ResizeAction::Rebuild { purge } => {
                        viewport_height = self.viewport_height();
                        self.rebuild(terminal, viewport_height, purge)?;
                    }
                }
                execute!(io::stdout(), EndSynchronizedUpdate)?;
                dirty = true;
            }
            if !dirty && self.pending.is_empty() {
                // Nothing to show: wait for input, a worker event, or (only while
                // a reply is in progress) the spinner tick.
                tokio::select! {
                    Some(event) = input.recv() => self.on_input(event, &cmds, &cancel),
                    Some(ev) = events.recv() => self.on_event(ev),
                    _ = tick.tick(), if self.live_active() => {
                        self.frame = self.frame.wrapping_add(1);
                    }
                    _ = reveal.tick(), if !self.backlog.is_empty() => self.reveal_step(),
                }
                // Apply everything else already queued (a burst of streamed
                // tokens, fast typing, a paste) before drawing, so the screen
                // shows one frame per batch instead of falling behind.
                for _ in 0..COALESCE_LIMIT {
                    match events.try_recv() {
                        Ok(ev) => self.on_event(ev),
                        Err(_) => break,
                    }
                }
                for _ in 0..COALESCE_LIMIT {
                    match input.try_recv() {
                        Ok(event) => self.on_input(event, &cmds, &cancel),
                        Err(_) => break,
                    }
                }
                self.send_queued(&cmds);
                dirty = true;
                continue;
            }
            dirty = false;
            // Present each frame atomically (scrollback lines, any resize, and the
            // redraw) so terminals that support synchronized output never show a
            // half-drawn state. Terminals without support ignore the markers.
            execute!(io::stdout(), BeginSynchronizedUpdate)?;
            self.flush_pending(terminal)?;
            let mut wanted = self.viewport_height();
            // Each resize redraws the whole pinned area, so while the menu
            // stays open it only grows, rather than shrinking on every key
            // as the list narrows.
            let menu_open = !self.menu().is_empty();
            if menu_open && menu_was_open {
                wanted = wanted.max(viewport_height);
            }
            menu_was_open = menu_open;
            if wanted != viewport_height {
                resize_viewport(terminal, wanted)?;
                viewport_height = wanted;
            }
            self.draw_frame(terminal)?;
            execute!(io::stdout(), EndSynchronizedUpdate)?;
            if self.quit {
                return Ok(());
            }
        }
    }

    /// Rows the pinned area needs right now.
    fn viewport_height(&self) -> u16 {
        let cap = self.height.saturating_sub(2).max(CHAT_HEIGHT);
        if self.editor.is_some() {
            return EDITOR_MAX_HEIGHT.min(cap);
        }
        // The input box grows with its text; the constants assume one line.
        let extra = self.input_rows() - 1;
        let menu = self.menu().len().min(MENU_ROWS) as u16;
        let queued = self.queued_rows();
        if menu > 0 {
            // live row + gap + input box + suggestions + gap + key hints.
            (menu + 7 + extra + queued).min(cap)
        } else {
            (CHAT_HEIGHT + extra + queued).min(cap.max(CHAT_HEIGHT + extra))
        }
    }

    /// Rows for queued messages: up to [`QUEUED_ROWS`], plus one for "+N more".
    fn queued_rows(&self) -> u16 {
        let n = self.queued.len();
        (n.min(QUEUED_ROWS) + usize::from(n > QUEUED_ROWS)) as u16
    }

    /// Sends the next queued message once the running turn has finished and
    /// its reply is fully shown.
    fn send_queued(&mut self, cmds: &UnboundedSender<Cmd>) {
        if self.live_active() || self.editor.is_some() || self.confirm.is_some() {
            return;
        }
        // Some commands ("/help") don't start a turn: keep going until one does.
        while !self.live_active() && self.editor.is_none() && self.confirm.is_none() {
            let Some(next) = self.queued.pop_front() else {
                break;
            };
            self.dispatch(next, cmds);
        }
    }

    /// Stopping a turn doesn't send what was queued behind it: those
    /// messages go back into the input box to edit or send again.
    fn unqueue_into_input(&mut self) {
        if self.queued.is_empty() {
            return;
        }
        let mut parts: Vec<String> = self.queued.drain(..).collect();
        let typed = self.input_text();
        if !typed.trim().is_empty() {
            parts.push(typed);
        }
        self.set_input(&parts.join("\n"));
    }

    /// Columns available for text inside the input box (borders and padding).
    fn input_width(&self) -> usize {
        (self.width as usize).saturating_sub(4).max(1)
    }

    /// Lines of text the input box shows: one per wrapped line, up to
    /// [`INPUT_MAX_ROWS`] (longer input scrolls inside the box).
    fn input_rows(&self) -> u16 {
        if self.search.is_some() {
            return 1;
        }
        let lines = wrap(&self.input_text(), self.input_width()).len();
        (lines as u16).clamp(1, INPUT_MAX_ROWS)
    }

    /// The `chat_only` setting: no model/status bar or reply timings.
    fn chat_only(&self) -> bool {
        self.status.config.as_deref().is_some_and(|c| c.chat_only)
    }

    /// Whether the status line is shown: always, except in chat-only mode,
    /// where it only appears while the server needs attention or the voice
    /// is loading.
    fn show_status(&self) -> bool {
        let trouble = matches!(self.health, BackendHealth::Loading | BackendHealth::Offline);
        !self.chat_only() || trouble || (self.status.speak && self.voice_loading.is_some())
    }

    /// A reply, spinner, or listening indicator needs the live row.
    fn live_active(&self) -> bool {
        self.busy || self.listening || self.reply.is_some() || !self.backlog.is_empty()
    }

    /// Pushes finished transcript lines above the pinned area, into scrollback.
    /// With ratatui's `scrolling-regions` feature this scrolls only the region
    /// above the pinned area, so the input box isn't cleared and redrawn.
    fn flush_pending<B: Backend>(&mut self, terminal: &mut Terminal<B>) -> Result<(), B::Error> {
        self.flush(terminal, true)
    }

    /// Pushes everything, including the held line, into scrollback (on exit).
    fn flush_all<B: Backend>(&mut self, terminal: &mut Terminal<B>) -> Result<(), B::Error> {
        self.flush(terminal, false)
    }

    fn flush<B: Backend>(
        &mut self,
        terminal: &mut Terminal<B>,
        hold: bool,
    ) -> Result<(), B::Error> {
        let hold = hold && !self.live_active();
        // The held line stays in the live row until something follows it, or
        // the live row is needed (a reply starting).
        if self.pending.is_empty() && (hold && self.held.is_some() || self.held.is_none()) {
            return Ok(());
        }
        let mut lines = std::mem::take(&mut self.pending);
        let mut links = std::mem::take(&mut self.pending_links);
        if let Some((line, line_links)) = self.held.take() {
            lines.insert(0, line);
            for (i, _) in &mut links {
                *i += 1;
            }
            if let Some(line_links) = line_links {
                links.push((0, line_links));
            }
        }
        if hold && let Some(line) = lines.pop() {
            let last = lines.len();
            let line_links = links
                .iter()
                .position(|(i, _)| *i == last)
                .map(|at| links.remove(at).1);
            self.held = Some((line, line_links));
        }
        for (n, chunk) in lines.chunks(32).enumerate() {
            let base = n * 32;
            let chunk = chunk.to_vec();
            let chunk_links: Vec<&(usize, Vec<Link>)> = links
                .iter()
                .filter(|(i, _)| (base..base + chunk.len()).contains(i))
                .collect();
            terminal.insert_before(chunk.len() as u16, |buf| {
                Paragraph::new(chunk).render(buf.area, buf);
                for (i, row_links) in chunk_links {
                    hyperlink_cells(buf, (*i - base) as u16, row_links);
                }
            })?;
        }
        Ok(())
    }

    /// Draws the pinned area and leaves the terminal's cursor where ratatui
    /// thinks it is, so [`reanchor`] can find the viewport again after a
    /// resize. With the input box shown, the frame places the cursor itself;
    /// the settings editor hides it, so park it at the viewport's top-left
    /// (otherwise it could be left above the viewport by `insert_before`).
    fn draw_frame<B: Backend>(&self, terminal: &mut Terminal<B>) -> Result<(), B::Error> {
        terminal.draw(|f| self.draw(f))?;
        if self.editor.is_some() {
            let top = terminal.get_frame().area().as_position();
            terminal.set_cursor_position(top)?;
        }
        Ok(())
    }

    /// Whether Fern has printed (or is printing) anything into scrollback.
    fn has_transcript(&self) -> bool {
        !self.log.is_empty() || self.reply.is_some()
    }

    /// After a width change the terminal has reflowed (and often mangled) what
    /// was on screen, and where the input area ended up can't be known
    /// reliably. So start clean: clear the screen, then reprint the
    /// conversation wrapped to the new width with the input area below it.
    ///
    /// With `purge` the scrollback is cleared too. That also removes whatever
    /// was there before Fern started, but it is the only way to avoid a second,
    /// mangled copy of the conversation in scrollback: terminals offer no way
    /// to erase part of the scrollback, and after a reflow the number of rows
    /// Fern's lines take up there (and whether they were rewrapped or cut off)
    /// depends on the terminal. Without a transcript there is nothing to
    /// duplicate, so the scrollback is left alone.
    fn rebuild(
        &mut self,
        terminal: &mut DefaultTerminal,
        height: u16,
        purge: bool,
    ) -> io::Result<()> {
        // Clear the screen before purging: some terminals push the cleared
        // screen into scrollback, and the purge then removes that copy too.
        execute!(io::stdout(), Clear(ClearType::All))?;
        if purge {
            execute!(io::stdout(), Clear(ClearType::Purge))?;
        }
        execute!(io::stdout(), MoveTo(0, 0))?;
        *terminal = Terminal::with_options(
            CrosstermBackend::new(io::stdout()),
            TerminalOptions {
                viewport: Viewport::Inline(height),
            },
        )?;
        self.relayout();
        Ok(())
    }

    /// Queues the whole transcript again, wrapped to the current width.
    fn relayout(&mut self) {
        self.pending.clear();
        self.pending_links.clear();
        self.held = None;
        self.printed_any = false;
        let separated = std::mem::take(&mut self.separated);
        let log = std::mem::take(&mut self.log);
        for entry in &log {
            self.render_entry(entry);
        }
        self.log = log;
        // A reply still streaming: reprint its finished rows at the new width.
        if let Some(text) = self.reply.as_ref().map(|r| r.text.clone()) {
            self.separate();
            let complete = wrap(&text, self.body_width()).len().saturating_sub(1);
            self.emit_rows(Who::Fern, &text, 0..complete);
            if let Some(reply) = self.reply.as_mut() {
                reply.flushed = complete;
            }
        } else if separated {
            self.separate_early();
        }
    }

    /// Records a finished transcript item (for rebuilding after a resize).
    fn remember(&mut self, entry: Entry) {
        self.log.push(entry);
        let excess = self.log.len().saturating_sub(LOG_LIMIT);
        self.log.drain(..excess);
    }

    fn render_entry(&mut self, entry: &Entry) {
        match entry {
            Entry::Message(who, text) => {
                self.separate();
                self.emit_rows(*who, text, 0..usize::MAX);
            }
            Entry::Meta(meta) => {
                let lines: Vec<Line<'static>> = meta.lines().map(Self::meta_line).collect();
                self.pending.extend(lines);
            }
            Entry::Help => {
                self.separate();
                let rows = help_rows(self.width as usize);
                self.pending.extend(rows);
            }
        }
    }

    fn meta_line(meta: &str) -> Line<'static> {
        Line::from(vec![
            Span::raw(INDENT),
            Span::styled(meta.to_owned(), fg(muted())),
        ])
    }

    fn body_width(&self) -> usize {
        (self.width as usize)
            .saturating_sub(INDENT.len() + 1)
            .max(10)
    }

    /// Starts a new message: one blank line after the previous one, if any
    /// (or the one [`Self::separate_early`] already printed).
    fn separate(&mut self) {
        if std::mem::take(&mut self.separated) {
            return;
        }
        if self.printed_any {
            self.pending.push(Line::default());
        }
        self.printed_any = true;
    }

    /// Prints the blank line before the next message now, so the thinking
    /// line has a gap above it too; the next message then reuses it.
    fn separate_early(&mut self) {
        if self.printed_any && !self.separated {
            self.pending.push(Line::default());
            self.separated = true;
        }
    }

    /// Queues wrapped rows `range` of a message, with its links styled and
    /// registered so [`Self::flush_pending`] can make them clickable.
    fn emit_rows(&mut self, who: Who, text: &str, range: std::ops::Range<usize>) {
        let rows = wrap(text, self.body_width());
        let links = row_links(&rows, text);
        let end = range.end.min(rows.len());
        for i in range.start.min(end)..end {
            let row_links = &links[i];
            if !row_links.is_empty() {
                self.pending_links
                    .push((self.pending.len(), row_links.clone()));
            }
            self.pending
                .push(Self::body_line(who, &rows[i], i == 0, row_links));
        }
    }

    /// One wrapped row of a message. The first row carries the speaker's
    /// marker in the gutter; the rest line up under its text. Links are
    /// underlined.
    fn body_line(who: Who, row: &str, first: bool, links: &[Link]) -> Line<'static> {
        let (mark, mark_style, text_style) = match who {
            Who::User => (USER_MARK, fg(accent_alt()).bold(), fg(text())),
            Who::Fern => ("", Style::new(), Style::new()),
            Who::System => (SYSTEM_MARK, fg(muted()).bold(), fg(subtle())),
            Who::Error => (ERROR_MARK, fg(error()).bold(), fg(error())),
        };
        let gutter = if first && !mark.is_empty() {
            Span::styled(format!("{mark} "), mark_style)
        } else {
            Span::raw(INDENT)
        };
        let mut spans = vec![gutter];
        let link_style = text_style.patch(fg(accent_alt())).underlined();
        let mut at = 0;
        for link in links {
            spans.push(Span::styled(row[at..link.start].to_owned(), text_style));
            spans.push(Span::styled(
                row[link.start..link.end].to_owned(),
                link_style,
            ));
            at = link.end;
        }
        spans.push(Span::styled(row[at..].to_owned(), text_style));
        spans.retain(|s| !s.content.is_empty());
        Line::from(spans)
    }

    /// Appends a complete labeled message to the transcript.
    fn block(&mut self, who: Who, text: &str) {
        self.finish_reply(None);
        let entry = Entry::Message(who, text.to_owned());
        self.render_entry(&entry);
        self.remember(entry);
    }

    /// Adds streamed text, pushing every completed wrapped row into scrollback
    /// and keeping the last (still growing) row in the live line.
    fn stream(&mut self, delta: &str) {
        if self.reply.is_none() {
            self.separate();
            self.reply = Some(Reply {
                text: String::new(),
                flushed: 0,
            });
        }
        let width = self.body_width();
        let reply = self.reply.as_mut().unwrap();
        reply.text.push_str(delta);
        let complete = wrap(&reply.text, width).len().saturating_sub(1);
        let start = reply.flushed.min(complete);
        reply.flushed = complete.max(reply.flushed);
        if start < complete {
            let text = reply.text.clone();
            self.emit_rows(Who::Fern, &text, start..complete);
        }
    }

    /// Flushes the rest of the streaming reply plus its metadata footer.
    fn finish_reply(&mut self, meta: Option<String>) {
        let Some(reply) = self.reply.take() else {
            return;
        };
        self.emit_rows(Who::Fern, &reply.text, reply.flushed..usize::MAX);
        self.remember(Entry::Message(Who::Fern, reply.text));
        if let Some(meta) = meta.filter(|m| !m.is_empty()) {
            self.pending.extend(meta.lines().map(Self::meta_line));
            self.remember(Entry::Meta(meta));
        }
    }

    /// The not-yet-flushed tail of the streaming reply.
    fn live_row(&self) -> Option<String> {
        let reply = self.reply.as_ref()?;
        wrap(&reply.text, self.body_width())
            .into_iter()
            .nth(reply.flushed)
            .filter(|row| !row.is_empty())
    }

    fn on_event(&mut self, ev: Ev) {
        match ev {
            Ev::Delta(delta) if self.smooth => {
                self.backlog.push_str(&delta);
                return;
            }
            // Let the backlog finish revealing before wrapping up the turn.
            Ev::TurnDone(_) if !self.backlog.is_empty() => {
                self.deferred = Some(ev);
                return;
            }
            Ev::TurnCancelled | Ev::TurnError(_) if !self.backlog.is_empty() => {
                let rest = std::mem::take(&mut self.backlog);
                self.stream(&rest);
            }
            _ => {}
        }
        if matches!(
            ev,
            Ev::TurnDone(_) | Ev::TurnCancelled | Ev::TurnError(_) | Ev::Notice(_)
        ) {
            self.activity = None;
        }
        match ev {
            Ev::Delta(delta) => self.stream(&delta),
            Ev::TurnDone(metrics) => {
                self.busy = false;
                let meta = metrics
                    .as_ref()
                    .filter(|_| !self.chat_only())
                    .map(describe_turn);
                self.finish_reply(meta);
            }
            Ev::TurnCancelled => {
                self.busy = false;
                if self.reply.is_some() {
                    self.finish_reply(Some("stopped".to_owned()));
                } else {
                    self.block(Who::System, "stopped");
                }
            }
            Ev::TurnError(err) => {
                self.busy = false;
                self.listening = false;
                match self.editor.as_mut() {
                    Some(editor) => editor.message = Some((err, true)),
                    None => self.block(Who::Error, &err),
                }
            }
            Ev::Notice(lines) => {
                self.busy = false;
                self.listening = false;
                match self.editor.as_mut() {
                    Some(editor) => editor.message = Some((lines.join(" "), false)),
                    None => self.block(Who::System, &lines.join("\n")),
                }
            }
            Ev::Listening => self.listening = true,
            Ev::Heard(text) => {
                self.listening = false;
                self.block(Who::User, &text);
                self.separate_early();
            }
            Ev::Status(status) => self.status = *status,
            Ev::Health(health) => self.health = health,
            Ev::ContextWindow(n) => self.context_window = Some(n),
            Ev::Confirm(cmd, reply) => self.confirm = Some((cmd, reply)),
            Ev::Activity(label) => self.activity = Some(label),
            Ev::VoiceLoading(label) => self.voice_loading = label,
        }
    }

    fn input_text(&self) -> String {
        self.input.iter().collect()
    }

    fn set_input(&mut self, text: &str) {
        self.input = text.chars().collect();
        self.cursor = self.input.len();
        self.menu_selected = 0;
    }

    /// Menu entries for the current input (empty when closed or dismissed).
    fn menu(&self) -> Vec<MenuItem> {
        let text = self.input_text();
        if self.busy
            || self.search.is_some()
            || self.menu_dismissed.as_deref() == Some(text.as_str())
        {
            return Vec::new();
        }
        menu_items(&text, &self.status)
    }

    fn submit(&mut self, cmds: &UnboundedSender<Cmd>) {
        let text = self.input_text();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.history.last().map(String::as_str) != Some(trimmed) {
            self.history.push(trimmed.to_owned());
            self.save_history_entry(trimmed);
        }
        self.history_pos = None;
        let trimmed = trimmed.to_owned();
        self.set_input("");
        self.menu_dismissed = None;
        // While a turn runs (or the one before it is still being shown),
        // messages wait their turn instead of being turned away.
        if self.live_active() || !self.queued.is_empty() {
            self.queued.push_back(trimmed);
            return;
        }
        self.dispatch(trimmed, cmds);
    }

    /// Runs a submitted message: a slash command or a prompt for the model.
    fn dispatch(&mut self, trimmed: String, cmds: &UnboundedSender<Cmd>) {
        match parse_slash_command(&trimmed) {
            Some(SlashCommand::Exit) => self.quit = true,
            Some(SlashCommand::Config) => {
                self.editor = Some(Editor::default());
            }
            Some(SlashCommand::Help) => {
                self.finish_reply(None);
                self.render_entry(&Entry::Help);
                self.remember(Entry::Help);
            }
            Some(cmd) => {
                self.separate_early();
                self.start_turn();
                let _ = cmds.send(Cmd::Slash(cmd));
            }
            None => {
                self.block(Who::User, &trimmed);
                self.separate_early();
                self.start_turn();
                let _ = cmds.send(Cmd::Prompt(trimmed));
            }
        }
    }

    fn start_turn(&mut self) {
        self.busy = true;
        self.turn_started = Instant::now();
        self.thinking = pick_thinking(self.thinking);
    }

    fn on_input(
        &mut self,
        event: Event,
        cmds: &UnboundedSender<Cmd>,
        cancel: &UnboundedSender<()>,
    ) {
        match event {
            Event::Paste(text) if self.search.is_some() => {
                if let Some(search) = self.search.as_mut() {
                    search
                        .query
                        .extend(text.chars().filter(|c| !c.is_control()));
                }
                self.refresh_search(usize::MAX);
            }
            Event::Paste(text) => {
                for c in text.chars().filter(|c| *c != '\r') {
                    self.insert(c);
                }
            }
            Event::Key(key) if key.kind != KeyEventKind::Release && self.confirm.is_some() => {
                self.on_confirm_key(key);
            }
            Event::Key(key) if key.kind != KeyEventKind::Release && self.search.is_some() => {
                self.on_search_key(key);
            }
            Event::Key(key) if key.kind != KeyEventKind::Release => {
                if self.editor.is_some() {
                    self.on_editor_key(key, cmds);
                } else {
                    self.on_key(key, cmds, cancel);
                }
            }
            _ => {}
        }
    }

    /// y approves the pending shell command; n, Esc, Enter, or Ctrl-C decline.
    fn on_confirm_key(&mut self, key: KeyEvent) {
        let approve = match key.code {
            KeyCode::Char('y' | 'Y') => true,
            KeyCode::Char('n' | 'N') | KeyCode::Esc | KeyCode::Enter => false,
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => false,
            _ => return,
        };
        if let Some((cmd, reply)) = self.confirm.take() {
            let _ = reply.send(approve);
            let note = if approve {
                format!("running `{cmd}`")
            } else {
                format!("declined `{cmd}`")
            };
            self.block(Who::System, &note);
        }
    }

    fn on_key(&mut self, key: KeyEvent, cmds: &UnboundedSender<Cmd>, cancel: &UnboundedSender<()>) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);

        // The `/` menu takes the arrow, tab, enter, and esc keys while open.
        let menu = self.menu();
        if !menu.is_empty() {
            let selected = self.menu_selected.min(menu.len() - 1);
            match key.code {
                KeyCode::Up => {
                    self.menu_selected = selected.checked_sub(1).unwrap_or(menu.len() - 1);
                    return;
                }
                KeyCode::Down => {
                    self.menu_selected = (selected + 1) % menu.len();
                    return;
                }
                KeyCode::Tab => {
                    self.set_input(&menu[selected].insert);
                    return;
                }
                KeyCode::Enter if !(alt || shift) => {
                    let item = &menu[selected];
                    if item.runnable {
                        self.set_input(item.insert.trim_end());
                        self.submit(cmds);
                    } else {
                        self.set_input(&item.insert);
                    }
                    return;
                }
                KeyCode::Esc => {
                    self.menu_dismissed = Some(self.input_text());
                    return;
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::Char('c') if ctrl => {
                if self.busy {
                    let _ = cancel.send(());
                    self.unqueue_into_input();
                } else if !self.input.is_empty() {
                    self.set_input("");
                } else {
                    self.quit = true;
                }
            }
            KeyCode::Char('d') if ctrl && self.input.is_empty() => self.quit = true,
            KeyCode::Char('u') if ctrl => {
                self.input.drain(..self.cursor);
                self.cursor = 0;
            }
            KeyCode::Char('w') if ctrl => {
                let mut start = self.cursor;
                while start > 0 && self.input[start - 1] == ' ' {
                    start -= 1;
                }
                while start > 0 && self.input[start - 1] != ' ' {
                    start -= 1;
                }
                self.input.drain(start..self.cursor);
                self.cursor = start;
            }
            KeyCode::Char('r') if ctrl => {
                self.search = Some(Search {
                    saved: self.input_text(),
                    ..Search::default()
                });
                self.refresh_search(usize::MAX);
            }
            KeyCode::Char('a') if ctrl => self.cursor = 0,
            KeyCode::Char('e') if ctrl => self.cursor = self.input.len(),
            KeyCode::Char('j') if ctrl => self.insert('\n'),
            KeyCode::Enter if alt || shift => self.insert('\n'),
            KeyCode::Enter => self.submit(cmds),
            KeyCode::Char(c) if !ctrl => self.insert(c),
            KeyCode::Backspace if self.cursor > 0 => {
                self.cursor -= 1;
                self.input.remove(self.cursor);
                self.menu_selected = 0;
            }
            KeyCode::Delete if self.cursor < self.input.len() => {
                self.input.remove(self.cursor);
            }
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(self.input.len()),
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = self.input.len(),
            KeyCode::Esc => {
                if self.busy {
                    let _ = cancel.send(());
                    self.unqueue_into_input();
                } else {
                    self.set_input("");
                }
            }
            KeyCode::Up if !self.history.is_empty() => {
                let pos = self
                    .history_pos
                    .map_or(self.history.len() - 1, |p| p.saturating_sub(1));
                self.history_pos = Some(pos);
                let text = self.history[pos].clone();
                self.set_input(&text);
                self.menu_dismissed = Some(text);
            }
            KeyCode::Down => match self.history_pos {
                Some(p) if p + 1 < self.history.len() => {
                    self.history_pos = Some(p + 1);
                    let text = self.history[p + 1].clone();
                    self.set_input(&text);
                    self.menu_dismissed = Some(text);
                }
                Some(_) => {
                    self.history_pos = None;
                    self.set_input("");
                }
                None => {}
            },
            _ => {}
        }
    }

    /// Shows the next slice of the streamed backlog: a fraction of what's
    /// waiting, so a burst drains in about a tenth of a second while a
    /// steady stream shows as it arrives.
    fn reveal_step(&mut self) {
        let chars = self.backlog.chars().count();
        let take = if chars <= 3 { chars } else { chars.div_ceil(6) };
        let split = self
            .backlog
            .char_indices()
            .nth(take)
            .map_or(self.backlog.len(), |(i, _)| i);
        let chunk: String = self.backlog.drain(..split).collect();
        self.stream(&chunk);
        if self.backlog.is_empty()
            && let Some(ev) = self.deferred.take()
        {
            self.on_event(ev);
        }
    }

    /// Loads saved input history and saves new entries to `path` from now on.
    fn load_history(&mut self, path: std::path::PathBuf) {
        self.history = history::load(&path);
        self.history_path = Some(path);
    }

    fn save_history_entry(&self, entry: &str) {
        if let Some(path) = &self.history_path {
            history::append(path, entry);
        }
    }

    /// Points the search at the newest entry before `before` containing the query.
    fn refresh_search(&mut self, before: usize) {
        let Some(search) = self.search.as_mut() else {
            return;
        };
        let query = search.query.to_lowercase();
        let end = before.min(self.history.len());
        search.found = self.history[..end]
            .iter()
            .rposition(|h| h.to_lowercase().contains(&query));
    }

    /// Keys during a Ctrl+R search: type to search, Ctrl+R for older
    /// matches, Enter or arrows to take the match, Esc to cancel.
    fn on_search_key(&mut self, key: KeyEvent) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let Some(search) = self.search.as_mut() else {
            return;
        };
        match key.code {
            KeyCode::Char('r') if ctrl => {
                let before = search.found.unwrap_or(self.history.len());
                if let Some(older) = self.history[..before]
                    .iter()
                    .rposition(|h| h.to_lowercase().contains(&search.query.to_lowercase()))
                {
                    search.found = Some(older);
                }
            }
            KeyCode::Esc | KeyCode::Char('c' | 'g') if ctrl || key.code == KeyCode::Esc => {
                let saved = std::mem::take(&mut search.saved);
                self.search = None;
                self.set_input(&saved);
            }
            KeyCode::Enter | KeyCode::Left | KeyCode::Right | KeyCode::Tab => {
                let text = search.found.map(|i| self.history[i].clone());
                let saved = std::mem::take(&mut search.saved);
                self.search = None;
                let text = text.unwrap_or(saved);
                self.set_input(&text);
                self.menu_dismissed = Some(text);
            }
            KeyCode::Backspace => {
                search.query.pop();
                self.refresh_search(usize::MAX);
            }
            KeyCode::Char(c) if !ctrl => {
                search.query.push(c);
                self.refresh_search(usize::MAX);
            }
            _ => {}
        }
    }

    fn insert(&mut self, c: char) {
        self.input.insert(self.cursor, c);
        self.cursor += 1;
        self.menu_selected = 0;
        // At the end of each word: if the message so far points at a network
        // tool ("what's the weather"), open its connection before Enter.
        if c == ' '
            && let Some(warmer) = &self.warmer
            && self.input.first() != Some(&'/')
        {
            warmer.warm_for(&self.input_text());
        }
    }

    /// Keys while the settings editor is open.
    fn on_editor_key(&mut self, key: KeyEvent, cmds: &UnboundedSender<Cmd>) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let Some(config) = self.status.config.clone() else {
            self.editor = None;
            return;
        };
        let editor = self.editor.as_mut().expect("editor open");
        let save = |key: &str, value: String| {
            let _ = cmds.send(Cmd::Slash(SlashCommand::ConfigSet {
                key: key.to_owned(),
                value,
            }));
        };

        // Typing a new text value.
        if let Some(buf) = editor.editing.as_mut() {
            match key.code {
                KeyCode::Enter => {
                    let value: String = buf.iter().collect();
                    if let Some(spec) = editor.current() {
                        save(spec.key, value);
                    }
                    editor.editing = None;
                }
                KeyCode::Esc => editor.editing = None,
                KeyCode::Backspace => {
                    buf.pop();
                }
                KeyCode::Char('u') if ctrl => buf.clear(),
                KeyCode::Char(c) if !ctrl => buf.push(c),
                _ => {}
            }
            return;
        }

        let visible = editor.visible();
        match key.code {
            KeyCode::Esc => {
                if editor.filter.is_empty() {
                    self.editor = None;
                } else {
                    editor.filter.clear();
                    editor.selected = 0;
                }
            }
            KeyCode::Char('c') if ctrl => self.editor = None,
            KeyCode::Up => editor.selected = editor.selected.saturating_sub(1),
            KeyCode::Down => {
                editor.selected = (editor.selected + 1).min(visible.len().saturating_sub(1));
            }
            KeyCode::PageUp => editor.selected = editor.selected.saturating_sub(8),
            KeyCode::PageDown => {
                editor.selected = (editor.selected + 8).min(visible.len().saturating_sub(1));
            }
            KeyCode::Enter | KeyCode::Char(' ') | KeyCode::Left | KeyCode::Right
                if editor.current().is_some()
                    && !(matches!(key.code, KeyCode::Char(' ')) && !editor.filter.is_empty()) =>
            {
                let spec = editor.current().unwrap();
                let current = config.raw_value(spec.key).unwrap_or_default();
                editor.message = None;
                match spec.kind {
                    SettingKind::Bool => save(spec.key, (current != "true").to_string()),
                    SettingKind::Choice(options) => {
                        let idx = options.iter().position(|o| *o == current).unwrap_or(0);
                        let next = if key.code == KeyCode::Left {
                            (idx + options.len() - 1) % options.len()
                        } else {
                            (idx + 1) % options.len()
                        };
                        save(spec.key, options[next].to_owned());
                    }
                    _ if matches!(key.code, KeyCode::Enter) => {
                        editor.editing = Some(current.chars().collect());
                    }
                    _ => {}
                }
            }
            KeyCode::Backspace => {
                editor.filter.pop();
                editor.selected = 0;
            }
            KeyCode::Char(c) if !ctrl => {
                editor.filter.push(c);
                editor.selected = 0;
            }
            _ => {}
        }
    }

    // -- drawing (the pinned area) ----------------------------------------------

    fn draw(&self, f: &mut Frame) {
        if let Some(editor) = &self.editor {
            self.draw_editor(f, editor);
            return;
        }
        let area = f.area();
        let menu = self.menu();
        let box_height = self.input_rows() + 2;
        let queued_height = self.queued_rows();
        if menu.is_empty() {
            // A blank row keeps streaming text from touching the input box.
            let [queued, live, _gap, input] = Layout::vertical([
                Constraint::Length(queued_height),
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(box_height),
            ])
            .areas(area);
            self.draw_queued(f, queued);
            self.draw_live(f, live);
            self.draw_input(f, input);
        } else {
            // Suggestions open below the input, with key hints under them.
            let [live, _gap, input, menu_area, _gap2, hints] = Layout::vertical([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(box_height),
                Constraint::Min(1),
                Constraint::Length(1),
                Constraint::Length(1),
            ])
            .areas(area);
            self.draw_live(f, live);
            self.draw_input(f, input);
            self.draw_menu(f, menu_area, &menu);
            let mut spans = vec![Span::raw(INDENT)];
            spans.extend(key_hints(&[
                ("↑↓", "navigate"),
                ("enter", "select"),
                ("tab", "complete"),
                ("esc", "close"),
            ]));
            f.render_widget(Paragraph::new(Line::from(spans)), hints);
        }
    }

    /// Messages waiting for the running turn to finish, oldest first.
    fn draw_queued(&self, f: &mut Frame, area: Rect) {
        if area.height == 0 {
            return;
        }
        let width = (area.width as usize)
            .saturating_sub(INDENT.len() + 9)
            .max(8);
        let mut lines: Vec<Line> = self
            .queued
            .iter()
            .take(QUEUED_ROWS)
            .map(|text| {
                let one_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
                let shown = if one_line.width() > width {
                    let mut cut = String::new();
                    for c in one_line.chars() {
                        if cut.width() + c.width().unwrap_or(0) + 1 > width {
                            break;
                        }
                        cut.push(c);
                    }
                    format!("{}…", cut.trim_end())
                } else {
                    one_line
                };
                Line::from(vec![
                    Span::raw(INDENT),
                    Span::styled("queued ", fg(subtle())),
                    Span::styled(shown, fg(muted())),
                ])
            })
            .collect();
        if self.queued.len() > QUEUED_ROWS {
            lines.push(Line::from(vec![
                Span::raw(INDENT),
                Span::styled(
                    format!("+{} more", self.queued.len() - QUEUED_ROWS),
                    fg(muted()),
                ),
            ]));
        }
        f.render_widget(Paragraph::new(lines), area);
    }

    /// One line above the input: the streaming reply's current row, a shell
    /// approval prompt, or an animated thinking/listening indicator.
    fn draw_live(&self, f: &mut Frame, area: Rect) {
        let elapsed = format!("  {:.1}s", self.turn_started.elapsed().as_secs_f32());
        let line = if let Some((cmd, _)) = &self.confirm {
            Line::from(vec![
                Span::styled("▲ ", fg(warn()).bold()),
                Span::styled("run ", fg(subtle())),
                Span::styled(cmd.clone(), fg(text()).bold()),
                Span::raw("   "),
                Span::styled("y", fg(accent()).bold()),
                Span::styled(" allow  ", fg(muted())),
                Span::styled("n", fg(error()).bold()),
                Span::styled(" deny", fg(muted())),
            ])
        } else if let Some(row) = self.live_row() {
            Line::from(vec![Span::raw(INDENT), Span::raw(row)])
        } else if self.listening {
            let mut spans = vec![
                Span::styled(level_bars(self.frame), fg(accent())),
                Span::raw(" "),
            ];
            spans.extend(shimmer("listening", self.frame));
            spans.push(Span::styled(elapsed, fg(muted())));
            Line::from(spans)
        } else if self.busy {
            let mut spans = vec![
                Span::styled(SPINNER[self.frame % SPINNER.len()], fg(accent()).bold()),
                Span::raw(" "),
            ];
            spans.extend(shimmer(
                self.activity.as_deref().unwrap_or(self.thinking),
                self.frame,
            ));
            spans.push(Span::styled(elapsed, fg(muted())));
            Line::from(spans)
        } else if let Some((held, _)) = &self.held {
            held.clone()
        } else {
            Line::default()
        };
        f.render_widget(Paragraph::new(line), area);
    }

    /// The `/` menu: label + hint, description, and category/alias on the right.
    fn draw_menu(&self, f: &mut Frame, area: Rect, items: &[MenuItem]) {
        let selected = self.menu_selected.min(items.len() - 1);
        let rows = area.height as usize;
        let start = (selected + 1).saturating_sub(rows);
        let label_w = items.iter().map(|i| i.label.width()).max().unwrap_or(0);
        let hint_w = items
            .iter()
            .map(|i| i.hint.width())
            .max()
            .unwrap_or(0)
            .min(28);
        for (row, item) in items.iter().enumerate().skip(start).take(rows) {
            let is_sel = row == selected;
            let rect = Rect::new(area.x, area.y + (row - start) as u16, area.width, 1);
            let (bar, name_style, row_style) = if is_sel {
                ("▍ ", fg(accent()).bold(), Style::new().bg(c(surface())))
            } else {
                ("  ", fg(text()), Style::new())
            };
            let hint: String = item.hint.chars().take(28).collect();
            let left = Line::from(vec![
                Span::styled(bar, fg(accent())),
                Span::styled(format!("{:<label_w$}", item.label), name_style),
                Span::styled(format!("  {hint:<hint_w$}  "), fg(muted())),
                Span::styled(item.description.clone(), fg(subtle())),
            ]);
            let right = Line::from(Span::styled(format!("{} ", item.tag), fg(muted())));
            f.render_widget(Paragraph::new(left.clone()).style(row_style), rect);
            if left.width() + right.width() + 2 <= rect.width as usize {
                f.render_widget(Paragraph::new(right.right_aligned()).style(row_style), rect);
            }
        }
    }

    /// The input box. Its bottom border carries the status line: server
    /// state and model on the left, a context gauge on the right.
    fn draw_input(&self, f: &mut Frame, area: Rect) {
        let typing = !self.input.is_empty() && !self.busy;
        let border = if typing {
            theme::mix(dim(), accent(), 0.45)
        } else {
            dim()
        };
        let mut block = Block::new()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(fg(border));
        let inner = block.inner(area);
        // One cell of padding on each side of the text.
        let width = inner.width.saturating_sub(2).max(1) as usize;

        let text = self.input_text();
        let rows = wrap(&text, width);
        let (cur_row, cur_col) = cursor_position(&self.input[..self.cursor], width);
        // Rows shown: all of them, or a window that keeps the cursor in view.
        let visible = (inner.height as usize).max(1);
        let first = (cur_row + 1).saturating_sub(visible);
        let lines: Vec<Line> = if let Some(search) = &self.search {
            vec![self.search_line(search)]
        } else if text.is_empty() {
            vec![Line::from(vec![
                Span::raw(" "),
                Span::styled("ask fern anything", fg(muted())),
                Span::styled(" · ", fg(dim())),
                Span::styled("/", fg(subtle())),
                Span::styled(" for commands", fg(muted())),
            ])]
        } else {
            rows.iter()
                .skip(first)
                .take(visible)
                .map(|row| {
                    Line::from(vec![
                        Span::raw(" "),
                        Span::styled(row.clone(), fg(theme::text())),
                    ])
                })
                .collect()
        };

        if let Some(search) = &self.search {
            // The query sits in the top border, with the cursor after it.
            let label = " search history ";
            let query = format!("{} ", search.query);
            block = block.title_top(Line::from(vec![
                Span::styled(label, fg(muted())),
                Span::styled(query, fg(theme::text()).bold()),
            ]));
            f.render_widget(Paragraph::new(lines).block(block), area);
            let x = area.x + 1 + (label.width() + search.query.width()) as u16;
            f.set_cursor_position(Position::new(x, area.y));
            return;
        }
        // Top right: how to stop a reply, or where the cursor is in a long input.
        if self.busy {
            block = block.title_top(
                Line::from(vec![
                    Span::styled(" esc", fg(subtle())),
                    Span::styled(" to stop ", fg(muted())),
                ])
                .right_aligned(),
            );
        } else if rows.len() > visible {
            block = block.title_top(
                Line::from(Span::styled(
                    format!(" {}/{} ", cur_row + 1, rows.len()),
                    fg(muted()),
                ))
                .right_aligned(),
            );
        }
        // Hidden while the `/` menu is open, so the suggestions stand alone.
        if self.show_status() && self.menu().is_empty() {
            let left = Line::from(self.status_spans());
            let right = Line::from(self.context_gauge());
            let fits = left.width() + right.width() + 4 <= area.width as usize;
            block = block.title_bottom(left);
            if fits && !self.chat_only() {
                block = block.title_bottom(right.right_aligned());
            }
        }
        f.render_widget(Paragraph::new(lines).block(block), area);
        f.set_cursor_position(Position::new(
            inner.x + 1 + cur_col as u16,
            inner.y + (cur_row - first) as u16,
        ));
    }

    /// The current Ctrl+R match with the query highlighted, or "no match".
    fn search_line(&self, search: &Search) -> Line<'static> {
        let Some(found) = search.found.map(|i| self.history[i].replace('\n', " ")) else {
            let what = if self.history.is_empty() {
                "no history yet"
            } else {
                "no match"
            };
            return Line::from(vec![Span::raw(" "), Span::styled(what, fg(muted()))]);
        };
        let mut spans = vec![Span::raw(" ")];
        let at = (!search.query.is_empty())
            .then(|| found.to_lowercase().find(&search.query.to_lowercase()))
            .flatten()
            // Lowercasing can shift byte offsets for some scripts; only
            // highlight when the match lines up with the original.
            .filter(|&i| {
                found.is_char_boundary(i) && found.is_char_boundary(i + search.query.len())
            });
        match at {
            Some(i) => {
                let end = i + search.query.len();
                spans.push(Span::styled(found[..i].to_owned(), fg(subtle())));
                spans.push(Span::styled(found[i..end].to_owned(), fg(accent()).bold()));
                spans.push(Span::styled(found[end..].to_owned(), fg(subtle())));
            }
            None => spans.push(Span::styled(found, fg(subtle()))),
        }
        Line::from(spans)
    }

    /// `● gemma-4-E2B-it · Q8_0`, with the server state when it isn't ready.
    fn status_spans(&self) -> Vec<Span<'static>> {
        let (dot, dot_color, state) = match self.health {
            BackendHealth::Online => ("●", accent(), None),
            BackendHealth::Loading => ("◌", warn(), Some(("loading", warn()))),
            BackendHealth::Offline => ("●", error(), Some(("offline", error()))),
            BackendHealth::Unknown => ("○", muted(), None),
        };
        let mut spans = vec![
            Span::raw(" "),
            Span::styled(dot, fg(dot_color)),
            Span::styled(
                format!(" {} ", short_model_name(&self.status.model)),
                fg(muted()),
            ),
        ];
        if let Some((label, color)) = state {
            spans.push(Span::styled(format!("{label} "), fg(color)));
        }
        if self.status.speak {
            spans.push(Span::styled("♪ ", fg(accent_alt())));
            if let Some(loading) = &self.voice_loading {
                spans.push(Span::styled(format!("{loading} "), fg(warn())));
            }
        }
        spans
    }

    /// A thin gauge of the context window in use: `━━━━━━━━━━ 10%`. Turns
    /// yellow past 60% and red past 85%. Uses server-reported token counts
    /// when available, else an estimate.
    fn context_gauge(&self) -> Vec<Span<'static>> {
        let s = &self.status;
        let (used, approx) = match s.last_usage {
            Some(u) if s.history_msgs > 0 => (u.total() as usize, false),
            _ => (s.est_tokens, true),
        };
        match self.context_window {
            Some(window) if window > 0 => {
                let ratio = (used as f64 / f64::from(window)).clamp(0.0, 1.0);
                let color = match ratio {
                    r if r > 0.85 => error(),
                    r if r > 0.6 => warn(),
                    _ => accent(),
                };
                let mut filled = (ratio * GAUGE_CELLS as f64).round() as usize;
                if used > 0 {
                    filled = filled.max(1);
                }
                let label_color = if color == accent() { muted() } else { color };
                vec![
                    Span::raw(" "),
                    Span::styled("━".repeat(filled), fg(color)),
                    Span::styled("━".repeat(GAUGE_CELLS - filled), fg(dim())),
                    Span::styled(format!(" {:.0}% ", ratio * 100.0), fg(label_color)),
                ]
            }
            _ if used > 0 => {
                let tilde = if approx { "~" } else { "" };
                vec![Span::styled(format!(" {tilde}{used} tok "), fg(muted()))]
            }
            _ => Vec::new(),
        }
    }

    /// The `/config` settings editor: grouped list, description, and key hints.
    fn draw_editor(&self, f: &mut Frame, editor: &Editor) {
        let area = f.area();
        let hints: &[(&str, &str)] = if editor.editing.is_some() {
            &[("enter", "save"), ("esc", "cancel")]
        } else {
            &[
                ("↑↓", "move"),
                ("enter", "toggle"),
                ("←→", "change"),
                ("esc", "close"),
            ]
        };
        let mut hint_spans = key_hints(hints);
        hint_spans.insert(0, Span::raw(" "));
        hint_spans.push(Span::raw(" "));
        let block = Block::new()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(fg(dim()))
            .title(Line::from(vec![
                Span::styled(format!(" {FERN_MARK} "), fg(accent()).bold()),
                Span::styled("settings ", fg(text()).bold()),
            ]))
            .title_bottom(Line::from(hint_spans).right_aligned());
        let inner = block.inner(area);
        f.render_widget(block, area);
        let [filter_area, _gap, list_area, info_area] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(4),
        ])
        .areas(inner);

        let filter = Line::from(vec![
            Span::styled(" ❯ ", fg(accent()).bold()),
            if editor.filter.is_empty() {
                Span::styled("type to filter", fg(muted()))
            } else {
                Span::styled(editor.filter.clone(), fg(text()))
            },
        ]);
        f.render_widget(Paragraph::new(filter), filter_area);

        let Some(config) = self.status.config.as_deref() else {
            return;
        };
        // Build rows with category headers; remember which row holds the selection.
        let visible = editor.visible();
        let key_w = visible
            .iter()
            .map(|&i| SETTINGS[i].key.len())
            .max()
            .unwrap_or(0);
        let mut rows: Vec<Line> = Vec::new();
        let mut selected_row = 0;
        let mut category = "";
        for (pos, &i) in visible.iter().enumerate() {
            let spec = &SETTINGS[i];
            if spec.category != category {
                if !category.is_empty() {
                    rows.push(Line::default());
                }
                category = spec.category;
                rows.push(Line::from(Span::styled(
                    format!("   {}", category.to_uppercase()),
                    fg(muted()).bold(),
                )));
            }
            let is_sel = pos == editor.selected;
            if is_sel {
                selected_row = rows.len();
            }
            let value = match (&editor.editing, is_sel) {
                (Some(buf), true) => {
                    let typed: String = if spec.kind == SettingKind::Secret {
                        "•".repeat(buf.len())
                    } else {
                        buf.iter().collect()
                    };
                    vec![
                        Span::styled(typed, fg(text())),
                        Span::styled("▏", fg(accent())),
                    ]
                }
                _ => {
                    let shown = config.display_value(spec.key);
                    match (spec.kind, shown.as_str()) {
                        (SettingKind::Bool, "true") => vec![Span::styled("● on", fg(accent()))],
                        (SettingKind::Bool, _) => vec![Span::styled("○ off", fg(muted()))],
                        (_, "(unset)") => vec![Span::styled("—", fg(muted()))],
                        (SettingKind::Choice(_), _) if is_sel => vec![
                            Span::styled("‹ ", fg(muted())),
                            Span::styled(shown, fg(accent_alt())),
                            Span::styled(" ›", fg(muted())),
                        ],
                        (SettingKind::Choice(_), _) => {
                            vec![Span::styled(shown, fg(accent_alt()))]
                        }
                        _ => vec![Span::styled(shown, fg(subtle()))],
                    }
                }
            };
            let mut spans = vec![
                Span::styled(if is_sel { "▍  " } else { "   " }, fg(accent())),
                Span::styled(
                    format!("{:<key_w$}   ", spec.key),
                    if is_sel {
                        fg(text()).bold()
                    } else {
                        fg(subtle())
                    },
                ),
            ];
            spans.extend(value);
            if !spec.live {
                // Restart markers line up in a column at the right edge.
                let used: usize = spans.iter().map(Span::width).sum();
                let pad = (list_area.width as usize).saturating_sub(used + 3).max(2);
                spans.push(Span::raw(" ".repeat(pad)));
                spans.push(Span::styled("↻", fg(muted())));
            }
            let mut line = Line::from(spans);
            if is_sel {
                line = line.style(Style::new().bg(c(surface())));
            }
            rows.push(line);
        }
        if visible.is_empty() {
            rows.push(Line::from(Span::styled(
                "   no settings match",
                fg(muted()),
            )));
        }
        let height = list_area.height as usize;
        let start = (selected_row + 1).saturating_sub(height);
        let shown: Vec<Line> = rows.into_iter().skip(start).take(height).collect();
        f.render_widget(Paragraph::new(shown), list_area);

        // A rule, then the selected setting's description and the last save result.
        let mut info: Vec<Line> = vec![Line::from(Span::styled(
            "─".repeat(info_area.width as usize),
            fg(dim()),
        ))];
        if let Some(spec) = editor.current() {
            for row in wrap(spec.description, info_area.width.saturating_sub(4) as usize)
                .into_iter()
                .take(2)
            {
                info.push(Line::from(Span::styled(format!("   {row}"), fg(subtle()))));
            }
            let status = match &editor.message {
                Some((msg, true)) => Span::styled(format!("   {ERROR_MARK} {msg}"), fg(error())),
                Some((msg, false)) => Span::styled(format!("   ✓ {msg}"), fg(accent())),
                None if spec.live => Span::styled("   applies immediately", fg(muted())),
                None => Span::styled("   ↻ applies after restart", fg(muted())),
            };
            info.push(Line::from(status));
        }
        f.render_widget(Paragraph::new(info), info_area);
    }
}

/// `key label   key label …`, keys brighter than their labels.
fn key_hints(pairs: &[(&str, &str)]) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    for (i, (key, what)) in pairs.iter().enumerate() {
        if i > 0 {
            spans.push(Span::raw("   "));
        }
        spans.push(Span::styled(key.to_string(), fg(subtle()).bold()));
        spans.push(Span::styled(format!(" {what}"), fg(muted())));
    }
    spans
}

/// The `/help` table: commands grouped by category (name, arguments,
/// description), then the keys. Descriptions are cut to fit `width`.
fn help_rows(width: usize) -> Vec<Line<'static>> {
    let name_w = COMMANDS
        .iter()
        .flat_map(|c| {
            std::iter::once(c.name.len()).chain(c.subcommands.iter().map(|s| s.name.len() + 2))
        })
        .max()
        .unwrap_or(0);
    let args_w = COMMANDS
        .iter()
        .flat_map(|c| {
            std::iter::once(c.args.len()).chain(c.subcommands.iter().map(|s| s.args.len()))
        })
        .max()
        .unwrap_or(0)
        .min(28);
    let row = |name: String, name_style: Style, args: &str, desc: &str| {
        let used = INDENT.len() + name_w + 2 + args_w + 2;
        let desc: String = desc.chars().take(width.saturating_sub(used + 1)).collect();
        let args: String = args.chars().take(28).collect();
        Line::from(vec![
            Span::raw(INDENT),
            Span::styled(format!("{name:<name_w$}  "), name_style),
            Span::styled(format!("{args:<args_w$}  "), fg(muted())),
            Span::styled(desc, fg(subtle())),
        ])
    };
    let mut out = Vec::new();
    let mut category = "";
    for c in COMMANDS {
        if c.category != category {
            if !category.is_empty() {
                out.push(Line::default());
            }
            category = c.category;
            out.push(Line::from(vec![
                Span::raw(INDENT),
                Span::styled(category.to_uppercase(), fg(muted()).bold()),
            ]));
        }
        out.push(row(
            c.name.to_owned(),
            fg(theme::text()).bold(),
            c.args,
            c.description,
        ));
        for s in c.subcommands {
            out.push(row(
                format!("  {}", s.name),
                fg(theme::text()),
                s.args,
                s.description,
            ));
        }
    }
    out.push(Line::default());
    out.push(Line::from(vec![
        Span::raw(INDENT),
        Span::styled("KEYS", fg(muted()).bold()),
    ]));
    for keys in [
        &[
            ("enter", "send"),
            ("shift+enter", "new line"),
            ("tab", "complete"),
        ][..],
        &[
            ("↑↓", "history"),
            ("ctrl+r", "search history"),
            ("esc", "stop / clear"),
        ][..],
        &[("ctrl+c", "stop / clear / quit"), ("ctrl+u", "clear line")][..],
    ] {
        let mut spans = vec![Span::raw(INDENT)];
        spans.extend(key_hints(keys));
        out.push(Line::from(spans));
    }
    out
}

/// A URL (or the part of one that fits) on one wrapped row: byte range
/// `start..end` of the row's text, which starts at display column `col`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Link {
    start: usize,
    end: usize,
    col: usize,
    url: String,
}

/// The `http(s)://` URLs in `text`, in order, minus trailing punctuation.
fn find_urls(text: &str) -> Vec<String> {
    text.split_whitespace()
        .filter_map(|word| {
            let at = word.find("https://").or_else(|| word.find("http://"))?;
            let url =
                word[at..].trim_end_matches(['.', ',', ')', ']', '!', '?', ';', ':', '"', '\'']);
            (url.is_ascii() && url.len() > "https://".len()).then(|| url.to_owned())
        })
        .collect()
}

/// For each of `rows` (the wrapped `text`), the links on it. A URL longer
/// than a row continues at the start of the next one(s).
fn row_links(rows: &[String], text: &str) -> Vec<Vec<Link>> {
    let mut urls = find_urls(text).into_iter();
    let mut next = urls.next();
    // A URL cut off at the end of the previous row, and how much was placed.
    let mut open: Option<(String, usize)> = None;
    let link = |row: &str, start: usize, end: usize, url: &str| Link {
        start,
        end,
        col: row[..start].width(),
        url: url.to_owned(),
    };
    rows.iter()
        .map(|row| {
            let mut out = Vec::new();
            let mut pos = 0;
            if let Some((url, placed)) = open.take() {
                let rest = &url[placed..];
                if row.starts_with(rest) {
                    out.push(link(row, 0, rest.len(), &url));
                    pos = rest.len();
                } else if !row.is_empty() && rest.starts_with(row.as_str()) {
                    out.push(link(row, 0, row.len(), &url));
                    open = Some((url.clone(), placed + row.len()));
                    return out;
                }
            }
            while let Some(url) = next.clone() {
                let head = &url[..url.len().min(8)];
                let Some(at) = row[pos..].find(head).map(|i| i + pos) else {
                    break;
                };
                let tail = &row[at..];
                if tail.starts_with(&url) {
                    out.push(link(row, at, at + url.len(), &url));
                    pos = at + url.len();
                    next = urls.next();
                } else if url.starts_with(tail) {
                    out.push(link(row, at, row.len(), &url));
                    open = Some((url, tail.len()));
                    next = urls.next();
                    break;
                } else {
                    break;
                }
            }
            out
        })
        .collect()
}

/// Wraps each link's cells on buffer row `y` in an OSC 8 hyperlink, so
/// terminals that support it open the URL on click. Each cell carries the
/// full link, so a URL wrapped across rows stays clickable everywhere; the
/// forced width keeps ratatui from counting the escape bytes as columns.
fn hyperlink_cells(buf: &mut ratatui::buffer::Buffer, y: u16, links: &[Link]) {
    use ratatui::buffer::CellDiffOption;
    let area = buf.area;
    let one = std::num::NonZeroU16::MIN;
    for link in links {
        let x0 = area.x as usize + INDENT.len() + link.col;
        for x in x0..x0 + (link.end - link.start) {
            if x >= (area.x + area.width) as usize {
                break;
            }
            let cell = &mut buf[(x as u16, area.y + y)];
            let symbol = format!("\x1b]8;;{}\x1b\\{}\x1b]8;;\x1b\\", link.url, cell.symbol());
            cell.set_symbol(&symbol);
            cell.set_diff_option(CellDiffOption::ForcedWidth(one));
        }
    }
}

/// `text` with a soft highlight sweeping across it, one cell per frame.
fn shimmer(text: &str, frame: usize) -> Vec<Span<'static>> {
    let chars: Vec<char> = text.chars().collect();
    let period = chars.len() + 10;
    let head = (frame % period) as f32 - 3.0;
    chars
        .iter()
        .enumerate()
        .map(|(i, ch)| {
            let glow = (1.0 - (i as f32 - head).abs() / 3.0).clamp(0.0, 1.0);
            Span::styled(ch.to_string(), fg(theme::mix(muted(), theme::text(), glow)))
        })
        .collect()
}

/// A small animated level meter for the listening indicator.
fn level_bars(frame: usize) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    (0..5)
        .map(|i| {
            let phase = frame as f32 * 0.7 + i as f32 * 1.3;
            BARS[((phase.sin() * 0.5 + 0.5) * 7.0).round() as usize]
        })
        .collect()
}

/// `"ggml-org/gemma-4-E2B-it-GGUF:Q8_0"` -> `"gemma-4-E2B-it · Q8_0"`.
pub fn short_model_name(model: &str) -> String {
    let name = model.rsplit('/').next().unwrap_or(model);
    let (base, quant) = match name.split_once(':') {
        Some((b, q)) => (b, Some(q)),
        None => (name, None),
    };
    let base = base.trim_end_matches("-GGUF").trim_end_matches("-gguf");
    match quant {
        Some(q) => format!("{base} · {q}"),
        None if base.is_empty() => "model".to_owned(),
        None => base.to_owned(),
    }
}

/// What a reply was based on: one branch per tool call (the tool, what it
/// did, and whether it failed), then the time it took and, for LLM replies,
/// tokens as reported by the server and how fast the reply was generated
/// (after its first token, so prompt processing doesn't count):
///
/// ```text
/// ├─ calendar
/// │  ╰─ delete "piano"
/// ╰─ 1.2s · 412 tok · 78 tok/s
/// ```
///
/// Replies without tools get just the last line.
fn describe_turn(m: &TurnMetrics) -> String {
    // Each tool is its own item, with what it did listed under it.
    let mut items: Vec<(String, Vec<String>)> = m
        .tool_uses
        .iter()
        .map(|u| {
            let mut details = Vec::new();
            if !u.detail.is_empty() {
                details.push(u.detail.clone());
            }
            if u.failed {
                details.push("failed".to_owned());
            }
            (u.tool.clone(), details)
        })
        .collect();
    // Older callers fill in only the tool names.
    if items.is_empty() {
        items = m
            .tools_invoked
            .iter()
            .map(|t| (t.clone(), Vec::new()))
            .collect();
    }
    let mut parts: Vec<String> = vec![format_ms(m.total_ms)];
    if let Some(usage) = m.usage {
        parts.push(format!("{} tok", usage.total()));
        if let Some(rate) = tokens_per_second(m, usage.completion_tokens) {
            parts.push(format!("{rate:.0} tok/s"));
        }
    }
    let summary = parts.join(" · ");
    if items.is_empty() {
        return summary;
    }
    let mut lines = Vec::new();
    for (tool, details) in items {
        lines.push(format!("├─ {tool}"));
        let last = details.len().saturating_sub(1);
        for (i, d) in details.iter().enumerate() {
            let branch = if i == last { "╰─" } else { "├─" };
            lines.push(format!("│  {branch} {d}"));
        }
    }
    lines.push(format!("╰─ {summary}"));
    lines.join("\n")
}

/// Generation speed: tokens after the first, over the time from the first
/// token to the last. `None` when there's too little to measure.
fn tokens_per_second(m: &TurnMetrics, completion_tokens: u32) -> Option<f64> {
    let gen_ms = m.llm_total_ms?.checked_sub(m.llm_ttft_ms?)?;
    (completion_tokens > 1 && gen_ms > 0)
        .then(|| f64::from(completion_tokens - 1) * 1000.0 / gen_ms as f64)
}

fn format_ms(ms: u64) -> String {
    if ms < 1000 {
        format!("{ms}ms")
    } else {
        format!("{:.1}s", ms as f64 / 1000.0)
    }
}

/// Wraps `text` to `width` display columns, breaking at spaces when possible
/// and honoring explicit newlines. Always returns at least one line.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut out = Vec::new();
    for para in text.split('\n') {
        let mut line = String::new();
        let mut line_w = 0;
        for word in para.split_inclusive(' ') {
            let word_w = word.width();
            if line_w + word_w.saturating_sub(usize::from(word.ends_with(' '))) > width
                && !line.is_empty()
            {
                out.push(std::mem::take(&mut line).trim_end().to_owned());
                line_w = 0;
            }
            if word.trim_end().width() > width {
                // Hard-break words longer than the line.
                for c in word.chars() {
                    let cw = c.width().unwrap_or(0);
                    if line_w + cw > width {
                        out.push(std::mem::take(&mut line));
                        line_w = 0;
                    }
                    line.push(c);
                    line_w += cw;
                }
            } else {
                line.push_str(word);
                line_w += word_w;
            }
        }
        out.push(line.trim_end().to_owned());
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

/// Row/column of the cursor after typing `before`, using the same rules as [`wrap`].
fn cursor_position(before: &[char], width: usize) -> (usize, usize) {
    let text: String = before.iter().collect();
    let rows = wrap(&text, width);
    let row = rows.len() - 1;
    let mut col = rows[row].width();
    // `wrap` trims trailing spaces; the cursor still sits after them.
    let trailing = text.chars().rev().take_while(|c| *c == ' ').count();
    if !text.ends_with('\n') {
        col += trailing;
    }
    (row, col.min(width))
}

#[cfg(test)]
mod tests {
    use ratatui::backend::TestBackend;

    use super::*;

    fn screen(app: &App, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let buf = terminal.backend().buffer();
        (0..height)
            .map(|y| {
                (0..width)
                    .map(|x| buf[(x, y)].symbol().to_owned())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn transcript(app: &App) -> String {
        app.pending
            .iter()
            .map(|line| {
                line.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn sample_app() -> App {
        let mut app = App::new();
        app.width = 120;
        app.height = 40;
        app.status = Status {
            model: "ggml-org/gemma-4-E2B-it-GGUF:Q8_0".into(),
            history_msgs: 2,
            est_tokens: 40,
            last_usage: Some(TokenUsage {
                prompt_tokens: 380,
                completion_tokens: 32,
            }),
            speak: false,
            memory_keys: vec!["city".into(), "coffee".into()],
            config: Some(Box::new(FernConfig::default())),
        };
        app.health = BackendHealth::Online;
        app.context_window = Some(4096);
        app
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    /// Sends a key through the same routing as a real key press.
    fn press(
        app: &mut App,
        event: KeyEvent,
        cmds: &UnboundedSender<Cmd>,
        cancel: &UnboundedSender<()>,
    ) {
        app.on_input(Event::Key(event), cmds, cancel);
    }

    #[test]
    fn a_resize_rewraps_the_whole_transcript_at_the_new_width() {
        let mut app = sample_app();
        app.width = 80;
        app.block(
            Who::User,
            "add piano practice at 8 pm tomorrow to my work calendar please",
        );
        app.busy = true;
        app.stream("added 'piano practice' on Work, Mon Dec 14, 8:00-9:00 PM. ");
        app.on_event(Ev::TurnDone(Some(TurnMetrics::default())));
        app.stream("a second reply that is still streaming in right now and is long");
        app.pending.clear();

        // Narrow the window: every message is re-wrapped, nothing is lost.
        app.width = 30;
        app.relayout();
        let text: Vec<String> = app.pending.iter().map(ToString::to_string).collect();
        let width = app.body_width() + INDENT.len();
        assert!(
            text.iter().all(|l| l.trim_end().chars().count() <= width),
            "{text:#?}"
        );
        let joined = text.join(" ");
        for expected in [USER_MARK, "piano practice", "8:00-9:00", "still streaming"] {
            assert!(joined.contains(expected), "{expected:?} missing: {text:#?}");
        }
        // Blank lines only between messages, never doubled or trailing.
        assert!(
            !text
                .windows(2)
                .any(|w| w[0].trim().is_empty() && w[1].trim().is_empty())
        );
        // The streaming reply keeps going from where the reprint left off.
        let flushed = app.reply.as_ref().unwrap().flushed;
        app.stream(" and more");
        assert!(app.reply.as_ref().unwrap().flushed >= flushed);
    }

    #[test]
    fn only_width_changes_rebuild_and_only_a_transcript_is_purged() {
        use ResizeAction::{Reanchor, Rebuild};
        // Height-only changes, either way, never purge.
        assert_eq!(resize_action((80, 24), (80, 40), false, true), Reanchor);
        assert_eq!(resize_action((80, 24), (80, 10), false, true), Reanchor);
        // A drag that wobbled the height and came back still re-anchors.
        assert_eq!(resize_action((80, 24), (80, 24), false, true), Reanchor);
        // Width changes rebuild, purging only what Fern printed would be duplicated.
        assert_eq!(
            resize_action((80, 24), (100, 24), false, true),
            Rebuild { purge: true }
        );
        assert_eq!(
            resize_action((80, 24), (60, 30), false, false),
            Rebuild { purge: false }
        );
        // The width moved mid-drag (the terminal may have reflowed) but came back.
        assert_eq!(
            resize_action((80, 24), (80, 30), true, true),
            Rebuild { purge: true }
        );
    }

    /// Rows of a test terminal: its scrollback, then its screen.
    fn rows(terminal: &Terminal<TestBackend>) -> (Vec<String>, Vec<String>) {
        let dump = |buf: &ratatui::buffer::Buffer| -> Vec<String> {
            (0..buf.area.height)
                .map(|y| {
                    (0..buf.area.width)
                        .map(|x| buf[(x, y)].symbol().to_owned())
                        .collect::<String>()
                        .trim_end()
                        .to_owned()
                })
                .collect()
        };
        let backend = terminal.backend();
        (dump(backend.scrollback()), dump(backend.buffer()))
    }

    /// An app with `messages` one-line messages printed above an inline viewport.
    fn printed(width: u16, height: u16, messages: usize) -> (App, Terminal<TestBackend>) {
        let mut app = sample_app();
        (app.width, app.height) = (width, height);
        let mut terminal = Terminal::with_options(
            TestBackend::new(width, height),
            TerminalOptions {
                viewport: Viewport::Inline(app.viewport_height()),
            },
        )
        .unwrap();
        for i in 0..messages {
            app.block(Who::User, &format!("message {i}"));
        }
        app.flush_pending(&mut terminal).unwrap();
        app.draw_frame(&mut terminal).unwrap();
        (app, terminal)
    }

    /// Checks that every message appears exactly once (scrollback or screen),
    /// that the input box sits one blank row below the last one, and that
    /// nothing but the pinned area follows it.
    fn assert_anchored(terminal: &Terminal<TestBackend>, messages: usize) {
        let (scrollback, screen) = rows(terminal);
        let all: Vec<&String> = scrollback.iter().chain(&screen).collect();
        for i in 0..messages {
            let wanted = format!("{USER_MARK} message {i}");
            let count = all.iter().filter(|r| r.as_str() == wanted).count();
            assert_eq!(
                count, 1,
                "{wanted:?} x{count}:\n{scrollback:#?}\n{screen:#?}"
            );
        }
        let last = screen
            .iter()
            .rposition(|r| r.contains(&format!("message {}", messages - 1)))
            .expect("last message on screen");
        let boxes: Vec<usize> = (0..screen.len())
            .filter(|&y| screen[y].starts_with('╭'))
            .collect();
        assert_eq!(boxes, vec![last + 2], "{screen:#?}");
        assert!(screen[last + 1].is_empty(), "{screen:#?}");
        assert!(screen[last + 4].starts_with('╰'), "{screen:#?}");
        // The status line is the box's bottom border; nothing follows it.
        assert!(screen[last + 4].contains("gemma"), "{screen:#?}");
        assert!(
            screen[last + 5..].iter().all(String::is_empty),
            "{screen:#?}"
        );
    }

    #[test]
    fn taller_window_keeps_the_input_below_the_transcript() {
        let (mut app, mut terminal) = printed(60, 20, 4);
        assert_anchored(&terminal, 4);
        terminal.backend_mut().resize(60, 30);
        app.height = 30;
        reanchor(&mut terminal).unwrap();
        app.draw_frame(&mut terminal).unwrap();
        assert_anchored(&terminal, 4);
        assert!(
            terminal
                .backend()
                .scrollback()
                .content
                .iter()
                .all(|c| c.symbol() == " ")
        );
    }

    #[test]
    fn shorter_window_scrolls_the_transcript_up_without_fragments() {
        // The viewport sits mid-screen; shrinking cuts off its bottom rows.
        let (mut app, mut terminal) = printed(60, 20, 4);
        let top = terminal.get_frame().area().y;
        terminal.backend_mut().resize(60, top + 4);
        app.height = top + 4;
        reanchor(&mut terminal).unwrap();
        app.draw_frame(&mut terminal).unwrap();
        assert_anchored(&terminal, 4);
        let (scrollback, _) = rows(&terminal);
        assert!(
            scrollback
                .iter()
                .all(|r| !r.contains('╭') && !r.contains('│')),
            "no box pieces in scrollback: {scrollback:#?}"
        );
    }

    #[test]
    fn the_editor_parks_the_cursor_in_the_viewport() {
        let (mut app, mut terminal) = printed(60, 30, 2);
        app.editor = Some(Editor::default());
        app.draw_frame(&mut terminal).unwrap();
        // A line printed while the editor is open moves the real cursor above
        // the viewport; the next frame must bring it back.
        app.pending.push(Line::from("note"));
        app.flush_pending(&mut terminal).unwrap();
        app.draw_frame(&mut terminal).unwrap();
        let top = terminal.get_frame().area().as_position();
        terminal.backend_mut().assert_cursor_position(top);
    }

    #[test]
    fn shell_commands_are_approved_in_the_input_area() {
        let mut app = sample_app();
        let (cmds, _cmd_rx) = mpsc::unbounded_channel();
        let (cancel, _cancel_rx) = mpsc::unbounded_channel();
        app.busy = true;

        let (reply, answer) = std::sync::mpsc::channel();
        app.on_event(Ev::Confirm("git pull".to_owned(), reply));
        let text = screen(&app, 100, CHAT_HEIGHT);
        assert!(text.contains("run git pull"), "{text}");
        assert!(text.contains("y allow  n deny"), "{text}");
        // Other keys are ignored while waiting.
        press(
            &mut app,
            KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE),
            &cmds,
            &cancel,
        );
        assert!(app.confirm.is_some());
        press(
            &mut app,
            KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE),
            &cmds,
            &cancel,
        );
        assert!(answer.recv().unwrap());
        assert!(app.confirm.is_none());
        assert!(app.input.is_empty(), "the y isn't typed into the input");

        let (reply, answer) = std::sync::mpsc::channel();
        app.on_event(Ev::Confirm("rm notes.txt".to_owned(), reply));
        press(
            &mut app,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmds,
            &cancel,
        );
        assert!(!answer.recv().unwrap(), "enter declines");
    }

    #[test]
    fn chat_only_hides_the_status_bar_and_reply_timings() {
        let mut app = sample_app();
        app.status.config = Some(Box::new(FernConfig {
            chat_only: true,
            ..FernConfig::default()
        }));
        app.health = BackendHealth::Online;
        assert_eq!(app.viewport_height(), IDLE_HEIGHT);
        let text = screen(&app, 120, IDLE_HEIGHT);
        assert!(text.contains("ask fern anything"), "{text}");
        for hidden in ["gemma", "%", "━"] {
            assert!(!text.contains(hidden), "{hidden:?} shown:\n{text}");
        }

        app.busy = true;
        app.stream("hi there");
        app.on_event(Ev::TurnDone(Some(TurnMetrics::default())));
        let printed: String = app.pending.iter().map(|l| l.to_string() + "\n").collect();
        assert!(printed.contains("hi there"), "{printed}");
        assert!(
            !printed.contains("instant") && !printed.contains("ms"),
            "{printed}"
        );

        // Server trouble still shows.
        app.health = BackendHealth::Offline;
        assert_eq!(app.viewport_height(), IDLE_HEIGHT);
        assert!(screen(&app, 120, IDLE_HEIGHT).contains("offline"));
    }

    #[test]
    fn voice_loading_progress_shows_in_the_status_bar() {
        let mut app = sample_app();
        app.health = BackendHealth::Online;
        app.status.speak = true;
        app.on_event(Ev::VoiceLoading(Some("warming up voice 4s".to_owned())));
        assert!(screen(&app, 120, IDLE_HEIGHT).contains("♪ warming up voice 4s"));
        // Shown in chat-only mode too, until it's done.
        app.status.config = Some(Box::new(FernConfig {
            chat_only: true,
            ..FernConfig::default()
        }));
        assert!(screen(&app, 120, IDLE_HEIGHT).contains("warming up voice 4s"));
        app.on_event(Ev::VoiceLoading(None));
        assert!(!screen(&app, 120, IDLE_HEIGHT).contains("voice"));
    }

    #[test]
    fn pinned_area_is_minimal() {
        let app = sample_app();
        assert_eq!(app.viewport_height(), IDLE_HEIGHT);
        let text = screen(&app, 120, IDLE_HEIGHT);
        let rows: Vec<&str> = text.lines().collect();
        // The live row (empty: nothing printed yet), then the gap.
        assert!(
            rows[0].trim().is_empty() && rows[1].trim().is_empty(),
            "blank rows above the input:\n{text}"
        );
        assert!(rows[2].contains('╭'), "{text}");
        assert!(
            rows[4].starts_with('╰'),
            "status sits in the border:\n{text}"
        );
        for expected in [
            "│ ask fern anything · / for commands",
            "● gemma-4-E2B-it · Q8_0",
            "━━━━━━━━━━ 10%",
        ] {
            assert!(text.contains(expected), "missing {expected:?} in:\n{text}");
        }
        for unexpected in [
            "needle",
            "toolsets",
            "memories",
            "zero-llm",
            "fern is ready",
        ] {
            assert!(
                !text.contains(unexpected),
                "found {unexpected:?} in:\n{text}"
            );
        }
    }

    #[test]
    fn streaming_text_has_a_gap_above_the_input() {
        let mut app = sample_app();
        app.busy = true;
        app.on_event(Ev::Delta("hello there".into()));
        let text = screen(&app, 120, CHAT_HEIGHT);
        let rows: Vec<&str> = text.lines().collect();
        assert!(rows[0].contains("hello there"), "{text}");
        assert!(
            rows[1].trim().is_empty(),
            "spacer row must be blank:\n{text}"
        );
        assert!(rows[2].contains('╭'), "{text}");
    }

    #[test]
    fn transcript_goes_to_scrollback_with_labels() {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut app = sample_app();
        assert!(app.pending.is_empty(), "no startup banner");

        app.set_input("12cm+34m");
        app.submit(&cmd_tx);
        assert!(matches!(cmd_rx.try_recv(), Ok(Cmd::Prompt(p)) if p == "12cm+34m"));
        app.on_event(Ev::Delta("that's ".into()));
        app.on_event(Ev::Delta("3412 cm".into()));
        app.on_event(Ev::TurnDone(Some(TurnMetrics {
            total_ms: 1,
            tool_ms: 1,
            tools_invoked: vec!["calculator".into()],
            ..TurnMetrics::default()
        })));
        app.on_event(Ev::Notice(vec!["unknown or incomplete command: /x".into()]));

        assert_eq!(
            transcript(&app),
            "❯ 12cm+34m\n\n  that's 3412 cm\n  ├─ calculator\n  ╰─ 1ms\n\n· unknown or incomplete command: /x"
        );
    }

    #[test]
    fn replies_with_a_list_after_a_blank_line_show_it_all() {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = sample_app();
        app.set_input("can you give me my calendar");
        app.submit(&cmd_tx);
        for piece in [
            "here's what i see:",
            "\n\n",
            "dec 17: pilates 6:30",
            "\n",
            "dec 18: dentist 3:00",
        ] {
            app.on_event(Ev::Delta(piece.into()));
        }
        app.on_event(Ev::TurnDone(Some(TurnMetrics {
            total_ms: 1,
            ..TurnMetrics::default()
        })));
        let shown = transcript(&app);
        assert!(shown.contains("dec 17: pilates"), "{shown}");
        assert!(shown.contains("dec 18: dentist"), "{shown}");
    }

    #[test]
    fn finished_replies_leave_exactly_one_blank_line() {
        let mut app = sample_app();
        app.busy = true;
        app.on_event(Ev::Delta("hey".into()));
        assert_eq!(
            app.viewport_height(),
            CHAT_HEIGHT,
            "live row while streaming"
        );
        app.on_event(Ev::TurnDone(None));
        assert_eq!(
            app.viewport_height(),
            IDLE_HEIGHT,
            "live row gone when done"
        );
        assert!(
            !transcript(&app).ends_with('\n'),
            "no trailing blank after the reply: {:?}",
            transcript(&app)
        );
    }

    #[test]
    fn long_replies_stream_row_by_row() {
        let mut app = App::new();
        app.width = 23; // body width 20
        app.busy = true;
        app.on_event(Ev::Delta("one two three four ".into()));
        assert_eq!(transcript(&app), "");
        app.on_event(Ev::Delta("five six seven eight nine".into()));
        assert_eq!(
            transcript(&app),
            "  one two three four\n  five six seven eight"
        );
        assert_eq!(app.live_row().as_deref(), Some("nine"));
        app.on_event(Ev::TurnDone(None));
        assert_eq!(
            transcript(&app),
            "  one two three four\n  five six seven eight\n  nine"
        );
    }

    #[test]
    fn slash_menu_lists_commands_subcommands_and_keys() {
        let status = sample_app().status;
        let labels = |input: &str| -> Vec<String> {
            menu_items(input, &status)
                .into_iter()
                .map(|i| i.label)
                .collect()
        };
        assert_eq!(labels("/").len(), COMMANDS.len());
        // "/stats" matches through its alias "/metrics", after the name match.
        assert_eq!(labels("/me"), vec!["/memory", "/stats"]);
        assert_eq!(labels("/sta")[0], "/stats");
        // Aliases and descriptions match too.
        assert_eq!(labels("/quit"), vec!["/exit"]);
        assert!(labels("/settings")[0] == "/config");
        assert_eq!(labels("/memory s"), vec!["/memory set", "/memory stale"]);
        assert_eq!(labels("/config "), vec!["/config", "/config set"]);
        assert_eq!(labels("/memory delete c"), vec!["city", "coffee"]);
        assert_eq!(
            labels("/config set emo"),
            vec!["emoji", "memory_autosave", "memory_path"]
        );
        let emoji = &menu_items("/config set emo", &status)[0];
        assert_eq!(emoji.hint, "mirror");
        assert_eq!(emoji.insert, "/config set emoji ");
        assert!(labels("/memory set city Springfield").is_empty());
        assert!(labels("hello").is_empty());
    }

    #[test]
    fn menu_keys_navigate_complete_and_run() {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let (cancel_tx, _cancel_rx) = mpsc::unbounded_channel();
        let mut app = sample_app();

        for c in "/me".chars() {
            app.on_key(key(KeyCode::Char(c)), &cmd_tx, &cancel_tx);
        }
        assert_eq!(app.viewport_height(), 2 + 7);
        let text = screen(&app, 120, app.viewport_height());
        // Input box first, then the suggestions, then the key hints.
        let row_of = |needle: &str| text.lines().position(|l| l.contains(needle)).unwrap();
        assert!(row_of("│ /me") < row_of("▍ /memory"), "{text}");
        assert!(row_of("▍ /memory") < row_of("tab complete"), "{text}");
        assert!(
            !text.contains("gemma"),
            "no status bar while suggesting:\n{text}"
        );
        assert!(
            text.contains("/memory") && text.contains("list saved memories"),
            "{text}"
        );
        assert!(text.contains("memory · /memories"), "{text}");
        assert!(text.contains("tab complete"), "{text}");

        // Tab fills the command; the menu moves on to its subcommands.
        app.on_key(key(KeyCode::Tab), &cmd_tx, &cancel_tx);
        assert_eq!(app.input_text(), "/memory ");
        // The bare command comes first, then its 6 subcommands.
        assert_eq!(app.menu().len(), 7);
        assert_eq!(app.menu()[0].label, "/memory");
        app.on_key(key(KeyCode::Down), &cmd_tx, &cancel_tx);
        app.on_key(key(KeyCode::Down), &cmd_tx, &cancel_tx);
        app.on_key(key(KeyCode::Enter), &cmd_tx, &cancel_tx);
        // "set" needs arguments, so Enter fills instead of running.
        assert_eq!(app.input_text(), "/memory set ");
        assert!(cmd_rx.try_recv().is_err());

        // Runnable entries run on Enter.
        app.set_input("/sta");
        app.on_key(key(KeyCode::Enter), &cmd_tx, &cancel_tx);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(Cmd::Slash(SlashCommand::Stats))
        ));
        app.on_event(Ev::Notice(vec!["ok".into()]));

        // Esc closes the menu; arrows go back to input history.
        app.set_input("/");
        app.on_key(key(KeyCode::Esc), &cmd_tx, &cancel_tx);
        assert!(app.menu().is_empty());
        assert_eq!(app.viewport_height(), IDLE_HEIGHT);
    }

    #[test]
    fn config_opens_an_editor_that_saves_changes() {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let (cancel_tx, _cancel_rx) = mpsc::unbounded_channel();
        let mut app = sample_app();
        app.set_input("/config");
        app.submit(&cmd_tx);
        assert!(app.editor.is_some());
        assert!(cmd_rx.try_recv().is_err(), "the editor opens locally");
        assert_eq!(app.viewport_height(), EDITOR_MAX_HEIGHT);

        let text = screen(&app, 120, app.viewport_height());
        for expected in [
            "settings",
            "conversation",
            "conversational_replies",
            "on",
            "emoji",
            "mirror",
            "↻",
        ] {
            assert!(text.contains(expected), "missing {expected:?} in:\n{text}");
        }

        // Enter toggles a bool.
        press(&mut app, key(KeyCode::Enter), &cmd_tx, &cancel_tx);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(Cmd::Slash(SlashCommand::ConfigSet { key, value })) if key == "conversational_replies" && value == "false"
        ));
        // Right cycles a choice (emoji is two rows down, after conversational_tools).
        press(&mut app, key(KeyCode::Down), &cmd_tx, &cancel_tx);
        press(&mut app, key(KeyCode::Down), &cmd_tx, &cancel_tx);
        press(&mut app, key(KeyCode::Right), &cmd_tx, &cancel_tx);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(Cmd::Slash(SlashCommand::ConfigSet { key, value })) if key == "emoji" && value == "never"
        ));
        // Typing filters; Enter edits text values inline.
        for c in "model".chars() {
            press(&mut app, key(KeyCode::Char(c)), &cmd_tx, &cancel_tx);
        }
        assert_eq!(app.editor.as_ref().unwrap().current().unwrap().key, "model");
        press(&mut app, key(KeyCode::Enter), &cmd_tx, &cancel_tx);
        press(
            &mut app,
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
            &cmd_tx,
            &cancel_tx,
        );
        for c in "gemma:Q4_0".chars() {
            press(&mut app, key(KeyCode::Char(c)), &cmd_tx, &cancel_tx);
        }
        press(&mut app, key(KeyCode::Enter), &cmd_tx, &cancel_tx);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(Cmd::Slash(SlashCommand::ConfigSet { key, value })) if key == "model" && value == "gemma:Q4_0"
        ));
        // Results show inside the editor, not in the transcript.
        app.on_event(Ev::Notice(vec![
            "model = gemma:Q4_0 (restart fern to apply)".into(),
        ]));
        assert!(app.pending.is_empty());
        // Esc clears the filter, then closes.
        press(&mut app, key(KeyCode::Esc), &cmd_tx, &cancel_tx);
        press(&mut app, key(KeyCode::Esc), &cmd_tx, &cancel_tx);
        assert!(app.editor.is_none());
        assert_eq!(app.viewport_height(), IDLE_HEIGHT);
    }

    #[test]
    fn wrapping_and_names() {
        assert_eq!(wrap("hello world", 5), vec!["hello", "world"]);
        assert_eq!(wrap("a\nb", 10), vec!["a", "b"]);
        assert_eq!(wrap("abcdefgh", 3), vec!["abc", "def", "gh"]);
        assert_eq!(wrap("", 10), vec![""]);
        assert_eq!(
            cursor_position(&"hello ".chars().collect::<Vec<_>>(), 20),
            (0, 6)
        );
        assert_eq!(
            short_model_name("ggml-org/gemma-4-E2B-it-GGUF:Q4_0"),
            "gemma-4-E2B-it · Q4_0"
        );
        assert_eq!(short_model_name("gpt-4o-mini"), "gpt-4o-mini");
    }

    #[test]
    fn light_and_dark_palettes_differ_and_switch() {
        theme::set_mode(theme::ThemeMode::Light);
        assert_eq!(*theme::palette(), theme::LIGHT);
        theme::set_mode(theme::ThemeMode::Dark);
        assert_eq!(*theme::palette(), theme::DARK);
        assert_ne!(theme::LIGHT.text, theme::DARK.text);
    }

    #[test]
    fn the_input_box_grows_with_its_text_up_to_a_limit() {
        let mut app = sample_app();
        app.width = 40; // 36 columns of text
        assert_eq!(app.viewport_height(), IDLE_HEIGHT);
        app.set_input("one\ntwo\nthree");
        assert_eq!(app.input_rows(), 3);
        assert_eq!(app.viewport_height(), IDLE_HEIGHT + 2);
        let text = screen(&app, 40, app.viewport_height());
        for word in ["one", "two", "three"] {
            assert!(text.contains(word), "{text}");
        }
        app.set_input(&"word ".repeat(80));
        assert_eq!(app.input_rows(), INPUT_MAX_ROWS);
        let text = screen(&app, 40, app.viewport_height());
        // The cursor's row (the last) is in view, with a position marker.
        assert!(text.contains("/12 "), "{text}");
    }

    #[test]
    fn urls_are_found_across_wrapped_rows() {
        let text = "see https://example.com/a/very/long/path/to/a/page, ok";
        let rows = wrap(text, 16);
        let links = row_links(&rows, text);
        let url = "https://example.com/a/very/long/path/to/a/page";
        // Every piece of the URL is linked, and nothing else is.
        let linked: String = rows
            .iter()
            .zip(&links)
            .flat_map(|(row, ls)| ls.iter().map(move |l| row[l.start..l.end].to_owned()))
            .collect();
        assert_eq!(linked, url);
        assert!(links.iter().flatten().all(|l| l.url == url));
        assert_eq!(
            find_urls("go to http://a.io. or https://b.dev/x)"),
            vec!["http://a.io", "https://b.dev/x"]
        );
    }

    #[test]
    fn links_become_osc8_hyperlinks_in_scrollback() {
        let (mut app, mut terminal) = printed(60, 20, 0);
        app.block(Who::Fern, "docs at https://fern.dev/start now");
        // A later message moves it out of the live row into scrollback.
        app.block(Who::User, "thanks");
        app.flush_pending(&mut terminal).unwrap();
        let backend = terminal.backend();
        let cells: Vec<String> = backend
            .buffer()
            .content
            .iter()
            .chain(&backend.scrollback().content)
            .map(|c| c.symbol().to_owned())
            .collect();
        let linked = cells
            .iter()
            .filter(|s| s.starts_with("\x1b]8;;https://fern.dev/start\x1b\\"))
            .count();
        assert_eq!(linked, "https://fern.dev/start".len());
    }

    #[test]
    fn history_persists_and_ctrl_r_searches_it() {
        let (cmds, _rx) = mpsc::unbounded_channel();
        let (cancel, _crx) = mpsc::unbounded_channel();
        let path = std::env::temp_dir().join(format!("fern-history-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let mut app = sample_app();
        app.load_history(path.clone());
        for text in ["add piano at 6", "what's the weather", "line one\nline two"] {
            app.set_input(text);
            app.submit(&cmds);
            app.busy = false;
        }

        // A new session sees the same history.
        let mut app = sample_app();
        app.load_history(path.clone());
        assert_eq!(
            app.history,
            vec!["add piano at 6", "what's the weather", "line one\nline two"]
        );

        press(
            &mut app,
            KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL),
            &cmds,
            &cancel,
        );
        for c in "pia".chars() {
            press(&mut app, key(KeyCode::Char(c)), &cmds, &cancel);
        }
        let text = screen(&app, 80, app.viewport_height());
        assert!(text.contains("search history pia"), "{text}");
        assert!(text.contains("add piano at 6"), "{text}");
        press(&mut app, key(KeyCode::Enter), &cmds, &cancel);
        assert!(app.search.is_none());
        assert_eq!(app.input_text(), "add piano at 6");

        // Esc restores what was typed before searching.
        app.set_input("draft");
        press(
            &mut app,
            KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL),
            &cmds,
            &cancel,
        );
        press(&mut app, key(KeyCode::Char('z')), &cmds, &cancel);
        assert!(screen(&app, 80, app.viewport_height()).contains("no match"));
        press(&mut app, key(KeyCode::Esc), &cmds, &cancel);
        assert_eq!(app.input_text(), "draft");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn smooth_streaming_reveals_bursts_gradually_and_finishes_in_order() {
        let mut app = sample_app();
        app.smooth = true;
        app.busy = true;
        app.on_event(Ev::Delta("a burst of text that arrived all at once".into()));
        app.on_event(Ev::TurnDone(None));
        // Nothing shown yet, and the turn isn't wrapped up before its text.
        assert!(app.reply.is_none() && app.busy);
        app.reveal_step();
        let shown = app.reply.as_ref().unwrap().text.clone();
        assert!(!shown.is_empty() && shown.len() < 40, "{shown:?}");
        let mut steps = 1;
        while !app.backlog.is_empty() {
            app.reveal_step();
            steps += 1;
        }
        assert!(steps > 3 && steps < 30, "{steps}");
        assert!(
            !app.busy && app.reply.is_none(),
            "turn finished after the text"
        );
        assert!(transcript(&app).contains("a burst of text that arrived all at once"));
    }

    #[test]
    fn reply_info_shows_time_and_tokens() {
        let llm = TurnMetrics {
            total_ms: 548,
            llm_ttft_ms: Some(100),
            llm_total_ms: Some(500),
            used_llm: true,
            usage: Some(TokenUsage {
                prompt_tokens: 380,
                completion_tokens: 32,
            }),
            ..TurnMetrics::default()
        };
        // 31 tokens after the first, in 400 ms.
        assert_eq!(describe_turn(&llm), "548ms · 412 tok · 78 tok/s");
        // Without timings (or a one-token reply) there's no rate to show.
        let untimed = TurnMetrics {
            llm_ttft_ms: None,
            ..llm.clone()
        };
        assert_eq!(describe_turn(&untimed), "548ms · 412 tok");
        let instant = TurnMetrics {
            total_ms: 1,
            tools_invoked: vec!["calculator".into()],
            ..TurnMetrics::default()
        };
        assert_eq!(describe_turn(&instant), "├─ calculator\n╰─ 1ms");
        let with_calls = TurnMetrics {
            total_ms: 1200,
            used_llm: true,
            tool_uses: vec![
                crate::ToolUse {
                    tool: "calendar".into(),
                    detail: "delete \"piano\"".into(),
                    failed: false,
                },
                crate::ToolUse {
                    tool: "media_control".into(),
                    detail: "play".into(),
                    failed: true,
                },
            ],
            ..TurnMetrics::default()
        };
        assert_eq!(
            describe_turn(&with_calls),
            "├─ calendar\n│  ╰─ delete \"piano\"\n├─ media_control\n│  ├─ play\n│  ╰─ failed\n╰─ 1.2s"
        );
    }

    #[test]
    fn messages_sent_while_busy_wait_their_turn() {
        let (cmds, mut rx) = mpsc::unbounded_channel();
        let mut app = sample_app();
        app.set_input("first");
        app.submit(&cmds);
        assert!(matches!(rx.try_recv(), Ok(Cmd::Prompt(p)) if p == "first"));
        // Sent while the first is running: queued and shown, not sent.
        app.set_input("second");
        app.submit(&cmds);
        app.set_input("third");
        app.submit(&cmds);
        assert!(rx.try_recv().is_err());
        assert_eq!(app.input_text(), "");
        let shown = screen(&app, 60, app.viewport_height());
        assert!(shown.contains("queued second"), "{shown}");
        assert!(shown.contains("queued third"), "{shown}");

        // Nothing goes out until the turn is over.
        app.send_queued(&cmds);
        assert!(rx.try_recv().is_err());
        app.on_event(Ev::Delta("done".into()));
        app.on_event(Ev::TurnDone(None));
        app.send_queued(&cmds);
        assert!(matches!(rx.try_recv(), Ok(Cmd::Prompt(p)) if p == "second"));
        assert!(app.busy);
        assert!(
            transcript(&app).ends_with("❯ second\n"),
            "{:?}",
            transcript(&app)
        );
        // One at a time.
        assert!(rx.try_recv().is_err());
        app.on_event(Ev::TurnDone(None));
        app.send_queued(&cmds);
        assert!(matches!(rx.try_recv(), Ok(Cmd::Prompt(p)) if p == "third"));
        assert!(app.queued.is_empty());
    }

    #[test]
    fn stopping_a_turn_puts_queued_messages_back_in_the_input() {
        let (cmds, mut rx) = mpsc::unbounded_channel();
        let (cancel, mut cancelled) = mpsc::unbounded_channel();
        let mut app = sample_app();
        app.set_input("first");
        app.submit(&cmds);
        app.set_input("second");
        app.submit(&cmds);
        app.set_input("half typed");
        press(&mut app, key(KeyCode::Esc), &cmds, &cancel);
        assert!(cancelled.try_recv().is_ok());
        assert_eq!(app.input_text(), "second\nhalf typed");
        app.on_event(Ev::TurnCancelled);
        app.send_queued(&cmds);
        let _ = rx.try_recv(); // "first"
        assert!(
            rx.try_recv().is_err(),
            "nothing queued is sent after stopping"
        );
    }

    #[test]
    fn the_spinner_says_something_different_each_turn() {
        for previous in THINKING {
            let next = pick_thinking(previous);
            assert_ne!(next, *previous);
            assert!(THINKING.contains(&next));
        }
        let (cmds, _rx) = mpsc::unbounded_channel();
        let mut app = sample_app();
        app.set_input("hi");
        app.submit(&cmds);
        let shown = screen(&app, 60, app.viewport_height());
        assert!(shown.contains(app.thinking), "{shown}");
        // A running tool says what it's doing instead.
        app.on_event(Ev::Activity("checking your calendar".into()));
        let shown = screen(&app, 60, app.viewport_height());
        assert!(shown.contains("checking your calendar"), "{shown}");
    }

    #[test]
    fn the_thinking_line_has_a_gap_above_it() {
        let (cmds, _rx) = mpsc::unbounded_channel();
        let mut app = sample_app();
        app.block(Who::Fern, "earlier reply");
        app.set_input("hi");
        app.submit(&cmds);
        // Blank line already printed under the message, before any reply.
        assert_eq!(transcript(&app), "  earlier reply\n\n❯ hi\n");
        app.on_event(Ev::Delta("hey".into()));
        app.on_event(Ev::TurnDone(None));
        // The reply reuses it: still exactly one blank line between messages.
        assert_eq!(transcript(&app), "  earlier reply\n\n❯ hi\n\n  hey");
        // Survives a rebuild while waiting, too.
        app.set_input("again");
        app.submit(&cmds);
        app.relayout();
        assert!(
            transcript(&app).ends_with("❯ again\n"),
            "{:?}",
            transcript(&app)
        );

        // A turn that ends without a reply doesn't leave a double gap.
        app.on_event(Ev::TurnError("server down".into()));
        assert!(
            !transcript(&app).contains("\n\n\n"),
            "{:?}",
            transcript(&app)
        );
    }

    #[test]
    fn the_input_box_never_jumps_up_during_a_turn() {
        // At the bottom of the screen (6 messages fill it) and mid-screen (1).
        for messages in [6, 1] {
            let (mut app, mut terminal) = printed(60, 14, messages);
            let (cmds, _rx) = mpsc::unbounded_channel();
            let height = app.viewport_height();
            let box_row = |terminal: &Terminal<TestBackend>| {
                let (_, screen) = rows(terminal);
                screen.iter().position(|r| r.starts_with('╭')).unwrap()
            };
            let mut seen = vec![box_row(&terminal)];
            let mut frame = |app: &mut App, terminal: &mut Terminal<TestBackend>| {
                app.flush_pending(terminal).unwrap();
                assert_eq!(
                    app.viewport_height(),
                    height,
                    "the pinned area keeps its height"
                );
                app.draw_frame(terminal).unwrap();
                seen.push(box_row(terminal));
            };
            app.set_input("hi");
            app.submit(&cmds);
            frame(&mut app, &mut terminal);
            app.on_event(Ev::Delta("hello there, ".into()));
            frame(&mut app, &mut terminal);
            app.on_event(Ev::Delta(
                "this reply is long enough to wrap onto more rows".into(),
            ));
            frame(&mut app, &mut terminal);
            app.on_event(Ev::TurnDone(Some(TurnMetrics::default())));
            frame(&mut app, &mut terminal);
            assert!(
                seen.windows(2).all(|w| w[1] >= w[0]),
                "{messages} messages: box rows {seen:?}"
            );
            // Idle again: the last line sits in the live row, one blank above the box.
            let (_, screen) = rows(&terminal);
            let at = box_row(&terminal);
            assert!(screen[at - 1].is_empty(), "{screen:#?}");
            assert!(!screen[at - 2].is_empty(), "{screen:#?}");
        }
    }
}
