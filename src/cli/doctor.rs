//! `fern --doctor`: reports what Fern can do on this machine (compiled features,
//! toolsets, OS helpers found on `PATH`, OCR/TTS/hotkey choices, LLM server).

use std::{fmt::Write, time::Duration};

use crate::{
    FernConfig,
    apple::{eventkit, vision},
    platform::{Os, which},
    system::default_backend,
    toolsets::Toolset,
};

/// Optional external commands each OS backend can use, grouped by capability.
fn helper_commands(os: Os) -> &'static [(&'static str, &'static [&'static str])] {
    match os {
        Os::MacOs => &[
            ("notifications/apps", &["osascript", "open"]),
            ("file search", &["mdfind"]),
            ("screenshot", &["screencapture"]),
            ("speech", &["say"]),
            ("ocr fallback", &["tesseract"]),
            ("microphone", &["rec", "ffmpeg"]),
            ("speech-to-text", &["whisper-cli", "whisper-server"]),
        ],
        Os::Linux => &[
            ("volume", &["wpctl", "pactl", "amixer"]),
            ("media", &["playerctl"]),
            ("lock", &["loginctl", "xdg-screensaver"]),
            (
                "display sleep",
                &[
                    "xset",
                    "kscreen-doctor",
                    "swaymsg",
                    "hyprctl",
                    "wlopm",
                    "busctl",
                ],
            ),
            ("apps", &["gtk-launch", "pkill"]),
            ("dark mode", &["gsettings", "plasma-apply-colorscheme"]),
            ("clipboard context", &["wl-paste", "xclip", "xsel"]),
            ("network context", &["nmcli", "iwgetid"]),
            ("active window context", &["xdotool"]),
            ("file search", &["plocate", "locate"]),
            (
                "screenshot",
                &["grim", "gnome-screenshot", "spectacle", "scrot", "import"],
            ),
            ("ocr", &["tesseract"]),
            ("notifications", &["notify-send"]),
            ("speech", &["espeak-ng", "espeak", "spd-say"]),
            ("microphone", &["rec", "ffmpeg"]),
            ("speech-to-text", &["whisper-cli", "whisper-server"]),
        ],
        Os::Windows => &[
            ("system control, ocr, context", &["powershell"]),
            ("ocr fallback", &["tesseract"]),
            ("microphone", &["rec", "ffmpeg"]),
            ("speech-to-text", &["whisper-cli", "whisper-server"]),
        ],
        Os::Other => &[],
    }
}

/// Builds the doctor report. `llm_reachable` is the result of probing the endpoint.
pub fn doctor_report(config: &FernConfig, llm_reachable: Option<bool>) -> String {
    let os = Os::current();
    let mut out = String::new();
    let mark = |ok: bool| if ok { "ok " } else { "-- " };

    let _ = writeln!(out, "fern doctor ({})", os.name());
    let _ = writeln!(out, "\nbuild features");
    for (name, on) in [
        ("macos", cfg!(fern_macos)),
        ("eventkit", eventkit::AVAILABLE),
        ("vision", vision::AVAILABLE),
        ("hotkey", cfg!(feature = "hotkey")),
    ] {
        let _ = writeln!(out, "  {}{name}", mark(on));
    }

    let _ = writeln!(out, "\ntoolsets");
    for set in Toolset::ALL {
        let enabled = config
            .toolsets
            .iter()
            .any(|t| Toolset::parse(t) == Some(set));
        let status = match (set.available(), enabled) {
            (true, true) => "enabled",
            (true, false) => "available, not enabled",
            (false, _) => "not available on this build/platform",
        };
        let _ = writeln!(
            out,
            "  {}{:<7} {} ({})",
            mark(set.available() && enabled),
            set.name(),
            status,
            set.description()
        );
    }
    if !config.disabled_tools.is_empty() {
        let _ = writeln!(
            out,
            "  disabled tools: {}",
            config.disabled_tools.join(", ")
        );
    }

    capabilities(config, &mut out);

    let _ = writeln!(out, "\nsystem backend: {}", default_backend().name());
    let _ = writeln!(
        out,
        "ocr engine: {:?} (configured {:?})",
        config.ocr_backend.resolve(),
        config.ocr_backend
    );
    let hotkey = config.hotkey.clone().unwrap_or_else(|| {
        if os == Os::MacOs {
            "option+space".to_owned()
        } else {
            crate::voice::DEFAULT_PORTABLE_HOTKEY.to_owned()
        }
    });
    let _ = writeln!(out, "daemon hotkey: {hotkey}");

    let _ = writeln!(out, "\nhelper commands on PATH");
    for (capability, commands) in helper_commands(os) {
        let found: Vec<&str> = commands
            .iter()
            .copied()
            .filter(|c| which(c).is_some())
            .collect();
        let detail = if found.is_empty() {
            format!("none of {}", commands.join(", "))
        } else {
            found.join(", ")
        };
        let _ = writeln!(out, "  {}{capability}: {detail}", mark(!found.is_empty()));
    }

    if config.tts_engine == "caramel" {
        let dir = &config.caramel_dir;
        match crate::voice::caramel::missing(dir) {
            None => {
                let _ = writeln!(
                    out,
                    "  {}voice: Caramel-2 ({}, {} quality, {})",
                    mark(true),
                    config.caramel_voice,
                    config.caramel_quality,
                    dir.display()
                );
            }
            Some(why) => {
                let _ = writeln!(
                    out,
                    "  {}voice: Caramel-2 can't run ({why}); the system voice is used (see docs/caramel.md)",
                    mark(false)
                );
            }
        }
    }

    let _ = writeln!(out, "\nllm server: {}", config.endpoint);
    let _ = match llm_reachable {
        Some(true) => writeln!(out, "  ok reachable"),
        Some(false) => writeln!(out, "  -- not reachable (start it with `llama serve ...`)"),
        None => writeln!(out, "  -- could not parse endpoint"),
    };
    match config.to_tool_backend_config() {
        Some(tool) => {
            let _ = writeln!(out, "tool server: {} (model {})", tool.endpoint, tool.model);
        }
        None => {
            let _ = writeln!(out, "tool server: same as llm server");
        }
    }
    let _ = writeln!(
        out,
        "needle weights: {} ({})",
        config.weights_path.display(),
        if config.weights_path.exists() {
            "found"
        } else {
            "missing"
        }
    );
    let _ = writeln!(
        out,
        "tool ranking: {}",
        match config.semantic_embedder() {
            None => "by keywords (semantic_routing is off)".to_owned(),
            Some(Ok(_)) => format!("by meaning ({})", config.semantic_model.display()),
            Some(Err(e)) => format!("by keywords ({e})"),
        }
    );
    out
}

/// "what fern can do here": every registered tool and its actions, with notes
/// on which calendar/reminders backend is in use and what it supports.
fn capabilities(config: &FernConfig, out: &mut String) {
    let _ = writeln!(out, "\nwhat fern can do here");
    let memory = match crate::MemoryStore::load(&config.memory_path) {
        Ok(memory) => memory,
        Err(err) => {
            let _ = writeln!(out, "  -- can't read memory file: {err}");
            return;
        }
    };
    let (tools, _) = crate::toolsets::build_tools(config, &memory, ".".into());
    let native = |backend: crate::apple::AppleBackend| {
        backend.use_native(eventkit::AVAILABLE).unwrap_or(false)
    };
    for tool in &tools {
        let actions = tool
            .schema()
            .parameters()
            .pointer("/properties/action/enum")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(serde_json::Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        let apple = tool.schema().description().contains("Apple");
        let note = match tool.id() {
            "calendar" | "reminders" if !apple => " [CalDAV: confirmed by read-back]",
            "calendar" if native(config.calendar_backend) => {
                " [EventKit: confirmed by read-back, undo]"
            }
            "reminders" if native(config.reminders_backend) => {
                " [EventKit: confirmed by read-back, undo]"
            }
            "calendar" => " [AppleScript: no move or undo]",
            "reminders" => " [AppleScript: no reschedule or undo]",
            "memory" => " [confirmed by read-back, undo]",
            "volume" => " [confirmed by read-back, undo]",
            "timer" => " [undo]",
            "app_control" if cfg!(target_os = "macos") => " [confirmed by read-back]",
            "app_control" => " [dark mode confirmed where readable]",
            "media_control" if !cfg!(target_os = "windows") => " [reports the player's state]",
            _ => "",
        };
        let sep = if actions.is_empty() { "" } else { ": " };
        let _ = writeln!(out, "  ok {}{sep}{actions}{note}", tool.id());
    }
    for (id, how) in [
        (
            "calendar",
            "macOS, or set caldav_server or caldav_calendar_url",
        ),
        (
            "reminders",
            "macOS, or set caldav_server or caldav_tasks_url",
        ),
        ("notes", "macOS only"),
    ] {
        if !tools.iter().any(|t| t.id() == id) {
            let _ = writeln!(out, "  -- {id}: not available ({how})");
        }
    }
}

/// Probes whether the endpoint's host:port accepts TCP connections.
pub async fn probe_endpoint(endpoint: &str) -> Option<bool> {
    let rest = endpoint.split_once("://").map_or(endpoint, |(_, r)| r);
    let authority = rest.split('/').next()?;
    let addr = if authority.contains(':') {
        authority.to_owned()
    } else if endpoint.starts_with("https") {
        format!("{authority}:443")
    } else {
        format!("{authority}:80")
    };
    let connect = tokio::net::TcpStream::connect(addr);
    Some(matches!(
        tokio::time::timeout(Duration::from_secs(2), connect).await,
        Ok(Ok(_))
    ))
}

/// Styles a [`doctor_report`] for the terminal: section headings bold,
/// `ok`/`--` marks as colored ✓/✗, and details muted. Plain when color is off.
pub fn style_report(report: &str) -> String {
    use crate::cli::theme::{accent, color_stdout, error, muted, paint, paint_bold, subtle, text};
    if !color_stdout() {
        return report.to_owned();
    }
    let mut out = String::new();
    for (i, line) in report.lines().enumerate() {
        let styled = if i == 0 {
            format!("{}{}", paint_bold("✦ ", accent()), paint_bold(line, text()))
        } else if let Some(rest) = line.strip_prefix("  ok ") {
            format!("  {} {}", paint("✓", accent()), paint(rest, subtle()))
        } else if let Some(rest) = line.strip_prefix("  -- ") {
            format!("  {} {}", paint("✗", error()), paint(rest, muted()))
        } else if line.starts_with(' ') {
            paint(line, muted())
        } else if line.is_empty() {
            String::new()
        } else {
            paint_bold(line, text())
        };
        out.push_str(&styled);
        out.push('\n');
    }
    out
}
