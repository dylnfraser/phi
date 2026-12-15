//! Linux backend. Each capability tries the common tools in order and uses the
//! first one installed:
//!
//! - volume: `wpctl` (PipeWire), `pactl` (PulseAudio), `amixer` (ALSA)
//! - media: `playerctl` (any MPRIS player: Spotify, browsers, VLC, ...)
//! - lock: `loginctl lock-session`, `xdg-screensaver lock`
//! - display sleep: `xset` (X11); `kscreen-doctor`, `swaymsg`, `hyprctl`, `wlopm`, or Mutter via `busctl` (Wayland)
//! - apps: `gtk-launch <desktop-id>`, else exec the binary; quit with `pkill`;
//!   confirmed by matching the desktop entry's `Exec=` program against `/proc`
//! - dark mode: `gsettings` (GNOME/GTK) or `plasma-apply-colorscheme` (KDE)
//! - file search: `plocate` / `locate`, else a bounded home-directory walk
//! - screenshot: `grim`, `gnome-screenshot`, `spectacle`, `scrot`, `import`

use std::{
    io::Read,
    path::{Path, PathBuf},
    process::Stdio,
};

use tokio::process::Command;

use super::{
    MediaAction, PowerAction, SysResult, SystemBackend,
    apps::{self, DesktopEntry, Expected, LinuxProcess, ResolvedProgram},
    parse_percent, parse_wpctl_volume, search,
};
use crate::{
    BoxFuture,
    platform::{run_cmd, which},
};

pub struct LinuxSystem;

/// `busctl` arguments putting GNOME (Mutter) displays into power-save mode.
const GNOME_POWER_SAVE: [&str; 8] = [
    "--user",
    "set-property",
    "org.gnome.Mutter.DisplayConfig",
    "/org/gnome/Mutter/DisplayConfig",
    "org.gnome.Mutter.DisplayConfig",
    "PowerSaveMode",
    "i",
    "1",
];

/// Lowercased `XDG_CURRENT_DESKTOP` (e.g. `"kde"`, `"ubuntu:gnome"`).
fn current_desktop() -> String {
    std::env::var("XDG_CURRENT_DESKTOP")
        .unwrap_or_default()
        .to_lowercase()
}

/// Switches KDE Plasma between Breeze Dark and Breeze (Light).
async fn kde_dark_mode(dark: Option<bool>) -> SysResult<()> {
    let dark = match dark {
        Some(d) => d,
        None => {
            let mut current = String::new();
            for reader in ["kreadconfig6", "kreadconfig5"] {
                if has(reader)
                    && let Ok(out) =
                        run_cmd(reader, &["--group", "General", "--key", "ColorScheme"]).await
                {
                    current = out;
                    break;
                }
            }
            !current.to_lowercase().contains("dark")
        }
    };
    let scheme = if dark { "BreezeDark" } else { "BreezeLight" };
    run_cmd("plasma-apply-colorscheme", &[scheme]).await?;
    Ok(())
}

fn missing(what: &str, tools: &str) -> String {
    format!("{what} needs one of: {tools}")
}

fn has(program: &str) -> bool {
    which(program).is_some()
}

/// The desktop id `open_app` passes to `gtk-launch` for a spoken app name.
fn desktop_id(app: &str) -> String {
    app.to_lowercase().replace(' ', "-")
}

/// Finds `<id>.desktop` in the XDG application directories (first one wins,
/// like `gtk-launch`).
fn find_desktop_entry(id: &str) -> Option<DesktopEntry> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let data_home = std::env::var("XDG_DATA_HOME").ok();
    let data_dirs = std::env::var("XDG_DATA_DIRS").ok();
    let file = format!("{id}.desktop");
    apps::desktop_dirs(home.as_deref(), data_home.as_deref(), data_dirs.as_deref())
        .into_iter()
        .find_map(|dir| std::fs::read_to_string(dir.join(&file)).ok())
        .map(|text| apps::parse_desktop_entry(&text))
}

/// Looks up `program` (a path, or a name on `PATH`) on disk.
fn resolve_program(program: &str) -> Option<ResolvedProgram> {
    let path = if program.contains('/') {
        PathBuf::from(program)
    } else {
        PathBuf::from(which(program)?)
    };
    let canonical = std::fs::canonicalize(&path).ok()?;
    let mut magic = [0u8; 2];
    let is_script = std::fs::File::open(&canonical)
        .and_then(|mut f| f.read_exact(&mut magic))
        .is_ok()
        && &magic == b"#!";
    Some(ResolvedProgram {
        path,
        canonical,
        is_script,
    })
}

/// The processes `app` should run as, resolved the way `open_app` launches it:
/// its desktop entry when `gtk-launch` is available, else the binary on `PATH`.
fn expected_processes(app: &str) -> Option<Expected> {
    let id = desktop_id(app);
    if has("gtk-launch")
        && let Some(entry) = find_desktop_entry(&id)
    {
        let (program, wrapped) = apps::exec_program(entry.exec.as_deref()?)?;
        let resolved = (!wrapped).then(|| resolve_program(&program)).flatten();
        return apps::expected_processes(
            &program,
            wrapped,
            entry.wm_class.as_deref(),
            resolved.as_ref(),
        );
    }
    let program = which(&id).or_else(|| which(app))?;
    let resolved = resolve_program(&program)?;
    apps::expected_processes(&program, false, None, Some(&resolved))
}

/// Every process in `/proc` (`comm`, first `cmdline` argument, and `exe` when
/// readable).
fn list_processes() -> SysResult<Vec<LinuxProcess>> {
    let dir = std::fs::read_dir("/proc").map_err(|e| format!("can't read /proc: {e}"))?;
    let mut processes = Vec::new();
    for entry in dir.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let base: &Path = &entry.path();
        let Ok(comm) = std::fs::read_to_string(base.join("comm")) else {
            continue;
        };
        let cmdline = std::fs::read(base.join("cmdline")).unwrap_or_default();
        let argv0 = cmdline.split(|&b| b == 0).next().unwrap_or_default();
        processes.push(LinuxProcess {
            comm: comm.trim_end().to_owned(),
            argv0: String::from_utf8_lossy(argv0).into_owned(),
            exe: std::fs::read_link(base.join("exe")).ok(),
        });
    }
    if processes.is_empty() {
        return Err("no processes visible in /proc".to_owned());
    }
    Ok(processes)
}

impl SystemBackend for LinuxSystem {
    fn name(&self) -> &'static str {
        "linux"
    }

    fn get_volume(&self) -> BoxFuture<'_, SysResult<u8>> {
        Box::pin(async {
            if has("wpctl") {
                let out = run_cmd("wpctl", &["get-volume", "@DEFAULT_AUDIO_SINK@"]).await?;
                return parse_wpctl_volume(&out).ok_or(format!("unexpected wpctl output: {out}"));
            }
            if has("pactl") {
                let out = run_cmd("pactl", &["get-sink-volume", "@DEFAULT_SINK@"]).await?;
                return parse_percent(&out).ok_or(format!("unexpected pactl output: {out}"));
            }
            if has("amixer") {
                let out = run_cmd("amixer", &["get", "Master"]).await?;
                return parse_percent(&out).ok_or(format!("unexpected amixer output: {out}"));
            }
            Err(missing("reading the volume", "wpctl, pactl, amixer"))
        })
    }

    fn set_volume(&self, level: u8) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let pct = format!("{}%", level.min(100));
            if has("wpctl") {
                run_cmd("wpctl", &["set-volume", "@DEFAULT_AUDIO_SINK@", &pct]).await?;
            } else if has("pactl") {
                run_cmd("pactl", &["set-sink-volume", "@DEFAULT_SINK@", &pct]).await?;
            } else if has("amixer") {
                run_cmd("amixer", &["-q", "set", "Master", &pct]).await?;
            } else {
                return Err(missing("setting the volume", "wpctl, pactl, amixer"));
            }
            Ok(())
        })
    }

    fn get_muted(&self) -> BoxFuture<'_, SysResult<bool>> {
        Box::pin(async {
            if has("wpctl") {
                let out = run_cmd("wpctl", &["get-volume", "@DEFAULT_AUDIO_SINK@"]).await?;
                return Ok(out.contains("[MUTED]"));
            }
            if has("pactl") {
                let out = run_cmd("pactl", &["get-sink-mute", "@DEFAULT_SINK@"]).await?;
                return Ok(out.contains("yes"));
            }
            if has("amixer") {
                let out = run_cmd("amixer", &["get", "Master"]).await?;
                return Ok(out.contains("[off]"));
            }
            Err(missing("reading the mute state", "wpctl, pactl, amixer"))
        })
    }

    fn set_muted(&self, muted: bool) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let flag = if muted { "1" } else { "0" };
            if has("wpctl") {
                run_cmd("wpctl", &["set-mute", "@DEFAULT_AUDIO_SINK@", flag]).await?;
            } else if has("pactl") {
                run_cmd("pactl", &["set-sink-mute", "@DEFAULT_SINK@", flag]).await?;
            } else if has("amixer") {
                let state = if muted { "mute" } else { "unmute" };
                run_cmd("amixer", &["-q", "set", "Master", state]).await?;
            } else {
                return Err(missing("muting audio", "wpctl, pactl, amixer"));
            }
            Ok(())
        })
    }

    fn media(
        &self,
        action: MediaAction,
        player: Option<String>,
    ) -> BoxFuture<'_, SysResult<String>> {
        Box::pin(async move {
            if !has("playerctl") {
                return Err(missing("media control", "playerctl"));
            }
            let player = player.map(|p| p.to_lowercase());
            let mut args: Vec<&str> = Vec::new();
            if let Some(p) = &player {
                args.extend(["-p", p.as_str()]);
            }
            let target = player.as_deref().unwrap_or("the active player");
            Ok(match action {
                // Each action reports the player's state afterwards.
                MediaAction::PlayPause | MediaAction::Play | MediaAction::Pause => {
                    let verb = match action {
                        MediaAction::Play => "play",
                        MediaAction::Pause => "pause",
                        _ => "play-pause",
                    };
                    let mut cmd = args.clone();
                    cmd.push(verb);
                    run_cmd("playerctl", &cmd).await?;
                    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                    let mut query = args.clone();
                    query.push("status");
                    match run_cmd("playerctl", &query).await.as_deref().map(str::trim) {
                        Ok("Playing") => format!("playing in {target}"),
                        Ok("Paused") => format!("paused {target}"),
                        Ok("Stopped") => format!("{target} is stopped"),
                        _ => format!("toggled playback in {target}"),
                    }
                }
                MediaAction::Next | MediaAction::Previous => {
                    let (verb, label) = if action == MediaAction::Next {
                        ("next", "next track")
                    } else {
                        ("previous", "previous track")
                    };
                    let mut cmd = args.clone();
                    cmd.push(verb);
                    run_cmd("playerctl", &cmd).await?;
                    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                    let mut query = args.clone();
                    query.extend(["metadata", "--format", "{{ title }} by {{ artist }}"]);
                    match run_cmd("playerctl", &query).await {
                        Ok(track) if !track.trim().is_empty() && track.trim() != "by" => {
                            format!("now playing {} in {target}", track.trim())
                        }
                        _ => format!("skipped to the {label} in {target}"),
                    }
                }
                MediaAction::Current => {
                    args.extend(["metadata", "--format", "{{ title }} by {{ artist }}"]);
                    match run_cmd("playerctl", &args).await {
                        Ok(track) if !track.trim().is_empty() && track.trim() != "by" => track,
                        _ => format!("nothing playing in {target}"),
                    }
                }
            })
        })
    }

    fn power(&self, action: PowerAction) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            match action {
                PowerAction::LockScreen => {
                    if run_cmd("loginctl", &["lock-session"]).await.is_ok() {
                        return Ok(());
                    }
                    run_cmd("xdg-screensaver", &["lock"])
                        .await
                        .map_err(|_| missing("locking the screen", "loginctl, xdg-screensaver"))?;
                }
                PowerAction::SleepDisplay => {
                    let wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
                    let desktop = current_desktop();
                    let attempts: Vec<(&str, Vec<&str>)> = if wayland {
                        vec![
                            ("kscreen-doctor", vec!["--dpms", "off"]),
                            ("swaymsg", vec!["output * dpms off"]),
                            ("hyprctl", vec!["dispatch", "dpms", "off"]),
                            ("wlopm", vec!["--off", "*"]),
                            ("busctl", GNOME_POWER_SAVE.to_vec()),
                        ]
                    } else {
                        vec![("xset", vec!["dpms", "force", "off"])]
                    };
                    let mut slept = false;
                    for (tool, args) in attempts {
                        // Only use busctl's Mutter call on GNOME.
                        if tool == "busctl" && !desktop.contains("gnome") {
                            continue;
                        }
                        if has(tool) && run_cmd(tool, &args).await.is_ok() {
                            slept = true;
                            break;
                        }
                    }
                    if !slept {
                        return Err(missing(
                            "sleeping the display",
                            "xset (X11), kscreen-doctor (KDE), swaymsg, hyprctl, wlopm, busctl (GNOME)",
                        ));
                    }
                }
            }
            Ok(())
        })
    }

    fn is_app_running(&self, app: String) -> BoxFuture<'_, SysResult<bool>> {
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let expected = expected_processes(&app)
                    .ok_or_else(|| format!("can't tell which process {app} runs as"))?;
                apps::linux_app_running(&app, &expected, &list_processes()?)
            })
            .await
            .map_err(|e| format!("checking running apps failed: {e}"))?
        })
    }

    fn open_app(&self, app: String) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let id = desktop_id(&app);
            if has("gtk-launch") && run_cmd("gtk-launch", &[&id]).await.is_ok() {
                return Ok(());
            }
            let program = which(&id)
                .or_else(|| which(&app))
                .ok_or_else(|| format!("couldn't find an app named '{app}'"))?;
            Command::new(program)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("failed to launch '{app}': {e}"))?;
            Ok(())
        })
    }

    fn quit_app(&self, app: String) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let name = app.to_lowercase().replace(' ', "-");
            run_cmd("pkill", &["-i", "-x", &name])
                .await
                .map_err(|_| format!("no running app named '{app}'"))?;
            Ok(())
        })
    }

    fn set_dark_mode(&self, dark: Option<bool>) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            if current_desktop().contains("kde") && has("plasma-apply-colorscheme") {
                return kde_dark_mode(dark).await;
            }
            if !has("gsettings") {
                return Err(missing(
                    "switching dark mode",
                    "gsettings (GNOME/GTK) or plasma-apply-colorscheme (KDE)",
                ));
            }
            const SCHEMA: &str = "org.gnome.desktop.interface";
            let dark = match dark {
                Some(d) => d,
                None => {
                    let current = run_cmd("gsettings", &["get", SCHEMA, "color-scheme"]).await?;
                    !current.contains("dark")
                }
            };
            let (scheme, theme) = if dark {
                ("prefer-dark", "Adwaita-dark")
            } else {
                ("default", "Adwaita")
            };
            run_cmd("gsettings", &["set", SCHEMA, "color-scheme", scheme]).await?;
            let _ = run_cmd("gsettings", &["set", SCHEMA, "gtk-theme", theme]).await;
            Ok(())
        })
    }

    fn search_files(&self, query: String, limit: usize) -> BoxFuture<'_, SysResult<Vec<PathBuf>>> {
        Box::pin(async move {
            for locate in ["plocate", "locate"] {
                if has(locate) {
                    let n = limit.to_string();
                    if let Ok(out) = run_cmd(locate, &["-i", "-b", "-l", &n, &query]).await
                        && !out.trim().is_empty()
                    {
                        return Ok(out.lines().map(PathBuf::from).collect());
                    }
                }
            }
            search::walk_home(query, limit).await
        })
    }

    fn capture_screen(&self, path: PathBuf) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let target = path.to_string_lossy().into_owned();
            let attempts: [(&str, Vec<&str>); 5] = [
                ("grim", vec![target.as_str()]),
                ("gnome-screenshot", vec!["-f", target.as_str()]),
                ("spectacle", vec!["-b", "-n", "-f", "-o", target.as_str()]),
                ("scrot", vec!["-o", target.as_str()]),
                ("import", vec!["-window", "root", target.as_str()]),
            ];
            for (tool, args) in attempts {
                if has(tool) && run_cmd(tool, &args).await.is_ok() && path.exists() {
                    return Ok(());
                }
            }
            Err(missing(
                "screen capture",
                "grim, gnome-screenshot, spectacle, scrot, import",
            ))
        })
    }
}
