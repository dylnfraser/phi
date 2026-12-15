//! Cross-platform OS control behind one [`SystemBackend`] trait.
//!
//! Fern ships a backend per OS ([`default_backend`] picks one at runtime):
//!
//! | capability    | macOS                    | Linux                                   | Windows                         |
//! |---------------|--------------------------|-----------------------------------------|---------------------------------|
//! | volume        | AppleScript              | `wpctl` / `pactl` / `amixer`            | Core Audio (PowerShell)         |
//! | media         | AppleScript (Music, Spotify) | `playerctl` (any MPRIS player)      | media keys                      |
//! | lock / sleep  | `pmset`, System Events   | `loginctl`, `xdg-screensaver`, `xset`   | `LockWorkStation`, monitor off  |
//! | apps          | `open -a`, AppleScript   | `gtk-launch` / exec, `pkill`            | `Start-Process`, `Stop-Process` |
//! | app running?  | AppleScript              | desktop entry + `/proc`                 | `Get-Process`                   |
//! | dark mode     | System Events            | `gsettings` (GNOME)                     | registry (`AppsUseLightTheme`)  |
//! | file search   | Spotlight (`mdfind`)     | `plocate` / `locate`, then a home walk  | Windows Search, then a home walk |
//! | screenshot    | `screencapture`          | `grim` / `gnome-screenshot` / `spectacle` / `scrot` / `import` | .NET `CopyFromScreen` |
//!
//! Implement [`SystemBackend`] yourself to support another platform or desktop,
//! then pass it to the system tools with `with_backend`.

pub mod apps;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
pub mod ocr;
pub mod search;
#[cfg(target_os = "windows")]
pub mod windows;

use std::{path::PathBuf, sync::Arc};

use crate::{BoxFuture, platform::Os};

/// Media playback commands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaAction {
    PlayPause,
    /// Start or resume playback (not a toggle: never pauses).
    Play,
    Pause,
    Next,
    Previous,
    /// Returns a description of the current track.
    Current,
}

/// Screen and session power commands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerAction {
    LockScreen,
    SleepDisplay,
}

/// Result type used by every backend call (errors are user-facing strings).
pub type SysResult<T> = Result<T, String>;

/// OS integration used by the `system` toolset. Every method has a default that
/// reports "unsupported", so a backend only implements what its platform can do.
pub trait SystemBackend: Send + Sync {
    /// Short backend name shown by `fern --doctor` (e.g. `"linux"`).
    fn name(&self) -> &'static str;

    /// Output volume as a percentage (0-100).
    fn get_volume(&self) -> BoxFuture<'_, SysResult<u8>> {
        unsupported("reading the volume")
    }

    fn set_volume(&self, _level: u8) -> BoxFuture<'_, SysResult<()>> {
        unsupported("setting the volume")
    }

    fn set_muted(&self, _muted: bool) -> BoxFuture<'_, SysResult<()>> {
        unsupported("muting audio")
    }

    /// Whether the output is muted (used to confirm volume changes).
    fn get_muted(&self) -> BoxFuture<'_, SysResult<bool>> {
        unsupported("reading the mute state")
    }

    /// Whether dark mode is on (used to confirm dark mode changes).
    fn get_dark_mode(&self) -> BoxFuture<'_, SysResult<bool>> {
        unsupported("reading dark mode")
    }

    /// Whether an app is running (used to confirm open/quit). Must not launch it.
    fn is_app_running(&self, _app: String) -> BoxFuture<'_, SysResult<bool>> {
        unsupported("checking running apps")
    }

    /// Controls playback. `player` names a specific app or MPRIS player; `None`
    /// uses the backend's default. Returns a short user-facing message.
    fn media(
        &self,
        _action: MediaAction,
        _player: Option<String>,
    ) -> BoxFuture<'_, SysResult<String>> {
        unsupported("media control")
    }

    /// Plays something by name: a playlist, artist, album, or song.
    fn media_play(
        &self,
        _query: String,
        _player: Option<String>,
    ) -> BoxFuture<'_, SysResult<String>> {
        unsupported("playing music by name")
    }

    fn power(&self, _action: PowerAction) -> BoxFuture<'_, SysResult<()>> {
        unsupported("screen power control")
    }

    fn open_app(&self, _app: String) -> BoxFuture<'_, SysResult<()>> {
        unsupported("opening apps")
    }

    fn quit_app(&self, _app: String) -> BoxFuture<'_, SysResult<()>> {
        unsupported("quitting apps")
    }

    /// Sets dark mode on (`Some(true)`), off (`Some(false)`), or toggles it (`None`).
    fn set_dark_mode(&self, _dark: Option<bool>) -> BoxFuture<'_, SysResult<()>> {
        unsupported("switching dark mode")
    }

    /// Finds files whose name contains `query`. Defaults to a bounded walk of the
    /// home directory, which works everywhere but is slower than an OS index.
    fn search_files(&self, query: String, limit: usize) -> BoxFuture<'_, SysResult<Vec<PathBuf>>> {
        Box::pin(search::walk_home(query, limit))
    }

    /// Saves a screenshot of the main display as a PNG at `path`.
    fn capture_screen(&self, _path: PathBuf) -> BoxFuture<'_, SysResult<()>> {
        unsupported("screen capture")
    }
}

fn unsupported<T: Send + 'static>(what: &str) -> BoxFuture<'static, SysResult<T>> {
    let msg = format!("{what} isn't supported on {}", Os::current().name());
    Box::pin(async move { Err(msg) })
}

/// Backend for platforms Fern has no OS integration for (file search still works).
pub struct UnsupportedSystem;

impl SystemBackend for UnsupportedSystem {
    fn name(&self) -> &'static str {
        "unsupported"
    }
}

/// Returns the backend for the current OS.
pub fn default_backend() -> Arc<dyn SystemBackend> {
    #[cfg(target_os = "macos")]
    return Arc::new(macos::MacOsSystem);
    #[cfg(target_os = "linux")]
    return Arc::new(linux::LinuxSystem);
    #[cfg(target_os = "windows")]
    return Arc::new(windows::WindowsSystem);
    #[allow(unreachable_code)]
    Arc::new(UnsupportedSystem)
}

/// Parses the first `NN%` in `text` (used for `pactl`/`amixer` output).
pub fn parse_percent(text: &str) -> Option<u8> {
    let idx = text.find('%')?;
    let digits: String = text[..idx]
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    digits.parse::<u16>().ok().map(|v| v.min(100) as u8)
}

/// Parses `wpctl get-volume` output (`"Volume: 0.45 [MUTED]"`) into a percentage.
pub fn parse_wpctl_volume(text: &str) -> Option<u8> {
    let value: f32 = text
        .trim()
        .strip_prefix("Volume:")?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some((value * 100.0).round().clamp(0.0, 100.0) as u8)
}
