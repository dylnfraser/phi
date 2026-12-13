//! macOS backend: AppleScript, `pmset`, `open`, Spotlight, and `screencapture`.

use std::path::PathBuf;

use super::{MediaAction, PowerAction, SysResult, SystemBackend};
use crate::{BoxFuture, platform::run_cmd};

pub struct MacOsSystem;

fn escape(input: &str) -> String {
    input.replace('\\', "\\\\").replace('"', "\\\"")
}

async fn osascript(script: &str) -> SysResult<String> {
    run_cmd("osascript", &["-e", script]).await
}

impl SystemBackend for MacOsSystem {
    fn name(&self) -> &'static str {
        "macos"
    }

    fn get_volume(&self) -> BoxFuture<'_, SysResult<u8>> {
        Box::pin(async {
            let out = osascript("output volume of (get volume settings)").await?;
            out.trim()
                .parse::<u8>()
                .map_err(|_| format!("unexpected volume output: {out}"))
        })
    }

    fn set_volume(&self, level: u8) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            osascript(&format!("set volume output volume {}", level.min(100))).await?;
            Ok(())
        })
    }

    fn set_muted(&self, muted: bool) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let verb = if muted { "with" } else { "without" };
            osascript(&format!("set volume {verb} output muted")).await?;
            Ok(())
        })
    }

    fn media(
        &self,
        action: MediaAction,
        player: Option<String>,
    ) -> BoxFuture<'_, SysResult<String>> {
        Box::pin(async move {
            let app = escape(player.as_deref().unwrap_or("Music"));
            Ok(match action {
                MediaAction::PlayPause => {
                    osascript(&format!("tell application \"{app}\" to playpause")).await?;
                    format!("toggled playback in {app}")
                }
                MediaAction::Next => {
                    osascript(&format!("tell application \"{app}\" to next track")).await?;
                    format!("skipped to next track in {app}")
                }
                MediaAction::Previous => {
                    osascript(&format!("tell application \"{app}\" to previous track")).await?;
                    format!("went to previous track in {app}")
                }
                MediaAction::Current => {
                    let track = osascript(&format!(
                        "tell application \"{app}\" to return (name of current track) & \" by \" & (artist of current track)"
                    ))
                    .await?;
                    if track.is_empty() {
                        format!("nothing playing in {app}")
                    } else {
                        track
                    }
                }
            })
        })
    }

    fn power(&self, action: PowerAction) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            match action {
                PowerAction::SleepDisplay => run_cmd("pmset", &["displaysleepnow"]).await?,
                PowerAction::LockScreen => {
                    osascript(
                        r#"tell application "System Events" to keystroke "q" using {control down, command down}"#,
                    )
                    .await?
                }
            };
            Ok(())
        })
    }

    fn open_app(&self, app: String) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            run_cmd("open", &["-a", &app]).await?;
            Ok(())
        })
    }

    fn quit_app(&self, app: String) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            osascript(&format!("tell application \"{}\" to quit", escape(&app))).await?;
            Ok(())
        })
    }

    fn set_dark_mode(&self, dark: Option<bool>) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let expr = match dark {
                Some(true) => "true",
                Some(false) => "false",
                None => "not dark mode",
            };
            osascript(&format!(
                "tell application \"System Events\" to tell appearance preferences to set dark mode to {expr}"
            ))
            .await?;
            Ok(())
        })
    }

    fn search_files(&self, query: String, limit: usize) -> BoxFuture<'_, SysResult<Vec<PathBuf>>> {
        Box::pin(async move {
            // Spotlight first; fall back to a home walk if it is disabled or not indexed yet.
            let indexed: Vec<PathBuf> = run_cmd("mdfind", &["-name", &query])
                .await
                .unwrap_or_default()
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .take(limit)
                .map(PathBuf::from)
                .collect();
            if indexed.is_empty() {
                super::search::walk_home(query, limit).await
            } else {
                Ok(indexed)
            }
        })
    }

    fn capture_screen(&self, path: PathBuf) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let target = path.to_string_lossy().into_owned();
            run_cmd("/usr/sbin/screencapture", &["-x", "-m", &target]).await?;
            if path.exists() {
                Ok(())
            } else {
                Err("failed to capture screen (grant Screen Recording permission in macOS Privacy & Security)".to_owned())
            }
        })
    }
}
