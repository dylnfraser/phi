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

    fn get_muted(&self) -> BoxFuture<'_, SysResult<bool>> {
        Box::pin(async {
            let out = osascript("output muted of (get volume settings)").await?;
            match out.trim() {
                "true" => Ok(true),
                "false" => Ok(false),
                other => Err(format!("unexpected mute state: {other}")),
            }
        })
    }

    fn get_dark_mode(&self) -> BoxFuture<'_, SysResult<bool>> {
        Box::pin(async {
            let out = osascript(
                "tell application \"System Events\" to tell appearance preferences to get dark mode",
            )
            .await?;
            Ok(out.trim() == "true")
        })
    }

    fn is_app_running(&self, app: String) -> BoxFuture<'_, SysResult<bool>> {
        Box::pin(async move {
            // `application "X" is running` checks without launching the app.
            let out = osascript(&format!("application \"{}\" is running", escape(&app))).await?;
            Ok(out.trim() == "true")
        })
    }

    fn media(
        &self,
        action: MediaAction,
        player: Option<String>,
    ) -> BoxFuture<'_, SysResult<String>> {
        Box::pin(async move {
            let player = pick_player(player).await;
            if !app_installed(&player) {
                return Err(format!("{player} isn't installed"));
            }
            let app = escape(&player);
            Ok(match action {
                // Each action reports the player's state afterwards, not just
                // what was asked for.
                MediaAction::PlayPause | MediaAction::Play | MediaAction::Pause => {
                    let verb = match action {
                        MediaAction::Play => "play",
                        MediaAction::Pause => "pause",
                        _ => "playpause",
                    };
                    osascript(&format!("tell application \"{app}\" to {verb}")).await?;
                    let mut state = player_state(&app).await;
                    // "Play music" with nothing queued in Music: the library.
                    if action == MediaAction::Play && player == "Music" && state != "playing" {
                        osascript("tell application \"Music\" to play library playlist 1").await?;
                        state = player_state(&app).await;
                    }
                    match state.as_str() {
                        "playing" => match now_playing(&app).await {
                            Some(track) => format!("playing {track} in {app}"),
                            None => format!("playing in {app}"),
                        },
                        "paused" => format!("paused {app}"),
                        "stopped" => format!("{app} is stopped (nothing queued)"),
                        _ => format!("toggled playback in {app}"),
                    }
                }
                MediaAction::Next | MediaAction::Previous => {
                    let verb = if action == MediaAction::Next {
                        "next track"
                    } else {
                        "previous track"
                    };
                    osascript(&format!("tell application \"{app}\" to {verb}")).await?;
                    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                    match now_playing(&app).await {
                        Some(track) => format!("now playing {track} in {app}"),
                        None => format!("skipped to the {verb} in {app}"),
                    }
                }
                MediaAction::Current => match now_playing(&app).await {
                    Some(track) => track,
                    None => format!("nothing playing in {app}"),
                },
            })
        })
    }

    fn media_play(
        &self,
        query: String,
        player: Option<String>,
    ) -> BoxFuture<'_, SysResult<String>> {
        Box::pin(async move {
            let player = pick_player(player).await;
            match player.as_str() {
                "Music" => {
                    let out = osascript(&music_play_script(&query)).await?;
                    let out = out.trim();
                    Ok(if let Some(name) = out.strip_prefix("playlist:") {
                        format!("playing your {name} playlist in Music")
                    } else if let Some(track) = out.strip_prefix("track:") {
                        format!("playing {track} in Music")
                    } else {
                        format!("nothing in your Music library matches '{query}'")
                    })
                }
                "Spotify" => {
                    // Spotify's scripting can't play a search: open it instead.
                    let uri = format!("spotify:search:{}", url_encode(&query));
                    osascript(&format!(
                        "tell application \"Spotify\" to open location \"{}\"",
                        escape(&uri)
                    ))
                    .await?;
                    Ok(format!(
                        "opened a Spotify search for '{query}' (Spotify can't start a search's results itself)"
                    ))
                }
                other => Err(format!(
                    "playing music by name works in Music or Spotify, not {other}"
                )),
            }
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

/// The player to use: the one asked for (or configured), else Spotify if it's
/// open, else Music.
/// Whether an app called `name` is installed in the usual places. Checked on
/// disk: asking AppleScript about a missing app can pop up a "Where is it?"
/// dialog.
fn app_installed(name: &str) -> bool {
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
    let bundle = format!("{name}.app");
    [
        Some(std::path::PathBuf::from("/Applications")),
        Some(std::path::PathBuf::from("/System/Applications")),
        home.map(|h| h.join("Applications")),
    ]
    .into_iter()
    .flatten()
    .any(|dir| dir.join(&bundle).exists())
}

async fn pick_player(player: Option<String>) -> String {
    if let Some(player) = player.filter(|p| !p.trim().is_empty()) {
        // What people call it; the app is "Music".
        return match player.trim().to_lowercase().as_str() {
            "apple music" | "itunes" | "music app" => "Music".to_owned(),
            _ => player,
        };
    }
    let spotify_open = osascript("application \"Spotify\" is running")
        .await
        .is_ok_and(|out| out.trim() == "true");
    if spotify_open { "Spotify" } else { "Music" }.to_owned()
}

async fn player_state(app: &str) -> String {
    osascript(&format!(
        "tell application \"{app}\" to return player state as string"
    ))
    .await
    .unwrap_or_default()
    .trim()
    .to_owned()
}

/// "Song by Artist", if something is loaded.
async fn now_playing(app: &str) -> Option<String> {
    let track = osascript(&format!(
        "tell application \"{app}\" to return (name of current track) & \" by \" & (artist of current track)"
    ))
    .await
    .ok()?;
    let track = track.trim();
    (!track.is_empty() && track != "by").then(|| track.to_owned())
}

/// AppleScript that plays the first thing in the Music library matching
/// `query`: a playlist (exact name, then containing it), then an artist,
/// album, or song. Returns `playlist:<name>`, `track:<song> by <artist>`, or
/// `none`.
pub fn music_play_script(query: &str) -> String {
    let q = query.trim().to_lowercase();
    let q = q.strip_suffix(" playlist").unwrap_or(&q);
    let q = q
        .strip_prefix("my ")
        .or_else(|| q.strip_prefix("the "))
        .unwrap_or(q);
    let q = escape(q.trim());
    format!(
        r#"tell application "Music"
set q to "{q}"
set hits to (every user playlist whose name is q)
if hits is {{}} then set hits to (every user playlist whose name contains q)
if hits is not {{}} then
play item 1 of hits
return "playlist:" & (name of item 1 of hits)
end if
set lib to library playlist 1
set hits to (every track of lib whose artist contains q)
if hits is {{}} then set hits to (every track of lib whose album contains q)
if hits is {{}} then set hits to (every track of lib whose name contains q)
if hits is {{}} then return "none"
play item 1 of hits
return "track:" & (name of item 1 of hits) & " by " & (artist of item 1 of hits)
end tell"#
    )
}

fn url_encode(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            b' ' => "%20".to_owned(),
            b => format!("%{b:02X}"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::music_play_script;

    #[test]
    fn music_play_script_quotes_the_query_safely() {
        let script = music_play_script("My Workout Playlist");
        assert!(script.contains(r#"set q to "workout""#), "{script}");
        let script = music_play_script(r#"say "hi" \ now"#);
        assert!(
            script.contains(r#"set q to "say \"hi\" \\ now""#),
            "{script}"
        );
        assert!(script.contains("every user playlist whose name is q"));
        assert!(script.contains("whose artist contains q"));
    }
}
