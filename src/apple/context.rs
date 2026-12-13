use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use tokio::process::Command;

use crate::context::Dynamic;

/// Runs a short shell command and returns trimmed stdout, or an empty string on error.
async fn run_cmd(program: &str, args: &[&str]) -> String {
    match Command::new(program).args(args).output().await {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).trim().to_owned(),
        _ => String::new(),
    }
}

/// Dynamic provider returning the frontmost macOS application and focused window title
/// (cached for 2 seconds to avoid redundant AppleScript calls).
pub fn active_app_provider() -> Dynamic {
    Dynamic::new_async("active_app", || async {
        let script = r#"tell application "System Events"
            set frontApp to name of first application process whose frontmost is true
            try
                set winTitle to name of front window of application process frontApp
                return frontApp & " — " & winTitle
            on error
                return frontApp
            end try
        end tell"#;
        let out = run_cmd("osascript", &["-e", script]).await;
        if out.is_empty() {
            "unknown".to_owned()
        } else {
            out
        }
    })
    .with_ttl(Duration::from_secs(2))
}

/// Dynamic provider returning macOS battery percentage and charging status via `pmset`
/// (cached for 30 seconds).
pub fn battery_provider() -> Dynamic {
    Dynamic::new_async("battery", || async {
        let raw = run_cmd("pmset", &["-g", "batt"]).await;
        parse_pmset_battery(&raw).unwrap_or_else(|| "unknown".to_owned())
    })
    .with_ttl(Duration::from_secs(30))
}

/// Parses `pmset -g batt` output into a concise string like `"84%, discharging, 4:12 remaining"`.
pub fn parse_pmset_battery(raw: &str) -> Option<String> {
    let line = raw.lines().find(|l| l.contains('%'))?;
    let after_tab = line.split('\t').nth(1).unwrap_or(line).trim();
    if after_tab.is_empty() {
        None
    } else {
        Some(after_tab.replace("; ", ", "))
    }
}

/// Dynamic provider returning macOS Wi-Fi network state (cached for 15 seconds).
pub fn network_provider() -> Dynamic {
    Dynamic::new_async("network", || async {
        let out = run_cmd("networksetup", &["-getairportnetwork", "en0"]).await;
        if let Some(ssid) = out.strip_prefix("Current Wi-Fi Network: ") {
            format!("wifi: {}", ssid.trim())
        } else if out.is_empty() {
            "offline or non-wifi".to_owned()
        } else {
            out
        }
    })
    .with_ttl(Duration::from_secs(15))
}

/// Dynamic provider returning macOS clipboard text (truncated to 500 chars) when
/// `enabled` is `true`; returns `"disabled"` when privacy toggle is off.
pub fn clipboard_provider(enabled: Arc<AtomicBool>) -> Dynamic {
    Dynamic::new_async("clipboard", move || {
        let flag = Arc::clone(&enabled);
        async move {
            if !flag.load(Ordering::Relaxed) {
                return "disabled".to_owned();
            }
            let text = run_cmd("pbpaste", &[]).await;
            if text.is_empty() {
                return "empty".to_owned();
            }
            let truncated: String = text.chars().take(500).collect();
            if text.chars().count() > 500 {
                format!("{truncated}...")
            } else {
                truncated
            }
        }
    })
    .with_ttl(Duration::from_secs(2))
}
