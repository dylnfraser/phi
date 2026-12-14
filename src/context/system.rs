//! Cross-platform live context providers (time, battery, network, clipboard,
//! active window), selected with `context_providers` in `fern.toml`.
//!
//! | provider     | macOS                   | Linux                                  | Windows                      |
//! |--------------|-------------------------|----------------------------------------|------------------------------|
//! | `battery`    | `pmset -g batt`         | `/sys/class/power_supply/BAT*`         | `Win32_Battery` (CIM)        |
//! | `network`    | `networksetup`          | `nmcli`, then `iwgetid`                | `netsh wlan show interfaces` |
//! | `clipboard`  | `pbpaste`               | `wl-paste`, `xclip`, `xsel`            | `Get-Clipboard`              |
//! | `active_app` | System Events           | `xdotool` (X11)                        | `GetForegroundWindow`        |
//!
//! Every provider is TTL-cached and returns `"unknown"` rather than failing.
//! All but `time` are keyword-gated: battery is only sent when the message
//! mentions battery or charging, network when it mentions wifi or internet, and
//! so on, so the model doesn't bring them up unprompted.

use std::{fs, path::Path, time::Duration};

use chrono::Local;

use crate::{
    context::Dynamic,
    platform::{Os, powershell, run, run_cmd},
};

/// Provider names accepted in `context_providers`.
pub const PROVIDERS: [&str; 5] = ["time", "battery", "network", "clipboard", "active_app"];

/// Builds the providers named in `names` (unknown names are returned separately).
pub fn build_providers(names: &[String]) -> (Vec<Dynamic>, Vec<String>) {
    let mut providers = Vec::new();
    let mut unknown = Vec::new();
    for name in names {
        match name.trim().to_ascii_lowercase().as_str() {
            "time" => providers.push(time_provider()),
            "battery" => providers.push(battery_provider()),
            "network" => providers.push(network_provider()),
            "clipboard" => providers.push(clipboard_provider()),
            "active_app" => providers.push(active_app_provider()),
            _ => unknown.push(name.clone()),
        }
    }
    (providers, unknown)
}

async fn quiet(program: &str, args: &[&str]) -> String {
    run_cmd(program, args).await.unwrap_or_default()
}

async fn quiet_ps(script: &str) -> String {
    run(powershell(script)).await.unwrap_or_default()
}

fn or_unknown(value: String) -> String {
    let value = value.trim().to_owned();
    if value.is_empty() {
        "unknown".to_owned()
    } else {
        value
    }
}

/// Local date and time, e.g. `2026-12-13][17:40:02`.
pub fn time_provider() -> Dynamic {
    Dynamic::new("time", || {
        Local::now().format("%Y-%m-%d][%H:%M:%S").to_string()
    })
}

/// Battery percentage and charging state (cached 30 seconds).
pub fn battery_provider() -> Dynamic {
    Dynamic::new_async("battery", || async {
        or_unknown(match Os::current() {
            Os::MacOs => parse_pmset_battery(&quiet("pmset", &["-g", "batt"]).await)
                .unwrap_or_default(),
            Os::Linux => linux_battery(Path::new("/sys/class/power_supply")),
            Os::Windows => parse_windows_battery(
                &quiet_ps(
                    "Get-CimInstance Win32_Battery | ForEach-Object { \"$($_.EstimatedChargeRemaining) $($_.BatteryStatus)\" }",
                )
                .await,
            ),
            Os::Other => String::new(),
        })
    })
    .with_ttl(Duration::from_secs(30))
    .with_keywords(["battery", "charge", "charging", "charged", "power", "plugged", "plug in", "unplug"])
}

/// Wi-Fi network name or offline state (cached 15 seconds).
pub fn network_provider() -> Dynamic {
    Dynamic::new_async("network", || async {
        let ssid = match Os::current() {
            Os::MacOs => quiet("networksetup", &["-getairportnetwork", "en0"])
                .await
                .strip_prefix("Current Wi-Fi Network: ")
                .map(str::to_owned),
            Os::Linux => {
                let nmcli = quiet("nmcli", &["-t", "-f", "active,ssid", "dev", "wifi"]).await;
                match parse_nmcli_ssid(&nmcli) {
                    Some(ssid) => Some(ssid),
                    None => Some(quiet("iwgetid", &["-r"]).await).filter(|s| !s.is_empty()),
                }
            }
            Os::Windows => parse_netsh_ssid(&quiet("netsh", &["wlan", "show", "interfaces"]).await),
            Os::Other => None,
        };
        match ssid {
            Some(ssid) if !ssid.trim().is_empty() => format!("wifi: {}", ssid.trim()),
            // No SSID (wired, or hidden: macOS redacts it without Location access).
            _ if has_default_route().await => "online".to_owned(),
            _ => "offline".to_owned(),
        }
    })
    .with_ttl(Duration::from_secs(15))
    .with_keywords([
        "wifi",
        "wi-fi",
        "network",
        "internet",
        "online",
        "offline",
        "connected",
        "connection",
        "signal",
    ])
}

/// Whether the OS has a default network route (i.e. is probably online).
async fn has_default_route() -> bool {
    match Os::current() {
        Os::MacOs => quiet("route", &["-n", "get", "default"])
            .await
            .contains("interface:"),
        Os::Linux => !quiet("ip", &["route", "show", "default"]).await.is_empty(),
        Os::Windows => quiet_ps(
            "(Get-NetRoute -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue | Measure-Object).Count",
        )
        .await
        .trim()
        .parse::<u32>()
        .is_ok_and(|n| n > 0),
        Os::Other => false,
    }
}

/// Clipboard text, truncated to 500 characters (cached 2 seconds). Only
/// registered when enabled, since clipboards often hold private data.
pub fn clipboard_provider() -> Dynamic {
    Dynamic::new_async("clipboard", || async {
        let text = match Os::current() {
            Os::MacOs => quiet("pbpaste", &[]).await,
            Os::Linux => {
                let mut text = quiet("wl-paste", &["--no-newline"]).await;
                if text.is_empty() {
                    text = quiet("xclip", &["-selection", "clipboard", "-o"]).await;
                }
                if text.is_empty() {
                    text = quiet("xsel", &["--clipboard", "--output"]).await;
                }
                text
            }
            Os::Windows => quiet_ps("Get-Clipboard -Raw").await,
            Os::Other => String::new(),
        };
        if text.is_empty() {
            return "empty".to_owned();
        }
        let truncated: String = text.chars().take(500).collect();
        if text.chars().count() > 500 {
            format!("{truncated}...")
        } else {
            truncated
        }
    })
    .with_ttl(Duration::from_secs(2))
    .with_keywords(["clipboard", "copied", "copy", "paste", "pasted"])
}

/// Frontmost application and window title (cached 2 seconds).
pub fn active_app_provider() -> Dynamic {
    Dynamic::new_async("active_app", || async {
        or_unknown(match Os::current() {
            Os::MacOs => {
                quiet(
                    "osascript",
                    &[
                        "-e",
                        r#"tell application "System Events"
                            set frontApp to name of first application process whose frontmost is true
                            try
                                set winTitle to name of front window of application process frontApp
                                return frontApp & " — " & winTitle
                            on error
                                return frontApp
                            end try
                        end tell"#,
                    ],
                )
                .await
            }
            Os::Linux => quiet("xdotool", &["getactivewindow", "getwindowname"]).await,
            Os::Windows => {
                quiet_ps(
                    r#"Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices; using System.Text;
public class FernFg {
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  public static string Title() { var sb = new StringBuilder(512); GetWindowText(GetForegroundWindow(), sb, 512); return sb.ToString(); }
}
'@
[FernFg]::Title()"#,
                )
                .await
            }
            Os::Other => String::new(),
        })
    })
    .with_ttl(Duration::from_secs(2))
    .with_keywords(["app", "window", "screen", "working on", "looking at", "focused", "in front of me"])
}

/// Parses `pmset -g batt` output into `"84%, discharging, 4:12 remaining"`.
pub fn parse_pmset_battery(raw: &str) -> Option<String> {
    let line = raw.lines().find(|l| l.contains('%'))?;
    let after_tab = line.split('\t').nth(1).unwrap_or(line).trim();
    if after_tab.is_empty() {
        None
    } else {
        Some(after_tab.replace("; ", ", "))
    }
}

/// Reads the first `BAT*` entry under `root` (normally `/sys/class/power_supply`).
pub fn linux_battery(root: &Path) -> String {
    let Ok(entries) = fs::read_dir(root) else {
        return String::new();
    };
    let mut batteries: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("BAT"))
        })
        .collect();
    batteries.sort();
    let Some(bat) = batteries.first() else {
        return "no battery (ac power)".to_owned();
    };
    let read = |name: &str| {
        fs::read_to_string(bat.join(name))
            .map(|s| s.trim().to_owned())
            .unwrap_or_default()
    };
    let capacity = read("capacity");
    let status = read("status").to_lowercase();
    match (capacity.is_empty(), status.is_empty()) {
        (true, _) => String::new(),
        (false, true) => format!("{capacity}%"),
        (false, false) => format!("{capacity}%, {status}"),
    }
}

/// Parses `"<percent> <BatteryStatus>"` lines from `Win32_Battery`.
pub fn parse_windows_battery(raw: &str) -> String {
    let Some(line) = raw.lines().map(str::trim).find(|l| !l.is_empty()) else {
        return "no battery (ac power)".to_owned();
    };
    let mut parts = line.split_whitespace();
    let percent = parts.next().unwrap_or("");
    // BatteryStatus: 1 = discharging, 2 = on AC, 6-9 = charging variants.
    let state = match parts.next().and_then(|s| s.parse::<u8>().ok()) {
        Some(1) => "discharging",
        Some(2) => "on ac power",
        Some(3) => "fully charged",
        Some(6..=9) => "charging",
        _ => "",
    };
    if state.is_empty() {
        format!("{percent}%")
    } else {
        format!("{percent}%, {state}")
    }
}

/// Extracts the active SSID from `nmcli -t -f active,ssid dev wifi` output.
pub fn parse_nmcli_ssid(raw: &str) -> Option<String> {
    raw.lines()
        .find_map(|l| l.strip_prefix("yes:"))
        .map(|s| s.replace("\\:", ":"))
        .filter(|s| !s.is_empty())
}

/// Extracts the SSID from `netsh wlan show interfaces` output (ignoring BSSID).
pub fn parse_netsh_ssid(raw: &str) -> Option<String> {
    raw.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key.trim() == "SSID")
            .then(|| value.trim().to_owned())
            .filter(|v| !v.is_empty())
    })
}
