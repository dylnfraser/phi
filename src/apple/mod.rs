//! Apple ecosystem integration. Tools, context providers, and AppleScript
//! helpers compile only on macOS with the `macos` Cargo feature (`cfg(fern_macos)`).
//! Native framework hooks sit behind their own sub-features:
//!
//! - [`eventkit`]: Calendar & Reminders via EventKit (`eventkit` feature, `eventkit-rs`)
//! - [`vision`]: on-device screen OCR via Apple Vision (`vision` feature, `objc2-vision`)
//!
//! Tools choose a backend at runtime through [`AppleBackend`], configurable in
//! `fern.toml` or with `FERN_*_BACKEND` environment variables.

#[cfg(fern_macos)]
pub mod context;
pub mod eventkit;
#[cfg(fern_macos)]
pub mod tools;
pub mod vision;

#[cfg(fern_macos)]
pub use tools::{CalendarTool, NotesTool, RemindersTool, ShortcutsTool, applescript_date_block};

#[cfg(fern_macos)]
/// Escapes `"` and `\` for embedding user text in AppleScript string literals.
pub fn escape_applescript(input: &str) -> String {
    input.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(fern_macos)]
/// Runs an AppleScript snippet via `osascript`, returning trimmed stdout.
pub async fn run_osascript(script: &str) -> Result<String, String> {
    let out = tokio::process::Command::new("osascript")
        .args(["-e", script])
        .output()
        .await
        .map_err(|e| format!("failed to run osascript: {e}"))?;

    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_owned())
    }
}

/// Which implementation an Apple-ecosystem tool should use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AppleBackend {
    /// Native framework bindings when compiled in, otherwise AppleScript.
    #[default]
    Auto,
    /// Native framework bindings only (errors if the feature is not compiled in).
    Native,
    /// AppleScript via `osascript` only.
    AppleScript,
}

impl AppleBackend {
    /// Parses `auto`, `native` (alias `eventkit`/`vision`), or `applescript`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(Self::Auto),
            "native" | "eventkit" | "vision" => Some(Self::Native),
            "applescript" | "osascript" => Some(Self::AppleScript),
            _ => None,
        }
    }

    /// Resolves whether to use the native path, given whether it was compiled in.
    pub fn use_native(self, native_available: bool) -> Result<bool, String> {
        match self {
            Self::Auto => Ok(native_available),
            Self::Native if native_available => Ok(true),
            Self::Native => {
                Err("native backend requested but fern was built without it".to_owned())
            }
            Self::AppleScript => Ok(false),
        }
    }
}
