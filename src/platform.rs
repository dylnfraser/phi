//! Cross-platform OS helpers (desktop notifications, speech synthesis commands).
//!
//! Each helper picks the native tool for the current OS:
//!
//! | helper   | macOS       | Linux                   | Windows             |
//! |----------|-------------|-------------------------|---------------------|
//! | notify   | `osascript` | `notify-send`           | PowerShell balloon  |
//! | speech   | `say`       | `espeak-ng` / `spd-say` | PowerShell SAPI     |
//!
//! OS control (volume, media, apps, files, screenshots) lives in [`crate::system`].

use tokio::process::Command;

/// The operating system Fern is running on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Os {
    MacOs,
    Linux,
    Windows,
    Other,
}

impl Os {
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::Other
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::MacOs => "macos",
            Self::Linux => "linux",
            Self::Windows => "windows",
            Self::Other => "other",
        }
    }
}

fn escape_double_quoted(input: &str) -> String {
    input.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Escapes text for a single-quoted PowerShell string literal.
pub fn escape_powershell(input: &str) -> String {
    input.replace('\'', "''")
}

/// Shows a desktop notification. Failures are ignored (notifications are best-effort).
pub async fn notify(title: &str, body: &str) {
    let mut cmd = match Os::current() {
        Os::MacOs => {
            let mut c = Command::new("osascript");
            c.args([
                "-e",
                &format!(
                    "display notification \"{}\" with title \"{}\" sound name \"Glass\"",
                    escape_double_quoted(body),
                    escape_double_quoted(title)
                ),
            ]);
            c
        }
        Os::Linux => {
            let mut c = Command::new("notify-send");
            c.args([title, body]);
            c
        }
        Os::Windows => powershell(&format!(
            "Add-Type -AssemblyName System.Windows.Forms; \
             $n = New-Object System.Windows.Forms.NotifyIcon; \
             $n.Icon = [System.Drawing.SystemIcons]::Information; \
             $n.Visible = $true; \
             $n.ShowBalloonTip(5000, '{}', '{}', 'Info'); \
             Start-Sleep -Seconds 6; $n.Dispose()",
            escape_powershell(title),
            escape_powershell(body)
        )),
        Os::Other => return,
    };
    let _ = cmd.output().await;
}

/// Builds the platform speech command for `text`, or `None` if unsupported.
///
/// `voice` and `rate_wpm` are honored where the platform tool supports them.
pub fn speech_command(voice: Option<&str>, rate_wpm: Option<u32>, text: &str) -> Option<Command> {
    match Os::current() {
        Os::MacOs => {
            let mut c = Command::new("say");
            if let Some(v) = voice {
                c.args(["-v", v]);
            }
            if let Some(r) = rate_wpm {
                c.args(["-r", &r.to_string()]);
            }
            c.arg(text);
            Some(c)
        }
        Os::Linux => {
            let bin = which("espeak-ng")
                .or_else(|| which("espeak"))
                .or_else(|| which("spd-say"))?;
            let mut c = Command::new(&bin);
            let is_spd = bin.ends_with("spd-say");
            if let Some(v) = voice {
                c.args([if is_spd { "-y" } else { "-v" }, v]);
            }
            if let Some(r) = rate_wpm
                && !is_spd
            {
                c.args(["-s", &r.to_string()]);
            }
            if is_spd {
                c.arg("-w");
            }
            c.arg(text);
            Some(c)
        }
        Os::Windows => {
            let mut script = String::from(
                "Add-Type -AssemblyName System.Speech; \
                 $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; ",
            );
            if let Some(v) = voice {
                script.push_str(&format!("$s.SelectVoice('{}'); ", escape_powershell(v)));
            }
            script.push_str(&format!("$s.Speak('{}')", escape_powershell(text)));
            Some(powershell(&script))
        }
        Os::Other => None,
    }
}

/// Builds a `powershell` command running `script`, passed base64-encoded via
/// `-EncodedCommand` so quotes and newlines survive Windows argument parsing.
pub fn powershell(script: &str) -> Command {
    let utf16: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let mut c = Command::new("powershell");
    c.args([
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-EncodedCommand",
        &base64(&utf16),
    ]);
    c
}

/// Runs `cmd` to completion, returning trimmed stdout or trimmed stderr on failure.
pub async fn run(mut cmd: Command) -> Result<String, String> {
    let program = cmd.as_std().get_program().to_string_lossy().into_owned();
    let out = cmd
        .output()
        .await
        .map_err(|e| format!("failed to run {program}: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        Err(if err.is_empty() {
            format!("{program} exited with {}", out.status)
        } else {
            err
        })
    }
}

/// Convenience wrapper: `run(Command::new(program).args(args))`.
pub async fn run_cmd(program: &str, args: &[&str]) -> Result<String, String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    run(cmd).await
}

/// Standard base64 (RFC 4648) with padding.
pub fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(TABLE[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Returns the full path of `program` if found on `PATH`.
pub fn which(program: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    let exts: &[&str] = if cfg!(windows) {
        &["", ".exe", ".cmd", ".bat"]
    } else {
        &[""]
    };
    std::env::split_paths(&path).find_map(|dir| {
        exts.iter().find_map(|ext| {
            let candidate = dir.join(format!("{program}{ext}"));
            candidate
                .is_file()
                .then(|| candidate.to_string_lossy().into_owned())
        })
    })
}
