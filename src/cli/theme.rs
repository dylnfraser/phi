//! Fern's terminal palette, shared by the full-screen UI and the plain
//! line-based output (REPL, `--doctor`, voice modes).
//!
//! Colors are defined once as RGB, in a dark and a light variant. Terminals
//! that advertise 24-bit color get them as-is; everything else gets the
//! nearest xterm-256 color, so the look stays consistent instead of falling
//! apart into garbled escapes.

use std::{
    io::IsTerminal,
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

pub type Rgb = (u8, u8, u8);

/// One set of colors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    /// Fern green: the brand color (assistant marker, prompt, highlights).
    pub accent: Rgb,
    /// Cool blue for the user's side and choice values.
    pub accent_alt: Rgb,
    /// Primary text.
    pub text: Rgb,
    /// Secondary text (descriptions, system notes).
    pub subtle: Rgb,
    /// Tertiary text (hints, metadata).
    pub muted: Rgb,
    /// Borders and inactive gauge segments.
    pub dim: Rgb,
    /// Background of the selected row.
    pub surface: Rgb,
    pub warn: Rgb,
    pub error: Rgb,
}

pub const DARK: Palette = Palette {
    accent: (126, 231, 170),
    accent_alt: (130, 170, 255),
    text: (226, 230, 236),
    subtle: (160, 168, 182),
    muted: (104, 112, 128),
    dim: (60, 66, 80),
    surface: (32, 38, 48),
    warn: (240, 192, 110),
    error: (255, 122, 140),
};

pub const LIGHT: Palette = Palette {
    accent: (18, 138, 78),
    accent_alt: (40, 92, 204),
    text: (28, 32, 40),
    subtle: (78, 86, 100),
    muted: (128, 136, 150),
    dim: (196, 202, 212),
    surface: (230, 238, 233),
    warn: (176, 110, 0),
    error: (200, 36, 68),
};

/// The `theme` setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThemeMode {
    /// Follow the terminal's background where it can be detected.
    #[default]
    Auto,
    Dark,
    Light,
}

impl ThemeMode {
    pub const NAMES: &'static [&'static str] = &["auto", "dark", "light"];

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "dark" => Some(Self::Dark),
            "light" => Some(Self::Light),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }
}

static LIGHT_ON: AtomicBool = AtomicBool::new(false);

/// Switches the palette. Takes effect on the next frame / printed line.
pub fn set_mode(mode: ThemeMode) {
    let light = match mode {
        ThemeMode::Auto => detect_light(),
        ThemeMode::Dark => false,
        ThemeMode::Light => true,
    };
    LIGHT_ON.store(light, Ordering::Relaxed);
}

/// The active palette.
pub fn palette() -> &'static Palette {
    if LIGHT_ON.load(Ordering::Relaxed) {
        &LIGHT
    } else {
        &DARK
    }
}

/// The background the terminal reported (light or not), if it was asked.
static PROBED: OnceLock<bool> = OnceLock::new();

/// Best guess at whether the terminal has a light background: what the
/// terminal reported to [`probe_background`], else `COLORFGBG` when the
/// terminal sets it, else (for Terminal.app, whose default profile follows
/// the system appearance) the macOS appearance. Dark otherwise.
fn detect_light() -> bool {
    if let Some(&light) = PROBED.get() {
        return light;
    }
    static GUESS: OnceLock<bool> = OnceLock::new();
    *GUESS.get_or_init(|| {
        if let Ok(v) = std::env::var("COLORFGBG")
            && let Some(bg) = v.rsplit(';').next().and_then(|b| b.parse::<u8>().ok())
        {
            return matches!(bg, 7 | 15);
        }
        if cfg!(target_os = "macos")
            && std::env::var("TERM_PROGRAM").as_deref() == Ok("Apple_Terminal")
        {
            // Prints "Dark" in dark mode; fails (key unset) in light mode.
            return std::process::Command::new("defaults")
                .args(["read", "-g", "AppleInterfaceStyle"])
                .output()
                .is_ok_and(|o| !String::from_utf8_lossy(&o.stdout).contains("Dark"));
        }
        false
    })
}

/// Asks the terminal for its background color (OSC 11) and remembers whether
/// it is light. Call once, in raw mode, before anything else reads input.
///
/// A cursor-position request follows the question; every terminal answers
/// that one, and in order, so there's no waiting out a timeout on terminals
/// that ignore OSC 11. Keys typed during the (few-millisecond) exchange are
/// lost.
#[cfg(unix)]
pub fn probe_background() {
    use std::{
        io::Write,
        time::{Duration, Instant},
    };
    let mut out = std::io::stdout();
    if out
        .write_all(b"\x1b]11;?\x1b\\\x1b[6n")
        .and_then(|()| out.flush())
        .is_err()
    {
        return;
    }
    let deadline = Instant::now() + Duration::from_millis(300);
    let mut reply = Vec::new();
    while !cursor_reply_seen(&reply) {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        let mut pfd = libc::pollfd {
            fd: libc::STDIN_FILENO,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd, and a buffer of the length passed to read.
        let ready = unsafe { libc::poll(&raw mut pfd, 1, left.as_millis() as libc::c_int) };
        if ready <= 0 {
            break;
        }
        let mut chunk = [0u8; 256];
        let n = unsafe { libc::read(libc::STDIN_FILENO, chunk.as_mut_ptr().cast(), chunk.len()) };
        if n <= 0 {
            break;
        }
        reply.extend_from_slice(&chunk[..n as usize]);
    }
    if let Some(rgb) = parse_background_reply(&reply) {
        let _ = PROBED.set(is_light(rgb));
    }
}

#[cfg(not(unix))]
pub fn probe_background() {}

/// Whether `bytes` holds a cursor position report (`ESC [ row ; col R`).
#[cfg(any(unix, test))]
fn cursor_reply_seen(bytes: &[u8]) -> bool {
    bytes.windows(2).enumerate().any(|(i, w)| {
        w == b"\x1b["
            && bytes[i + 2..]
                .iter()
                .position(|&b| b == b'R')
                .is_some_and(|end| {
                    let body = &bytes[i + 2..i + 2 + end];
                    !body.is_empty() && body.iter().all(|b| b.is_ascii_digit() || *b == b';')
                })
    })
}

/// The color in an OSC 11 reply: `ESC ] 11 ; rgb:RRRR/GGGG/BBBB` (1-4 hex
/// digits per channel), ended by BEL or ST.
pub fn parse_background_reply(bytes: &[u8]) -> Option<Rgb> {
    let text = String::from_utf8_lossy(bytes);
    let start = text.find("]11;rgb:")? + "]11;rgb:".len();
    let body: String = text[start..]
        .chars()
        .take_while(|c| c.is_ascii_hexdigit() || *c == '/')
        .collect();
    let mut channels = body.split('/').map(|h| {
        let max = 16u32.checked_pow(h.len() as u32)?.checked_sub(1)?;
        let v = u32::from_str_radix(h, 16).ok()?;
        (!h.is_empty() && h.len() <= 4).then(|| (v * 255 / max) as u8)
    });
    let rgb = (channels.next()??, channels.next()??, channels.next()??);
    channels.next().is_none().then_some(rgb)
}

/// Perceived brightness above the midpoint.
pub fn is_light((r, g, b): Rgb) -> bool {
    0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b) > 127.5
}

pub fn accent() -> Rgb {
    palette().accent
}
pub fn accent_alt() -> Rgb {
    palette().accent_alt
}
pub fn text() -> Rgb {
    palette().text
}
pub fn subtle() -> Rgb {
    palette().subtle
}
pub fn muted() -> Rgb {
    palette().muted
}
pub fn dim() -> Rgb {
    palette().dim
}
pub fn surface() -> Rgb {
    palette().surface
}
pub fn warn() -> Rgb {
    palette().warn
}
pub fn error() -> Rgb {
    palette().error
}

/// Whether the terminal renders 24-bit color.
pub fn truecolor() -> bool {
    static TRUECOLOR: OnceLock<bool> = OnceLock::new();
    *TRUECOLOR.get_or_init(|| {
        let var = |k: &str| std::env::var(k).unwrap_or_default().to_lowercase();
        let colorterm = var("COLORTERM");
        if colorterm.contains("truecolor") || colorterm.contains("24bit") {
            return true;
        }
        let program = var("TERM_PROGRAM");
        let term = var("TERM");
        [
            "iterm", "wezterm", "ghostty", "vscode", "warp", "rio", "tabby", "hyper",
        ]
        .iter()
        .any(|p| program.contains(p))
            || ["kitty", "ghostty", "alacritty", "foot", "wezterm", "direct"]
                .iter()
                .any(|t| term.contains(t))
    })
}

/// The xterm-256 palette index closest to `rgb` (6x6x6 cube or gray ramp).
pub fn nearest_256((r, g, b): Rgb) -> u8 {
    const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let cube = |v: u8| -> usize {
        LEVELS
            .iter()
            .enumerate()
            .min_by_key(|(_, l)| (i32::from(**l) - i32::from(v)).abs())
            .map_or(0, |(i, _)| i)
    };
    let (ri, gi, bi) = (cube(r), cube(g), cube(b));
    let cube_rgb = (LEVELS[ri], LEVELS[gi], LEVELS[bi]);
    let avg = (u16::from(r) + u16::from(g) + u16::from(b)) / 3;
    let gray_i = ((i32::from(avg) - 8).max(0) / 10).min(23) as u8;
    let gray_v = 8 + gray_i * 10;
    let dist = |(x, y, z): Rgb| {
        let d = |a: u8, b: u8| (i32::from(a) - i32::from(b)).pow(2);
        d(x, r) + d(y, g) + d(z, b)
    };
    // Near-grays (a slight tint, like most UI grays) go to the gray ramp: the
    // cube's nearest match can be a visibly colored step (a bluish gray
    // turning purple).
    let spread = r.max(g).max(b) - r.min(g).min(b);
    if spread <= 32 {
        // The ramp, or one of the cube's pure grays (exact black and white).
        let li = cube(avg as u8);
        let level = LEVELS[li];
        return if dist((level, level, level)) < dist((gray_v, gray_v, gray_v)) {
            16 + 43 * li as u8
        } else {
            232 + gray_i
        };
    }
    if dist((gray_v, gray_v, gray_v)) < dist(cube_rgb) {
        232 + gray_i
    } else {
        16 + (36 * ri + 6 * gi + bi) as u8
    }
}

/// Linear blend from `a` to `b` (`t` in 0..=1).
pub fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    let lerp = |x: u8, y: u8| (f32::from(x) + (f32::from(y) - f32::from(x)) * t).round() as u8;
    (lerp(a.0, b.0), lerp(a.1, b.1), lerp(a.2, b.2))
}

/// Whether plain (non-TUI) output to stdout should be colored.
pub fn color_stdout() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal())
}

/// Whether plain output to stderr should be colored.
pub fn color_stderr() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NO_COLOR").is_none() && std::io::stderr().is_terminal())
}

/// SGR foreground sequence for `rgb`.
fn fg_code(rgb: Rgb) -> String {
    if truecolor() {
        format!("\x1b[38;2;{};{};{}m", rgb.0, rgb.1, rgb.2)
    } else {
        format!("\x1b[38;5;{}m", nearest_256(rgb))
    }
}

/// `text` in `rgb` for stdout (plain when color is off).
pub fn paint(text: &str, rgb: Rgb) -> String {
    paint_if(color_stdout(), text, rgb, false)
}

/// Bold `text` in `rgb` for stdout.
pub fn paint_bold(text: &str, rgb: Rgb) -> String {
    paint_if(color_stdout(), text, rgb, true)
}

/// `text` in `rgb` for stderr.
pub fn paint_err(text: &str, rgb: Rgb) -> String {
    paint_if(color_stderr(), text, rgb, false)
}

fn paint_if(on: bool, text: &str, rgb: Rgb, bold: bool) -> String {
    if !on {
        return text.to_owned();
    }
    let bold = if bold { "\x1b[1m" } else { "" };
    format!("{bold}{}{text}\x1b[0m", fg_code(rgb))
}

/// The plain-output error prefix: `✕ ` in red.
pub fn error_prefix() -> String {
    paint_err("✕ ", error())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_256_picks_cube_and_gray() {
        assert_eq!(nearest_256((0, 0, 0)), 16);
        assert_eq!(nearest_256((255, 255, 255)), 231);
        assert_eq!(nearest_256((255, 0, 0)), 196);
        // A mid gray lands on the gray ramp, not the cube.
        assert!((232..=255).contains(&nearest_256((128, 128, 128))));
        // So does a bluish UI gray (the cube would make it purple).
        assert!((232..=255).contains(&nearest_256((104, 112, 128))));
        // Saturated colors stay colors.
        assert_eq!(nearest_256((126, 231, 170)), 115);
    }

    #[test]
    fn mix_blends_endpoints() {
        assert_eq!(mix((0, 0, 0), (200, 100, 50), 0.0), (0, 0, 0));
        assert_eq!(mix((0, 0, 0), (200, 100, 50), 1.0), (200, 100, 50));
        assert_eq!(mix((0, 0, 0), (200, 100, 50), 0.5), (100, 50, 25));
    }

    #[test]
    fn background_replies_parse() {
        let white = b"\x1b]11;rgb:ffff/ffff/ffff\x1b\\\x1b[12;1R";
        assert_eq!(parse_background_reply(white), Some((255, 255, 255)));
        assert!(is_light((255, 255, 255)));
        let dark = b"\x1b]11;rgb:1e/1e/2e\x07";
        assert_eq!(parse_background_reply(dark), Some((30, 30, 46)));
        assert!(!is_light((30, 30, 46)));
        assert_eq!(parse_background_reply(b"\x1b[3;1R"), None);
        assert!(cursor_reply_seen(b"junk\x1b[3;14R"));
        assert!(!cursor_reply_seen(b"\x1b]11;rgb:ffff/ffff/ffff\x07"));
    }
}
