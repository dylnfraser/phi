//! The Caramel-2 voice (optional, `tts_engine = "caramel"`): a natural
//! sounding local voice from <https://github.com/naklecha/caramel-2>, run by a
//! small Python helper that keeps the model loaded and plays sentences as Fern
//! writes them. Fern speaks with the system voice while the helper loads, and
//! whenever it isn't installed or fails.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, Command},
    sync::mpsc,
};

/// The helper, written next to the install when the voice starts.
const HELPER: &str = include_str!("caramel_voice.py");
const HELPER_NAME: &str = "fern_caramel_voice.py";

/// The voices Caramel-2 has.
pub const VOICES: &[&str] = &["caramel-2-female", "caramel-2-male"];

/// Quality levels, fastest first: `fast` (7 flow steps), `balanced` (10),
/// `high` (16), `best` (16, plus mastering as the audio is made). Higher sounds smoother and less strained, but takes longer.
pub const QUALITIES: &[&str] = &["fast", "balanced", "high", "best"];

/// Where Caramel-2 is installed by default: `~/.local/share/fern/caramel-2`.
pub fn default_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join(".local/share/fern/caramel-2")
}

/// What's missing for the Caramel voice in `dir`, if anything (for
/// `fern --doctor` and to decide whether to start it).
pub fn missing(dir: &Path) -> Option<String> {
    if !cfg!(target_os = "macos") {
        return Some("Caramel-2 runs on Apple Silicon Macs only".to_owned());
    }
    if !dir.join("caramel.py").is_file() {
        return Some(format!("Caramel-2 isn't installed in {}", dir.display()));
    }
    if !python(dir).is_file() {
        return Some(format!("no Python environment in {}/.venv", dir.display()));
    }
    for file in [
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        "vocoder.safetensors",
        "voices.safetensors",
    ] {
        if !dir.join("weights").join(file).is_file() {
            return Some(format!("weights/{file} is missing in {}", dir.display()));
        }
    }
    if crate::platform::which("ffplay").is_none() {
        return Some("ffplay (part of ffmpeg) isn't installed".to_owned());
    }
    None
}

fn python(dir: &Path) -> PathBuf {
    dir.join(".venv/bin/python")
}

/// A sentence sent to the helper: what to do once it has played (`true`)
/// or couldn't be (`false`, so it can be said with the system voice).
struct Sent {
    on_done: Box<dyn FnOnce(bool) + Send>,
}

/// How long replies wait for the helper to load before the system voice
/// takes them instead. Loading takes a few seconds, longer when macOS is
/// swapping; without the wait, every reply in that time came out in the
/// system voice.
const LOAD_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// The running helper.
pub struct CaramelVoice {
    stdin: Mutex<Option<mpsc::UnboundedSender<String>>>,
    started: std::time::Instant,
    /// How far loading has got: 0 starting, 1 loading the model, 2 warming up.
    stage: Arc<std::sync::atomic::AtomicU8>,
    ready: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    next_id: AtomicU64,
    sent: Arc<Mutex<HashMap<u64, Sent>>>,
}

impl CaramelVoice {
    /// Starts the helper for the install in `dir` (it loads and warms up in
    /// the background; [`CaramelVoice::is_ready`] says when it can speak).
    pub fn start(dir: &Path, voice: &str, quality: &str) -> Result<Arc<Self>, String> {
        if let Some(why) = missing(dir) {
            return Err(why);
        }
        let script = dir.join(HELPER_NAME);
        if std::fs::read_to_string(&script).ok().as_deref() != Some(HELPER) {
            std::fs::write(&script, HELPER)
                .map_err(|e| format!("couldn't write the helper: {e}"))?;
        }
        let voice = if VOICES.contains(&voice) {
            voice
        } else {
            VOICES[0]
        };
        let mut child: Child = Command::new(python(dir))
            .arg(&script)
            .arg(dir)
            .arg(voice)
            .arg(if QUALITIES.contains(&quality) {
                quality
            } else {
                "best"
            })
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            // FERN_CARAMEL_DEBUG=1: the helper's timings, on Fern's stderr.
            .stderr(if std::env::var_os("FERN_CARAMEL_DEBUG").is_some() {
                Stdio::inherit()
            } else {
                Stdio::null()
            })
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| format!("couldn't start Caramel-2: {e}"))?;
        let mut child_in: ChildStdin = child.stdin.take().ok_or("no helper input")?;
        let child_out = child.stdout.take().ok_or("no helper output")?;
        let ready = Arc::new(AtomicBool::new(false));
        let stage = Arc::new(std::sync::atomic::AtomicU8::new(0));
        let alive = Arc::new(AtomicBool::new(true));
        let sent: Arc<Mutex<HashMap<u64, Sent>>> = Arc::default();

        // Writes, in order, from any thread.
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        tokio::spawn(async move {
            while let Some(line) = rx.recv().await {
                if child_in.write_all(line.as_bytes()).await.is_err()
                    || child_in.flush().await.is_err()
                {
                    break;
                }
            }
        });
        // Reads "loading", "warming", "ready", "done <id>", "error <id> ...".
        {
            let ready = Arc::clone(&ready);
            let stage = Arc::clone(&stage);
            let alive = Arc::clone(&alive);
            let sent = Arc::clone(&sent);
            tokio::spawn(async move {
                let mut lines = BufReader::new(child_out).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let mut words = line.split_whitespace();
                    match words.next() {
                        Some("loading") => stage.store(1, Ordering::SeqCst),
                        Some("warming") => stage.store(2, Ordering::SeqCst),
                        Some("ready") => ready.store(true, Ordering::SeqCst),
                        Some(kind @ ("done" | "error")) => {
                            let id = words.next().and_then(|w| w.parse::<u64>().ok());
                            let done = id.and_then(|id| {
                                sent.lock().unwrap_or_else(|p| p.into_inner()).remove(&id)
                            });
                            if let Some(done) = done {
                                (done.on_done)(kind == "done");
                            }
                        }
                        _ => {}
                    }
                }
                // The helper quit: everything still waiting is said another way.
                alive.store(false, Ordering::SeqCst);
                ready.store(false, Ordering::SeqCst);
                let left: Vec<Sent> = sent
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .drain()
                    .map(|(_, s)| s)
                    .collect();
                for s in left {
                    (s.on_done)(false);
                }
                let _ = child.wait().await;
            });
        }
        Ok(Arc::new(Self {
            stdin: Mutex::new(Some(tx)),
            started: std::time::Instant::now(),
            stage,
            ready,
            alive,
            next_id: AtomicU64::new(1),
            sent,
        }))
    }

    /// Whether the model is loaded and the helper is running.
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::SeqCst) && self.alive.load(Ordering::SeqCst)
    }

    /// While it loads: what it's doing ("loading voice") and for how long.
    pub fn loading(&self) -> Option<(&'static str, std::time::Duration)> {
        if self.is_ready() || !self.is_alive() {
            return None;
        }
        let what = match self.stage.load(Ordering::SeqCst) {
            0 => "starting voice",
            1 => "loading voice",
            _ => "warming up voice",
        };
        Some((what, self.started.elapsed()))
    }

    /// Whether it's worth queueing a sentence: ready, or still loading but
    /// recently started (the helper speaks what's queued once it's loaded).
    pub fn will_speak(&self) -> bool {
        self.is_ready() || (self.is_alive() && self.started.elapsed() < LOAD_WAIT)
    }

    /// Whether the helper is still running (loading or ready).
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    /// Queues `text`; `on_done(true)` once it has played, `on_done(false)`
    /// if it couldn't be (with `text`, to say another way).
    /// `starts_reply`: the first sentence of a reply (nothing else playing).
    pub fn say(
        &self,
        text: &str,
        starts_reply: bool,
        on_done: impl FnOnce(bool) + Send + 'static,
    ) -> bool {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let mut said = speakable(text);
        if starts_reply {
            said = with_lead_in(&said);
        }
        let line = serde_json::json!({ "say": said, "id": id }).to_string() + "\n";
        self.sent.lock().unwrap_or_else(|p| p.into_inner()).insert(
            id,
            Sent {
                on_done: Box::new(on_done),
            },
        );
        let ok = self
            .stdin
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .is_some_and(|tx| tx.send(line).is_ok());
        if !ok
            && let Some(s) = self
                .sent
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&id)
        {
            (s.on_done)(false);
        }
        ok
    }

    /// Stops what's playing and drops what's queued.
    pub fn stop(&self) {
        if let Some(tx) = self
            .stdin
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            let _ = tx.send("{\"stop\": true}\n".to_owned());
        }
    }
}

/// A short reply that opens cold ("timer set for thirty minutes") with
/// "okay, " in front: Caramel-2 garbled the first word of such lines in
/// listening tests, and said it clearly after "okay,". Longer sentences, and
/// ones that already open with an acknowledgment, are left alone.
pub fn with_lead_in(text: &str) -> String {
    const OPENERS: &[&str] = &[
        "okay", "ok", "sure", "got", "done", "alright", "yes", "yep", "no", "nope", "hey", "hi",
        "hmm", "oh", "ooh", "sorry", "thanks", "so", "well",
    ];
    let words: Vec<&str> = text.split_whitespace().collect();
    let first = words
        .first()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .unwrap_or_default();
    if words.is_empty() || words.len() > 6 || OPENERS.contains(&first.as_str()) {
        text.to_owned()
    } else {
        format!("okay, {text}")
    }
}

/// `text` as it should be read aloud: numbers, times, and units in words
/// ("8:30" -> "eight thirty", "25%" -> "twenty-five percent", "61°F" ->
/// "sixty-one degrees"). Caramel-2 garbles digits, and runs short lines with
/// numbers together.
pub fn speakable(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        // "#2" is "number two".
        if c == '#' && chars.get(i + 1).is_some_and(char::is_ascii_digit) {
            out.push_str("number ");
            i += 1;
            continue;
        }
        // An aside in parentheses: a short pause either side, not "paren".
        if matches!(c, '(' | ')') {
            out.push_str(", ");
            i += 1;
            continue;
        }
        if !c.is_ascii_digit() {
            out.push(c);
            i += 1;
            continue;
        }
        // A number, maybe a time ("8:30") or a decimal ("3.5").
        let start = i;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
        let whole: String = chars[start..i].iter().collect();
        // Part of a word ("mp3", "4k"): leave it.
        let glued_before = start > 0 && chars[start - 1].is_alphabetic();
        if glued_before {
            out.push_str(&whole);
            continue;
        }
        let digit_at = |j: usize| chars.get(j).is_some_and(char::is_ascii_digit);
        if chars.get(i) == Some(&':') && digit_at(i + 1) && digit_at(i + 2) && !digit_at(i + 3) {
            let hour: u64 = whole.parse().unwrap_or(0);
            let minute: u64 = chars[i + 1..i + 3]
                .iter()
                .collect::<String>()
                .parse()
                .unwrap_or(0);
            out.push_str(&number_words(hour));
            match minute {
                0 => {
                    // "8:00 pm" -> "eight p m"; "8:00" -> "eight o'clock".
                    let rest: String = chars[i + 3..].iter().collect();
                    if !starts_with_meridiem(&rest) {
                        out.push_str(" o'clock");
                    }
                }
                1..=9 => {
                    out.push_str(" oh ");
                    out.push_str(&number_words(minute));
                }
                _ => {
                    out.push(' ');
                    out.push_str(&number_words(minute));
                }
            }
            i += 3;
            continue;
        }
        if chars.get(i) == Some(&'.') && digit_at(i + 1) {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            out.push_str(&number_words(whole.parse().unwrap_or(0)));
            out.push_str(" point");
            for d in &chars[i + 1..j] {
                out.push(' ');
                out.push_str(&number_words(u64::from(d.to_digit(10).unwrap_or(0))));
            }
            i = j;
            continue;
        }
        // "7am", "30m", "5min": the letters are their own word, and time
        // units are said in full.
        if chars.get(i).is_some_and(|c| c.is_alphabetic()) {
            let n = whole.parse::<u64>().ok().filter(|_| whole.len() <= 9);
            let words = n.map_or_else(|| whole.clone(), number_words);
            let mut j = i;
            while j < chars.len() && chars[j].is_alphabetic() {
                j += 1;
            }
            let letters: String = chars[i..j].iter().collect::<String>().to_lowercase();
            let unit = match letters.as_str() {
                "h" | "hr" | "hrs" => Some("hour"),
                "m" | "min" | "mins" => Some("minute"),
                "s" | "sec" | "secs" => Some("second"),
                _ => None,
            };
            out.push_str(&words);
            out.push(' ');
            if let Some(unit) = unit {
                out.push_str(unit);
                if n != Some(1) {
                    out.push('s');
                }
                i = j;
            }
            continue;
        }
        match whole.parse::<u64>() {
            Ok(n) if whole.len() <= 9 => out.push_str(&number_words(n)),
            // Long digit strings (codes, phone numbers): one digit at a time.
            _ => {
                let spelled: Vec<String> = whole
                    .chars()
                    .map(|d| number_words(u64::from(d.to_digit(10).unwrap_or(0))))
                    .collect();
                out.push_str(&spelled.join(" "));
            }
        }
    }
    // Units and symbols after numbers.
    let out = out
        .replace("°F", " degrees")
        .replace("°C", " degrees celsius")
        .replace('°', " degrees")
        .replace('%', " percent");
    // "6:30 pm" / "7am": letters, so they aren't read as words.
    let mut words: Vec<String> = Vec::new();
    for word in out.split(' ') {
        let lower = word.to_lowercase();
        let core = lower.trim_end_matches(['.', ',', '!', '?', ';', ':']);
        let tail = &word[core.len().min(word.len())..];
        let spoken = match core {
            "am" | "a.m" | "a.m." => Some("a m"),
            "pm" | "p.m" | "p.m." => Some("p m"),
            _ => None,
        };
        // "am" only after a number ("i am" stays).
        let after_number = words
            .last()
            .is_some_and(|w| w.ends_with(|c: char| c.is_alphabetic()) && is_number_word(w));
        match spoken {
            Some(s) if after_number => words.push(format!("{s}{tail}")),
            _ => words.push(word.to_owned()),
        }
    }
    let spoken = words
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    // Commas the parentheses left doubled or dangling (", ," / " ,").
    let mut tidy = spoken.replace(" ,", ",");
    while tidy.contains(",,") {
        tidy = tidy.replace(",,", ",");
    }
    tidy.trim_matches([',', ' ']).replace(",.", ".")
}

fn starts_with_meridiem(rest: &str) -> bool {
    let r = rest.trim_start().to_lowercase();
    ["am", "pm", "a.m", "p.m"]
        .iter()
        .any(|m| r.starts_with(m) && !r[m.len()..].starts_with(|c: char| c.is_alphabetic()))
}

fn is_number_word(word: &str) -> bool {
    const WORDS: &[&str] = &[
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "o'clock",
    ];
    let w = word.to_lowercase();
    let last = w.rsplit(['-', ' ']).next().unwrap_or(&w);
    WORDS.contains(&last)
}

/// `n` in words: 25 -> "twenty-five", 1200 -> "one thousand two hundred".
pub fn number_words(n: u64) -> String {
    const ONES: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    fn below_thousand(n: u64) -> String {
        let mut parts = Vec::new();
        if n >= 100 {
            parts.push(format!("{} hundred", ONES[(n / 100) as usize]));
        }
        let rest = n % 100;
        if rest > 0 || n == 0 {
            parts.push(if rest < 20 {
                ONES[rest as usize].to_owned()
            } else if rest.is_multiple_of(10) {
                TENS[(rest / 10) as usize].to_owned()
            } else {
                format!(
                    "{}-{}",
                    TENS[(rest / 10) as usize],
                    ONES[(rest % 10) as usize]
                )
            });
        }
        parts.join(" ")
    }
    if n < 1000 {
        return below_thousand(n);
    }
    let mut parts = Vec::new();
    for (scale, name) in [
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1000, "thousand"),
    ] {
        if n >= scale && !(n / scale).is_multiple_of(1000) {
            parts.push(format!("{} {name}", below_thousand((n / scale) % 1000)));
        }
    }
    if !n.is_multiple_of(1000) {
        parts.push(below_thousand(n % 1000));
    }
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_times_are_read_as_words() {
        assert_eq!(
            speakable("you've got pilates at 8:30 tomorrow morning."),
            "you've got pilates at eight thirty tomorrow morning."
        );
        assert_eq!(
            speakable("timer set for 25 minutes."),
            "timer set for twenty-five minutes."
        );
        assert_eq!(
            speakable("added piano on work, wed at 6:30 pm."),
            "added piano on work, wed at six thirty p m."
        );
        assert_eq!(speakable("lunch at 12:05"), "lunch at twelve oh five");
        assert_eq!(speakable("dinner at 7:00 pm"), "dinner at seven p m");
        assert_eq!(
            speakable("the call is at 9:00"),
            "the call is at nine o'clock"
        );
        assert_eq!(speakable("wake up at 7am"), "wake up at seven a m");
        assert_eq!(
            speakable("it's 61°F, 40% chance of rain"),
            "it's sixty-one degrees, forty percent chance of rain"
        );
        assert_eq!(speakable("that's 3.5 cups"), "that's three point five cups");
        assert_eq!(
            speakable("about 1200 steps"),
            "about one thousand two hundred steps"
        );
        assert_eq!(speakable("i am here"), "i am here");
        assert_eq!(
            speakable("timer #1 (timer) set for 30m"),
            "timer number one, timer, set for thirty minutes"
        );
        assert_eq!(speakable("1h 5m left"), "one hour five minutes left");
        assert_eq!(speakable("in 1min"), "in one minute");
        assert_eq!(speakable("ends at 10pm."), "ends at ten p m.");
        assert_eq!(
            with_lead_in("timer set for thirty minutes"),
            "okay, timer set for thirty minutes"
        );
        assert_eq!(with_lead_in("got it, saved."), "got it, saved.");
        assert_eq!(
            with_lead_in("you've got pilates at eight thirty tomorrow morning."),
            "you've got pilates at eight thirty tomorrow morning."
        );
        assert_eq!(speakable("an mp3 file"), "an mp3 file");
        assert_eq!(
            speakable("code 1234567890"),
            "code one two three four five six seven eight nine zero"
        );
    }
}
