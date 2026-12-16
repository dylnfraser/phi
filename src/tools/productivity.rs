use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use chrono::{Local, NaiveDate, NaiveDateTime, NaiveTime};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::task::JoinHandle;

use crate::{
    BoxFuture,
    tools::{Tool, ToolOutput, ToolSchema, Undo, UndoSlot},
};

struct ActiveTimer {
    label: String,
    deadline: Instant,
    /// Unix time it ends, for saving across restarts.
    ends_at: i64,
    handle: JoinHandle<()>,
}

/// A timer as saved on disk.
#[derive(Serialize, Deserialize)]
struct SavedTimer {
    id: u64,
    label: String,
    ends_at: i64,
}

type Timers = Arc<Mutex<BTreeMap<u64, ActiveTimer>>>;

/// Async countdown timers that fire desktop notifications on completion.
/// With [`TimerTool::with_persistence`], running timers are saved and re-armed
/// when Fern starts again.
pub struct TimerTool {
    schema: ToolSchema,
    next_id: Arc<AtomicU64>,
    timers: Timers,
    notify_os: bool,
    store: Option<PathBuf>,
    restored: AtomicBool,
    undo: UndoSlot,
}

impl TimerTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "timer",
                "Set, list, or cancel countdown timers (e.g. 'set a timer for 10 minutes').",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["set", "list", "cancel"],
                            "description": "Timer action"
                        },
                        "seconds": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Duration in seconds (for 'set')"
                        },
                        "label": {
                            "type": "string",
                            "description": "Optional label for the timer"
                        },
                        "id": {
                            "type": "integer",
                            "description": "Timer ID (for 'cancel')"
                        }
                    },
                    "required": ["action"]
                }),
            ),
            next_id: Arc::new(AtomicU64::new(1)),
            timers: Arc::new(Mutex::new(BTreeMap::new())),
            notify_os: true,
            store: None,
            restored: AtomicBool::new(true),
            undo: UndoSlot::default(),
        }
    }

    /// Disables OS notification dispatch (useful in headless tests).
    pub fn with_os_notifications(mut self, enabled: bool) -> Self {
        self.notify_os = enabled;
        self
    }

    /// Saves running timers to `path` and re-arms unfinished ones from it (right
    /// away when a Tokio runtime is running, otherwise on first use).
    pub fn with_persistence(mut self, path: impl Into<PathBuf>) -> Self {
        self.store = Some(path.into());
        self.restored = AtomicBool::new(false);
        if tokio::runtime::Handle::try_current().is_ok() {
            self.restore();
        }
        self
    }

    /// Returns the number of currently active timers.
    pub fn active_count(&self) -> usize {
        self.timers.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    fn restore(&self) {
        if self.restored.swap(true, Ordering::SeqCst) {
            return;
        }
        let Some(path) = &self.store else {
            return;
        };
        let saved: Vec<SavedTimer> = std::fs::read_to_string(path)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default();
        let now = Local::now().timestamp();
        for timer in saved.into_iter().filter(|t| t.ends_at > now) {
            self.next_id.fetch_max(timer.id + 1, Ordering::SeqCst);
            self.arm(timer.id, timer.label, (timer.ends_at - now) as u64);
        }
        persist(&self.timers, self.store.as_deref());
    }

    /// Starts timer `id` for `secs` seconds and records it.
    fn arm(&self, id: u64, label: String, secs: u64) {
        let timers = Arc::clone(&self.timers);
        let store = self.store.clone();
        let notify_os = self.notify_os;
        let fired_label = label.clone();
        let handle = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(secs)).await;
            timers.lock().unwrap_or_else(|p| p.into_inner()).remove(&id);
            persist(&timers, store.as_deref());
            if notify_os {
                crate::platform::notify("Fern Timer", &format!("{fired_label} finished")).await;
            }
        });
        self.timers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(
                id,
                ActiveTimer {
                    label,
                    deadline: Instant::now() + Duration::from_secs(secs),
                    ends_at: Local::now().timestamp() + secs as i64,
                    handle,
                },
            );
        persist(&self.timers, self.store.as_deref());
    }
}

/// Writes the running timers to `store` (best-effort).
fn persist(timers: &Timers, store: Option<&Path>) {
    let Some(path) = store else {
        return;
    };
    let saved: Vec<SavedTimer> = timers
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .map(|(id, t)| SavedTimer {
            id: *id,
            label: t.label.clone(),
            ends_at: t.ends_at,
        })
        .collect();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(text) = serde_json::to_string(&saved) {
        let _ = std::fs::write(path, text);
    }
}

impl Default for TimerTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for TimerTool {
    fn id(&self) -> &str {
        "timer"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn take_undo(&self) -> Option<Undo> {
        self.undo.take()
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("set")
            .to_ascii_lowercase();
        let seconds = args.get("seconds").and_then(Value::as_u64);
        let label = args
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or("timer")
            .trim()
            .to_owned();
        let cancel_id = args.get("id").and_then(Value::as_u64);

        Box::pin(async move {
            self.restore();
            self.undo.clear();
            match action.as_str() {
                "set" => {
                    let secs = seconds
                        .filter(|&s| s > 0)
                        .ok_or("missing positive 'seconds'")?;
                    let id = self.next_id.fetch_add(1, Ordering::SeqCst);
                    self.arm(id, label.clone(), secs);
                    self.undo.set(
                        format!("cancelled the {}", timer_name(&label)),
                        "timer",
                        json!({ "action": "cancel", "id": id }),
                    );
                    Ok(ToolOutput::Direct(format!(
                        "{} set for {}",
                        timer_name(&label),
                        long_duration(secs)
                    )))
                }
                "list" => {
                    let guard = self.timers.lock().unwrap_or_else(|p| p.into_inner());
                    if guard.is_empty() {
                        return Ok(ToolOutput::Direct("no active timers".to_owned()));
                    }
                    let now = Instant::now();
                    let several = guard.len() > 1;
                    let lines: Vec<String> = guard
                        .iter()
                        .map(|(id, t)| {
                            // Rounded up: a 1-minute timer just set has 1 minute left.
                            let rem = t
                                .deadline
                                .saturating_duration_since(now)
                                .as_millis()
                                .div_ceil(1000) as u64;
                            let line =
                                format!("{}: {} left", timer_name(&t.label), long_duration(rem));
                            // Numbered when there are several, for "cancel timer 2".
                            if several {
                                format!("{id}. {line}")
                            } else {
                                line
                            }
                        })
                        .collect();
                    Ok(ToolOutput::Direct(lines.join("\n")))
                }
                "cancel" => {
                    // Without an id, cancel the only (or most recent) timer.
                    let id = match cancel_id {
                        Some(id) => id,
                        None => {
                            let guard = self.timers.lock().unwrap_or_else(|p| p.into_inner());
                            match guard.keys().next_back() {
                                Some(&latest) => latest,
                                None => {
                                    return Ok(ToolOutput::Direct("no active timers".to_owned()));
                                }
                            }
                        }
                    };
                    let removed = self
                        .timers
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(&id);
                    persist(&self.timers, self.store.as_deref());
                    match removed {
                        Some(t) => {
                            t.handle.abort();
                            let left = t
                                .deadline
                                .saturating_duration_since(Instant::now())
                                .as_secs();
                            if left > 0 {
                                self.undo.set(
                                    format!(
                                        "restarted the {} ({} left)",
                                        timer_name(&t.label),
                                        long_duration(left)
                                    ),
                                    "timer",
                                    json!({ "action": "set", "seconds": left, "label": t.label }),
                                );
                            }
                            Ok(ToolOutput::Direct(format!(
                                "cancelled the {}",
                                timer_name(&t.label)
                            )))
                        }
                        None => Ok(ToolOutput::Direct(format!("there's no timer {id}"))),
                    }
                }
                other => Err(format!("unknown timer action '{other}'")),
            }
        })
    }
}

/// How a timer is called in replies: "timer", or "tea timer" for one
/// labeled "tea".
fn timer_name(label: &str) -> String {
    let label = label.trim();
    if label.is_empty() || label.eq_ignore_ascii_case("timer") {
        "timer".to_owned()
    } else if label.to_lowercase().ends_with("timer") {
        label.to_owned()
    } else {
        format!("{label} timer")
    }
}

/// A duration as said: `"30 minutes"`, `"1 hour 5 minutes"`, `"45 seconds"`
/// (seconds only under ten minutes, where they matter).
pub fn long_duration(total_secs: u64) -> String {
    let unit = |n: u64, one: &str| {
        if n == 1 {
            format!("1 {one}")
        } else {
            format!("{n} {one}s")
        }
    };
    let (h, m, s) = (total_secs / 3600, (total_secs % 3600) / 60, total_secs % 60);
    let mut parts = Vec::new();
    if h > 0 {
        parts.push(unit(h, "hour"));
    }
    if m > 0 {
        parts.push(unit(m, "minute"));
    }
    if s > 0 && total_secs < 600 || parts.is_empty() {
        parts.push(unit(s, "second"));
    }
    parts.join(" ")
}

/// Formats seconds into a concise human-readable duration (e.g. `"10m"`, `"1h 5m 30s"`).
pub fn format_duration(total_secs: u64) -> String {
    let h = total_secs / 3600;
    let m = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    let mut parts = Vec::with_capacity(3);
    if h > 0 {
        parts.push(format!("{h}h"));
    }
    if m > 0 {
        parts.push(format!("{m}m"));
    }
    if s > 0 || parts.is_empty() {
        parts.push(format!("{s}s"));
    }
    parts.join(" ")
}

/// Parses user/model date-time inputs into a local [`NaiveDateTime`].
///
/// Accepts:
/// - ISO/RFC3339: `"2026-12-14 09:30"`, `"2026-12-14T09:30:00Z"`, `"2026-12-14"`, `"14:45"`
/// - Relative offsets: `"in 20 minutes"`, `"in 2 hours"`, `"in 1 hour 30 mins"`, `"in 3 days"`
/// - Natural day + time: `"tomorrow at 3pm"`, `"today at 8:30pm"`, `"tonight at 8"`,
///   `"friday at 10am"`, `"next monday 9:30 am"`, `"3pm"`, `"noon"`, `"midnight"`
pub fn parse_datetime_input(raw: &str) -> Result<NaiveDateTime, String> {
    parse_datetime_from(raw, Local::now().naive_local())
}

/// Deterministic variant of [`parse_datetime_input`] anchored to `now` (ideal for testing).
/// Also accepts the time before the day ("6:00 pm tomorrow", "1600 on friday").
pub fn parse_datetime_from(raw: &str, now: NaiveDateTime) -> Result<NaiveDateTime, String> {
    let first_err = match parse_datetime_ordered(raw, now) {
        Ok(dt) => return Ok(dt),
        Err(err) => err,
    };
    let words: Vec<&str> = raw
        .split_whitespace()
        .filter(|w| !w.eq_ignore_ascii_case("at"))
        .collect();
    for day_len in [1, 2] {
        if words.len() <= day_len {
            continue;
        }
        let (time, day) = words.split_at(words.len() - day_len);
        let day: Vec<&str> = day
            .iter()
            .copied()
            .filter(|w| !w.eq_ignore_ascii_case("on"))
            .collect();
        if day.is_empty() {
            continue;
        }
        let candidate = format!("{} at {}", day.join(" "), time.join(" "));
        if let Ok(dt) = parse_datetime_ordered(&candidate, now) {
            return Ok(dt);
        }
    }
    Err(first_err)
}

/// A part of the day named in a date/time phrase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DayPart {
    Morning,
    Afternoon,
    Evening,
    Night,
}

impl DayPart {
    /// When it starts, for a day with no clock time ("tomorrow morning").
    fn default_time(self) -> NaiveTime {
        let hour = match self {
            Self::Morning => 9,
            Self::Afternoon => 14,
            Self::Evening => 18,
            Self::Night => 20,
        };
        NaiveTime::from_hms_opt(hour, 0, 0).unwrap()
    }

    /// A clock time in this part of the day: 6 "in the evening" is 18:00,
    /// 12 "at night" is midnight, 12 "in the morning" too.
    fn apply(self, time: NaiveTime) -> NaiveTime {
        use chrono::Timelike;
        let hour = time.hour();
        let hour = match self {
            Self::Morning => hour % 12,
            Self::Afternoon | Self::Evening => hour % 12 + 12,
            Self::Night if hour == 12 => 0,
            Self::Night if (1..=4).contains(&hour) => hour,
            Self::Night => hour % 12 + 12,
        };
        time.with_hour(hour).unwrap_or(time)
    }
}

/// Removes a part-of-the-day phrase ("in the morning", "evening", "at
/// night"; " at " is already gone) from `text`, returning what's left.
fn take_day_part(text: &str) -> (String, Option<DayPart>) {
    let words: Vec<&str> = text.split_whitespace().collect();
    let part_of = |w: &str| match w {
        "morning" => Some(DayPart::Morning),
        "afternoon" => Some(DayPart::Afternoon),
        "evening" => Some(DayPart::Evening),
        "night" => Some(DayPart::Night),
        _ => None,
    };
    let Some(at) = words.iter().position(|w| part_of(w).is_some()) else {
        return (text.to_owned(), None);
    };
    // Drop "in the" / "the" before it.
    let mut start = at;
    if start > 0 && words[start - 1] == "the" {
        start -= 1;
        if start > 0 && words[start - 1] == "in" {
            start -= 1;
        }
    }
    let rest: Vec<&str> = words[..start]
        .iter()
        .chain(&words[at + 1..])
        .copied()
        .collect();
    (rest.join(" "), part_of(words[at]))
}

fn parse_datetime_ordered(raw: &str, now: NaiveDateTime) -> Result<NaiveDateTime, String> {
    use chrono::{Datelike, Weekday};

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty date/time string".to_owned());
    }

    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt.with_timezone(&Local).naive_local());
    }

    for fmt in [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
    ] {
        if let Ok(dt) = NaiveDateTime::parse_from_str(trimmed, fmt) {
            return Ok(dt);
        }
    }

    if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        let time = NaiveTime::from_hms_opt(9, 0, 0).unwrap();
        return Ok(date.and_time(time));
    }

    if let Ok(time) = NaiveTime::parse_from_str(trimmed, "%H:%M") {
        return Ok(now.date().and_time(time));
    }

    let lower = trimmed.to_ascii_lowercase();

    // 1. Relative offsets: "in 20 minutes", "in 1 hour 30 mins", "in 2 days"
    if let Some(rest) = lower.strip_prefix("in ")
        && let Some(delta) = parse_relative_offset(rest)
    {
        return Ok(now + delta);
    }

    // 2. Natural day keyword + optional time ("tomorrow at 3pm", "next friday 10am", "tonight", "3pm")
    let cleaned = lower.replace(" at ", " ").replace(',', " ");
    let cleaned = cleaned.strip_prefix("on ").unwrap_or(&cleaned).to_owned();
    // "6 in the morning", "tomorrow evening", "friday afternoon at 3": the
    // part of the day is taken out here and applied once the rest is parsed.
    let (cleaned, day_part) = take_day_part(&cleaned);
    let tokens: Vec<&str> = cleaned.split_whitespace().collect();
    if tokens.is_empty() {
        return match day_part {
            // "morning" alone: today.
            Some(part) => Ok(now.date().and_time(part.default_time())),
            None => Err(format!("could not parse date/time '{trimmed}'")),
        };
    }

    let mut date = now.date();
    let mut default_time = NaiveTime::from_hms_opt(9, 0, 0).unwrap();
    let mut idx = 0usize;
    let mut matched_day = false;
    // Today's own weekday ("tuesday at 7pm" on a Tuesday): today if that
    // time is still ahead, otherwise a week from today.
    let mut same_weekday = false;

    let is_next = tokens.get(idx).copied() == Some("next");
    if is_next || tokens.get(idx).copied() == Some("this") {
        idx += 1;
    }

    if let Some(&word) = tokens.get(idx) {
        match word {
            "today" => {
                matched_day = true;
                idx += 1;
            }
            "tonight" | "tn" | "tonite" => {
                matched_day = true;
                default_time = NaiveTime::from_hms_opt(20, 0, 0).unwrap();
                idx += 1;
            }
            "tomorrow" | "tmr" | "tmrw" | "tomorow" | "tommorow" | "tmrrw" => {
                date += chrono::Duration::days(1);
                matched_day = true;
                idx += 1;
            }
            "yesterday" => {
                date -= chrono::Duration::days(1);
                matched_day = true;
                idx += 1;
            }
            w if month_day(w, tokens.get(idx + 1).copied(), now.date()).is_some() => {
                // "dec 20", "december 20th", "20 dec"
                date = month_day(w, tokens.get(idx + 1).copied(), now.date()).unwrap();
                matched_day = true;
                idx += 2;
            }
            w => {
                let target_wd = match w {
                    "mon" | "monday" => Some(Weekday::Mon),
                    "tue" | "tues" | "tuesday" => Some(Weekday::Tue),
                    "wed" | "wednesday" => Some(Weekday::Wed),
                    "thu" | "thur" | "thurs" | "thursday" => Some(Weekday::Thu),
                    "fri" | "friday" => Some(Weekday::Fri),
                    "sat" | "saturday" => Some(Weekday::Sat),
                    "sun" | "sunday" => Some(Weekday::Sun),
                    _ => None,
                };
                if let Some(wd) = target_wd {
                    let cur = now.date().weekday().num_days_from_monday() as i64;
                    let tgt = wd.num_days_from_monday() as i64;
                    let mut diff = (tgt - cur).rem_euclid(7);
                    if diff == 0 {
                        same_weekday = !is_next;
                        diff = 7;
                    } else if is_next {
                        diff += 7;
                    }
                    date += chrono::Duration::days(diff);
                    matched_day = true;
                    idx += 1;
                }
            }
        }
    }

    let time_part = tokens[idx..].join(" ");
    if !time_part.is_empty() {
        if let Some(parsed_time) = parse_natural_time(&time_part) {
            let parsed_time = day_part.map_or(parsed_time, |part| part.apply(parsed_time));
            let today = now.date().and_time(parsed_time);
            if same_weekday && today > now {
                return Ok(today);
            }
            return Ok(date.and_time(parsed_time));
        }
    } else if matched_day {
        let time = day_part.map_or(default_time, DayPart::default_time);
        let today = now.date().and_time(time);
        if same_weekday && day_part.is_some() && today > now {
            return Ok(today);
        }
        return Ok(date.and_time(time));
    }

    Err(format!(
        "could not parse date/time '{trimmed}' (expected 'YYYY-MM-DD HH:MM', 'tomorrow at 3pm', 'in 20 minutes', etc.)"
    ))
}

/// Whether a date/time phrase names a day ("friday", "tomorrow at 3",
/// "dec 20", "2026-12-20"), rather than only a time ("3pm").
pub fn names_a_day(raw: &str) -> bool {
    const DAY_WORDS: &[&str] = &[
        "today",
        "tonight",
        "tomorrow",
        "yesterday",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "mon",
        "tue",
        "tues",
        "wed",
        "thu",
        "thur",
        "thurs",
        "fri",
        "sat",
        "sun",
        "next",
        "in",
        "week",
    ];
    let lower = raw.trim().to_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    words.iter().any(|w| DAY_WORDS.contains(w))
        || lower.contains('-')
        || lower.contains('/')
        || words
            .windows(2)
            .any(|p| month_day(p[0], Some(p[1]), Local::now().date_naive()).is_some())
}

/// Whether a date/time phrase includes a time of day ("3pm", "15:00",
/// "noon", "tonight", "7-10 pm"), as opposed to only a day ("friday", "dec
/// 20", "in 2 days").
pub fn has_clock_time(raw: &str) -> bool {
    const UNITS: &[&str] = &[
        "day", "days", "week", "weeks", "wk", "wks", "month", "months", "year", "years", "hour",
        "hours", "hr", "hrs", "minute", "minutes", "min", "mins", "second", "seconds", "sec",
        "secs",
    ];
    let lower = raw.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|w| !w.is_empty())
        .collect();
    let today = Local::now().date_naive();
    words.iter().enumerate().any(|(i, w)| {
        let part_of_date = (i > 0 && month_day(words[i - 1], Some(w), today).is_some())
            || month_day(w, words.get(i + 1).copied(), today).is_some()
            // The year in "dec 20 2025".
            || (i > 1 && w.len() == 4 && month_day(words[i - 2], Some(words[i - 1]), today).is_some())
            || w.contains('/');
        let counts_something = words.get(i + 1).is_some_and(|n| UNITS.contains(n));
        let clock = match w.split_once('-') {
            // "7-10", "7:30-8pm": a time range; "2024-12-20": a date.
            Some((from, to)) => looks_like_clock(from) && looks_like_clock(to),
            None => looks_like_clock(w),
        };
        (clock && !part_of_date && !counts_something)
            || matches!(
                *w,
                "am" | "pm"
                    | "noon"
                    | "midnight"
                    | "morning"
                    | "afternoon"
                    | "evening"
                    | "night"
                    | "tonight"
            )
    })
}

/// Whether one word reads as a clock time: "6", "6:30", "1600", "6pm",
/// "6:30am", "@7". Not "2nd", "team", or "2024".
fn looks_like_clock(word: &str) -> bool {
    let word = word.strip_prefix('@').unwrap_or(word);
    let split = word
        .find(|c: char| !c.is_ascii_digit() && c != ':')
        .unwrap_or(word.len());
    let (num, suffix) = word.split_at(split);
    if !matches!(suffix, "" | "am" | "pm" | "a" | "p" | "a.m." | "p.m.") {
        return false;
    }
    match num.split_once(':') {
        Some((h, m)) => {
            (1..=2).contains(&h.len())
                && h.chars().all(|c| c.is_ascii_digit())
                && m.len() == 2
                && m.chars().all(|c| c.is_ascii_digit())
        }
        None => {
            let value: Option<u32> = num.parse().ok();
            match num.len() {
                1 | 2 => value.is_some_and(|v| v <= 24),
                // "930", "1600": a time without a colon.
                3 | 4 => value.is_some_and(|v| v % 100 < 60 && v / 100 <= 24),
                _ => false,
            }
        }
    }
}

/// The clock time in a message that names no day, and when it falls: its
/// next occurrence ("6:30 pm" at 9 PM is tomorrow's). Only clear times count
/// (with am/pm or a colon: "6:30 pm", "6pm", "18:30"), not a bare "6".
pub fn dayless_time(text: &str) -> Option<(String, NaiveDateTime)> {
    if names_a_day(text) {
        return None;
    }
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| matches!(c, ',' | '.' | '?' | '!' | '"' | '\'')))
        .filter(|w| !w.is_empty())
        .collect();
    for (i, first) in words.iter().enumerate() {
        if !looks_like_clock(first) {
            continue;
        }
        // "6:30 pm" (two words) before "6:30pm" / "18:30" (one).
        for len in [2, 1] {
            let Some(window) = words.get(i..i + len) else {
                continue;
            };
            let phrase = window.join(" ");
            let clear = phrase.contains(':') || phrase.ends_with("am") || phrase.ends_with("pm");
            if clear
                && has_clock_time(&phrase)
                && let Ok(when) = parse_datetime_input(&phrase)
            {
                return Some((phrase.clone(), upcoming(when, &phrase)));
            }
        }
    }
    None
}

/// Whether a date/time phrase says which half of the day it means: "6pm",
/// "6 am", "6 p.m.", "noon", "this morning", "tonight".
pub fn has_explicit_meridiem(raw: &str) -> bool {
    let lower = raw.to_lowercase();
    lower.contains("a.m")
        || lower.contains("p.m")
        || lower
            .split(|c: char| c.is_whitespace() || c == ',')
            .any(|w| {
                matches!(
                    w,
                    "am" | "pm"
                        | "noon"
                        | "midnight"
                        | "morning"
                        | "afternoon"
                        | "evening"
                        | "night"
                        | "tonight"
                ) || ((w.ends_with("am") || w.ends_with("pm"))
                    && w.chars().next().is_some_and(|c| c.is_ascii_digit()))
            })
}

/// A date/time that says which event is meant ("tuesday", "friday at 2"),
/// and whether it's only a day: then any event that day counts, not just
/// those near the default 9 AM the day alone parses to.
pub fn parse_narrowing(raw: &str) -> Result<(NaiveDateTime, bool), String> {
    Ok((parse_datetime_input(raw)?, !has_clock_time(raw)))
}

/// "At 6" with no am/pm: an hour from 1 to 7 means the evening (6 PM for
/// "piano at 6"), the way people mean it; 8-11 stay morning and 12 is noon.
/// A 24-hour time ("18:00") or an explicit am/pm is left alone.
pub fn assume_daytime(when: NaiveDateTime, raw: &str) -> NaiveDateTime {
    use chrono::Timelike;
    if has_clock_time(raw) && !has_explicit_meridiem(raw) && (1..=7).contains(&when.hour()) {
        when + chrono::Duration::hours(12)
    } else {
        when
    }
}

/// A start time the user gave: a bare hour from 1 to 7 is in the evening
/// ([`assume_daytime`]), and without a day it is the next one coming up:
/// "6:30 pm" at 9 PM means tomorrow, not earlier today.
pub fn upcoming(when: NaiveDateTime, raw: &str) -> NaiveDateTime {
    let when = assume_daytime(when, raw);
    if names_a_day(raw) || when >= Local::now().naive_local() {
        when
    } else {
        when + chrono::Duration::days(1)
    }
}

/// Removes a day a model added that the user never said: "tomorrow at
/// 6:30pm" -> "6:30pm" when the user only said "at 6:30 pm".
pub fn drop_unsaid_day(value: &str, said: &str) -> String {
    const DAYS: &[(&str, &[&str])] = &[
        ("today", &["today", "tonight", "this"]),
        ("tonight", &["tonight", "today", "evening"]),
        (
            "tomorrow",
            &["tomorrow", "tmr", "tmrw", "tomorow", "tommorow", "tmrrw"],
        ),
        ("monday", &["monday", "mon"]),
        ("tuesday", &["tuesday", "tue", "tues"]),
        ("wednesday", &["wednesday", "wed"]),
        ("thursday", &["thursday", "thu", "thur", "thurs"]),
        ("friday", &["friday", "fri"]),
        ("saturday", &["saturday", "sat"]),
        ("sunday", &["sunday", "sun"]),
    ];
    let said: Vec<String> = said
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .map(str::to_owned)
        .collect();
    let mut kept: Vec<&str> = Vec::new();
    let mut dropped = false;
    for word in value.split_whitespace() {
        let lower = word.to_lowercase();
        let unsaid = DAYS.iter().any(|(day, forms)| {
            lower == *day && !forms.iter().any(|f| said.iter().any(|s| s == f))
        });
        if unsaid {
            dropped = true;
        } else {
            kept.push(word);
        }
    }
    if !dropped {
        return value.to_owned();
    }
    let rest = kept.join(" ");
    let rest = rest
        .trim_start_matches("at ")
        .trim_start_matches("on ")
        .trim();
    // Only when a time remains: never turn a date into nothing.
    if rest.is_empty() || !has_clock_time(rest) {
        value.to_owned()
    } else {
        rest.to_owned()
    }
}

/// Joins a separately given day and time ("thursday" + "2pm" -> "thursday at
/// 2pm"), as models sometimes split them. A time that already names a day is
/// left alone.
pub fn with_day(time: &str, day: Option<&str>) -> String {
    match day.map(str::trim).filter(|d| !d.is_empty()) {
        Some(day) if !names_a_day(time) => format!("{day} at {time}"),
        _ => time.to_owned(),
    }
}

/// A new time for something that already has one ("move it to 7"): a time
/// with no day keeps `original`'s day, and a bare hour ("7", "7:30") means
/// whichever of AM/PM is closer to the original time. Anything naming a day
/// ("friday at 7", "tomorrow") is parsed as usual.
pub fn resolve_time_near(raw: &str, original: NaiveDateTime) -> Result<NaiveDateTime, String> {
    use chrono::Timelike;
    let lower = raw.trim().to_lowercase();
    // "pm" / "am" alone: the same clock time in the other half of the day
    // (a 6 AM event "pm" -> 6 PM).
    match lower.replace('.', "").as_str() {
        "pm" if original.hour() < 12 => return Ok(original + chrono::Duration::hours(12)),
        "am" if original.hour() >= 12 => return Ok(original - chrono::Duration::hours(12)),
        "pm" | "am" => return Ok(original),
        _ => {}
    }
    // "the afternoon", "in the morning": the same day, that part of it.
    let bare = lower
        .trim_start_matches("to ")
        .trim_start_matches("for ")
        .trim_start_matches("at ");
    if let (rest, Some(part)) = take_day_part(bare)
        && rest.trim().is_empty()
    {
        return Ok(original.date().and_time(part.default_time()));
    }
    if names_a_day(raw) {
        let when = parse_datetime_input(raw)?;
        // "move it to today" / "friday": a new day, same time of day.
        return Ok(if has_clock_time(raw) {
            when
        } else {
            when.date().and_time(original.time())
        });
    }
    let time = parse_datetime_input(raw)?.time();
    let explicit = lower.contains("am")
        || lower.contains("pm")
        || matches!(lower.as_str(), "noon" | "midnight")
        || time.hour() > 12
        || (lower.len() >= 3 && lower.chars().all(|c| c.is_ascii_digit()));
    let time = if explicit {
        time
    } else {
        // "7" for a 6 PM event means 7 PM.
        let am = time.with_hour(time.hour() % 12).unwrap_or(time);
        let pm = time.with_hour(time.hour() % 12 + 12).unwrap_or(time);
        let dist = |t: NaiveTime| (t - original.time()).num_minutes().abs();
        if dist(pm) < dist(am) { pm } else { am }
    };
    Ok(original.date().and_time(time))
}

/// "dec 20" / "20 dec" / "december 20th": that date this year, or next year
/// if it has already passed.
pub fn month_day(a: &str, b: Option<&str>, today: NaiveDate) -> Option<NaiveDate> {
    use chrono::Datelike;
    let month = |w: &str| -> Option<u32> {
        let names = [
            "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
        ];
        let w = w.trim_end_matches('.');
        if w.len() < 3 {
            return None;
        }
        names
            .iter()
            .position(|n| w.starts_with(n) && (w.len() == 3 || "january february march april may june july august september sept october november december".split(' ').any(|full| full == w)))
            .map(|i| i as u32 + 1)
    };
    let day = |w: &str| -> Option<u32> {
        w.trim_end_matches(|c: char| c.is_ascii_alphabetic())
            .parse::<u32>()
            .ok()
            .filter(|d| (1..=31).contains(d))
            .filter(|_| {
                let suffix = w.trim_start_matches(|c: char| c.is_ascii_digit());
                matches!(suffix, "" | "st" | "nd" | "rd" | "th")
            })
    };
    let b = b?;
    let (m, d) = match (month(a), day(b)) {
        (Some(m), Some(d)) => (m, d),
        _ => (month(b)?, day(a)?),
    };
    let this_year = NaiveDate::from_ymd_opt(today.year(), m, d)?;
    if this_year < today {
        NaiveDate::from_ymd_opt(today.year() + 1, m, d)
    } else {
        Some(this_year)
    }
}

fn parse_relative_offset(input: &str) -> Option<chrono::Duration> {
    let tokens: Vec<&str> = input.split_whitespace().filter(|t| *t != "and").collect();
    if tokens.len() < 2 {
        return None;
    }

    let mut total_secs: i64 = 0;
    let mut i = 0;
    let mut matched = false;
    while i + 1 < tokens.len() {
        let Ok(num) = tokens[i].parse::<i64>() else {
            return None;
        };
        let unit = tokens[i + 1].trim_end_matches([',', '.']);
        let mult = match unit {
            "s" | "sec" | "secs" | "second" | "seconds" => 1,
            "m" | "min" | "mins" | "minute" | "minutes" => 60,
            "h" | "hr" | "hrs" | "hour" | "hours" => 3600,
            "d" | "day" | "days" => 86_400,
            "w" | "wk" | "wks" | "week" | "weeks" => 604_800,
            _ => return None,
        };
        total_secs += num * mult;
        matched = true;
        i += 2;
    }

    matched.then(|| chrono::Duration::seconds(total_secs))
}

fn parse_natural_time(input: &str) -> Option<NaiveTime> {
    let s = input.trim();
    match s {
        "noon" => return NaiveTime::from_hms_opt(12, 0, 0),
        "midnight" => return NaiveTime::from_hms_opt(0, 0, 0),
        "morning" => return NaiveTime::from_hms_opt(9, 0, 0),
        "afternoon" => return NaiveTime::from_hms_opt(14, 0, 0),
        "evening" => return NaiveTime::from_hms_opt(18, 0, 0),
        "night" => return NaiveTime::from_hms_opt(20, 0, 0),
        _ => {}
    }

    if let Ok(t) = NaiveTime::parse_from_str(s, "%H:%M") {
        return Some(t);
    }

    let compact = s.replace(' ', "");
    let (digits, is_pm, has_meridiem) = if let Some(d) = compact.strip_suffix("pm") {
        (d, true, true)
    } else if let Some(d) = compact.strip_suffix("am") {
        (d, false, true)
    } else {
        (compact.as_str(), false, false)
    };

    let (raw_hour, minute) = if let Some((h, m)) = digits.split_once(':') {
        (h.parse::<u32>().ok()?, m.parse::<u32>().ok()?)
    } else if (3..=4).contains(&digits.len()) && digits.chars().all(|c| c.is_ascii_digit()) {
        // 24-hour "1600" / "930" (or "730pm").
        let n = digits.parse::<u32>().ok()?;
        (n / 100, n % 100)
    } else {
        (digits.parse::<u32>().ok()?, 0)
    };

    if minute >= 60 {
        return None;
    }

    let hour = if has_meridiem {
        if raw_hour == 0 || raw_hour > 12 {
            return None;
        }
        match (raw_hour, is_pm) {
            (12, false) => 0,
            (12, true) => 12,
            (h, true) => h + 12,
            (h, false) => h,
        }
    } else if raw_hour < 24 {
        raw_hour
    } else {
        return None;
    };

    NaiveTime::from_hms_opt(hour, minute, 0)
}

/// Ranks `candidates` against `query` using case-insensitive exact, prefix,
/// substring, and token-overlap matching (>= 50% query token overlap).
pub fn fuzzy_match_title<'a>(query: &str, candidates: &'a [String]) -> Option<&'a str> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return None;
    }

    let q_tokens: Vec<&str> = q
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();

    let mut best: Option<(&'a str, usize)> = None;
    for cand in candidates {
        let c = cand.trim().to_ascii_lowercase();
        let score = if c == q {
            100
        } else if c.starts_with(&q) {
            85
        } else if c.contains(&q) {
            75
        } else if !q_tokens.is_empty() {
            let c_tokens: Vec<&str> = c
                .split(|ch: char| !ch.is_alphanumeric())
                .filter(|t| !t.is_empty())
                .collect();
            let hits = q_tokens.iter().filter(|t| c_tokens.contains(t)).count();
            let pct = (hits * 100) / q_tokens.len();
            if pct >= 50 { pct } else { 0 }
        } else {
            0
        };

        if score > 0 && best.is_none_or(|(_, prev)| score > prev) {
            best = Some((cand.as_str(), score));
        }
    }

    best.map(|(title, _)| title)
}
