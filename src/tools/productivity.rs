use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use chrono::{Local, NaiveDate, NaiveDateTime, NaiveTime};
use serde_json::{Value, json};
use tokio::task::JoinHandle;

use crate::{
    BoxFuture,
    tools::{Tool, ToolOutput, ToolSchema},
};

struct ActiveTimer {
    label: String,
    deadline: Instant,
    handle: JoinHandle<()>,
}

/// In-memory async timer manager that fires desktop notifications on completion.
pub struct TimerTool {
    schema: ToolSchema,
    next_id: AtomicU64,
    timers: Arc<Mutex<BTreeMap<u64, ActiveTimer>>>,
    notify_os: bool,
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
            next_id: AtomicU64::new(1),
            timers: Arc::new(Mutex::new(BTreeMap::new())),
            notify_os: true,
        }
    }

    /// Disables OS notification dispatch (useful in headless tests).
    pub fn with_os_notifications(mut self, enabled: bool) -> Self {
        self.notify_os = enabled;
        self
    }

    /// Returns the number of currently active timers.
    pub fn active_count(&self) -> usize {
        self.timers.lock().unwrap_or_else(|p| p.into_inner()).len()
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
            match action.as_str() {
                "set" => {
                    let secs = seconds
                        .filter(|&s| s > 0)
                        .ok_or("missing positive 'seconds'")?;
                    let id = self.next_id.fetch_add(1, Ordering::SeqCst);
                    let deadline = Instant::now() + Duration::from_secs(secs);
                    let timers_ref = Arc::clone(&self.timers);
                    let label_clone = label.clone();
                    let notify_os = self.notify_os;

                    let handle = tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_secs(secs)).await;
                        timers_ref
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .remove(&id);
                        if notify_os {
                            crate::platform::notify(
                                "Fern Timer",
                                &format!("{label_clone} finished"),
                            )
                            .await;
                        }
                    });

                    self.timers
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .insert(
                            id,
                            ActiveTimer {
                                label: label.clone(),
                                deadline,
                                handle,
                            },
                        );

                    Ok(ToolOutput::Direct(format!(
                        "timer #{id} ({label}) set for {}",
                        format_duration(secs)
                    )))
                }
                "list" => {
                    let guard = self.timers.lock().unwrap_or_else(|p| p.into_inner());
                    if guard.is_empty() {
                        return Ok(ToolOutput::Direct("no active timers".to_owned()));
                    }
                    let now = Instant::now();
                    let lines: Vec<String> = guard
                        .iter()
                        .map(|(id, t)| {
                            let rem = t.deadline.saturating_duration_since(now).as_secs();
                            format!("#{id} ({}): {} left", t.label, format_duration(rem))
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
                    match removed {
                        Some(t) => {
                            t.handle.abort();
                            Ok(ToolOutput::Direct(format!(
                                "cancelled timer #{id} ({})",
                                t.label
                            )))
                        }
                        None => Ok(ToolOutput::Direct(format!("no active timer #{id}"))),
                    }
                }
                other => Err(format!("unknown timer action '{other}'")),
            }
        })
    }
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
pub fn parse_datetime_from(raw: &str, now: NaiveDateTime) -> Result<NaiveDateTime, String> {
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
    let cleaned = lower.replace(" at ", " ");
    let tokens: Vec<&str> = cleaned.split_whitespace().collect();
    if tokens.is_empty() {
        return Err(format!("could not parse date/time '{trimmed}'"));
    }

    let mut date = now.date();
    let mut default_time = NaiveTime::from_hms_opt(9, 0, 0).unwrap();
    let mut idx = 0usize;
    let mut matched_day = false;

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
            "tonight" => {
                matched_day = true;
                default_time = NaiveTime::from_hms_opt(20, 0, 0).unwrap();
                idx += 1;
            }
            "tomorrow" => {
                date += chrono::Duration::days(1);
                matched_day = true;
                idx += 1;
            }
            "yesterday" => {
                date -= chrono::Duration::days(1);
                matched_day = true;
                idx += 1;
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
                    if diff == 0 || is_next {
                        if diff == 0 {
                            diff = 7;
                        } else if is_next && diff < 7 {
                            diff += 7;
                        }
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
            return Ok(date.and_time(parsed_time));
        }
    } else if matched_day {
        return Ok(date.and_time(default_time));
    }

    Err(format!(
        "could not parse date/time '{trimmed}' (expected 'YYYY-MM-DD HH:MM', 'tomorrow at 3pm', 'in 20 minutes', etc.)"
    ))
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
