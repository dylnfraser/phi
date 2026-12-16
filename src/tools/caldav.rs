//! Cross-platform Calendar & Reminders over CalDAV (iCloud, Google, Fastmail,
//! Nextcloud, Radicale, ...). Exposes the same `calendar` and `reminders` tool
//! ids, schemas, and reply wording as the Apple tools, so routing is identical.
//!
//! Configuration points directly at CalDAV *collection* URLs (no discovery):
//! one for events (`calendar_url`) and one for tasks (`tasks_url`).
//!
//! Time zones: `...Z` timestamps are UTC and converted to local time. Values
//! with a `TZID` parameter, and floating times, are treated as local wall-clock
//! time. That is exact when the event's zone matches the machine's zone and an
//! approximation otherwise (no tz database is bundled).
//!
//! Moving an event writes its new times in the form it already used: UTC stays
//! UTC (exact), TZID and floating values get the local wall-clock time, and
//! all-day events stay all-day. Repeating events are not edited.

use std::{
    fmt,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

use chrono::{DateTime, Local, NaiveDate, NaiveDateTime, TimeZone, Utc};
use reqwest::{Client, Method, StatusCode};
use serde_json::{Value, json};

use crate::{
    BoxFuture,
    tools::{
        Tool, ToolOutput, ToolSchema, Undo, UndoSlot,
        productivity::{fuzzy_match_title, parse_datetime_input, resolve_time_near},
    },
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// CalDAV connection settings.
#[derive(Clone, Default)]
pub struct CalDavConfig {
    /// Collection URL for events (VEVENT), e.g. `https://dav.example.com/cal/me/personal/`.
    pub calendar_url: Option<String>,
    /// Collection URL for tasks (VTODO).
    pub tasks_url: Option<String>,
    /// The server, when the collection URLs aren't given: they're found on
    /// it (`.well-known/caldav`, then the user's calendar home) on first use.
    pub server: Option<String>,
    pub username: String,
    pub password: String,
}

impl fmt::Debug for CalDavConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CalDavConfig")
            .field("calendar_url", &self.calendar_url)
            .field("tasks_url", &self.tasks_url)
            .field("server", &self.server)
            .field("username", &self.username)
            .field(
                "password",
                &if self.password.is_empty() {
                    ""
                } else {
                    "<redacted>"
                },
            )
            .finish()
    }
}

// ---------------------------------------------------------------------------
// iCalendar parsing & building
// ---------------------------------------------------------------------------

/// One content line of an iCalendar component (`NAME;PARAM=V:value`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IcalProperty {
    /// Upper-cased property name.
    pub name: String,
    /// Parameters as `(UPPER-NAME, value)` pairs.
    pub params: Vec<(String, String)>,
    /// Raw (still escaped) value.
    pub value: String,
}

impl IcalProperty {
    pub fn param(&self, name: &str) -> Option<&str> {
        self.params
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// A parsed `VEVENT` / `VTODO` (top-level properties only; nested `VALARM`s are skipped).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IcalComponent {
    pub properties: Vec<IcalProperty>,
}

impl IcalComponent {
    pub fn get(&self, name: &str) -> Option<&IcalProperty> {
        self.properties
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }

    /// Unescaped text value of a property.
    pub fn text(&self, name: &str) -> Option<String> {
        self.get(name).map(|p| unescape_text(&p.value))
    }

    pub fn summary(&self) -> String {
        self.text("SUMMARY")
            .unwrap_or_else(|| "Untitled".to_owned())
    }

    pub fn start(&self) -> Option<DateTime<Local>> {
        self.get("DTSTART").and_then(parse_ical_datetime)
    }

    pub fn due(&self) -> Option<DateTime<Local>> {
        self.get("DUE").and_then(parse_ical_datetime)
    }

    /// Whether a VTODO is finished (`STATUS:COMPLETED` or a `COMPLETED` timestamp).
    pub fn is_completed(&self) -> bool {
        self.get("COMPLETED").is_some()
            || self
                .get("STATUS")
                .is_some_and(|p| p.value.trim().eq_ignore_ascii_case("COMPLETED"))
    }
}

/// Unfolds RFC 5545 content lines (CRLF/LF followed by a space or tab continues a line).
pub fn unfold_lines(text: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for raw in text.split('\n') {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if let Some(rest) = line.strip_prefix([' ', '\t'])
            && let Some(last) = lines.last_mut()
        {
            last.push_str(rest);
            continue;
        }
        if !line.is_empty() {
            lines.push(line.to_owned());
        }
    }
    lines
}

/// Splits `NAME;P1=a;P2="b:c":value` into an [`IcalProperty`].
pub fn parse_property(line: &str) -> Option<IcalProperty> {
    // Find the first ':' not inside a quoted parameter value.
    let mut in_quotes = false;
    let mut colon = None;
    for (i, ch) in line.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            ':' if !in_quotes => {
                colon = Some(i);
                break;
            }
            _ => {}
        }
    }
    let colon = colon?;
    let (head, value) = (&line[..colon], &line[colon + 1..]);
    let mut parts = head.split(';');
    let name = parts.next()?.trim().to_ascii_uppercase();
    if name.is_empty() {
        return None;
    }
    let params = parts
        .filter_map(|p| {
            let (k, v) = p.split_once('=')?;
            Some((
                k.trim().to_ascii_uppercase(),
                v.trim().trim_matches('"').to_owned(),
            ))
        })
        .collect();
    Some(IcalProperty {
        name,
        params,
        value: value.to_owned(),
    })
}

/// Extracts every top-level component of `kind` (`"VEVENT"` or `"VTODO"`).
pub fn parse_ical_components(text: &str, kind: &str) -> Vec<IcalComponent> {
    let mut out = Vec::new();
    let mut current: Option<IcalComponent> = None;
    let mut nested = 0usize;

    for line in unfold_lines(text) {
        let Some(prop) = parse_property(&line) else {
            continue;
        };
        let value = prop.value.trim();
        match prop.name.as_str() {
            "BEGIN" if value.eq_ignore_ascii_case(kind) && current.is_none() => {
                current = Some(IcalComponent::default());
            }
            "BEGIN" if current.is_some() => nested += 1,
            "END" if current.is_some() && nested > 0 => nested -= 1,
            "END" if value.eq_ignore_ascii_case(kind) => {
                if let Some(c) = current.take() {
                    out.push(c);
                }
            }
            _ => {
                if nested == 0
                    && let Some(c) = current.as_mut()
                {
                    c.properties.push(prop);
                }
            }
        }
    }
    out
}

/// Escapes text for an iCalendar TEXT value (RFC 5545 §3.3.11).
pub fn escape_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            ';' => out.push_str("\\;"),
            ',' => out.push_str("\\,"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            other => out.push(other),
        }
    }
    out
}

/// Reverses [`escape_text`].
pub fn unescape_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n' | 'N') => out.push('\n'),
                Some(other) => out.push(other),
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Parses a DATE / DATE-TIME property into local time (see module docs for zones).
pub fn parse_ical_datetime(prop: &IcalProperty) -> Option<DateTime<Local>> {
    let value = prop.value.trim();
    let is_date = prop
        .param("VALUE")
        .is_some_and(|v| v.eq_ignore_ascii_case("DATE"))
        || (value.len() == 8 && value.chars().all(|c| c.is_ascii_digit()));
    if is_date {
        let date = NaiveDate::parse_from_str(value, "%Y%m%d").ok()?;
        return Local
            .from_local_datetime(&date.and_hms_opt(0, 0, 0)?)
            .earliest();
    }
    if let Some(utc) = value.strip_suffix(['Z', 'z']) {
        let naive = NaiveDateTime::parse_from_str(utc, "%Y%m%dT%H%M%S").ok()?;
        return Some(Utc.from_utc_datetime(&naive).with_timezone(&Local));
    }
    let naive = NaiveDateTime::parse_from_str(value, "%Y%m%dT%H%M%S").ok()?;
    Local.from_local_datetime(&naive).earliest()
}

/// Formats a UTC timestamp as an iCalendar UTC DATE-TIME (`YYYYMMDDTHHMMSSZ`).
pub fn format_utc(dt: DateTime<Utc>) -> String {
    dt.format("%Y%m%dT%H%M%SZ").to_string()
}

/// Formats events as `"SUMMARY (YYYY-MM-DD HH:MM-HH:MM)"` sorted by start, joined by `"; "`.
/// Events without a parseable start are listed last without a time.
pub fn format_event_list(events: &[IcalComponent]) -> String {
    struct Row {
        start: Option<DateTime<Local>>,
        end: Option<DateTime<Local>>,
        title: String,
        location: Option<String>,
    }
    let mut rows: Vec<Row> = events
        .iter()
        .map(|e| Row {
            start: e.start(),
            // All-day events end at midnight after; that isn't a useful end.
            end: e
                .get("DTEND")
                .filter(|p| !is_date_value(p))
                .and_then(parse_ical_datetime),
            title: e.summary(),
            location: e.text("LOCATION"),
        })
        .collect();
    rows.sort_by_key(|r| (r.start.is_none(), r.start));
    rows.into_iter()
        .map(|r| match r.start {
            Some(s) => format!(
                "{} ({})",
                r.title,
                crate::tools::relative::listing_details(
                    s.naive_local(),
                    r.end.map(|e| e.naive_local()),
                    r.location.as_deref()
                )
            ),
            None => r.title,
        })
        .collect::<Vec<_>>()
        .join("; ")
}

static UID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Generates a unique iCalendar UID without extra dependencies.
pub fn new_uid() -> String {
    let nanos = Utc::now().timestamp_nanos_opt().unwrap_or_default();
    let count = UID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{nanos:x}-{:x}-{count:x}@fern", std::process::id())
}

fn wrap_calendar(body: &str) -> String {
    format!(
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//Fern//CalDAV//EN\r\n{body}END:VCALENDAR\r\n"
    )
}

/// Builds a VCALENDAR containing one VEVENT with UTC times.
pub fn build_vevent(
    uid: &str,
    title: &str,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
    location: Option<&str>,
    notes: Option<&str>,
    now: DateTime<Utc>,
) -> String {
    let mut body = format!(
        "BEGIN:VEVENT\r\nUID:{uid}\r\nDTSTAMP:{}\r\nDTSTART:{}\r\nDTEND:{}\r\nSUMMARY:{}\r\n",
        format_utc(now),
        format_utc(start),
        format_utc(end),
        escape_text(title)
    );
    if let Some(loc) = location {
        body.push_str(&format!("LOCATION:{}\r\n", escape_text(loc)));
    }
    if let Some(desc) = notes {
        body.push_str(&format!("DESCRIPTION:{}\r\n", escape_text(desc)));
    }
    body.push_str("END:VEVENT\r\n");
    wrap_calendar(&body)
}

/// Builds a VCALENDAR containing one VTODO.
pub fn build_vtodo(
    uid: &str,
    title: &str,
    due: Option<DateTime<Utc>>,
    notes: Option<&str>,
    now: DateTime<Utc>,
) -> String {
    let mut body = format!(
        "BEGIN:VTODO\r\nUID:{uid}\r\nDTSTAMP:{}\r\nSUMMARY:{}\r\nSTATUS:NEEDS-ACTION\r\n",
        format_utc(now),
        escape_text(title)
    );
    if let Some(due) = due {
        body.push_str(&format!("DUE:{}\r\n", format_utc(due)));
    }
    if let Some(desc) = notes {
        body.push_str(&format!("DESCRIPTION:{}\r\n", escape_text(desc)));
    }
    body.push_str("END:VTODO\r\n");
    wrap_calendar(&body)
}

/// Rewrites a VCALENDAR so its VTODO is completed: replaces `STATUS`, `COMPLETED`,
/// and `PERCENT-COMPLETE`, inserting the new values before `END:VTODO`.
pub fn mark_todo_completed(ical: &str, now: DateTime<Utc>) -> String {
    let mut out = Vec::new();
    let mut depth = 0usize; // nesting inside the VTODO (e.g. VALARM)
    let mut in_todo = false;

    for line in unfold_lines(ical) {
        let upper = line.to_ascii_uppercase();
        if !in_todo {
            if upper.trim() == "BEGIN:VTODO" {
                in_todo = true;
            }
            out.push(line);
            continue;
        }
        if upper.starts_with("BEGIN:") {
            depth += 1;
        } else if upper.starts_with("END:") && depth > 0 {
            depth -= 1;
        } else if depth == 0 && upper.trim() == "END:VTODO" {
            out.push("STATUS:COMPLETED".to_owned());
            out.push(format!("COMPLETED:{}", format_utc(now)));
            out.push("PERCENT-COMPLETE:100".to_owned());
            out.push(line);
            in_todo = false;
            continue;
        } else if depth == 0 {
            let name = upper
                .split([';', ':'])
                .next()
                .unwrap_or_default()
                .to_owned();
            if matches!(name.as_str(), "STATUS" | "COMPLETED" | "PERCENT-COMPLETE") {
                continue;
            }
        }
        out.push(line);
    }
    let mut text = out.join("\r\n");
    text.push_str("\r\n");
    text
}

/// Whether a DATE / DATE-TIME property holds a date only (an all-day value).
fn is_date_value(prop: &IcalProperty) -> bool {
    let value = prop.value.trim();
    prop.param("VALUE")
        .is_some_and(|v| v.eq_ignore_ascii_case("DATE"))
        || (value.len() == 8 && value.chars().all(|c| c.is_ascii_digit()))
}

/// Serializes a property back to a content line, quoting parameter values
/// that contain `:`, `;`, or `,`.
fn format_property(prop: &IcalProperty) -> String {
    let mut line = prop.name.clone();
    for (key, value) in &prop.params {
        line.push(';');
        line.push_str(key);
        line.push('=');
        if value.contains([':', ';', ',']) {
            line.push('"');
            line.push_str(value);
            line.push('"');
        } else {
            line.push_str(value);
        }
    }
    line.push(':');
    line.push_str(&prop.value);
    line
}

/// Folds a content line at 75 octets (RFC 5545 §3.1), on character boundaries.
fn fold_line(line: &str) -> String {
    let mut out = String::with_capacity(line.len() + line.len() / 70 * 3);
    let mut width = 0;
    for ch in line.chars() {
        let len = ch.len_utf8();
        if width + len > 75 {
            out.push_str("\r\n ");
            width = 1;
        }
        out.push(ch);
        width += len;
    }
    out
}

fn join_lines(lines: &[String]) -> String {
    let mut text = String::new();
    for line in lines {
        text.push_str(&fold_line(line));
        text.push_str("\r\n");
    }
    text
}

/// Finds the VEVENT with `uid` (the main event, not an overridden occurrence)
/// in unfolded `lines`: the indices of its top-level property lines and of its
/// `END:VEVENT` line.
fn locate_vevent(lines: &[String], uid: &str) -> Option<(Vec<usize>, usize)> {
    let mut inside = false;
    let mut depth = 0usize;
    let mut top = Vec::new();
    let mut uid_matches = false;
    let mut overridden = false;
    for (i, line) in lines.iter().enumerate() {
        let Some(prop) = parse_property(line) else {
            continue;
        };
        let value = prop.value.trim();
        if !inside {
            if prop.name == "BEGIN" && value.eq_ignore_ascii_case("VEVENT") {
                inside = true;
                depth = 0;
                top.clear();
                uid_matches = false;
                overridden = false;
            }
            continue;
        }
        match prop.name.as_str() {
            "BEGIN" => depth += 1,
            "END" if depth > 0 => depth -= 1,
            "END" => {
                inside = false;
                if uid_matches && !overridden {
                    return Some((top, i));
                }
            }
            name if depth == 0 => {
                if name == "UID" && unescape_text(value) == uid {
                    uid_matches = true;
                }
                if name == "RECURRENCE-ID" {
                    overridden = true;
                }
                top.push(i);
            }
            _ => {}
        }
    }
    None
}

/// Refuses to edit repeating events: rewriting the series (or one expanded
/// occurrence) as a single event would change every occurrence.
fn ensure_single_event(ical: &str, uid: &str) -> Result<(), String> {
    let events: Vec<IcalComponent> = parse_ical_components(ical, "VEVENT")
        .into_iter()
        .filter(|e| e.text("UID").as_deref() == Some(uid))
        .collect();
    let repeats = events.len() > 1
        || events.iter().any(|e| {
            e.get("RRULE").is_some() || e.get("RDATE").is_some() || e.get("RECURRENCE-ID").is_some()
        });
    if repeats {
        let title = events
            .first()
            .map(IcalComponent::summary)
            .unwrap_or_default();
        return Err(format!(
            "'{title}' is a repeating event; change it in your calendar app"
        ));
    }
    Ok(())
}

/// Writes `local` (local wall-clock time) in the form `prop` already uses: a
/// DATE stays a date, a UTC value (`...Z`) is converted to UTC, and TZID or
/// floating values get the wall-clock time (matching how they are read).
fn retime_property(prop: &IcalProperty, local: NaiveDateTime) -> Result<IcalProperty, String> {
    let mut out = prop.clone();
    out.value = if is_date_value(prop) {
        local.format("%Y%m%d").to_string()
    } else if prop.value.trim().ends_with(['Z', 'z']) {
        format_utc(to_utc(local)?)
    } else {
        local.format("%Y%m%dT%H%M%S").to_string()
    };
    Ok(out)
}

/// Rewrites the VEVENT with `uid` in a VCALENDAR so it starts at `new_start`
/// (local time), keeping its duration and every other property. All-day events
/// stay all-day and move to `new_start`'s date. A `DURATION` is left as is.
pub fn move_vevent(ical: &str, uid: &str, new_start: NaiveDateTime) -> Result<String, String> {
    move_vevent_to(ical, uid, new_start, None)
}

/// Like [`move_vevent`], but with `new_end` the event ends then instead of
/// keeping its length ("7 to 10 pm"). Ignored for all-day events and events
/// without a DTEND.
pub fn move_vevent_to(
    ical: &str,
    uid: &str,
    new_start: NaiveDateTime,
    new_end: Option<NaiveDateTime>,
) -> Result<String, String> {
    ensure_single_event(ical, uid)?;
    let mut lines = unfold_lines(ical);
    let (top, _) = locate_vevent(&lines, uid).ok_or("that event no longer exists")?;
    let find = |name: &str| {
        top.iter().copied().find_map(|i| {
            parse_property(&lines[i])
                .filter(|p| p.name == name)
                .map(|p| (i, p))
        })
    };
    let (start_idx, start_prop) = find("DTSTART").ok_or("that event has no start time")?;
    let old_start = parse_ical_datetime(&start_prop)
        .ok_or("can't read that event's start time")?
        .naive_local();
    let new_start = if is_date_value(&start_prop) {
        new_start.date().and_hms_opt(0, 0, 0).unwrap_or(new_start)
    } else {
        new_start
    };
    let delta = new_start - old_start;
    let end = find("DTEND");

    lines[start_idx] = format_property(&retime_property(&start_prop, new_start)?);
    if let Some((end_idx, end_prop)) = end {
        let old_end = parse_ical_datetime(&end_prop)
            .ok_or("can't read that event's end time")?
            .naive_local();
        let shifted = match new_end.filter(|_| !is_date_value(&end_prop)) {
            Some(end) if end > new_start => end,
            Some(_) => return Err("the new end has to be after the new start".to_owned()),
            None => old_end
                .checked_add_signed(delta)
                .ok_or("that time is out of range")?,
        };
        lines[end_idx] = format_property(&retime_property(&end_prop, shifted)?);
    }
    Ok(join_lines(&lines))
}

/// Rewrites the VEVENT with `uid` in a VCALENDAR so its SUMMARY is `title`
/// (escaped), keeping every other property.
pub fn retitle_vevent(ical: &str, uid: &str, title: &str) -> Result<String, String> {
    ensure_single_event(ical, uid)?;
    let mut lines = unfold_lines(ical);
    let (top, end) = locate_vevent(&lines, uid).ok_or("that event no longer exists")?;
    let summary = top.iter().copied().find_map(|i| {
        parse_property(&lines[i])
            .filter(|p| p.name == "SUMMARY")
            .map(|p| (i, p))
    });
    match summary {
        Some((i, mut prop)) => {
            prop.value = escape_text(title);
            lines[i] = format_property(&prop);
        }
        None => lines.insert(end, format!("SUMMARY:{}", escape_text(title))),
    }
    Ok(join_lines(&lines))
}

/// Events that `title` and/or `at` (local time) refer to. With `at`: events
/// starting within 30 minutes of it, closest first. With a title: events whose
/// title contains it (or is contained in it), else the closest fuzzy match.
/// With neither: nothing.
pub fn match_events<'a, T>(
    items: &'a [T],
    event: impl Fn(&T) -> &IcalComponent,
    title: &str,
    at: Option<NaiveDateTime>,
) -> Vec<&'a T> {
    match_events_in(items, event, title, at, false)
}

/// [`match_events`], where `whole_day` means `at` only names a day: any
/// event in `items` counts, not just those near its time.
pub fn match_events_in<'a, T>(
    items: &'a [T],
    event: impl Fn(&T) -> &IcalComponent,
    title: &str,
    at: Option<NaiveDateTime>,
    whole_day: bool,
) -> Vec<&'a T> {
    let mut pool: Vec<&T> = items.iter().collect();
    if let Some(at) = at.filter(|_| !whole_day) {
        let gap = |item: &&T| {
            event(item)
                .start()
                .map(|s| (s.naive_local() - at).num_minutes().abs())
        };
        pool.retain(|item| gap(item).is_some_and(|m| m <= 30));
        pool.sort_by_key(|item| gap(item));
    }
    let query = title.trim().to_lowercase();
    if query.is_empty() {
        return if at.is_some() { pool } else { Vec::new() };
    }
    let contained: Vec<&T> = pool
        .iter()
        .copied()
        .filter(|item| {
            let t = event(item).summary().to_lowercase();
            t.contains(&query) || (!t.is_empty() && query.contains(&t))
        })
        .collect();
    if !contained.is_empty() {
        return contained;
    }
    let titles: Vec<String> = pool.iter().map(|item| event(item).summary()).collect();
    match fuzzy_match_title(title, &titles) {
        Some(best) => pool
            .into_iter()
            .filter(|item| event(item).summary() == best)
            .collect(),
        None => Vec::new(),
    }
}

/// Picks the one event that matched, or explains: nothing matched, or which ones did.
pub fn single_event<T>(
    mut matches: Vec<T>,
    title: &str,
    at: Option<NaiveDateTime>,
    describe: impl Fn(&T) -> String,
) -> Result<T, String> {
    let (one, several) = match (title.trim().is_empty(), at) {
        (true, Some(at)) => {
            let when = at.format("%a %b %-d, %-I:%M %p");
            (
                format!("no calendar event at {when}"),
                format!("several calendar events start around {when}"),
            )
        }
        _ => (
            format!("no calendar event matching '{title}'"),
            format!("several calendar events match '{title}'"),
        ),
    };
    match matches.len() {
        0 => Err(one),
        1 => Ok(matches.remove(0)),
        _ => Err(format!(
            "{several}: {}. ask the user which one",
            matches
                .iter()
                .take(5)
                .map(describe)
                .collect::<Vec<_>>()
                .join("; ")
        )),
    }
}

// ---------------------------------------------------------------------------
// WebDAV multistatus parsing
// ---------------------------------------------------------------------------

/// One resource from a `207 Multi-Status` response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DavItem {
    pub href: String,
    pub etag: Option<String>,
    /// Unescaped `calendar-data` (iCalendar text).
    pub data: String,
}

/// Escapes text for an XML element body.
fn xml_escape(input: &str) -> String {
    input
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Decodes the XML entities that appear in CalDAV responses.
pub fn xml_unescape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let tail = &rest[amp..];
        let Some(semi) = tail.find(';').filter(|&i| i <= 10) else {
            out.push('&');
            rest = &tail[1..];
            continue;
        };
        let entity = &tail[1..semi];
        let decoded = match entity {
            "lt" => Some('<'),
            "gt" => Some('>'),
            "amp" => Some('&'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => entity
                .strip_prefix("#x")
                .or_else(|| entity.strip_prefix("#X"))
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| entity.strip_prefix('#').and_then(|d| d.parse().ok()))
                .and_then(char::from_u32),
        };
        match decoded {
            Some(ch) => {
                out.push(ch);
                rest = &tail[semi + 1..];
            }
            None => {
                out.push('&');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Returns the inner text of every element whose local name is `local`,
/// ignoring namespace prefixes (`<D:href>`, `<cal:calendar-data>`, `<href>`).
fn find_elements<'a>(xml: &'a str, local: &str) -> Vec<&'a str> {
    let mut found = Vec::new();
    let mut pos = 0;
    while let Some(rel) = xml[pos..].find('<') {
        let start = pos + rel;
        let after = &xml[start + 1..];
        let name_end = after
            .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
            .unwrap_or(after.len());
        let full_name = &after[..name_end];
        pos = start + 1;
        if full_name.starts_with(['/', '?', '!']) || full_name.is_empty() {
            continue;
        }
        let local_name = full_name.rsplit(':').next().unwrap_or(full_name);
        if local_name != local {
            continue;
        }
        let Some(tag_close) = after.find('>') else {
            break;
        };
        let open_end = start + 1 + tag_close + 1;
        if after[..tag_close].ends_with('/') {
            found.push("");
            pos = open_end;
            continue;
        }
        let closing = format!("</{full_name}>");
        let Some(close_rel) = xml[open_end..].find(&closing) else {
            break;
        };
        found.push(&xml[open_end..open_end + close_rel]);
        pos = open_end + close_rel + closing.len();
    }
    found
}

fn element_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(cdata) = trimmed
        .strip_prefix("<![CDATA[")
        .and_then(|s| s.strip_suffix("]]>"))
    {
        cdata.to_owned()
    } else {
        xml_unescape(trimmed)
    }
}

/// Extracts `href`, `getetag`, and `calendar-data` from each `response` that has data.
pub fn parse_multistatus(xml: &str) -> Vec<DavItem> {
    find_elements(xml, "response")
        .into_iter()
        .filter_map(|resp| {
            let data = find_elements(resp, "calendar-data")
                .first()
                .map(|d| element_text(d))
                .filter(|d| !d.trim().is_empty())?;
            let href = find_elements(resp, "href")
                .first()
                .map(|h| element_text(h))?;
            let etag = find_elements(resp, "getetag")
                .first()
                .map(|e| element_text(e))
                .filter(|e| !e.is_empty());
            Some(DavItem { href, etag, data })
        })
        .collect()
}

/// Resolves an `href` from a multistatus response against the collection URL.
pub fn resolve_href(collection_url: &str, href: &str) -> String {
    if href.starts_with("http://") || href.starts_with("https://") {
        return href.to_owned();
    }
    let scheme_end = collection_url.find("://").map_or(0, |i| i + 3);
    let origin_end = collection_url[scheme_end..]
        .find('/')
        .map_or(collection_url.len(), |i| scheme_end + i);
    let origin = &collection_url[..origin_end];
    if href.starts_with('/') {
        format!("{origin}{href}")
    } else {
        format!("{}/{href}", collection_url.trim_end_matches('/'))
    }
}

// ---------------------------------------------------------------------------
// HTTP client
// ---------------------------------------------------------------------------

struct DavClient {
    http: Client,
    config: CalDavConfig,
    /// Collections found on `config.server`, once looked up.
    discovered: tokio::sync::Mutex<Option<Vec<Collection>>>,
}

/// A calendar collection on a CalDAV server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Collection {
    pub url: String,
    pub name: String,
    /// It holds events (VEVENT).
    pub events: bool,
    /// It holds tasks (VTODO).
    pub tasks: bool,
}

/// `server` as a base URL: "caldav.fastmail.com" -> "https://caldav.fastmail.com".
pub fn server_url(server: &str) -> String {
    let s = server.trim().trim_end_matches('/');
    if s.contains("://") {
        s.to_owned()
    } else {
        format!("https://{s}")
    }
}

/// The `href` inside `property` (`current-user-principal`, `calendar-home-set`)
/// in a PROPFIND reply.
pub fn href_in(xml: &str, property: &str) -> Option<String> {
    find_elements(xml, property).into_iter().find_map(|inner| {
        find_elements(inner, "href")
            .first()
            .map(|h| element_text(h))
            .filter(|h| !h.is_empty())
    })
}

/// The calendar collections in a Depth 1 PROPFIND of a calendar home,
/// with absolute URLs.
pub fn parse_collections(xml: &str, base: &str) -> Vec<Collection> {
    find_elements(xml, "response")
        .into_iter()
        .filter_map(|resp| {
            let href = find_elements(resp, "href")
                .first()
                .map(|h| element_text(h))?;
            let kinds = find_elements(resp, "resourcetype")
                .first()
                .copied()
                .unwrap_or("");
            if find_elements(kinds, "calendar").is_empty() {
                return None;
            }
            let name = find_elements(resp, "displayname")
                .first()
                .map(|n| element_text(n))
                .unwrap_or_default();
            // Which components it holds; without the property, events and tasks.
            let comps: Vec<String> = find_elements(resp, "supported-calendar-component-set")
                .first()
                .map(|set| {
                    let mut names = Vec::new();
                    let mut rest = *set;
                    while let Some(at) = rest.find("name=") {
                        rest = &rest[at + 5..];
                        let quote = rest.chars().next().unwrap_or('"');
                        let value: String = rest[1..].chars().take_while(|c| *c != quote).collect();
                        names.push(value.to_uppercase());
                    }
                    names
                })
                .unwrap_or_default();
            let any = comps.is_empty();
            Some(Collection {
                url: resolve_href(base, &href),
                name,
                events: any || comps.iter().any(|c| c == "VEVENT"),
                tasks: any || comps.iter().any(|c| c == "VTODO"),
            })
        })
        .collect()
}

/// The collection to use for events (or tasks): the first that holds them,
/// preferring one that holds only them.
pub fn pick_collection(collections: &[Collection], tasks: bool) -> Option<&Collection> {
    let holds = |c: &&Collection| if tasks { c.tasks } else { c.events };
    let only = |c: &&Collection| if tasks { !c.events } else { !c.tasks };
    collections
        .iter()
        .filter(holds)
        .find(only)
        .or_else(|| collections.iter().find(holds))
}

/// A fetched resource and the components of the requested kind inside it.
#[derive(Clone)]
struct Resource {
    url: String,
    etag: Option<String>,
    data: String,
    components: Vec<IcalComponent>,
}

impl DavClient {
    fn new(config: CalDavConfig) -> Self {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(20))
            .user_agent("fern-assistant/0.1")
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            http,
            config,
            discovered: tokio::sync::Mutex::new(None),
        }
    }

    /// A PROPFIND, following redirects itself (some clients turn them into
    /// GETs). Returns the reply and the URL that answered.
    async fn propfind(
        &self,
        url: &str,
        depth: &str,
        body: &str,
    ) -> Result<(String, String), String> {
        let method = Method::from_bytes(b"PROPFIND").map_err(|e| e.to_string())?;
        let mut url = url.to_owned();
        for _ in 0..5 {
            let resp = self
                .request(method.clone(), &url)
                .header("Depth", depth)
                .header("Content-Type", "application/xml; charset=utf-8")
                .body(body.to_owned())
                .send()
                .await
                .map_err(|e| format!("couldn't reach {url}: {e}"))?;
            let status = resp.status();
            if status.is_redirection() {
                let location = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| format!("{url} redirected nowhere"))?;
                url = resolve_href(&url, location);
                continue;
            }
            if status == StatusCode::UNAUTHORIZED {
                return Err("the CalDAV server refused the username or password".to_owned());
            }
            if !status.is_success() {
                return Err(format!("{url} returned {status}"));
            }
            let text = resp.text().await.map_err(|e| e.to_string())?;
            return Ok((text, url));
        }
        Err(format!("too many redirects from {url}"))
    }

    /// The calendar collections on `server`: `.well-known/caldav` (or the
    /// server itself), the user's principal, their calendar home, and what's
    /// in it (RFC 6764 and RFC 4791).
    async fn discover(&self, server: &str) -> Result<Vec<Collection>, String> {
        const PRINCIPAL: &str = r#"<?xml version="1.0" encoding="utf-8"?><d:propfind xmlns:d="DAV:"><d:prop><d:current-user-principal/></d:prop></d:propfind>"#;
        const HOME: &str = r#"<?xml version="1.0" encoding="utf-8"?><d:propfind xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav"><d:prop><c:calendar-home-set/></d:prop></d:propfind>"#;
        const LIST: &str = r#"<?xml version="1.0" encoding="utf-8"?><d:propfind xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav"><d:prop><d:resourcetype/><d:displayname/><c:supported-calendar-component-set/></d:prop></d:propfind>"#;
        let base = server_url(server);
        let (reply, answered) = match self
            .propfind(&format!("{base}/.well-known/caldav"), "0", PRINCIPAL)
            .await
        {
            Ok(found) if href_in(&found.0, "current-user-principal").is_some() => found,
            _ => self.propfind(&base, "0", PRINCIPAL).await?,
        };
        let principal = href_in(&reply, "current-user-principal")
            .map(|h| resolve_href(&answered, &h))
            .ok_or_else(|| format!("{base} didn't say where your calendars are"))?;
        let (reply, answered) = self.propfind(&principal, "0", HOME).await?;
        let home = href_in(&reply, "calendar-home-set")
            .map(|h| resolve_href(&answered, &h))
            .ok_or_else(|| format!("{base} didn't give a calendar home"))?;
        let (reply, answered) = self.propfind(&home, "1", LIST).await?;
        let collections = parse_collections(&reply, &answered);
        if collections.is_empty() {
            return Err(format!("no calendars found on {base}"));
        }
        Ok(collections)
    }

    /// The configured collection URL for events (or tasks), or one found on
    /// the configured server.
    async fn collection_for(&self, tasks: bool) -> Result<String, String> {
        let given = if tasks {
            &self.config.tasks_url
        } else {
            &self.config.calendar_url
        };
        if let Some(url) = given.clone().filter(|u| !u.trim().is_empty()) {
            return Ok(url);
        }
        let setting = if tasks {
            "caldav_tasks_url"
        } else {
            "caldav_calendar_url"
        };
        let Some(server) = self.config.server.clone().filter(|s| !s.trim().is_empty()) else {
            return Err(format!("set {setting} or caldav_server in fern.toml"));
        };
        let mut discovered = self.discovered.lock().await;
        if discovered.is_none() {
            *discovered = Some(self.discover(&server).await?);
        }
        let collections = discovered.as_deref().unwrap_or_default();
        pick_collection(collections, tasks)
            .map(|c| c.url.clone())
            .ok_or_else(|| {
                let kind = if tasks { "task lists" } else { "calendars" };
                format!("no {kind} found on {server}; set {setting} in fern.toml")
            })
    }

    fn request(&self, method: Method, url: &str) -> reqwest::RequestBuilder {
        let req = self.http.request(method, url);
        if self.config.username.is_empty() && self.config.password.is_empty() {
            req
        } else {
            req.basic_auth(&self.config.username, Some(&self.config.password))
        }
    }

    async fn report(
        &self,
        collection: &str,
        kind: &str,
        range: Option<(DateTime<Utc>, DateTime<Utc>)>,
    ) -> Result<Vec<Resource>, String> {
        self.query(collection, kind, range, None).await
    }

    /// A `calendar-query` REPORT, optionally limited to a time range (with
    /// recurring events expanded) and/or one UID (returned as stored).
    async fn query(
        &self,
        collection: &str,
        kind: &str,
        range: Option<(DateTime<Utc>, DateTime<Utc>)>,
        uid: Option<&str>,
    ) -> Result<Vec<Resource>, String> {
        let uid_filter = uid
            .map(|u| {
                format!(
                    "<C:prop-filter name=\"UID\"><C:text-match collation=\"i;octet\">{}</C:text-match></C:prop-filter>",
                    xml_escape(u)
                )
            })
            .unwrap_or_default();
        let (time_range, expand) = match range {
            Some((start, end)) => (
                format!(
                    "<C:time-range start=\"{}\" end=\"{}\"/>",
                    format_utc(start),
                    format_utc(end)
                ),
                format!(
                    "<C:expand start=\"{}\" end=\"{}\"/>",
                    format_utc(start),
                    format_utc(end)
                ),
            ),
            None => (String::new(), String::new()),
        };
        let calendar_data = if expand.is_empty() {
            "<C:calendar-data/>".to_owned()
        } else {
            format!("<C:calendar-data>{expand}</C:calendar-data>")
        };
        let body = format!(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
             <C:calendar-query xmlns:D=\"DAV:\" xmlns:C=\"urn:ietf:params:xml:ns:caldav\">\n\
             <D:prop><D:getetag/>{calendar_data}</D:prop>\n\
             <C:filter><C:comp-filter name=\"VCALENDAR\"><C:comp-filter name=\"{kind}\">{time_range}{uid_filter}</C:comp-filter></C:comp-filter></C:filter>\n\
             </C:calendar-query>"
        );
        let method = Method::from_bytes(b"REPORT").map_err(|e| e.to_string())?;
        let resp = self
            .request(method, collection)
            .header("Depth", "1")
            .header("Content-Type", "application/xml; charset=utf-8")
            .body(body)
            .send()
            .await
            .map_err(|e| format!("caldav request failed: {e}"))?;
        let status = resp.status();
        if status != StatusCode::MULTI_STATUS && !status.is_success() {
            return Err(format!("caldav server returned {status}"));
        }
        let xml = resp
            .text()
            .await
            .map_err(|e| format!("failed reading caldav response: {e}"))?;
        Ok(parse_multistatus(&xml)
            .into_iter()
            .map(|item| Resource {
                url: resolve_href(collection, &item.href),
                etag: item.etag,
                components: parse_ical_components(&item.data, kind),
                data: item.data,
            })
            .collect())
    }

    /// Creates a new resource (`etag` = None) or replaces one only if it is
    /// unchanged since it was read (`If-Match`).
    async fn put(&self, url: &str, body: String, etag: Option<&str>) -> Result<(), String> {
        let req = match etag {
            Some(tag) => self.request(Method::PUT, url).header("If-Match", tag),
            None => self.request(Method::PUT, url).header("If-None-Match", "*"),
        };
        self.send_put(req, body).await
    }

    /// Replaces an existing resource, guarded by its etag when the server gave one.
    async fn update(&self, url: &str, body: String, etag: Option<&str>) -> Result<(), String> {
        match etag {
            Some(tag) => self.put(url, body, Some(tag)).await,
            None => self.send_put(self.request(Method::PUT, url), body).await,
        }
    }

    async fn send_put(&self, req: reqwest::RequestBuilder, body: String) -> Result<(), String> {
        let resp = req
            .header("Content-Type", "text/calendar; charset=utf-8")
            .body(body)
            .send()
            .await
            .map_err(|e| format!("caldav request failed: {e}"))?;
        if resp.status().is_success() {
            Ok(())
        } else {
            Err(format!("caldav server returned {}", resp.status()))
        }
    }

    async fn delete(&self, url: &str, etag: Option<&str>) -> Result<(), String> {
        let mut req = self.request(Method::DELETE, url);
        if let Some(tag) = etag {
            req = req.header("If-Match", tag);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("caldav request failed: {e}"))?;
        if resp.status().is_success() || resp.status() == StatusCode::NOT_FOUND {
            Ok(())
        } else {
            Err(format!("caldav server returned {}", resp.status()))
        }
    }
}

fn item_url(collection: &str, uid: &str) -> String {
    let safe: String = uid
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("{}/{safe}.ics", collection.trim_end_matches('/'))
}

fn to_utc(dt: NaiveDateTime) -> Result<DateTime<Utc>, String> {
    Local
        .from_local_datetime(&dt)
        .earliest()
        .map(|d| d.with_timezone(&Utc))
        .ok_or_else(|| format!("invalid local time: {dt}"))
}

fn str_arg(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Picks the resource whose component title best fuzzy-matches `query`.
fn best_match<'a>(
    query: &str,
    resources: &'a [Resource],
    filter: impl Fn(&IcalComponent) -> bool,
) -> Option<(&'a Resource, String)> {
    let candidates: Vec<(usize, String)> = resources
        .iter()
        .enumerate()
        .flat_map(|(i, r)| {
            r.components
                .iter()
                .filter(|c| filter(c))
                .map(move |c| (i, c.summary()))
        })
        .collect();
    let titles: Vec<String> = candidates.iter().map(|(_, t)| t.clone()).collect();
    let matched = fuzzy_match_title(query, &titles)?;
    let (idx, title) = candidates.iter().find(|(_, t)| t == matched)?;
    Some((&resources[*idx], title.clone()))
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

/// Calendar events over CalDAV (same id, schema, and replies as the Apple calendar tool).
pub struct CalDavCalendarTool {
    schema: ToolSchema,
    client: DavClient,
    direct: bool,
    undo: UndoSlot,
}

impl CalDavCalendarTool {
    pub fn new(config: CalDavConfig) -> Self {
        Self {
            schema: ToolSchema::new(
                "calendar",
                "Check the schedule in your calendar (today, tomorrow, a given day, or the next N days), or create, move, rename, or delete events. Find events to move/rename/delete by title or by start time.",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["today", "tomorrow", "day", "upcoming", "create", "move", "rename", "delete"],
                            "description": "Calendar action"
                        },
                        "date": {
                            "type": "string",
                            "description": "The day to show for 'day' ('friday', 'dec 20', '2026-12-20')"
                        },
                        "days": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 30,
                            "description": "Number of days ahead for 'upcoming' (default 7)"
                        },
                        "title": {
                            "type": "string",
                            "description": "Event title (create; or which event to move/rename/delete)"
                        },
                        "start": {
                            "type": "string",
                            "description": "Start date/time ('tomorrow at 3pm', 'friday at 10am'): the new event's for create, or the existing event's for move/rename/delete ('my 3pm meeting')"
                        },
                        "new_start": {
                            "type": "string",
                            "description": "New start date/time for 'move' ('7pm', 'friday at 10am'); a time alone keeps the event's day. Use this or shift_minutes"
                        },
                        "new_end": {
                            "type": "string",
                            "description": "Optional new end time for 'move' ('10pm'), changing the length"
                        },
                        "shift_minutes": {
                            "type": "integer",
                            "description": "For 'move' instead of new_start: minutes to shift the event by (positive = later, negative = earlier), e.g. 30 or -60"
                        },
                        "new_title": {
                            "type": "string",
                            "description": "New title for 'rename'"
                        },
                        "duration_minutes": {
                            "type": "integer",
                            "minimum": 5,
                            "description": "Event duration in minutes (defaults to 60)"
                        },
                        "calendar": {
                            "type": "string",
                            "description": "Optional target calendar name (defaults to first writable calendar)"
                        },
                        "location": {
                            "type": "string",
                            "description": "Optional event location"
                        },
                        "notes": {
                            "type": "string",
                            "description": "Optional event description/notes"
                        }
                    },
                    "required": ["action"]
                }),
            ),
            client: DavClient::new(config),
            direct: true,
            undo: UndoSlot::default(),
        }
    }

    pub fn with_direct_response(mut self, direct: bool) -> Self {
        self.direct = direct;
        self
    }

    fn wrap(&self, text: String) -> ToolOutput {
        if self.direct {
            ToolOutput::Direct(text)
        } else {
            ToolOutput::Context(text)
        }
    }

    /// Events from yesterday through the next 90 days.
    async fn nearby_events(&self, collection: &str) -> Result<Vec<Resource>, String> {
        let now = Utc::now();
        self.client
            .report(
                collection,
                "VEVENT",
                Some((
                    now - chrono::Duration::days(1),
                    now + chrono::Duration::days(90),
                )),
            )
            .await
    }

    async fn collection(&self) -> Result<String, String> {
        self.client.collection_for(false).await
    }

    /// The stored event with `uid` (not expanded, so it can be edited and put
    /// back), or `None` when it no longer exists.
    async fn find_by_uid(&self, collection: &str, uid: &str) -> Result<Option<Found>, String> {
        let resources = match self
            .client
            .query(collection, "VEVENT", None, Some(uid))
            .await
        {
            Ok(r) => r,
            // Servers without UID filtering: look through nearby events.
            Err(_) => self.nearby_events(collection).await?,
        };
        let mut found: Vec<Found> = flatten(resources)
            .into_iter()
            .filter(|f| uid_of(&f.event).as_deref() == Some(uid))
            .collect();
        // Prefer the main event over overridden occurrences.
        found.sort_by_key(|f| f.event.get("RECURRENCE-ID").is_some());
        Ok(found.into_iter().next())
    }

    /// The stored (unexpanded) copy of a found event, ready to edit, and its UID.
    async fn stored(&self, collection: &str, found: &Found) -> Result<(String, Found), String> {
        let uid = uid_of(&found.event).ok_or("that event has no UID, so it can't be changed")?;
        let stored = self
            .find_by_uid(collection, &uid)
            .await?
            .ok_or("that event no longer exists")?;
        Ok((uid, stored))
    }

    /// Reads a changed event back, so replies report what the server has.
    async fn read_back(&self, collection: &str, uid: &str) -> Result<IcalComponent, String> {
        self.find_by_uid(collection, uid)
            .await?
            .map(|f| f.event)
            .ok_or_else(|| "the server accepted the change but the event is gone".to_owned())
    }

    /// The one event `id`, `title`, and/or `at` (local start time) refer to.
    async fn target(
        &self,
        collection: &str,
        id: Option<&str>,
        title: &str,
        at: Option<(NaiveDateTime, bool)>,
    ) -> Result<Found, String> {
        let whole_day = at.is_some_and(|(_, day)| day);
        let at = at.map(|(at, _)| at);
        if let Some(id) = id {
            return self
                .find_by_uid(collection, id)
                .await?
                .ok_or_else(|| "that event no longer exists".to_owned());
        }
        if let Some(at) = at {
            let midnight = at.date().and_hms_opt(0, 0, 0).ok_or("invalid date")?;
            let from = to_utc(midnight)?;
            let day = flatten(
                self.client
                    .report(
                        collection,
                        "VEVENT",
                        Some((from, from + chrono::Duration::days(1))),
                    )
                    .await?,
            );
            let matches = match_events_in(&day, |f| &f.event, title, Some(at), whole_day);
            // A guessed time shouldn't hide an event whose title matches.
            if !matches.is_empty() || title.is_empty() {
                let matches = matches.into_iter().cloned().collect();
                return single_event(matches, title, Some(at), |f| describe_event(&f.event));
            }
        }
        let nearby = flatten(self.nearby_events(collection).await?);
        let matches = match_events(&nearby, |f| &f.event, title, None)
            .into_iter()
            .cloned()
            .collect();
        single_event(matches, title, None, |f| describe_event(&f.event))
    }
}

/// One event and the resource it is stored in.
#[derive(Clone)]
struct Found {
    url: String,
    etag: Option<String>,
    data: String,
    event: IcalComponent,
}

fn flatten(resources: Vec<Resource>) -> Vec<Found> {
    resources
        .into_iter()
        .flat_map(|r| {
            let Resource {
                url,
                etag,
                data,
                components,
            } = r;
            components.into_iter().map(move |event| Found {
                url: url.clone(),
                etag: etag.clone(),
                data: data.clone(),
                event,
            })
        })
        .collect()
}

/// The event's UID, if it has one.
fn uid_of(c: &IcalComponent) -> Option<String> {
    c.text("UID")
}

/// Format for times passed back into the tool (undo calls), which
/// `parse_datetime_input` reads exactly.
fn exact_time(dt: NaiveDateTime) -> String {
    dt.format("%Y-%m-%d %H:%M").to_string()
}

/// "Mon Dec 14, 6:00-7:00 PM", or "Mon Dec 14, all day" for all-day events.
fn event_span(c: &IcalComponent) -> Option<String> {
    let start_prop = c.get("DTSTART")?;
    let start = parse_ical_datetime(start_prop)?.naive_local();
    let end = c
        .get("DTEND")
        .and_then(parse_ical_datetime)
        .map(|e| e.naive_local());
    if is_date_value(start_prop) {
        // DTEND of an all-day event is the (exclusive) day after it ends.
        let last = end
            .map(|e| e.date() - chrono::Duration::days(1))
            .filter(|d| *d > start.date());
        return Some(match last {
            Some(last) => format!(
                "{} - {}, all day",
                start.format("%a %b %-d"),
                last.format("%a %b %-d")
            ),
            None => format!("{}, all day", start.format("%a %b %-d")),
        });
    }
    Some(match end {
        Some(end) => crate::apple::eventkit::format_span(start, end),
        None => start.format("%a %b %-d, %-I:%M %p").to_string(),
    })
}

/// "'title', Mon Dec 14, 6:00-7:00 PM" for an event component.
fn describe_event(c: &IcalComponent) -> String {
    match event_span(c) {
        Some(span) => format!("'{}', {span}", c.summary()),
        None => format!("'{}'", c.summary()),
    }
}

/// An integer argument, also accepting floats and numeric strings ("+30").
fn int_arg(args: &Value, key: &str) -> Option<i64> {
    let v = args.get(key)?;
    v.as_i64()
        .or_else(|| v.as_f64().map(|f| f.round() as i64))
        .or_else(|| v.as_str()?.trim().trim_start_matches('+').parse().ok())
}

impl Tool for CalDavCalendarTool {
    fn id(&self) -> &str {
        "calendar"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn take_undo(&self) -> Option<Undo> {
        self.undo.take()
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = str_arg(&args, "action")
            .unwrap_or_else(|| "today".to_owned())
            .to_ascii_lowercase();
        let days = args
            .get("days")
            .and_then(Value::as_u64)
            .unwrap_or(7)
            .clamp(1, 30) as i64;
        let title = str_arg(&args, "title").unwrap_or_default();
        let date = str_arg(&args, "date");
        // Models sometimes split "thursday at 2pm" into date + start.
        let start = str_arg(&args, "start")
            .map(|s| crate::tools::productivity::with_day(&s, date.as_deref()));
        let duration_minutes = args
            .get("duration_minutes")
            .and_then(Value::as_i64)
            .unwrap_or(60)
            .max(5);
        let location = str_arg(&args, "location");
        let notes = str_arg(&args, "notes");
        let new_start = str_arg(&args, "new_start");
        let new_end = str_arg(&args, "new_end");
        let shift_minutes = int_arg(&args, "shift_minutes");
        let new_title = str_arg(&args, "new_title");
        // Undo and check calls address events by UID (not part of the public schema).
        let id = str_arg(&args, "id");

        Box::pin(async move {
            self.undo.clear();
            let needs_target = matches!(action.as_str(), "move" | "rename" | "delete");
            if needs_target && id.is_none() && title.is_empty() && start.is_none() {
                return Err("which event? give its title or start time".to_owned());
            }
            match action.as_str() {
                "check" => {
                    let id = id.ok_or("calendar check needs the event's 'id'")?;
                    let collection = self.collection().await?;
                    let found = self
                        .find_by_uid(&collection, &id)
                        .await?
                        .ok_or("that event no longer exists")?;
                    Ok(self.wrap(match event_span(&found.event) {
                        Some(span) => format!("'{}' is on {span}", found.event.summary()),
                        None => format!("'{}' is in the calendar", found.event.summary()),
                    }))
                }
                "move" => {
                    match (&new_start, shift_minutes) {
                        (Some(_), Some(_)) => {
                            return Err(
                                "give either 'new_start' or 'shift_minutes' to move, not both"
                                    .to_owned(),
                            );
                        }
                        (None, None) => {
                            return Err("move needs 'new_start' (when it should start now) or 'shift_minutes'".to_owned());
                        }
                        _ => {}
                    }
                    let at = start
                        .as_deref()
                        .map(crate::tools::productivity::parse_narrowing)
                        .transpose()?;
                    let collection = self.collection().await?;
                    let found = self.target(&collection, id.as_deref(), &title, at).await?;
                    let (uid, stored) = self.stored(&collection, &found).await?;
                    let old_start = stored
                        .event
                        .start()
                        .ok_or("that event has no start time")?
                        .naive_local();
                    let old_end = stored
                        .event
                        .get("DTEND")
                        .and_then(parse_ical_datetime)
                        .map(|e| e.naive_local());
                    let (to, end) = match (new_start.as_deref(), new_end.as_deref(), shift_minutes)
                    {
                        // "7 to 10 pm": both ends, on the event's day.
                        (Some(raw), Some(end_raw), _) => {
                            let (s, e) = crate::tools::fast_router::resolve_time_range(
                                raw, end_raw, old_start,
                            )?;
                            (s, Some(e))
                        }
                        // "7" means 7 on the event's own day (PM for an evening event).
                        (Some(raw), None, _) => (resolve_time_near(raw, old_start)?, None),
                        (None, _, Some(minutes)) => (
                            chrono::Duration::try_minutes(minutes)
                                .and_then(|d| old_start.checked_add_signed(d))
                                .ok_or("that's too far to move it")?,
                            None,
                        ),
                        (None, _, None) => (old_start, None),
                    };
                    let body = move_vevent_to(&stored.data, &uid, to, end)?;
                    self.client
                        .update(&stored.url, body, stored.etag.as_deref())
                        .await?;
                    let saved = self.read_back(&collection, &uid).await?;
                    self.undo.set(
                        format!(
                            "moved '{}' back to {}",
                            stored.event.summary(),
                            event_span(&stored.event).unwrap_or_default()
                        ),
                        "calendar",
                        {
                            let mut undo =
                                json!({ "action": "move", "id": uid, "new_start": exact_time(old_start) });
                            if let Some(e) = old_end.filter(|_| end.is_some()) {
                                undo["new_end"] = json!(exact_time(e));
                            }
                            undo
                        },
                    );
                    Ok(self.wrap(format!("moved {}", describe_event(&saved))))
                }
                "rename" => {
                    let new_title = new_title.ok_or("rename needs 'new_title'")?;
                    let at = start
                        .as_deref()
                        .map(crate::tools::productivity::parse_narrowing)
                        .transpose()?;
                    let collection = self.collection().await?;
                    let found = self.target(&collection, id.as_deref(), &title, at).await?;
                    let (uid, stored) = self.stored(&collection, &found).await?;
                    let old_title = stored.event.summary();
                    let body = retitle_vevent(&stored.data, &uid, &new_title)?;
                    self.client
                        .update(&stored.url, body, stored.etag.as_deref())
                        .await?;
                    let saved = self.read_back(&collection, &uid).await?;
                    self.undo.set(
                        format!("renamed '{}' back to '{old_title}'", saved.summary()),
                        "calendar",
                        json!({ "action": "rename", "id": uid, "new_title": old_title }),
                    );
                    Ok(self.wrap(format!(
                        "renamed '{old_title}' to {}",
                        describe_event(&saved)
                    )))
                }
                "today" | "tomorrow" | "upcoming" | "day" => {
                    let today = Local::now().date_naive();
                    let (offset, span, label) = match action.as_str() {
                        "today" => (0, 1, "today".to_owned()),
                        "tomorrow" => (1, 1, "tomorrow".to_owned()),
                        "day" => {
                            let raw = date
                                .as_deref()
                                .or(start.as_deref())
                                .ok_or("which day? ('date' is missing, e.g. 'friday')")?;
                            let day = parse_datetime_input(raw)?.date();
                            (
                                (day - today).num_days(),
                                1,
                                day.format("%a %b %-d").to_string(),
                            )
                        }
                        _ => (0, days, format!("next {days} days")),
                    };
                    let collection = self.collection().await?;
                    let midnight = today.and_hms_opt(0, 0, 0).ok_or("invalid date")?;
                    let from = to_utc(midnight)? + chrono::Duration::days(offset);
                    let to = from + chrono::Duration::days(span);
                    let resources = self
                        .client
                        .report(&collection, "VEVENT", Some((from, to)))
                        .await?;
                    let events: Vec<IcalComponent> =
                        resources.into_iter().flat_map(|r| r.components).collect();
                    let out = format_event_list(&events);
                    if out.is_empty() {
                        Ok(self.wrap(format!("no calendar events for {label}")))
                    } else {
                        Ok(self.wrap(format!("events ({label}): {out}")))
                    }
                }
                "create" => {
                    if title.is_empty() {
                        return Err("calendar create requires 'title'".to_owned());
                    }
                    let start_raw = start.ok_or("calendar create requires 'start' date/time")?;
                    // "6:30 pm" with no day: the next 6:30 PM.
                    let start_dt = crate::tools::productivity::upcoming(
                        parse_datetime_input(&start_raw)?,
                        &start_raw,
                    );
                    let collection = self.collection().await?;
                    let start_utc = to_utc(start_dt)?;
                    let end_utc = start_utc + chrono::Duration::minutes(duration_minutes);
                    let uid = new_uid();
                    let body = build_vevent(
                        &uid,
                        &title,
                        start_utc,
                        end_utc,
                        location.as_deref(),
                        notes.as_deref(),
                        Utc::now(),
                    );
                    self.client
                        .put(&item_url(&collection, &uid), body, None)
                        .await?;
                    // Read it back: only report what the server actually has.
                    let window = (
                        start_utc - chrono::Duration::minutes(1),
                        end_utc + chrono::Duration::minutes(1),
                    );
                    let saved = self
                        .client
                        .report(&collection, "VEVENT", Some(window))
                        .await?
                        .into_iter()
                        .flat_map(|r| r.components)
                        .find(|c| uid_of(c).as_deref() == Some(uid.as_str()))
                        .ok_or("the server accepted the event but it isn't in the calendar")?;
                    self.undo.set(
                        format!("removed {}", describe_event(&saved)),
                        "calendar",
                        json!({ "action": "delete", "id": uid }),
                    );
                    Ok(self.wrap(format!("added {}", describe_event(&saved))))
                }
                "delete" => {
                    let at = start
                        .as_deref()
                        .map(crate::tools::productivity::parse_narrowing)
                        .transpose()?;
                    let collection = self.collection().await?;
                    let found = self.target(&collection, id.as_deref(), &title, at).await?;
                    let component = &found.event;
                    self.client
                        .delete(&found.url, found.etag.as_deref())
                        .await?;
                    if let Some(start) = component.start() {
                        let end = component.get("DTEND").and_then(parse_ical_datetime);
                        let minutes = end.map_or(60, |e| (e - start).num_minutes().max(5));
                        let mut undo = json!({
                            "action": "create",
                            "title": component.summary(),
                            "start": start.naive_local().format("%Y-%m-%d %H:%M").to_string(),
                            "duration_minutes": minutes,
                        });
                        if let Some(loc) = component.text("LOCATION") {
                            undo["location"] = json!(loc);
                        }
                        if let Some(desc) = component.text("DESCRIPTION") {
                            undo["notes"] = json!(desc);
                        }
                        self.undo.set(
                            format!("restored {}", describe_event(component)),
                            "calendar",
                            undo,
                        );
                    }
                    Ok(self.wrap(format!("deleted {}", describe_event(component))))
                }
                other => Err(format!("unknown calendar action '{other}'")),
            }
        })
    }
}

/// Tasks over CalDAV VTODO (same id, schema, and replies as the Apple reminders tool).
pub struct CalDavRemindersTool {
    schema: ToolSchema,
    client: DavClient,
    direct: bool,
    undo: UndoSlot,
}

impl CalDavRemindersTool {
    pub fn new(config: CalDavConfig) -> Self {
        Self {
            schema: ToolSchema::new(
                "reminders",
                "Create, list, complete, or delete tasks/reminders (with optional due date and notes): things to do, like \"don't let me forget to water the plants tonight\".",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["create", "list", "complete", "delete"],
                            "description": "Reminder action"
                        },
                        "title": {
                            "type": "string",
                            "description": "Title of the reminder (required for create/complete/delete)"
                        },
                        "due": {
                            "type": "string",
                            "description": "Optional due date/time ('YYYY-MM-DD HH:MM', 'tomorrow at 3pm', 'in 20 minutes')"
                        },
                        "list": {
                            "type": "string",
                            "description": "Optional Reminders list name (defaults to default list)"
                        },
                        "notes": {
                            "type": "string",
                            "description": "Optional notes/body for the reminder"
                        }
                    },
                    "required": ["action"]
                }),
            ),
            client: DavClient::new(config),
            direct: true,
            undo: UndoSlot::default(),
        }
    }

    pub fn with_direct_response(mut self, direct: bool) -> Self {
        self.direct = direct;
        self
    }

    fn wrap(&self, text: String) -> ToolOutput {
        if self.direct {
            ToolOutput::Direct(text)
        } else {
            ToolOutput::Context(text)
        }
    }

    async fn collection(&self) -> Result<String, String> {
        self.client.collection_for(true).await
    }
}

impl Tool for CalDavRemindersTool {
    fn id(&self) -> &str {
        "reminders"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn take_undo(&self) -> Option<Undo> {
        self.undo.take()
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = str_arg(&args, "action")
            .unwrap_or_else(|| "list".to_owned())
            .to_ascii_lowercase();
        let title = str_arg(&args, "title").unwrap_or_default();
        let due = str_arg(&args, "due");
        let notes = str_arg(&args, "notes");
        // Undo calls address tasks by UID (not part of the public schema).
        let id = str_arg(&args, "id");

        Box::pin(async move {
            self.undo.clear();
            match action.as_str() {
                "create" => {
                    if title.is_empty() {
                        return Err("missing reminder 'title'".to_owned());
                    }
                    let due_utc = match &due {
                        Some(raw) => Some(to_utc(crate::tools::productivity::upcoming(
                            parse_datetime_input(raw)?,
                            raw,
                        ))?),
                        None => None,
                    };
                    let collection = self.collection().await?;
                    let uid = new_uid();
                    let body = build_vtodo(&uid, &title, due_utc, notes.as_deref(), Utc::now());
                    self.client
                        .put(&item_url(&collection, &uid), body, None)
                        .await?;
                    // Read it back: only report what the server actually has.
                    let saved = self
                        .client
                        .report(&collection, "VTODO", None)
                        .await?
                        .into_iter()
                        .flat_map(|r| r.components)
                        .find(|c| uid_of(c).as_deref() == Some(uid.as_str()))
                        .ok_or("the server accepted the reminder but it isn't in the list")?;
                    let suffix = saved
                        .due()
                        .map(|d| format!(", due {}", d.format("%a %b %-d, %-I:%M %p")))
                        .unwrap_or_default();
                    self.undo.set(
                        format!("removed reminder '{}'", saved.summary()),
                        "reminders",
                        json!({ "action": "delete", "id": uid }),
                    );
                    Ok(self.wrap(format!("added reminder '{}'{suffix}", saved.summary())))
                }
                "list" => {
                    let collection = self.collection().await?;
                    let resources = self.client.report(&collection, "VTODO", None).await?;
                    let open: Vec<String> = resources
                        .iter()
                        .flat_map(|r| r.components.iter())
                        .filter(|c| !c.is_completed())
                        .map(IcalComponent::summary)
                        .collect();
                    if open.is_empty() {
                        Ok(self.wrap("no open reminders".to_owned()))
                    } else {
                        Ok(self.wrap(format!("open reminders: {}", open.join(", "))))
                    }
                }
                "complete" => {
                    if title.is_empty() {
                        return Err("missing reminder 'title' to complete".to_owned());
                    }
                    let collection = self.collection().await?;
                    let resources = self.client.report(&collection, "VTODO", None).await?;
                    match best_match(&title, &resources, |c| !c.is_completed()) {
                        Some((resource, matched)) => {
                            let updated = mark_todo_completed(&resource.data, Utc::now());
                            self.client
                                .put(&resource.url, updated, resource.etag.as_deref())
                                .await?;
                            Ok(self.wrap(format!("completed reminder: {matched}")))
                        }
                        None => Err(format!("no open reminder matching '{title}'")),
                    }
                }
                "delete" => {
                    let collection = self.collection().await?;
                    let resources = self.client.report(&collection, "VTODO", None).await?;
                    if let Some(id) = &id {
                        let resource = resources
                            .iter()
                            .find(|r| {
                                r.components
                                    .iter()
                                    .any(|c| uid_of(c).as_deref() == Some(id.as_str()))
                            })
                            .ok_or("that reminder no longer exists")?;
                        self.client
                            .delete(&resource.url, resource.etag.as_deref())
                            .await?;
                        let name = resource
                            .components
                            .first()
                            .map(IcalComponent::summary)
                            .unwrap_or_default();
                        return Ok(self.wrap(format!("deleted reminder '{name}'")));
                    }
                    if title.is_empty() {
                        return Err("missing reminder 'title' to delete".to_owned());
                    }
                    match best_match(&title, &resources, |_| true) {
                        Some((resource, matched)) => {
                            self.client
                                .delete(&resource.url, resource.etag.as_deref())
                                .await?;
                            Ok(self.wrap(format!("deleted reminder: {matched}")))
                        }
                        None => Err(format!("no reminder matching '{title}'")),
                    }
                }
                other => Err(format!("unknown reminders action '{other}'")),
            }
        })
    }
}
