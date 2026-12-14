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
        Tool, ToolOutput, ToolSchema,
        productivity::{fuzzy_match_title, parse_datetime_input},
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
    pub username: String,
    pub password: String,
}

impl fmt::Debug for CalDavConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CalDavConfig")
            .field("calendar_url", &self.calendar_url)
            .field("tasks_url", &self.tasks_url)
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

/// Formats events as `"SUMMARY (YYYY-MM-DD HH:MM)"` sorted by start, joined by `"; "`.
/// Events without a parseable start are listed last without a time.
pub fn format_event_list(events: &[IcalComponent]) -> String {
    let mut rows: Vec<(Option<DateTime<Local>>, String)> =
        events.iter().map(|e| (e.start(), e.summary())).collect();
    rows.sort_by_key(|(start, _)| (start.is_none(), *start));
    rows.into_iter()
        .map(|(start, title)| match start {
            Some(s) => format!("{title} ({})", s.format("%Y-%m-%d %H:%M")),
            None => title,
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
}

/// A fetched resource and the components of the requested kind inside it.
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
        Self { http, config }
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
             <C:filter><C:comp-filter name=\"VCALENDAR\"><C:comp-filter name=\"{kind}\">{time_range}</C:comp-filter></C:comp-filter></C:filter>\n\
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

    async fn put(&self, url: &str, body: String, etag: Option<&str>) -> Result<(), String> {
        let mut req = self
            .request(Method::PUT, url)
            .header("Content-Type", "text/calendar; charset=utf-8");
        req = match etag {
            Some(tag) => req.header("If-Match", tag),
            None => req.header("If-None-Match", "*"),
        };
        let resp = req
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
}

impl CalDavCalendarTool {
    pub fn new(config: CalDavConfig) -> Self {
        Self {
            schema: ToolSchema::new(
                "calendar",
                "Check today's, tomorrow's, or upcoming schedule in your calendar, or create/delete calendar events.",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["today", "tomorrow", "upcoming", "create", "delete"],
                            "description": "Calendar action"
                        },
                        "days": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 30,
                            "description": "Number of days ahead for 'upcoming' (default 7)"
                        },
                        "title": {
                            "type": "string",
                            "description": "Event title/summary (required for create/delete)"
                        },
                        "start": {
                            "type": "string",
                            "description": "Event start date/time ('YYYY-MM-DD HH:MM', 'tomorrow at 3pm', 'friday at 10am') for 'create'"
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

    fn collection(&self) -> Result<String, String> {
        self.client
            .config
            .calendar_url
            .clone()
            .filter(|u| !u.trim().is_empty())
            .ok_or_else(|| "set caldav_calendar_url in fern.toml".to_owned())
    }
}

impl Tool for CalDavCalendarTool {
    fn id(&self) -> &str {
        "calendar"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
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
        let start = str_arg(&args, "start");
        let duration_minutes = args
            .get("duration_minutes")
            .and_then(Value::as_i64)
            .unwrap_or(60)
            .max(5);
        let location = str_arg(&args, "location");
        let notes = str_arg(&args, "notes");

        Box::pin(async move {
            match action.as_str() {
                "today" | "tomorrow" | "upcoming" => {
                    let (offset, span, label) = match action.as_str() {
                        "today" => (0, 1, "today".to_owned()),
                        "tomorrow" => (1, 1, "tomorrow".to_owned()),
                        _ => (0, days, format!("next {days} days")),
                    };
                    let collection = self.collection()?;
                    let midnight = Local::now()
                        .date_naive()
                        .and_hms_opt(0, 0, 0)
                        .ok_or("invalid date")?;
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
                    let start_dt = parse_datetime_input(&start_raw)?;
                    let collection = self.collection()?;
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
                    Ok(self.wrap(format!(
                        "created calendar event '{title}' starting {start_raw} ({duration_minutes}m)"
                    )))
                }
                "delete" => {
                    if title.is_empty() {
                        return Err("calendar delete requires 'title'".to_owned());
                    }
                    let collection = self.collection()?;
                    let now = Utc::now();
                    let resources = self
                        .client
                        .report(
                            &collection,
                            "VEVENT",
                            Some((
                                now - chrono::Duration::days(1),
                                now + chrono::Duration::days(90),
                            )),
                        )
                        .await?;
                    match best_match(&title, &resources, |_| true) {
                        Some((resource, matched)) => {
                            self.client
                                .delete(&resource.url, resource.etag.as_deref())
                                .await?;
                            Ok(self.wrap(format!("deleted calendar event: {matched}")))
                        }
                        None => Ok(self.wrap(format!("no calendar event matching '{title}'"))),
                    }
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
}

impl CalDavRemindersTool {
    pub fn new(config: CalDavConfig) -> Self {
        Self {
            schema: ToolSchema::new(
                "reminders",
                "Create, list, complete, or delete tasks/reminders (with optional due date and notes).",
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

    fn collection(&self) -> Result<String, String> {
        self.client
            .config
            .tasks_url
            .clone()
            .filter(|u| !u.trim().is_empty())
            .ok_or_else(|| "set caldav_tasks_url in fern.toml".to_owned())
    }
}

impl Tool for CalDavRemindersTool {
    fn id(&self) -> &str {
        "reminders"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = str_arg(&args, "action")
            .unwrap_or_else(|| "list".to_owned())
            .to_ascii_lowercase();
        let title = str_arg(&args, "title").unwrap_or_default();
        let due = str_arg(&args, "due");
        let notes = str_arg(&args, "notes");

        Box::pin(async move {
            match action.as_str() {
                "create" => {
                    if title.is_empty() {
                        return Err("missing reminder 'title'".to_owned());
                    }
                    let due_utc = match &due {
                        Some(raw) => Some(to_utc(parse_datetime_input(raw)?)?),
                        None => None,
                    };
                    let collection = self.collection()?;
                    let uid = new_uid();
                    let body = build_vtodo(&uid, &title, due_utc, notes.as_deref(), Utc::now());
                    self.client
                        .put(&item_url(&collection, &uid), body, None)
                        .await?;
                    let suffix = due
                        .as_deref()
                        .map(|d| format!(" (due {d})"))
                        .unwrap_or_default();
                    Ok(self.wrap(format!("created reminder: {title}{suffix}")))
                }
                "list" => {
                    let collection = self.collection()?;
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
                    let collection = self.collection()?;
                    let resources = self.client.report(&collection, "VTODO", None).await?;
                    match best_match(&title, &resources, |c| !c.is_completed()) {
                        Some((resource, matched)) => {
                            let updated = mark_todo_completed(&resource.data, Utc::now());
                            self.client
                                .put(&resource.url, updated, resource.etag.as_deref())
                                .await?;
                            Ok(self.wrap(format!("completed reminder: {matched}")))
                        }
                        None => Ok(self.wrap(format!("no open reminder matching '{title}'"))),
                    }
                }
                "delete" => {
                    if title.is_empty() {
                        return Err("missing reminder 'title' to delete".to_owned());
                    }
                    let collection = self.collection()?;
                    let resources = self.client.report(&collection, "VTODO", None).await?;
                    match best_match(&title, &resources, |_| true) {
                        Some((resource, matched)) => {
                            self.client
                                .delete(&resource.url, resource.etag.as_deref())
                                .await?;
                            Ok(self.wrap(format!("deleted reminder: {matched}")))
                        }
                        None => Ok(self.wrap(format!("no reminder matching '{title}'"))),
                    }
                }
                other => Err(format!("unknown reminders action '{other}'")),
            }
        })
    }
}
