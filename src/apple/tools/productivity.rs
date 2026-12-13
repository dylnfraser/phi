//! Apple Reminders, Calendar, and Notes tools (EventKit with AppleScript fallback).

use chrono::NaiveDateTime;
use serde_json::{Value, json};

use crate::{
    BoxFuture,
    apple::{
        AppleBackend, escape_applescript,
        eventkit::{self, NewEvent, NewReminder},
        run_osascript,
    },
    tools::{Tool, ToolOutput, ToolSchema, productivity::parse_datetime_input},
};

/// Generates a locale-independent AppleScript block assigning `dt` to variable `var_name`.
/// Sets `day` to `1` before changing `year`/`month` to avoid 31st-of-month rollover bugs.
pub fn applescript_date_block(var_name: &str, dt: NaiveDateTime) -> String {
    use chrono::{Datelike, Timelike};
    format!(
        "set {var_name} to (current date)\n\
         set day of {var_name} to 1\n\
         set year of {var_name} to {}\n\
         set month of {var_name} to {}\n\
         set day of {var_name} to {}\n\
         set hours of {var_name} to {}\n\
         set minutes of {var_name} to {}\n\
         set seconds of {var_name} to {}",
        dt.year(),
        dt.month(),
        dt.day(),
        dt.hour(),
        dt.minute(),
        dt.second(),
    )
}

/// Creates, lists, completes, or deletes tasks in Apple Reminders via EventKit/AppleScript.
/// Defaults to `ToolOutput::Direct` to avoid waking the LLM for deterministic actions.
pub struct RemindersTool {
    schema: ToolSchema,
    direct: bool,
    backend: AppleBackend,
}

impl RemindersTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "reminders",
                "Create, list, complete, or delete tasks in Apple Reminders (with optional due date, list name, and notes).",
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
            direct: true,
            backend: AppleBackend::default(),
        }
    }

    pub fn with_direct_response(mut self, direct: bool) -> Self {
        self.direct = direct;
        self
    }

    /// Selects EventKit, AppleScript, or automatic backend resolution.
    pub fn with_backend(mut self, backend: AppleBackend) -> Self {
        self.backend = backend;
        self
    }

    fn wrap_output(&self, text: String) -> ToolOutput {
        if self.direct {
            ToolOutput::Direct(text)
        } else {
            ToolOutput::Context(text)
        }
    }
}

impl Default for RemindersTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for RemindersTool {
    fn id(&self) -> &str {
        "reminders"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("list")
            .to_ascii_lowercase();
        let title = args
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let due = args
            .get("due")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let list_name = args
            .get("list")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let notes = args
            .get("notes")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        Box::pin(async move {
            match action.as_str() {
                "create" => {
                    if title.is_empty() {
                        return Err("missing reminder 'title'".to_owned());
                    }
                    let due_dt = match &due {
                        Some(due_raw) => Some(parse_datetime_input(due_raw)?),
                        None => None,
                    };

                    if self.backend.use_native(eventkit::AVAILABLE)? {
                        eventkit::create_reminder(NewReminder {
                            title: title.clone(),
                            due: due_dt,
                            list: list_name.clone(),
                            notes: notes.clone(),
                        })
                        .await?;
                    } else {
                        let safe_title = escape_applescript(&title);
                        let mut props = vec![format!("name:\"{safe_title}\"")];
                        if let Some(body) = &notes {
                            props.push(format!("body:\"{}\"", escape_applescript(body)));
                        }

                        let date_setup = if let Some(dt) = due_dt {
                            props.push("remind me date:dueDate".to_owned());
                            format!("{}\n", applescript_date_block("dueDate", dt))
                        } else {
                            String::new()
                        };

                        let target = match &list_name {
                            Some(l) => format!("list \"{}\"", escape_applescript(l)),
                            None => "default list".to_owned(),
                        };

                        let script = format!(
                            "{date_setup}tell application \"Reminders\"\n\
                             \tmake new reminder at end of {target} with properties {{{}}}\n\
                             end tell",
                            props.join(", ")
                        );
                        run_osascript(&script).await?;
                    }

                    let suffix = due
                        .as_deref()
                        .map(|d| format!(" (due {d})"))
                        .unwrap_or_default();
                    Ok(self.wrap_output(format!("created reminder: {title}{suffix}")))
                }
                "list" => {
                    let out = if self.backend.use_native(eventkit::AVAILABLE)? {
                        eventkit::list_reminders(list_name.clone()).await?
                    } else {
                        let target = match &list_name {
                            Some(l) => format!("list \"{}\"", escape_applescript(l)),
                            None => "default list".to_owned(),
                        };
                        let script = format!(
                            "tell application \"Reminders\"\n\
                             \tset namesList to name of (every reminder of {target} whose completed is false)\n\
                             \tset AppleScript's text item delimiters to \", \"\n\
                             \treturn namesList as text\n\
                             end tell"
                        );
                        run_osascript(&script).await?
                    };
                    if out.is_empty() {
                        Ok(self.wrap_output("no open reminders".to_owned()))
                    } else {
                        Ok(self.wrap_output(format!("open reminders: {out}")))
                    }
                }
                "complete" => {
                    if title.is_empty() {
                        return Err("missing reminder 'title' to complete".to_owned());
                    }
                    let out = if self.backend.use_native(eventkit::AVAILABLE)? {
                        eventkit::complete_reminder(title.clone())
                            .await?
                            .unwrap_or_else(|| "not_found".to_owned())
                    } else {
                        let safe = escape_applescript(&title);
                        let script = format!(
                            "tell application \"Reminders\"\n\
                             \tset matches to (every reminder whose name contains \"{safe}\" and completed is false)\n\
                             \tif (count of matches) is 0 then return \"not_found\"\n\
                             \tset matchedName to name of (item 1 of matches)\n\
                             \tset completed of (item 1 of matches) to true\n\
                             \treturn matchedName\n\
                             end tell"
                        );
                        run_osascript(&script).await?
                    };
                    if out == "not_found" {
                        Ok(self.wrap_output(format!("no open reminder matching '{title}'")))
                    } else {
                        Ok(self.wrap_output(format!("completed reminder: {out}")))
                    }
                }
                "delete" => {
                    if title.is_empty() {
                        return Err("missing reminder 'title' to delete".to_owned());
                    }
                    let out = if self.backend.use_native(eventkit::AVAILABLE)? {
                        eventkit::delete_reminder(title.clone())
                            .await?
                            .unwrap_or_else(|| "not_found".to_owned())
                    } else {
                        let safe = escape_applescript(&title);
                        let script = format!(
                            "tell application \"Reminders\"\n\
                                 \tset matches to (every reminder whose name contains \"{safe}\")\n\
                                 \tif (count of matches) is 0 then return \"not_found\"\n\
                                 \tset matchedName to name of (item 1 of matches)\n\
                                 \tdelete (item 1 of matches)\n\
                                 \treturn matchedName\n\
                                 end tell"
                        );
                        run_osascript(&script).await?
                    };
                    if out == "not_found" {
                        Ok(self.wrap_output(format!("no reminder matching '{title}'")))
                    } else {
                        Ok(self.wrap_output(format!("deleted reminder: {out}")))
                    }
                }
                other => Err(format!("unknown reminders action '{other}'")),
            }
        })
    }
}

/// Queries today's/tomorrow's/upcoming schedule or creates/deletes events in Apple Calendar.
/// Defaults to `ToolOutput::Direct` to avoid waking the LLM for deterministic actions.
pub struct CalendarTool {
    schema: ToolSchema,
    direct: bool,
    backend: AppleBackend,
}

impl CalendarTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "calendar",
                "Check today's, tomorrow's, or upcoming schedule in Apple Calendar, or create/delete calendar events.",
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
            direct: true,
            backend: AppleBackend::default(),
        }
    }

    pub fn with_direct_response(mut self, direct: bool) -> Self {
        self.direct = direct;
        self
    }

    /// Selects EventKit, AppleScript, or automatic backend resolution.
    pub fn with_backend(mut self, backend: AppleBackend) -> Self {
        self.backend = backend;
        self
    }

    fn wrap_output(&self, text: String) -> ToolOutput {
        if self.direct {
            ToolOutput::Direct(text)
        } else {
            ToolOutput::Context(text)
        }
    }
}

impl Default for CalendarTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for CalendarTool {
    fn id(&self) -> &str {
        "calendar"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("today")
            .to_ascii_lowercase();
        let days = args
            .get("days")
            .and_then(Value::as_u64)
            .unwrap_or(7)
            .clamp(1, 30);
        let title = args
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let start = args
            .get("start")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let duration_minutes = args
            .get("duration_minutes")
            .and_then(Value::as_i64)
            .unwrap_or(60)
            .max(5);
        let calendar_name = args
            .get("calendar")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let location = args
            .get("location")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let notes = args
            .get("notes")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        Box::pin(async move {
            match action.as_str() {
                "today" | "tomorrow" | "upcoming" => {
                    let (offset_days, span_days, label) = match action.as_str() {
                        "today" => (0u64, 1u64, "today".to_owned()),
                        "tomorrow" => (1u64, 1u64, "tomorrow".to_owned()),
                        _ => (0u64, days, format!("next {days} days")),
                    };

                    let out = if self.backend.use_native(eventkit::AVAILABLE)? {
                        eventkit::list_events(offset_days as i64, span_days as i64).await?
                    } else {
                        let script = format!(
                            "set startDate to (current date)\n\
                             set time of startDate to 0\n\
                             set startDate to startDate + ({offset_days} * 86400)\n\
                             set endDate to startDate + ({span_days} * 86400)\n\
                             tell application \"Calendar\"\n\
                             \tset outList to {{}}\n\
                             \trepeat with c in calendars\n\
                             \t\trepeat with e in (every event of c whose start date >= startDate and start date < endDate)\n\
                             \t\t\tset end of outList to (summary of e) & \" (\" & (short date string of (start date of e)) & \" \" & (time string of (start date of e)) & \")\"\n\
                             \t\tend repeat\n\
                             \tend repeat\n\
                             \tset AppleScript's text item delimiters to \"; \"\n\
                             \treturn outList as text\n\
                             end tell"
                        );
                        run_osascript(&script).await?
                    };
                    if out.is_empty() {
                        Ok(self.wrap_output(format!("no calendar events for {label}")))
                    } else {
                        Ok(self.wrap_output(format!("events ({label}): {out}")))
                    }
                }
                "create" => {
                    if title.is_empty() {
                        return Err("calendar create requires 'title'".to_owned());
                    }
                    let start_raw = start.ok_or("calendar create requires 'start' date/time")?;
                    let start_dt = parse_datetime_input(&start_raw)?;
                    let end_dt = start_dt + chrono::Duration::minutes(duration_minutes);

                    if self.backend.use_native(eventkit::AVAILABLE)? {
                        eventkit::create_event(NewEvent {
                            title: title.clone(),
                            start: start_dt,
                            duration_minutes,
                            calendar: calendar_name.clone(),
                            location: location.clone(),
                            notes: notes.clone(),
                        })
                        .await?;
                    } else {
                        let mut props = vec![
                            format!("summary:\"{}\"", escape_applescript(&title)),
                            "start date:startDate".to_owned(),
                            "end date:endDate".to_owned(),
                        ];
                        if let Some(loc) = &location {
                            props.push(format!("location:\"{}\"", escape_applescript(loc)));
                        }
                        if let Some(desc) = &notes {
                            props.push(format!("description:\"{}\"", escape_applescript(desc)));
                        }

                        let cal_lookup = match &calendar_name {
                            Some(name) => format!("calendar \"{}\"", escape_applescript(name)),
                            None => "first calendar whose writable is true".to_owned(),
                        };

                        let script = format!(
                            "{}\n{}\n\
                             tell application \"Calendar\"\n\
                             \tset targetCal to ({cal_lookup})\n\
                             \tmake new event at end of events of targetCal with properties {{{}}}\n\
                             end tell",
                            applescript_date_block("startDate", start_dt),
                            applescript_date_block("endDate", end_dt),
                            props.join(", "),
                        );
                        run_osascript(&script).await?;
                    }
                    Ok(self.wrap_output(format!(
                        "created calendar event '{title}' starting {start_raw} ({duration_minutes}m)"
                    )))
                }
                "delete" => {
                    if title.is_empty() {
                        return Err("calendar delete requires 'title'".to_owned());
                    }
                    let out = if self.backend.use_native(eventkit::AVAILABLE)? {
                        eventkit::delete_event(title.clone())
                            .await?
                            .unwrap_or_else(|| "not_found".to_owned())
                    } else {
                        let safe = escape_applescript(&title);
                        let script = format!(
                            "tell application \"Calendar\"\n\
                                 \trepeat with c in calendars\n\
                                 \t\tset matches to (every event of c whose summary contains \"{safe}\")\n\
                                 \t\tif (count of matches) > 0 then\n\
                                 \t\t\tset matchedName to summary of (item 1 of matches)\n\
                                 \t\t\tdelete (item 1 of matches)\n\
                                 \t\t\treturn matchedName\n\
                                 \t\tend if\n\
                                 \tend repeat\n\
                                 \treturn \"not_found\"\n\
                                 end tell"
                        );
                        run_osascript(&script).await?
                    };
                    if out == "not_found" {
                        Ok(self.wrap_output(format!("no calendar event matching '{title}'")))
                    } else {
                        Ok(self.wrap_output(format!("deleted calendar event: {out}")))
                    }
                }
                other => Err(format!("unknown calendar action '{other}'")),
            }
        })
    }
}

/// Quick-capture note creation in Apple Notes via AppleScript.
pub struct NotesTool {
    schema: ToolSchema,
}

impl NotesTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "notes",
                "Create a quick note in Apple Notes.",
                json!({
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": "Short title for the note"
                        },
                        "body": {
                            "type": "string",
                            "description": "Body content of the note"
                        }
                    },
                    "required": ["title", "body"]
                }),
            ),
        }
    }
}

impl Default for NotesTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for NotesTool {
    fn id(&self) -> &str {
        "notes"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let title = args
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let body = args
            .get("body")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();

        Box::pin(async move {
            if title.is_empty() || body.is_empty() {
                return Err("notes requires both 'title' and 'body'".to_owned());
            }
            let safe_title = escape_applescript(&title);
            let safe_body = escape_applescript(&body);
            let script = format!(
                "tell application \"Notes\" to make new note with properties {{name:\"{safe_title}\", body:\"<h1>{safe_title}</h1><p>{safe_body}</p>\"}}"
            );
            run_osascript(&script).await?;
            Ok(ToolOutput::Direct(format!("created note '{title}'")))
        })
    }
}
