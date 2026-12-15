//! Apple Reminders, Calendar, and Notes tools (EventKit with AppleScript fallback).
//!
//! Every change is read back from the store before Fern reports it, so a reply
//! like "added 'piano practice' on Work, Mon Dec 14, 6:00-7:00 PM" means the
//! event exists. Changes made through EventKit record how to undo them.

use chrono::{Local, NaiveDateTime};
use serde_json::{Value, json};

use crate::{
    BoxFuture,
    apple::{
        AppleBackend, escape_applescript,
        eventkit::{
            self, EventInfo, EventQuery, NewEvent, NewReminder, ReminderInfo, single_match,
        },
        run_osascript,
    },
    tools::{
        Tool, ToolOutput, ToolSchema, Undo, UndoSlot,
        fast_router::resolve_time_range,
        productivity::{
            parse_datetime_input, parse_narrowing, resolve_time_near, upcoming, with_day,
        },
    },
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

/// A trimmed, non-empty string argument.
fn str_arg(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Format for times passed back into tools (undo calls), which
/// `parse_datetime_input` reads exactly.
fn exact_time(dt: NaiveDateTime) -> String {
    dt.format("%Y-%m-%d %H:%M").to_string()
}

/// A nonzero `shift_minutes` argument.
fn shift_arg(args: &Value) -> Option<i64> {
    args.get("shift_minutes")
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
        .filter(|m| *m != 0)
}

const NEEDS_EVENTKIT: &str =
    "this needs native Calendar/Reminders access (EventKit), which isn't available here";

/// Creates, lists, completes, reschedules, or deletes tasks in Apple Reminders
/// via EventKit/AppleScript. Defaults to `ToolOutput::Direct` to avoid waking
/// the LLM for deterministic actions.
pub struct RemindersTool {
    schema: ToolSchema,
    direct: bool,
    backend: AppleBackend,
    undo: UndoSlot,
}

impl RemindersTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "reminders",
                "Create, list, complete, reschedule, rename, or delete tasks in Apple Reminders (with optional due date, list name, and notes): things to do, like \"don't let me forget to water the plants tonight\".",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["create", "list", "complete", "reschedule", "rename", "delete"],
                            "description": "Reminder action"
                        },
                        "title": {
                            "type": "string",
                            "description": "Title of the reminder (required for create/complete/reschedule/rename/delete)"
                        },
                        "due": {
                            "type": "string",
                            "description": "Due date/time ('YYYY-MM-DD HH:MM', 'tomorrow at 3pm', 'in 20 minutes'); the new one for reschedule, where a part of the day alone ('the evening') keeps the day"
                        },
                        "shift_minutes": {
                            "type": "integer",
                            "description": "For reschedule instead of 'due': move the due time by this many minutes (positive later, negative earlier)"
                        },
                        "new_title": {
                            "type": "string",
                            "description": "The new title for 'rename'"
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
            undo: UndoSlot::default(),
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

    /// The one reminder `id` or `title` refers to (EventKit only).
    async fn target(
        &self,
        id: Option<String>,
        title: &str,
        include_completed: bool,
    ) -> Result<ReminderInfo, String> {
        if let Some(id) = id {
            return eventkit::get_reminder(id)
                .await
                .map_err(|_| "that reminder no longer exists".to_owned());
        }
        if title.is_empty() {
            return Err("which reminder? ('title' is missing)".to_owned());
        }
        let matches = eventkit::find_reminders(title.to_owned(), include_completed).await?;
        single_match(matches, &format!("reminder matching '{title}'"), |r| {
            r.describe()
        })
    }

    fn recreate_args(r: &ReminderInfo) -> Value {
        let mut args = json!({ "action": "create", "title": r.title });
        if let Some(due) = r.due {
            args["due"] = json!(exact_time(due));
        }
        if let Some(list) = &r.list {
            args["list"] = json!(list);
        }
        if let Some(notes) = &r.notes {
            args["notes"] = json!(notes);
        }
        args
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

    fn take_undo(&self) -> Option<Undo> {
        self.undo.take()
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = str_arg(&args, "action")
            .unwrap_or_else(|| "list".to_owned())
            .to_ascii_lowercase();
        let title = str_arg(&args, "title").unwrap_or_default();
        let due = str_arg(&args, "due");
        let list_name = str_arg(&args, "list");
        let notes = str_arg(&args, "notes");
        let new_title = str_arg(&args, "new_title");
        let shift = shift_arg(&args);
        // Undo calls address reminders by id (not part of the public schema).
        let id = str_arg(&args, "id");

        Box::pin(async move {
            self.undo.clear();
            let native = self.backend.use_native(eventkit::AVAILABLE)?;
            match action.as_str() {
                "create" => {
                    if title.is_empty() {
                        return Err("missing reminder 'title'".to_owned());
                    }
                    // "at 6:30 pm" with no day: the next 6:30 PM.
                    let due_dt = due
                        .as_deref()
                        .map(|raw| parse_datetime_input(raw).map(|d| upcoming(d, raw)))
                        .transpose()?;

                    if native {
                        let saved = eventkit::create_reminder(NewReminder {
                            title: title.clone(),
                            due: due_dt,
                            list: list_name.clone(),
                            notes: notes.clone(),
                        })
                        .await?;
                        self.undo.set(
                            format!("removed reminder {}", saved.describe()),
                            "reminders",
                            json!({ "action": "delete", "id": saved.id }),
                        );
                        return Ok(self.wrap_output(format!("added reminder {}", saved.describe())));
                    }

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
                    // Return the list it landed in, as confirmation it exists.
                    let script = format!(
                        "{date_setup}tell application \"Reminders\"\n\
                         \tset newReminder to make new reminder at end of {target} with properties {{{}}}\n\
                         \treturn name of container of newReminder\n\
                         end tell",
                        props.join(", ")
                    );
                    let list = run_osascript(&script).await?;
                    let suffix = due_dt
                        .map(|d| format!(", due {}", d.format("%a %b %-d, %-I:%M %p")))
                        .unwrap_or_default();
                    Ok(self.wrap_output(format!("added reminder '{title}' in {list}{suffix}")))
                }
                "list" => {
                    let out = if native {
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
                "complete" | "uncomplete" => {
                    let done = action == "complete";
                    if native {
                        let target = self.target(id, &title, !done).await?;
                        let saved = eventkit::set_reminder_done(target.id.clone(), done).await?;
                        let (verb, undo_action, undo_verb) = if done {
                            ("completed", "uncomplete", "reopened")
                        } else {
                            ("reopened", "complete", "completed")
                        };
                        self.undo.set(
                            format!("{undo_verb} reminder '{}'", saved.title),
                            "reminders",
                            json!({ "action": undo_action, "id": saved.id }),
                        );
                        return Ok(self.wrap_output(format!("{verb} reminder '{}'", saved.title)));
                    }
                    if !done {
                        return Err(NEEDS_EVENTKIT.to_owned());
                    }
                    if title.is_empty() {
                        return Err("missing reminder 'title' to complete".to_owned());
                    }
                    let safe = escape_applescript(&title);
                    let script = format!(
                        "tell application \"Reminders\"\n\
                         \tset matches to (every reminder whose name contains \"{safe}\" and completed is false)\n\
                         \tif (count of matches) is 0 then return \"not_found\"\n\
                         \tif (count of matches) > 1 then return \"several\"\n\
                         \tset matchedName to name of (item 1 of matches)\n\
                         \tset completed of (item 1 of matches) to true\n\
                         \treturn matchedName\n\
                         end tell"
                    );
                    match run_osascript(&script).await?.as_str() {
                        "not_found" => Err(format!("no open reminder matching '{title}'")),
                        "several" => Err(format!(
                            "several open reminders match '{title}'. ask the user which one"
                        )),
                        name => Ok(self.wrap_output(format!("completed reminder '{name}'"))),
                    }
                }
                "reschedule" => {
                    if !native {
                        return Err(NEEDS_EVENTKIT.to_owned());
                    }
                    let target = self.target(id, &title, false).await?;
                    let new_due = match (due.as_deref(), target.due, shift) {
                        (Some(raw), Some(old), _) => Some(resolve_time_near(raw, old)?),
                        (Some(raw), None, _) => Some(parse_datetime_input(raw)?),
                        (None, Some(old), Some(minutes)) => {
                            Some(old + chrono::Duration::minutes(minutes))
                        }
                        (None, None, Some(_)) => {
                            return Err(format!(
                                "{} has no due date to move; give the new one",
                                target.describe()
                            ));
                        }
                        (None, _, None) => None,
                    };
                    let (before, after) =
                        eventkit::reschedule_reminder(target.id.clone(), new_due).await?;
                    let mut undo_args = json!({ "action": "reschedule", "id": before.id });
                    if let Some(old) = before.due {
                        undo_args["due"] = json!(exact_time(old));
                    }
                    self.undo.set(
                        format!("put reminder back to {}", before.describe()),
                        "reminders",
                        undo_args,
                    );
                    Ok(self.wrap_output(format!("rescheduled reminder {}", after.describe())))
                }
                "rename" => {
                    if !native {
                        return Err(NEEDS_EVENTKIT.to_owned());
                    }
                    let new_title = new_title.ok_or("rename needs 'new_title'")?;
                    let target = self.target(id, &title, false).await?;
                    let (before, after) =
                        eventkit::rename_reminder(target.id.clone(), new_title).await?;
                    self.undo.set(
                        format!(
                            "renamed reminder '{}' back to '{}'",
                            after.title, before.title
                        ),
                        "reminders",
                        json!({ "action": "rename", "id": before.id, "new_title": before.title }),
                    );
                    Ok(self.wrap_output(format!(
                        "renamed reminder '{}' to {}",
                        before.title,
                        after.describe()
                    )))
                }
                // Hidden: looks a reminder up again by id ("i don't see it").
                "check" => {
                    if !native {
                        return Err(NEEDS_EVENTKIT.to_owned());
                    }
                    let id = id.ok_or("check needs the reminder's 'id'")?;
                    Ok(self.wrap_output(match eventkit::get_reminder(id).await {
                        Ok(r) => r.whereabouts(),
                        Err(_) => "that reminder no longer exists in Reminders".to_owned(),
                    }))
                }
                "delete" => {
                    if native {
                        let target = self.target(id, &title, true).await?;
                        let deleted = eventkit::delete_reminder_by_id(target.id.clone()).await?;
                        self.undo.set(
                            format!("restored reminder {}", deleted.describe()),
                            "reminders",
                            Self::recreate_args(&deleted),
                        );
                        return Ok(
                            self.wrap_output(format!("deleted reminder {}", deleted.describe()))
                        );
                    }
                    if title.is_empty() {
                        return Err("missing reminder 'title' to delete".to_owned());
                    }
                    let safe = escape_applescript(&title);
                    let script = format!(
                        "tell application \"Reminders\"\n\
                         \tset matches to (every reminder whose name contains \"{safe}\")\n\
                         \tif (count of matches) is 0 then return \"not_found\"\n\
                         \tif (count of matches) > 1 then return \"several\"\n\
                         \tset matchedName to name of (item 1 of matches)\n\
                         \tdelete (item 1 of matches)\n\
                         \treturn matchedName\n\
                         end tell"
                    );
                    match run_osascript(&script).await?.as_str() {
                        "not_found" => Err(format!("no reminder matching '{title}'")),
                        "several" => Err(format!(
                            "several reminders match '{title}'. ask the user which one"
                        )),
                        name => Ok(self.wrap_output(format!("deleted reminder '{name}'"))),
                    }
                }
                other => Err(format!("unknown reminders action '{other}'")),
            }
        })
    }
}

/// Reads the schedule (today, tomorrow, a given day, the next N days) and
/// creates, moves, or deletes events in Apple Calendar. Defaults to
/// `ToolOutput::Direct` to avoid waking the LLM for deterministic actions.
pub struct CalendarTool {
    schema: ToolSchema,
    direct: bool,
    backend: AppleBackend,
    undo: UndoSlot,
}

impl CalendarTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "calendar",
                "Check the schedule in Apple Calendar (today, tomorrow, a given day, or the next N days), or create, move, rename, or delete events. Find events to move/rename/delete by title or by start time. Move to a new start (and optionally a new end), or shift by minutes ('an hour later').",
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
                            "description": "New start date/time for 'move' ('7pm', 'friday at 10am'; a part of the day alone, 'the evening', keeps the day)"
                        },
                        "new_end": {
                            "type": "string",
                            "description": "Optional new end time for 'move' ('10pm'), changing the length"
                        },
                        "shift_minutes": {
                            "type": "integer",
                            "description": "For 'move' instead of 'new_start': minutes to shift the event (positive later, negative earlier); keeps its length"
                        },
                        "new_title": {
                            "type": "string",
                            "description": "The new title for 'rename'"
                        },
                        "duration_minutes": {
                            "type": "integer",
                            "minimum": 5,
                            "description": "Event duration in minutes (defaults to 60)"
                        },
                        "calendar": {
                            "type": "string",
                            "description": "Optional calendar name, e.g. 'work' (defaults to the default calendar)"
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
            undo: UndoSlot::default(),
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

    /// The one event `id`, `title`, and/or `start` refer to (EventKit only).
    async fn target(
        &self,
        id: Option<String>,
        title: &str,
        start: Option<(NaiveDateTime, bool)>,
    ) -> Result<EventInfo, String> {
        let whole_day = start.is_some_and(|(_, day)| day);
        let start = start.map(|(at, _)| at);
        if let Some(id) = id {
            return eventkit::get_event(id)
                .await
                .map_err(|_| "that event no longer exists".to_owned());
        }
        if title.is_empty() && start.is_none() {
            return Err("which event? give its title or start time".to_owned());
        }
        let mut matches = eventkit::find_events(EventQuery {
            title: (!title.is_empty()).then(|| title.to_owned()),
            at: start,
            whole_day,
        })
        .await?;
        // A guessed time shouldn't hide an event whose title matches.
        if matches.is_empty() && !title.is_empty() && start.is_some() {
            matches = eventkit::find_events(EventQuery {
                title: Some(title.to_owned()),
                at: None,
                whole_day: false,
            })
            .await?;
        }
        let what = match (title.is_empty(), start) {
            (false, _) => format!("calendar event matching '{title}'"),
            (true, Some(at)) => format!("calendar event at {}", at.format("%a %b %-d, %-I:%M %p")),
            (true, None) => "calendar event".to_owned(),
        };
        single_match(matches, &what, EventInfo::describe)
    }

    fn recreate_args(e: &EventInfo) -> Value {
        let mut args = json!({
            "action": "create",
            "title": e.title,
            "start": exact_time(e.start),
            "duration_minutes": e.duration_minutes(),
        });
        for (key, value) in [
            ("calendar", &e.calendar),
            ("location", &e.location),
            ("notes", &e.notes),
        ] {
            if let Some(v) = value {
                args[key] = json!(v);
            }
        }
        args
    }

    async fn list(&self, offset_days: i64, span_days: i64) -> Result<String, String> {
        if self.backend.use_native(eventkit::AVAILABLE)? {
            return eventkit::list_events(offset_days, span_days).await;
        }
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
        run_osascript(&script).await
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
            .clamp(1, 30);
        let title = str_arg(&args, "title").unwrap_or_default();
        let date = str_arg(&args, "date");
        // Models sometimes split "thursday at 2pm" into date + start.
        let start = str_arg(&args, "start").map(|s| with_day(&s, date.as_deref()));
        let new_start = str_arg(&args, "new_start");
        let new_end = str_arg(&args, "new_end");
        let new_title = str_arg(&args, "new_title");
        let shift = shift_arg(&args);
        let duration_minutes = args
            .get("duration_minutes")
            .and_then(Value::as_i64)
            .unwrap_or(60)
            .max(5);
        let calendar_name = str_arg(&args, "calendar");
        let location = str_arg(&args, "location");
        let notes = str_arg(&args, "notes");
        // Undo calls address events by id (not part of the public schema).
        let id = str_arg(&args, "id");

        Box::pin(async move {
            self.undo.clear();
            match action.as_str() {
                "today" | "tomorrow" | "upcoming" | "day" => {
                    let (offset_days, span_days, label) = match action.as_str() {
                        "today" => (0, 1, "today".to_owned()),
                        "tomorrow" => (1, 1, "tomorrow".to_owned()),
                        "day" => {
                            let raw = date
                                .as_deref()
                                .or(start.as_deref())
                                .ok_or("which day? ('date' is missing, e.g. 'friday')")?;
                            let day = parse_datetime_input(raw)?.date();
                            let offset = (day - Local::now().date_naive()).num_days();
                            (offset, 1, day.format("%a %b %-d").to_string())
                        }
                        _ => (0, days as i64, format!("next {days} days")),
                    };
                    let out = self.list(offset_days, span_days).await?;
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
                    // "6:30 pm" with no day: the next 6:30 PM.
                    let start_dt = upcoming(parse_datetime_input(&start_raw)?, &start_raw);

                    if self.backend.use_native(eventkit::AVAILABLE)? {
                        let saved = eventkit::create_event(NewEvent {
                            title: title.clone(),
                            start: start_dt,
                            duration_minutes,
                            calendar: calendar_name.clone(),
                            location: location.clone(),
                            notes: notes.clone(),
                        })
                        .await?;
                        self.undo.set(
                            format!("removed {}", saved.describe()),
                            "calendar",
                            json!({ "action": "delete", "id": saved.id }),
                        );
                        return Ok(self.wrap_output(format!("added {}", saved.describe())));
                    }

                    let end_dt = start_dt + chrono::Duration::minutes(duration_minutes);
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
                    // Return the calendar it landed in, as confirmation it exists.
                    let script = format!(
                        "{}\n{}\n\
                         tell application \"Calendar\"\n\
                         \tset targetCal to ({cal_lookup})\n\
                         \tset newEvent to make new event at end of events of targetCal with properties {{{}}}\n\
                         \treturn name of targetCal\n\
                         end tell",
                        applescript_date_block("startDate", start_dt),
                        applescript_date_block("endDate", end_dt),
                        props.join(", "),
                    );
                    let cal = run_osascript(&script).await?;
                    Ok(self.wrap_output(format!(
                        "added '{title}' on {cal}, {}",
                        eventkit::format_span(start_dt, end_dt)
                    )))
                }
                "move" => {
                    if !self.backend.use_native(eventkit::AVAILABLE)? {
                        return Err(NEEDS_EVENTKIT.to_owned());
                    }
                    if new_start.is_none() && shift.is_none() {
                        return Err(
                            "move needs 'new_start' (when it should start now) or 'shift_minutes'"
                                .to_owned(),
                        );
                    }
                    let at = start.as_deref().map(parse_narrowing).transpose()?;
                    let target = self.target(id, &title, at).await?;
                    let (to, end) = match (new_start.as_deref(), new_end.as_deref(), shift) {
                        (Some(raw), Some(end_raw), _) => {
                            let (s, e) = resolve_time_range(raw, end_raw, target.start)?;
                            (s, Some(e))
                        }
                        // "7" means 7 on the event's own day (PM for an evening event).
                        (Some(raw), None, _) => (resolve_time_near(raw, target.start)?, None),
                        (None, _, Some(minutes)) => {
                            (target.start + chrono::Duration::minutes(minutes), None)
                        }
                        (None, _, None) => unreachable!("checked above"),
                    };
                    let (before, after) = eventkit::move_event(target.id.clone(), to, end).await?;
                    self.undo.set(
                        format!(
                            "moved '{}' back to {}",
                            before.title,
                            eventkit::format_span(before.start, before.end)
                        ),
                        "calendar",
                        json!({
                            "action": "move",
                            "id": before.id,
                            "new_start": exact_time(before.start),
                            "new_end": exact_time(before.end),
                        }),
                    );
                    Ok(self.wrap_output(format!("moved {}", after.describe())))
                }
                "rename" => {
                    if !self.backend.use_native(eventkit::AVAILABLE)? {
                        return Err(NEEDS_EVENTKIT.to_owned());
                    }
                    let new_title = new_title.ok_or("rename needs 'new_title'")?;
                    let at = start.as_deref().map(parse_narrowing).transpose()?;
                    let target = self.target(id, &title, at).await?;
                    let (before, after) =
                        eventkit::rename_event(target.id.clone(), new_title).await?;
                    self.undo.set(
                        format!("renamed '{}' back to '{}'", after.title, before.title),
                        "calendar",
                        json!({ "action": "rename", "id": before.id, "new_title": before.title }),
                    );
                    Ok(self.wrap_output(format!(
                        "renamed '{}' to {}",
                        before.title,
                        after.describe()
                    )))
                }
                // Hidden: looks an event up again by id ("i don't see it").
                "check" => {
                    if !self.backend.use_native(eventkit::AVAILABLE)? {
                        return Err(NEEDS_EVENTKIT.to_owned());
                    }
                    let id = id.ok_or("check needs the event's 'id'")?;
                    Ok(self.wrap_output(match eventkit::get_event(id).await {
                        Ok(e) => e.whereabouts(),
                        Err(_) => "that event no longer exists in your calendar".to_owned(),
                    }))
                }
                "delete" => {
                    if self.backend.use_native(eventkit::AVAILABLE)? {
                        let at = start.as_deref().map(parse_narrowing).transpose()?;
                        let target = self.target(id, &title, at).await?;
                        let deleted = eventkit::delete_event_by_id(target.id.clone()).await?;
                        self.undo.set(
                            format!("restored {}", deleted.describe()),
                            "calendar",
                            Self::recreate_args(&deleted),
                        );
                        return Ok(self.wrap_output(format!("deleted {}", deleted.describe())));
                    }
                    if title.is_empty() {
                        return Err("calendar delete requires 'title' here".to_owned());
                    }
                    let safe = escape_applescript(&title);
                    let script = format!(
                        "tell application \"Calendar\"\n\
                         \tset found to {{}}\n\
                         \trepeat with c in calendars\n\
                         \t\tset found to found & (every event of c whose summary contains \"{safe}\")\n\
                         \tend repeat\n\
                         \tif (count of found) is 0 then return \"not_found\"\n\
                         \tif (count of found) > 1 then return \"several\"\n\
                         \tset matchedName to summary of (item 1 of found)\n\
                         \tdelete (item 1 of found)\n\
                         \treturn matchedName\n\
                         end tell"
                    );
                    match run_osascript(&script).await?.as_str() {
                        "not_found" => Err(format!("no calendar event matching '{title}'")),
                        "several" => Err(format!(
                            "several calendar events match '{title}'. ask the user which one"
                        )),
                        name => Ok(self.wrap_output(format!("deleted '{name}'"))),
                    }
                }
                other => Err(format!("unknown calendar action '{other}'")),
            }
        })
    }
}

/// Apple Notes via AppleScript: create a note, find notes, read one, or add to one.
pub struct NotesTool {
    schema: ToolSchema,
}

impl NotesTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "notes",
                "Create a note in Apple Notes, search notes by title or text, read a note, or append to one.",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["create", "search", "read", "append"],
                            "description": "Notes action (default create)"
                        },
                        "title": {
                            "type": "string",
                            "description": "Title for a new note"
                        },
                        "body": {
                            "type": "string",
                            "description": "Text of a new note, or the text to append"
                        },
                        "query": {
                            "type": "string",
                            "description": "Words to find the note by (search/read/append)"
                        }
                    },
                    "required": []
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

/// AppleScript that collects notes whose name (or, failing that, text) contains `query`.
fn find_notes_script(query: &str) -> String {
    let safe = escape_applescript(query);
    format!(
        "\tset found to (every note whose name contains \"{safe}\")\n\
         \tif (count of found) is 0 then set found to (every note whose plaintext contains \"{safe}\")\n"
    )
}

impl Tool for NotesTool {
    fn id(&self) -> &str {
        "notes"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = str_arg(&args, "action")
            .unwrap_or_else(|| "create".to_owned())
            .to_ascii_lowercase();
        let title = str_arg(&args, "title").unwrap_or_default();
        let body = str_arg(&args, "body").unwrap_or_default();
        let query = str_arg(&args, "query").unwrap_or_default();

        Box::pin(async move {
            match action.as_str() {
                "create" => {
                    if title.is_empty() && body.is_empty() {
                        return Err("a note needs a 'title' or 'body'".to_owned());
                    }
                    let title = if title.is_empty() {
                        body.chars().take(40).collect()
                    } else {
                        title
                    };
                    let safe_title = escape_applescript(&title);
                    let safe_body = escape_applescript(&body);
                    let script = format!(
                        "tell application \"Notes\"\n\
                         \tset newNote to make new note with properties {{name:\"{safe_title}\", body:\"<h1>{safe_title}</h1><p>{safe_body}</p>\"}}\n\
                         \treturn name of container of newNote\n\
                         end tell"
                    );
                    let folder = run_osascript(&script).await?;
                    Ok(ToolOutput::Direct(format!(
                        "added note '{title}' in {folder}"
                    )))
                }
                "search" => {
                    if query.is_empty() {
                        return Err("search needs a 'query'".to_owned());
                    }
                    let script = format!(
                        "tell application \"Notes\"\n{}\
                         \tset names to {{}}\n\
                         \trepeat with n in found\n\
                         \t\tset end of names to name of n\n\
                         \tend repeat\n\
                         \tset AppleScript's text item delimiters to \"; \"\n\
                         \treturn names as text\n\
                         end tell",
                        find_notes_script(&query)
                    );
                    let out = run_osascript(&script).await?;
                    Ok(ToolOutput::Context(if out.is_empty() {
                        format!("no notes matching '{query}'")
                    } else {
                        format!("notes matching '{query}': {out}")
                    }))
                }
                "read" | "append" => {
                    if query.is_empty() {
                        return Err(format!("{action} needs a 'query' naming the note"));
                    }
                    if action == "append" && body.is_empty() {
                        return Err("append needs the 'body' text to add".to_owned());
                    }
                    let act = if action == "read" {
                        "\treturn (name of n) & linefeed & (plaintext of n)\n".to_owned()
                    } else {
                        format!(
                            "\tset body of n to (body of n) & \"<p>{}</p>\"\n\
                             \treturn name of n\n",
                            escape_applescript(&body)
                        )
                    };
                    let script = format!(
                        "tell application \"Notes\"\n{}\
                         \tif (count of found) is 0 then return \"not_found\"\n\
                         \tif (count of found) > 1 then\n\
                         \t\tset names to {{}}\n\
                         \t\trepeat with m in found\n\
                         \t\t\tset end of names to name of m\n\
                         \t\tend repeat\n\
                         \t\tset AppleScript's text item delimiters to \"; \"\n\
                         \t\treturn \"several:\" & (names as text)\n\
                         \tend if\n\
                         \tset n to item 1 of found\n{act}\
                         end tell",
                        find_notes_script(&query)
                    );
                    let out = run_osascript(&script).await?;
                    if out == "not_found" {
                        return Err(format!("no note matching '{query}'"));
                    }
                    if let Some(names) = out.strip_prefix("several:") {
                        return Err(format!(
                            "several notes match '{query}': {names}. ask the user which one"
                        ));
                    }
                    if action == "read" {
                        let text: String = out.chars().take(3000).collect();
                        Ok(ToolOutput::Context(format!("note: {text}")))
                    } else {
                        Ok(ToolOutput::Direct(format!("added to note '{out}'")))
                    }
                }
                other => Err(format!("unknown notes action '{other}'")),
            }
        })
    }
}
