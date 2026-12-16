//! Native Calendar & Reminders access through EventKit (`eventkit-rs`).
//!
//! All calls run on Tokio's blocking pool because EventKit requests block
//! while waiting for authorization and store queries.

use chrono::NaiveDateTime;

/// Whether native EventKit support was compiled in.
pub const AVAILABLE: bool = cfg!(all(fern_macos, feature = "eventkit"));

/// Fields for a new calendar event.
#[derive(Clone, Debug)]
pub struct NewEvent {
    pub title: String,
    pub start: NaiveDateTime,
    pub duration_minutes: i64,
    pub calendar: Option<String>,
    pub location: Option<String>,
    pub notes: Option<String>,
}

/// Fields for a new reminder.
#[derive(Clone, Debug)]
pub struct NewReminder {
    pub title: String,
    pub due: Option<NaiveDateTime>,
    pub list: Option<String>,
    pub notes: Option<String>,
}

async fn blocking<T, F>(f: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| format!("eventkit task failed: {e}"))?
}

/// Lists events starting `offset_days` from today's midnight, spanning `span_days`,
/// as `"title (YYYY-MM-DD HH:MM)"` joined by `"; "`.
pub async fn list_events(offset_days: i64, span_days: i64) -> Result<String, String> {
    blocking(move || imp::list_events(offset_days, span_days)).await
}

/// A saved calendar event, as read back from the store.
#[derive(Clone, Debug, PartialEq)]
pub struct EventInfo {
    pub id: String,
    pub title: String,
    pub start: NaiveDateTime,
    pub end: NaiveDateTime,
    pub calendar: Option<String>,
    pub location: Option<String>,
    pub notes: Option<String>,
}

impl EventInfo {
    /// "'piano practice' on Work, Mon Dec 14, 6:00-7:00 PM".
    pub fn describe(&self) -> String {
        let cal = self
            .calendar
            .as_deref()
            .map(|c| format!(" on {c}"))
            .unwrap_or_default();
        format!(
            "'{}'{cal}, {}",
            self.title,
            format_span(self.start, self.end)
        )
    }

    /// Where the event is now: "'piano practice' is on Work, Mon Dec 14, 6:00-7:00 PM".
    pub fn whereabouts(&self) -> String {
        let cal = self
            .calendar
            .as_deref()
            .map(|c| format!("on {c}"))
            .unwrap_or_else(|| "on your calendar".to_owned());
        format!(
            "'{}' is {cal}, {}",
            self.title,
            format_span(self.start, self.end)
        )
    }

    pub fn duration_minutes(&self) -> i64 {
        (self.end - self.start).num_minutes().max(5)
    }
}

/// "Mon Dec 14, 6:00-7:00 PM" (or with both dates when it spans days).
pub fn format_span(start: NaiveDateTime, end: NaiveDateTime) -> String {
    if start.date() == end.date() {
        format!(
            "{}-{}",
            start.format("%a %b %-d, %-I:%M"),
            end.format("%-I:%M %p")
        )
    } else {
        format!(
            "{} - {}",
            start.format("%a %b %-d, %-I:%M %p"),
            end.format("%a %b %-d, %-I:%M %p")
        )
    }
}

/// A saved reminder, as read back from the store.
#[derive(Clone, Debug, PartialEq)]
pub struct ReminderInfo {
    pub id: String,
    pub title: String,
    pub due: Option<NaiveDateTime>,
    pub list: Option<String>,
    pub notes: Option<String>,
    pub completed: bool,
}

impl ReminderInfo {
    /// "'call mom' in Reminders, due Mon Dec 14, 8:00 PM".
    pub fn describe(&self) -> String {
        let list = self
            .list
            .as_deref()
            .map(|l| format!(" in {l}"))
            .unwrap_or_default();
        let due = self
            .due
            .map(|d| format!(", due {}", d.format("%a %b %-d, %-I:%M %p")))
            .unwrap_or_default();
        format!("'{}'{list}{due}", self.title)
    }

    /// Where the reminder is now: "'call mom' is in Reminders, due Mon Dec 14, 8:00 PM".
    pub fn whereabouts(&self) -> String {
        let list = self
            .list
            .as_deref()
            .map(|l| format!("in {l}"))
            .unwrap_or_else(|| "in Reminders".to_owned());
        let due = self
            .due
            .map(|d| format!(", due {}", d.format("%a %b %-d, %-I:%M %p")))
            .unwrap_or_default();
        let done = if self.completed { " (completed)" } else { "" };
        format!("'{}' is {list}{due}{done}", self.title)
    }
}

/// Which event(s) a delete or move refers to: by title, by start time, or both.
#[derive(Clone, Debug, Default)]
pub struct EventQuery {
    pub title: Option<String>,
    pub at: Option<NaiveDateTime>,
    /// `at` only names a day: any event that day, not just near its time.
    pub whole_day: bool,
}

/// Creates the event, then reads it back from the store so the reply reflects
/// what was really saved (calendar, resolved times).
pub async fn create_event(event: NewEvent) -> Result<EventInfo, String> {
    blocking(move || imp::create_event(&event)).await
}

/// Events matching `query`, best matches first (empty when none).
pub async fn find_events(query: EventQuery) -> Result<Vec<EventInfo>, String> {
    blocking(move || imp::find_events(&query)).await
}

/// One event by id.
pub async fn get_event(id: String) -> Result<EventInfo, String> {
    blocking(move || imp::get_event(&id)).await
}

/// One reminder by id.
pub async fn get_reminder(id: String) -> Result<ReminderInfo, String> {
    blocking(move || imp::get_reminder(&id)).await
}

/// Deletes one event by id, returning what it was (for undo).
pub async fn delete_event_by_id(id: String) -> Result<EventInfo, String> {
    blocking(move || imp::delete_event_by_id(&id)).await
}

/// Moves an event to `new_start`, ending at `new_end` when given (otherwise
/// keeping its length). Returns (before, after).
pub async fn move_event(
    id: String,
    new_start: NaiveDateTime,
    new_end: Option<NaiveDateTime>,
) -> Result<(EventInfo, EventInfo), String> {
    blocking(move || imp::move_event(&id, new_start, new_end)).await
}

/// Renames an event. Returns (before, after).
pub async fn rename_event(id: String, title: String) -> Result<(EventInfo, EventInfo), String> {
    blocking(move || imp::rename_event(&id, &title)).await
}

/// Renames a reminder. Returns (before, after).
pub async fn rename_reminder(
    id: String,
    title: String,
) -> Result<(ReminderInfo, ReminderInfo), String> {
    blocking(move || imp::rename_reminder(&id, &title)).await
}

/// Lists open reminder titles joined by `", "`, from one list or all lists.
pub async fn list_reminders(list: Option<String>) -> Result<String, String> {
    blocking(move || imp::list_reminders(list.as_deref())).await
}

/// Creates the reminder and reads it back.
pub async fn create_reminder(reminder: NewReminder) -> Result<ReminderInfo, String> {
    blocking(move || imp::create_reminder(&reminder)).await
}

/// Reminders matching `title` (open ones unless `include_completed`).
pub async fn find_reminders(
    title: String,
    include_completed: bool,
) -> Result<Vec<ReminderInfo>, String> {
    blocking(move || imp::find_reminders(&title, include_completed)).await
}

/// Marks a reminder done (`done = false` reopens it). Returns it as saved.
pub async fn set_reminder_done(id: String, done: bool) -> Result<ReminderInfo, String> {
    blocking(move || imp::set_reminder_done(&id, done)).await
}

/// Deletes a reminder by id, returning what it was (for undo).
pub async fn delete_reminder_by_id(id: String) -> Result<ReminderInfo, String> {
    blocking(move || imp::delete_reminder_by_id(&id)).await
}

/// Changes (or clears) a reminder's due date. Returns (before, after).
pub async fn reschedule_reminder(
    id: String,
    due: Option<NaiveDateTime>,
) -> Result<(ReminderInfo, ReminderInfo), String> {
    blocking(move || imp::reschedule_reminder(&id, due)).await
}

/// Picks the single match, or explains: nothing matched, or which ones did.
pub fn single_match<T>(
    mut matches: Vec<T>,
    what: &str,
    describe: impl Fn(&T) -> String,
) -> Result<T, String> {
    match matches.len() {
        0 => Err(format!("no {what} found")),
        1 => Ok(matches.remove(0)),
        _ => Err(format!(
            "several {what}s match: {}. ask the user which one",
            matches
                .iter()
                .take(5)
                .map(describe)
                .collect::<Vec<_>>()
                .join("; ")
        )),
    }
}

#[cfg(all(fern_macos, feature = "eventkit"))]
mod imp {
    use chrono::{DateTime, Duration, Local, NaiveDateTime, TimeZone};
    use eventkit::{
        AlarmInfo, EventDraft, EventItem, EventPatch, EventsManager, ReminderDraft, ReminderItem,
        ReminderPatch, RemindersManager,
    };

    use super::{EventInfo, EventQuery, NewEvent, NewReminder, ReminderInfo};
    use crate::tools::fuzzy_match_title;

    fn err(e: impl std::fmt::Display) -> String {
        format!("eventkit: {e}")
    }

    fn to_local(dt: NaiveDateTime) -> Result<DateTime<Local>, String> {
        Local
            .from_local_datetime(&dt)
            .earliest()
            .ok_or_else(|| format!("invalid local time: {dt}"))
    }

    fn today_midnight() -> Result<DateTime<Local>, String> {
        let midnight = Local::now().date_naive().and_hms_opt(0, 0, 0).unwrap();
        to_local(midnight)
    }

    pub fn list_events(offset_days: i64, span_days: i64) -> Result<String, String> {
        let start = today_midnight()? + Duration::days(offset_days);
        let end = start + Duration::days(span_days.max(1));
        let events = EventsManager::new()
            .fetch_events(start, end, None)
            .map_err(err)?;
        Ok(events
            .iter()
            .map(|e| {
                let when = crate::tools::relative::listing_details(
                    naive(e.start_date),
                    Some(naive(e.end_date)),
                    e.location.as_deref(),
                );
                format!("{} ({when})", e.title)
            })
            .collect::<Vec<_>>()
            .join("; "))
    }

    /// Resolves a spoken calendar name ("work") to a writable calendar's exact
    /// title ("Work"), since EventKit matches titles exactly.
    fn resolve_calendar(manager: &EventsManager, wanted: &str) -> Result<String, String> {
        let titles: Vec<String> = manager
            .list_calendars()
            .map_err(err)?
            .into_iter()
            .filter(|c| c.allows_modifications)
            .map(|c| c.title)
            .collect();
        let want = wanted.trim().to_lowercase();
        let found = titles
            .iter()
            .find(|t| t.to_lowercase() == want)
            .or_else(|| titles.iter().find(|t| t.to_lowercase().starts_with(&want)))
            .or_else(|| titles.iter().find(|t| t.to_lowercase().contains(&want)));
        match found {
            Some(title) => Ok(title.clone()),
            None => Err(format!(
                "no calendar named '{wanted}' (calendars: {})",
                titles.join(", ")
            )),
        }
    }

    fn naive(dt: DateTime<Local>) -> NaiveDateTime {
        dt.naive_local()
    }

    fn event_info(e: &EventItem) -> EventInfo {
        EventInfo {
            id: e.identifier.clone(),
            title: e.title.clone(),
            start: naive(e.start_date),
            end: naive(e.end_date),
            calendar: e.calendar_title.clone(),
            location: e.location.clone(),
            notes: e.notes.clone(),
        }
    }

    fn reminder_info(r: &ReminderItem) -> ReminderInfo {
        ReminderInfo {
            id: r.identifier.clone(),
            title: r.title.clone(),
            due: r.due_date.map(naive),
            list: r.calendar_title.clone(),
            notes: r.notes.clone(),
            completed: r.completed,
        }
    }

    pub fn create_event(event: &NewEvent) -> Result<EventInfo, String> {
        let start = to_local(event.start)?;
        let end = start + Duration::minutes(event.duration_minutes);
        let manager = EventsManager::new();
        let calendar = match event.calendar.as_deref() {
            Some(name) => Some(resolve_calendar(&manager, name)?),
            None => None,
        };
        let created = manager
            .create_event(&EventDraft {
                title: &event.title,
                start: Some(start),
                end: Some(end),
                notes: event.notes.as_deref(),
                location: event.location.as_deref(),
                calendar_title: calendar.as_deref(),
                ..Default::default()
            })
            .map_err(err)?;
        // Read it back: only report what the store actually has.
        let saved = manager
            .get_event(&created.identifier)
            .map_err(|e| format!("the event was sent but can't be found afterwards: {e}"))?;
        Ok(event_info(&saved))
    }

    /// Title matching: exact (ignoring case), then contained either way, then fuzzy.
    fn by_title<'a, T>(items: &'a [T], query: &str, title: impl Fn(&T) -> &str) -> Vec<&'a T> {
        let q = query.trim().to_lowercase();
        let exact: Vec<&T> = items
            .iter()
            .filter(|i| title(i).to_lowercase() == q)
            .collect();
        if !exact.is_empty() {
            return exact;
        }
        let contained: Vec<&T> = items
            .iter()
            .filter(|i| {
                let t = title(i).to_lowercase();
                t.contains(&q) || (!t.is_empty() && q.contains(&t))
            })
            .collect();
        if !contained.is_empty() {
            return contained;
        }
        let titles: Vec<String> = items.iter().map(|i| title(i).to_owned()).collect();
        match fuzzy_match_title(query, &titles) {
            Some(best) => items.iter().filter(|i| title(i) == best).collect(),
            None => Vec::new(),
        }
    }

    pub fn find_events(query: &EventQuery) -> Result<Vec<EventInfo>, String> {
        let manager = EventsManager::new();
        let (from, to) = match query.at {
            Some(at) => {
                let day = to_local(at.date().and_hms_opt(0, 0, 0).unwrap())?;
                (day, day + Duration::days(1))
            }
            None => {
                let now = Local::now();
                (now - Duration::days(1), now + Duration::days(90))
            }
        };
        let mut events: Vec<EventItem> = manager.fetch_events(from, to, None).map_err(err)?;
        if let Some(at) = query.at.filter(|_| !query.whole_day) {
            // Events starting within 30 minutes of the time, closest first.
            let at = to_local(at)?;
            events.retain(|e| (e.start_date - at).num_minutes().abs() <= 30);
            events.sort_by_key(|e| (e.start_date - at).num_minutes().abs());
        }
        let matched: Vec<&EventItem> = match query.title.as_deref().filter(|t| !t.is_empty()) {
            Some(title) => by_title(&events, title, |e| e.title.as_str()),
            None if query.at.is_some() => events.iter().collect(),
            None => Vec::new(),
        };
        Ok(matched.into_iter().map(event_info).collect())
    }

    pub fn get_event(id: &str) -> Result<EventInfo, String> {
        let event = EventsManager::new().get_event(id).map_err(err)?;
        Ok(event_info(&event))
    }

    pub fn get_reminder(id: &str) -> Result<ReminderInfo, String> {
        let item = RemindersManager::new().get_reminder(id).map_err(err)?;
        Ok(reminder_info(&item))
    }

    pub fn delete_event_by_id(id: &str) -> Result<EventInfo, String> {
        let manager = EventsManager::new();
        let event = manager.get_event(id).map_err(err)?;
        let info = event_info(&event);
        manager.delete_event(id, false).map_err(err)?;
        Ok(info)
    }

    pub fn move_event(
        id: &str,
        new_start: NaiveDateTime,
        new_end: Option<NaiveDateTime>,
    ) -> Result<(EventInfo, EventInfo), String> {
        let manager = EventsManager::new();
        let before = event_info(&manager.get_event(id).map_err(err)?);
        let start = to_local(new_start)?;
        let end = match new_end {
            Some(end) if end > new_start => to_local(end)?,
            Some(_) => return Err("the new end time must be after the new start".to_owned()),
            None => start + Duration::minutes(before.duration_minutes()),
        };
        manager
            .update_event(
                id,
                &EventPatch {
                    start: Some(start),
                    end: Some(end),
                    ..Default::default()
                },
            )
            .map_err(err)?;
        let after = event_info(&manager.get_event(id).map_err(err)?);
        Ok((before, after))
    }

    pub fn rename_event(id: &str, title: &str) -> Result<(EventInfo, EventInfo), String> {
        let manager = EventsManager::new();
        let before = event_info(&manager.get_event(id).map_err(err)?);
        manager
            .update_event(
                id,
                &EventPatch {
                    title: Some(title),
                    ..Default::default()
                },
            )
            .map_err(err)?;
        let after = event_info(&manager.get_event(id).map_err(err)?);
        Ok((before, after))
    }

    pub fn rename_reminder(id: &str, title: &str) -> Result<(ReminderInfo, ReminderInfo), String> {
        let manager = RemindersManager::new();
        let before = reminder_info(&manager.get_reminder(id).map_err(err)?);
        manager
            .update_reminder(
                id,
                &ReminderPatch {
                    title: Some(title),
                    ..Default::default()
                },
            )
            .map_err(err)?;
        let after = reminder_info(&manager.get_reminder(id).map_err(err)?);
        Ok((before, after))
    }

    pub fn list_reminders(list: Option<&str>) -> Result<String, String> {
        let manager = RemindersManager::new();
        let items = match list {
            Some(name) => manager.fetch_reminders(Some(&[name])).map_err(err)?,
            None => manager.fetch_incomplete_reminders().map_err(err)?,
        };
        Ok(items
            .iter()
            .filter(|r| !r.completed)
            .map(|r| r.title.as_str())
            .collect::<Vec<_>>()
            .join(", "))
    }

    pub fn create_reminder(reminder: &NewReminder) -> Result<ReminderInfo, String> {
        let manager = RemindersManager::new();
        let due = reminder.due.map(to_local).transpose()?;
        let created = manager
            .create_reminder(&ReminderDraft {
                title: &reminder.title,
                notes: reminder.notes.as_deref(),
                calendar_title: reminder.list.as_deref(),
                due_date: due,
                ..Default::default()
            })
            .map_err(err)?;
        if let Some(due) = due {
            let alarm = AlarmInfo {
                absolute_date: Some(due),
                ..Default::default()
            };
            manager
                .add_alarm(&created.identifier, &alarm)
                .map_err(err)?;
        }
        let saved = manager
            .get_reminder(&created.identifier)
            .map_err(|e| format!("the reminder was sent but can't be found afterwards: {e}"))?;
        Ok(reminder_info(&saved))
    }

    pub fn find_reminders(
        title: &str,
        include_completed: bool,
    ) -> Result<Vec<ReminderInfo>, String> {
        let manager = RemindersManager::new();
        let items = if include_completed {
            manager.fetch_all_reminders().map_err(err)?
        } else {
            manager.fetch_incomplete_reminders().map_err(err)?
        };
        Ok(by_title(&items, title, |r| r.title.as_str())
            .into_iter()
            .map(reminder_info)
            .collect())
    }

    pub fn set_reminder_done(id: &str, done: bool) -> Result<ReminderInfo, String> {
        let manager = RemindersManager::new();
        let item = if done {
            manager.complete_reminder(id)
        } else {
            manager.uncomplete_reminder(id)
        }
        .map_err(err)?;
        Ok(reminder_info(&item))
    }

    pub fn delete_reminder_by_id(id: &str) -> Result<ReminderInfo, String> {
        let manager = RemindersManager::new();
        let info = reminder_info(&manager.get_reminder(id).map_err(err)?);
        manager.delete_reminder(id).map_err(err)?;
        Ok(info)
    }

    pub fn reschedule_reminder(
        id: &str,
        due: Option<NaiveDateTime>,
    ) -> Result<(ReminderInfo, ReminderInfo), String> {
        let manager = RemindersManager::new();
        let before = reminder_info(&manager.get_reminder(id).map_err(err)?);
        let due = due.map(to_local).transpose()?;
        manager
            .update_reminder(
                id,
                &ReminderPatch {
                    due_date: Some(due),
                    ..Default::default()
                },
            )
            .map_err(err)?;
        manager.remove_all_alarms(id).map_err(err)?;
        if let Some(due) = due {
            let alarm = AlarmInfo {
                absolute_date: Some(due),
                ..Default::default()
            };
            manager.add_alarm(id, &alarm).map_err(err)?;
        }
        let after = reminder_info(&manager.get_reminder(id).map_err(err)?);
        Ok((before, after))
    }
}

#[cfg(not(all(fern_macos, feature = "eventkit")))]
mod imp {
    use chrono::NaiveDateTime;

    use super::{EventInfo, EventQuery, NewEvent, NewReminder, ReminderInfo};

    const UNAVAILABLE: &str = "EventKit is unavailable (requires macOS and the `eventkit` feature)";

    fn no<T>() -> Result<T, String> {
        Err(UNAVAILABLE.to_owned())
    }

    pub fn list_events(_: i64, _: i64) -> Result<String, String> {
        no()
    }
    pub fn create_event(_: &NewEvent) -> Result<EventInfo, String> {
        no()
    }
    pub fn find_events(_: &EventQuery) -> Result<Vec<EventInfo>, String> {
        no()
    }
    pub fn get_event(_: &str) -> Result<EventInfo, String> {
        no()
    }
    pub fn get_reminder(_: &str) -> Result<ReminderInfo, String> {
        no()
    }
    pub fn delete_event_by_id(_: &str) -> Result<EventInfo, String> {
        no()
    }
    pub fn move_event(
        _: &str,
        _: NaiveDateTime,
        _: Option<NaiveDateTime>,
    ) -> Result<(EventInfo, EventInfo), String> {
        no()
    }
    pub fn rename_event(_: &str, _: &str) -> Result<(EventInfo, EventInfo), String> {
        no()
    }
    pub fn rename_reminder(_: &str, _: &str) -> Result<(ReminderInfo, ReminderInfo), String> {
        no()
    }
    pub fn list_reminders(_: Option<&str>) -> Result<String, String> {
        no()
    }
    pub fn create_reminder(_: &NewReminder) -> Result<ReminderInfo, String> {
        no()
    }
    pub fn find_reminders(_: &str, _: bool) -> Result<Vec<ReminderInfo>, String> {
        no()
    }
    pub fn set_reminder_done(_: &str, _: bool) -> Result<ReminderInfo, String> {
        no()
    }
    pub fn delete_reminder_by_id(_: &str) -> Result<ReminderInfo, String> {
        no()
    }
    pub fn reschedule_reminder(
        _: &str,
        _: Option<NaiveDateTime>,
    ) -> Result<(ReminderInfo, ReminderInfo), String> {
        no()
    }
}
