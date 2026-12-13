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

pub async fn create_event(event: NewEvent) -> Result<(), String> {
    blocking(move || imp::create_event(&event)).await
}

/// Deletes the best fuzzy title match from yesterday through the next 90 days.
/// Returns the deleted title, or `None` when nothing matched.
pub async fn delete_event(title: String) -> Result<Option<String>, String> {
    blocking(move || imp::delete_event(&title)).await
}

/// Lists open reminder titles joined by `", "`, from one list or all lists.
pub async fn list_reminders(list: Option<String>) -> Result<String, String> {
    blocking(move || imp::list_reminders(list.as_deref())).await
}

pub async fn create_reminder(reminder: NewReminder) -> Result<(), String> {
    blocking(move || imp::create_reminder(&reminder)).await
}

/// Completes the best fuzzy match among open reminders. Returns its title.
pub async fn complete_reminder(title: String) -> Result<Option<String>, String> {
    blocking(move || imp::complete_reminder(&title)).await
}

/// Deletes the best fuzzy match among all reminders. Returns its title.
pub async fn delete_reminder(title: String) -> Result<Option<String>, String> {
    blocking(move || imp::delete_reminder(&title)).await
}

#[cfg(all(fern_macos, feature = "eventkit"))]
mod imp {
    use chrono::{DateTime, Duration, Local, NaiveDateTime, TimeZone};
    use eventkit::{
        AlarmInfo, EventDraft, EventsManager, ReminderDraft, ReminderItem, RemindersManager,
    };

    use super::{NewEvent, NewReminder};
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
            .map(|e| format!("{} ({})", e.title, e.start_date.format("%Y-%m-%d %H:%M")))
            .collect::<Vec<_>>()
            .join("; "))
    }

    pub fn create_event(event: &NewEvent) -> Result<(), String> {
        let start = to_local(event.start)?;
        let end = start + Duration::minutes(event.duration_minutes);
        EventsManager::new()
            .create_event(&EventDraft {
                title: &event.title,
                start: Some(start),
                end: Some(end),
                notes: event.notes.as_deref(),
                location: event.location.as_deref(),
                calendar_title: event.calendar.as_deref(),
                ..Default::default()
            })
            .map_err(err)?;
        Ok(())
    }

    pub fn delete_event(title: &str) -> Result<Option<String>, String> {
        let manager = EventsManager::new();
        let now = Local::now();
        let events = manager
            .fetch_events(now - Duration::days(1), now + Duration::days(90), None)
            .map_err(err)?;
        let titles: Vec<String> = events.iter().map(|e| e.title.clone()).collect();
        let Some(matched) = fuzzy_match_title(title, &titles) else {
            return Ok(None);
        };
        let event = events.iter().find(|e| e.title == matched).unwrap();
        manager
            .delete_event(&event.identifier, false)
            .map_err(err)?;
        Ok(Some(event.title.clone()))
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

    pub fn create_reminder(reminder: &NewReminder) -> Result<(), String> {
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
        Ok(())
    }

    fn best_match<'a>(title: &str, items: &'a [ReminderItem]) -> Option<&'a ReminderItem> {
        let titles: Vec<String> = items.iter().map(|r| r.title.clone()).collect();
        let matched = fuzzy_match_title(title, &titles)?;
        items.iter().find(|r| r.title == matched)
    }

    pub fn complete_reminder(title: &str) -> Result<Option<String>, String> {
        let manager = RemindersManager::new();
        let items = manager.fetch_incomplete_reminders().map_err(err)?;
        let Some(item) = best_match(title, &items) else {
            return Ok(None);
        };
        manager.complete_reminder(&item.identifier).map_err(err)?;
        Ok(Some(item.title.clone()))
    }

    pub fn delete_reminder(title: &str) -> Result<Option<String>, String> {
        let manager = RemindersManager::new();
        let items = manager.fetch_all_reminders().map_err(err)?;
        let Some(item) = best_match(title, &items) else {
            return Ok(None);
        };
        manager.delete_reminder(&item.identifier).map_err(err)?;
        Ok(Some(item.title.clone()))
    }
}

#[cfg(not(all(fern_macos, feature = "eventkit")))]
mod imp {
    use super::{NewEvent, NewReminder};

    const UNAVAILABLE: &str = "EventKit is unavailable (requires macOS and the `eventkit` feature)";

    pub fn list_events(_: i64, _: i64) -> Result<String, String> {
        Err(UNAVAILABLE.to_owned())
    }
    pub fn create_event(_: &NewEvent) -> Result<(), String> {
        Err(UNAVAILABLE.to_owned())
    }
    pub fn delete_event(_: &str) -> Result<Option<String>, String> {
        Err(UNAVAILABLE.to_owned())
    }
    pub fn list_reminders(_: Option<&str>) -> Result<String, String> {
        Err(UNAVAILABLE.to_owned())
    }
    pub fn create_reminder(_: &NewReminder) -> Result<(), String> {
        Err(UNAVAILABLE.to_owned())
    }
    pub fn complete_reminder(_: &str) -> Result<Option<String>, String> {
        Err(UNAVAILABLE.to_owned())
    }
    pub fn delete_reminder(_: &str) -> Result<Option<String>, String> {
        Err(UNAVAILABLE.to_owned())
    }
}
