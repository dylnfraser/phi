//! The last list of events or reminders Fern showed, so "cancel the second
//! one" or "mark the first one done" can name an item by its place in it.

use std::sync::Mutex;

use chrono::NaiveDateTime;

/// An item of a list Fern showed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listed {
    pub title: String,
    /// When it starts (events) or is due, if the list said.
    pub start: Option<NaiveDateTime>,
}

/// The last list, when it was shown, and which tool listed it.
static LAST_LIST: Mutex<Option<(std::time::Instant, String, Vec<Listed>)>> = Mutex::new(None);

/// How long "the second one" can mean an item of the last list.
const LIST_LIFETIME: std::time::Duration = std::time::Duration::from_secs(600);

/// The items in a list `tool` returned: events ("events (today): Gym
/// (2026-12-15 07:00); ...") or reminders ("open reminders: a, b, c").
pub fn parse(tool: &str, output: &str) -> Vec<Listed> {
    match tool {
        "calendar" => super::relative::listed_events(output)
            .into_iter()
            .map(|(title, start)| Listed {
                title,
                start: Some(start),
            })
            .collect(),
        "reminders" => output
            .strip_prefix("open reminders: ")
            .map(|items| {
                split_outside_parens(items)
                    .into_iter()
                    .map(|item| {
                        // "pay rent (due Fri Dec 18, 10:00 AM)": the title.
                        let title = item.split(" (").next().unwrap_or(item).trim();
                        Listed {
                            title: title.to_owned(),
                            start: None,
                        }
                    })
                    .filter(|l| !l.title.is_empty())
                    .collect()
            })
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// `text` split at ", " except inside parentheses ("a, b (due Wed, 6 PM)").
fn split_outside_parens(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0i32, 0);
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b',' if depth == 0 && bytes.get(i + 1) == Some(&b' ') => {
                parts.push(&text[start..i]);
                start = i + 2;
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    parts.push(&text[start..]);
    parts
}

/// Remembers what `tool` just listed (nothing if it wasn't a list).
pub fn remember(tool: &str, output: &str) {
    let items = parse(tool, output);
    if !items.is_empty() {
        *LAST_LIST.lock().unwrap_or_else(|p| p.into_inner()) =
            Some((std::time::Instant::now(), tool.to_owned(), items));
    }
}

/// The words in `text` that point at a place in a list: "the first one",
/// "number 2", "the last one", "the 3rd one".
pub fn reference_in(text: &str) -> Option<String> {
    const PLACES: &[&str] = &[
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth", "last", "1st", "2nd", "3rd", "4th", "5th", "6th",
    ];
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '#')
        .filter(|w| !w.is_empty())
        .collect();
    // Only an explicit pointer: "the first one", "number 2" ("first thing
    // tomorrow" and "what I added last" aren't).
    words.iter().enumerate().find_map(|(i, w)| {
        let prev = if i > 0 { words[i - 1] } else { "" };
        let next = words.get(i + 1).copied().unwrap_or("");
        if PLACES.contains(w)
            && prev == "the"
            && matches!(next, "one" | "item" | "event" | "reminder")
        {
            Some(format!("the {w} one"))
        } else if *w == "number" && !next.is_empty() && next.chars().all(|c| c.is_ascii_digit()) {
            Some(next.to_owned())
        } else {
            None
        }
    })
}

/// The tool whose list Fern showed last, and the item `reference` names.
pub fn last_item(reference: &str) -> Option<(String, Listed)> {
    let tool = LAST_LIST
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .filter(|(at, ..)| at.elapsed() < LIST_LIFETIME)
        .map(|(_, t, _)| t.clone())?;
    item(&tool, reference).map(|i| (tool, i))
}

/// The item of the last list from `tool` that `reference` names by its
/// place ("the second one", "2", "the last one").
pub fn item(tool: &str, reference: &str) -> Option<Listed> {
    let last = LAST_LIST.lock().unwrap_or_else(|p| p.into_inner());
    let (at, listed_by, items) = last.as_ref()?;
    if listed_by != tool || at.elapsed() >= LIST_LIFETIME {
        return None;
    }
    let n = super::reading::place_in_list(reference, items.len())?;
    items.get(n.checked_sub(1)?).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_items_by_their_place_in_the_last_list() {
        remember(
            "calendar",
            "events (today): Gym (2026-12-15 07:00); Dentist cleaning (2026-12-15 14:00)",
        );
        assert_eq!(
            item("calendar", "the second one").unwrap().title,
            "Dentist cleaning"
        );
        assert!(item("calendar", "the second one").unwrap().start.is_some());
        assert_eq!(item("calendar", "first").unwrap().title, "Gym");
        assert_eq!(item("calendar", "dentist"), None);
        // A reminders list replaces it; the calendar's is gone.
        remember(
            "reminders",
            "open reminders: pay rent, water the plants (due Wed Dec 16, 6:00 PM)",
        );
        assert_eq!(
            item("reminders", "the last one").unwrap().title,
            "water the plants"
        );
        assert_eq!(item("calendar", "first"), None);
        assert_eq!(
            reference_in("cancel the first one").as_deref(),
            Some("the first one")
        );
        assert_eq!(reference_in("mark number 2 done").as_deref(), Some("2"));
        assert_eq!(reference_in("first aid class at 6"), None);
        assert_eq!(
            reference_in("remind me to drop off the package first thing tomorrow"),
            None
        );
        assert_eq!(reference_in("cancel what i added last"), None);
        // Not a list: nothing changes.
        remember("reminders", "added reminder 'x'");
        assert_eq!(item("reminders", "1").unwrap().title, "pay rent");
    }
}
