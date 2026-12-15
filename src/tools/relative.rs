//! Times given relative to an event ("20 minutes before my next meeting",
//! "when the dentist starts"): the event is looked up in the calendar, and
//! the time worked out from its start, so a reminder or timer can depend on
//! another tool's answer.

use chrono::{Duration, NaiveDateTime};

/// "20 minutes before my next meeting" -> (-20, "my next meeting");
/// "when the dentist starts" -> (0, "the dentist"). `None` for anything else.
pub fn relative_time(value: &str) -> Option<(i64, String)> {
    let v = value
        .trim()
        .trim_end_matches(['.', '?', '!'])
        .to_lowercase();
    let words: Vec<&str> = v.split_whitespace().collect();
    // "when X starts", "at the start of X", "as X starts".
    for (lead, tail) in [
        ("when ", " starts"),
        ("as ", " starts"),
        ("when ", " begins"),
    ] {
        if let Some(rest) = v.strip_prefix(lead).and_then(|r| r.strip_suffix(tail)) {
            return Some((0, rest.trim().to_owned()));
        }
    }
    if let Some(rest) = v.strip_prefix("at the start of ") {
        return Some((0, rest.trim().to_owned()));
    }
    let before = words.iter().position(|w| *w == "before")?;
    let reference = words[before + 1..].join(" ");
    if reference.is_empty() {
        return None;
    }
    let amount = &words[..before];
    let minutes = match amount {
        [] | ["right"] | ["just"] => 0,
        [n, unit] | ["about", n, unit] => {
            let n: f64 = match *n {
                "a" | "an" | "one" => 1.0,
                "half" => 0.5,
                "two" => 2.0,
                "five" => 5.0,
                "ten" => 10.0,
                "fifteen" => 15.0,
                "twenty" => 20.0,
                "thirty" => 30.0,
                "forty" => 40.0,
                "forty-five" => 45.0,
                n => n.parse().ok().filter(|n: &f64| n.is_finite() && *n > 0.0)?,
            };
            let per = if unit.starts_with("hour") || unit.starts_with("hr") {
                60.0
            } else if unit.starts_with("min") {
                1.0
            } else {
                return None;
            };
            // More than a week before an event is a different kind of request.
            let minutes = (n * per).round();
            if !(1.0..=7.0 * 24.0 * 60.0).contains(&minutes) {
                return None;
            }
            minutes as i64
        }
        ["half", "an", unit] if unit.starts_with("hour") => 30,
        ["an", "hour", "and", "a", "half"] => 90,
        _ => return None,
    };
    Some((-minutes, reference))
}

/// Whether `text` gives a time relative to an event ("remind me to leave 20
/// minutes before the dentist"), as opposed to a plain time ("before 5pm").
pub fn mentions_relative_time(text: &str) -> bool {
    relative_phrase(text).is_some()
}

/// The time relative to an event at the end of `text`: "remind me to leave
/// 20 minutes before the dentist" -> "20 minutes before the dentist".
pub fn relative_phrase(text: &str) -> Option<String> {
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    (0..words.len()).find_map(|i| {
        let phrase = words[i..].join(" ");
        relative_time(&phrase)
            .is_some_and(|(_, reference)| {
                !reference.is_empty() && super::fast_router::normalize_when(&reference).is_none()
            })
            .then_some(phrase)
    })
}

/// `text` without a trailing time relative to an event: "leave 20 minutes
/// before dentist" -> "leave". `None` when there's none (or nothing would be
/// left).
pub fn without_relative_time(text: &str) -> Option<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    (1..words.len())
        .find(|&i| {
            relative_time(&words[i..].join(" ")).is_some_and(|(_, reference)| {
                !reference.is_empty() && super::fast_router::normalize_when(&reference).is_none()
            })
        })
        .map(|i| words[..i].join(" "))
}

/// `(title, start)` for each event in a calendar listing ("events (next 7
/// days): Gym (2026-12-15 07:00); Dentist (2026-12-16 14:00)").
pub fn listed_events(listing: &str) -> Vec<(String, NaiveDateTime)> {
    let body = listing.split_once("): ").map_or(listing, |(_, rest)| rest);
    // Each event ends with " (YYYY-MM-DD HH:MM)"; its title is everything
    // since the previous one (titles may contain "; ").
    let mut events = Vec::new();
    let mut from = 0;
    let mut search = 0;
    while let Some(rel) = body[search..].find(" (") {
        let open = search + rel;
        let stamp_start = open + 2;
        let stamp_end = stamp_start + 16;
        search = open + 2;
        let Some(stamp) = body.get(stamp_start..stamp_end) else {
            break;
        };
        if body.get(stamp_end..stamp_end + 1) != Some(")") {
            continue;
        }
        let Ok(when) = NaiveDateTime::parse_from_str(stamp, "%Y-%m-%d %H:%M") else {
            continue;
        };
        let title = body[from..open].trim().trim_start_matches(';').trim();
        events.push((title.to_owned(), when));
        from = stamp_end + 1;
        search = from;
    }
    events
}

/// Words that name events in general ("my next meeting" is whatever's next).
const ANY_EVENT: &[&str] = &[
    "meeting",
    "meetings",
    "appointment",
    "appointments",
    "event",
    "thing",
    "call",
    "class",
    "mtg",
    "appt",
];

/// The event `reference` means among `events`: the first one after `now`
/// whose title shares a word with it ("the dentist" -> "Dentist cleaning"),
/// or simply the next one for "my next meeting".
pub fn pick_event<'a>(
    events: &'a [(String, NaiveDateTime)],
    reference: &str,
    now: NaiveDateTime,
) -> Option<&'a (String, NaiveDateTime)> {
    let filler = [
        "my", "the", "a", "an", "next", "upcoming", "first", "our", "this", "that", "with", "at",
        "for", "of", "to", "and", "in", "on", "from",
    ];
    let wanted: Vec<String> = reference
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && !filler.contains(w))
        .map(str::to_lowercase)
        .collect();
    let any = wanted.is_empty() || wanted.iter().all(|w| ANY_EVENT.contains(&w.as_str()));
    let mut upcoming: Vec<&(String, NaiveDateTime)> =
        events.iter().filter(|(_, t)| *t > now).collect();
    upcoming.sort_by_key(|(_, t)| *t);
    upcoming.into_iter().find(|(title, _)| {
        any || {
            let title = title.to_lowercase();
            wanted
                .iter()
                .filter(|w| !ANY_EVENT.contains(&w.as_str()))
                .any(|w| {
                    title
                        .split(|c: char| !c.is_alphanumeric())
                        .any(|t| t == w || (w.len() >= 4 && t.starts_with(w.as_str())))
                })
        }
    })
}

/// The time `minutes` from `start`, as the tools take it.
pub fn shifted(start: NaiveDateTime, minutes: i64) -> Option<String> {
    let shift = Duration::try_minutes(minutes)?;
    start
        .checked_add_signed(shift)
        .map(|t| t.format("%Y-%m-%d %H:%M").to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(s: &str) -> NaiveDateTime {
        NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M").unwrap()
    }

    #[test]
    fn reads_times_relative_to_events() {
        let r = |v: &str| relative_time(v);
        assert_eq!(
            r("20 minutes before my next meeting"),
            Some((-20, "my next meeting".into()))
        );
        assert_eq!(
            r("an hour before the dentist"),
            Some((-60, "the dentist".into()))
        );
        assert_eq!(r("half an hour before gym"), Some((-30, "gym".into())));
        assert_eq!(r("before my flight"), Some((0, "my flight".into())));
        assert_eq!(
            r("when the standup starts"),
            Some((0, "the standup".into()))
        );
        assert_eq!(r("tomorrow at 6"), None);
        assert_eq!(r("before"), None);
        assert_eq!(r("1e15 minutes before my meeting"), None);
        assert_eq!(r("-20 minutes before my meeting"), None);
        assert_eq!(r("9999999999 hours before the dentist"), None);
        assert_eq!(r("lots of time before lunch"), None);
    }

    #[test]
    fn takes_the_time_out_of_titles() {
        assert_eq!(
            without_relative_time("leave 20 minutes before dentist").as_deref(),
            Some("leave")
        );
        assert_eq!(without_relative_time("call mom before 5pm"), None);
        assert_eq!(without_relative_time("leave"), None);
    }

    #[test]
    fn tells_event_times_from_plain_ones() {
        assert!(mentions_relative_time(
            "remind me to leave 20 minutes before the dentist"
        ));
        assert!(mentions_relative_time(
            "ping me an hour before my next meeting"
        ));
        assert!(!mentions_relative_time("remind me to call mom before 5pm"));
        assert!(!mentions_relative_time("remind me tomorrow to buy milk"));
    }

    #[test]
    fn finds_the_event_meant() {
        let events = listed_events(
            "events (next 7 days): Gym (2026-12-15 07:00); Dentist cleaning (2026-12-16 14:00); Team sync; weekly (2026-12-15 10:00)",
        );
        assert_eq!(events.len(), 3);
        let now = at("2026-12-15 08:00");
        assert_eq!(
            pick_event(&events, "my next meeting", now).unwrap().0,
            "Team sync; weekly"
        );
        assert_eq!(
            pick_event(&events, "the dentist", now).unwrap().0,
            "Dentist cleaning"
        );
        // Already started: not the "next" one.
        assert!(pick_event(&events, "gym", now).is_none());
        assert_eq!(
            shifted(at("2026-12-16 14:00"), -20).as_deref(),
            Some("2026-12-16 13:40")
        );
        // "with" alone doesn't make "Lunch with Bob" the call with sarah.
        let calls = listed_events(
            "events: Lunch with Bob (2026-12-15 12:00); Call with Sarah (2026-12-15 15:00)",
        );
        assert_eq!(
            pick_event(&calls, "my call with sarah", now).unwrap().0,
            "Call with Sarah"
        );
    }
}
