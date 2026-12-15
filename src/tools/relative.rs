//! Times given relative to an event ("20 minutes before my next meeting",
//! "when the dentist starts"): the event is looked up in the calendar, and
//! the time worked out from its start, so a reminder or timer can depend on
//! another tool's answer.

use chrono::{Duration, NaiveDateTime};

/// A time given relative to an event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Relative {
    /// Minutes from the event's start (or end), negative for before.
    pub minutes: i64,
    /// The words naming the event ("my next meeting").
    pub reference: String,
    /// Counted from when the event ends ("after the dentist").
    pub from_end: bool,
}

fn rel(minutes: i64, reference: &str, from_end: bool) -> Option<Relative> {
    let reference = reference.trim();
    (!reference.is_empty()).then(|| Relative {
        minutes,
        reference: reference.to_owned(),
        from_end,
    })
}

/// "20 minutes before my next meeting" -> -20 from the start of "my next
/// meeting"; "when the dentist starts" -> its start; "10 minutes after the
/// gym" and "when the gym ends" -> from its end. `None` for anything else.
pub fn relative_time(value: &str) -> Option<Relative> {
    let v = value
        .trim()
        .trim_end_matches(['.', '?', '!'])
        .to_lowercase();
    let words: Vec<&str> = v.split_whitespace().collect();
    // "when X starts", "at the start of X", "as X starts".
    for (lead, tail, from_end) in [
        ("when ", " starts", false),
        ("as ", " starts", false),
        ("when ", " begins", false),
        ("when ", " ends", true),
        ("when ", " finishes", true),
        ("when ", " is over", true),
        ("once ", " ends", true),
        ("once ", " is over", true),
    ] {
        if let Some(rest) = v.strip_prefix(lead).and_then(|r| r.strip_suffix(tail)) {
            return rel(0, rest, from_end);
        }
    }
    if let Some(rest) = v.strip_prefix("at the start of ") {
        return rel(0, rest, false);
    }
    if let Some(rest) = v.strip_prefix("at the end of ") {
        return rel(0, rest, true);
    }
    let (pivot, from_end) = words
        .iter()
        .position(|w| *w == "before")
        .map(|i| (i, false))
        .or_else(|| words.iter().position(|w| *w == "after").map(|i| (i, true)))?;
    let reference = words[pivot + 1..].join(" ");
    let minutes = amount_minutes(&words[..pivot])?;
    rel(
        if from_end { minutes } else { -minutes },
        &reference,
        from_end,
    )
}

/// "20 minutes", "an hour", "half an hour" (or nothing, "right") in minutes.
fn amount_minutes(amount: &[&str]) -> Option<i64> {
    Some(match amount {
        [] | ["right"] | ["just"] | ["straight"] => 0,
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
            // More than a week from an event is a different kind of request.
            let minutes = (n * per).round();
            if !(1.0..=7.0 * 24.0 * 60.0).contains(&minutes) {
                return None;
            }
            minutes as i64
        }
        ["half", "an", unit] if unit.starts_with("hour") => 30,
        ["an", "hour", "and", "a", "half"] => 90,
        _ => return None,
    })
}

/// Whether a relative `phrase` surely names an event, so a call mustn't run
/// at a guessed time when no such event is found. "after work" or "after
/// lunch" may be a plain part of the day; "after the dentist", "10 minutes
/// after gym" and "before lunch" (the event form Fern has always read) name
/// one.
pub fn names_an_event(phrase: &str) -> bool {
    let Some(r) = relative_time(phrase) else {
        return false;
    };
    let lower = phrase.trim().to_lowercase();
    let bare_after = lower.starts_with("after ")
        || lower.starts_with("right after ")
        || lower.starts_with("just after ")
        || lower.starts_with("straight after ");
    !bare_after
        || r.reference
            .split_whitespace()
            .next()
            .is_some_and(|w| matches!(w, "the" | "my" | "our" | "this" | "that"))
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
            .is_some_and(|r| super::fast_router::normalize_when(&r.reference).is_none())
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
            relative_time(&words[i..].join(" "))
                .is_some_and(|r| super::fast_router::normalize_when(&r.reference).is_none())
        })
        .map(|i| words[..i].join(" "))
}

/// `(title, start)` for each event in a calendar listing ("events (next 7
/// days): Gym (2026-12-15 07:00-08:00); Dentist (2026-12-16 14:00)").
pub fn listed_events(listing: &str) -> Vec<(String, NaiveDateTime)> {
    listed_spans(listing)
        .into_iter()
        .map(|e| (e.title, e.start))
        .collect()
}

/// An event in a calendar listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub title: String,
    pub start: NaiveDateTime,
    /// When it ends, if the listing said.
    pub end: Option<NaiveDateTime>,
}

/// Each event in a calendar listing, with its end when given ("Gym
/// (2026-12-15 07:00-08:00)", or "-2026-12-16 09:00" on another day).
pub fn listed_spans(listing: &str) -> Vec<Span> {
    const STAMP: &str = "%Y-%m-%d %H:%M";
    let body = listing.split_once("): ").map_or(listing, |(_, rest)| rest);
    // Each event ends with " (YYYY-MM-DD HH:MM[-end])"; its title is
    // everything since the previous one (titles may contain "; ").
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
        let Ok(start) = NaiveDateTime::parse_from_str(stamp, STAMP) else {
            continue;
        };
        let Some(close) = body[stamp_end..].find(')').map(|i| stamp_end + i) else {
            break;
        };
        let end = match &body[stamp_end..close] {
            "" => None,
            tail => {
                let Some(tail) = tail.strip_prefix('-') else {
                    continue;
                };
                if let Ok(t) = chrono::NaiveTime::parse_from_str(tail, "%H:%M") {
                    Some(start.date().and_time(t)).filter(|e| *e >= start)
                } else if let Ok(e) = NaiveDateTime::parse_from_str(tail, STAMP) {
                    Some(e).filter(|e| *e >= start)
                } else {
                    continue;
                }
            }
        };
        let title = body[from..open].trim().trim_start_matches(';').trim();
        events.push(Span {
            title: title.to_owned(),
            start,
            end,
        });
        from = close + 1;
        search = from;
    }
    events
}

/// How a listing shows an event's time: "2026-12-15 07:00-08:00", or
/// "2026-12-15 22:00-2026-12-16 01:00" when it ends on another day.
pub fn listing_time(start: NaiveDateTime, end: Option<NaiveDateTime>) -> String {
    let from = start.format("%Y-%m-%d %H:%M");
    match end.filter(|e| *e > start) {
        Some(e) if e.date() == start.date() => format!("{from}-{}", e.format("%H:%M")),
        Some(e) => format!("{from}-{}", e.format("%Y-%m-%d %H:%M")),
        None => from.to_string(),
    }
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
    pick(
        events,
        reference,
        |(_, start)| *start > now,
        |(title, start)| (title, *start),
    )
}

/// The event `r` means among `spans`, and the time it gives ("10 minutes
/// after the gym" -> ten minutes after the gym ends). An event still going
/// counts for times after it; one without a listed end doesn't.
pub fn resolve(spans: &[Span], r: &Relative, now: NaiveDateTime) -> Option<String> {
    let base = |s: &Span| if r.from_end { s.end } else { Some(s.start) };
    let event = pick(
        spans,
        &r.reference,
        |s| base(s).is_some_and(|t| t > now),
        |s| (&s.title, s.start),
    )?;
    shifted(base(event)?, r.minutes)
}

fn pick<'a, T>(
    events: &'a [T],
    reference: &str,
    ahead: impl Fn(&T) -> bool,
    key: impl Fn(&T) -> (&String, NaiveDateTime),
) -> Option<&'a T> {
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
    let mut upcoming: Vec<&T> = events.iter().filter(|e| ahead(e)).collect();
    upcoming.sort_by_key(|e| key(e).1);
    upcoming.into_iter().find(|e| {
        let title = key(e).0;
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
        let r = |v: &str| relative_time(v).map(|r| (r.minutes, r.reference, r.from_end));
        let s = |m: i64, reference: &str, end: bool| Some((m, reference.to_owned(), end));
        assert_eq!(
            r("20 minutes before my next meeting"),
            s(-20, "my next meeting", false)
        );
        assert_eq!(
            r("an hour before the dentist"),
            s(-60, "the dentist", false)
        );
        assert_eq!(r("half an hour before gym"), s(-30, "gym", false));
        assert_eq!(r("before my flight"), s(0, "my flight", false));
        assert_eq!(r("when the standup starts"), s(0, "the standup", false));
        assert_eq!(r("10 minutes after the gym"), s(10, "the gym", true));
        assert_eq!(r("right after my meeting"), s(0, "my meeting", true));
        assert_eq!(r("an hour after the dentist"), s(60, "the dentist", true));
        assert_eq!(r("when the standup ends"), s(0, "the standup", true));
        assert_eq!(r("once class is over"), s(0, "class", true));
        assert_eq!(r("tomorrow at 6"), None);
        assert_eq!(r("before"), None);
        assert_eq!(r("after"), None);
        assert_eq!(r("1e15 minutes before my meeting"), None);
        assert_eq!(r("-20 minutes before my meeting"), None);
        assert_eq!(r("9999999999 hours before the dentist"), None);
        assert_eq!(r("lots of time before lunch"), None);
        assert_eq!(r("lots of time after lunch"), None);
    }

    #[test]
    fn only_some_after_phrases_surely_name_an_event() {
        assert!(names_an_event("after the dentist"));
        assert!(names_an_event("10 minutes after gym"));
        assert!(names_an_event("when the standup ends"));
        assert!(names_an_event("20 minutes before the dentist"));
        assert!(!names_an_event("after work"));
        assert!(!names_an_event("right after lunch"));
    }

    #[test]
    fn counts_times_after_an_event_from_its_end() {
        let spans = listed_spans(
            "events (next 7 days): Gym (2026-12-15 07:00-08:30); Dentist (2026-12-16 14:00); Party (2026-12-15 22:00-2026-12-16 01:00)",
        );
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].end, Some(at("2026-12-15 08:30")));
        assert_eq!(spans[1].end, None);
        assert_eq!(spans[2].end, Some(at("2026-12-16 01:00")));
        assert_eq!(listed_events("Gym (2026-12-15 07:00-08:30)")[0].0, "Gym");
        let now = at("2026-12-15 08:00");
        let when = |p: &str| resolve(&spans, &relative_time(p).unwrap(), now);
        // Still going: it ends ahead, so "after" counts.
        assert_eq!(
            when("10 minutes after the gym").as_deref(),
            Some("2026-12-15 08:40")
        );
        assert_eq!(
            when("15 minutes before the dentist").as_deref(),
            Some("2026-12-16 13:45")
        );
        // No end listed: no guess.
        assert_eq!(when("after the dentist"), None);
        assert_eq!(
            when("when the party is over").as_deref(),
            Some("2026-12-16 01:00")
        );
        assert_eq!(
            listing_time(at("2026-12-15 07:00"), Some(at("2026-12-15 08:30"))),
            "2026-12-15 07:00-08:30"
        );
        assert_eq!(
            listing_time(at("2026-12-15 07:00"), None),
            "2026-12-15 07:00"
        );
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
