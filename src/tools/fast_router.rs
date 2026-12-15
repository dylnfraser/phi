use crate::tools::productivity::parse_datetime_input;
use chrono::Local;
use serde_json::json;

use crate::tools::{ToolCall, ToolExecution, ToolOutput};

/// Outcome of the deterministic zero-LLM pre-router (Tier -1 / Tier 0).
#[derive(Debug, Clone, PartialEq)]
pub enum FastRoute {
    /// Answered completely without waking Needle or the LLM (e.g. current time/date).
    InstantReply(String),
    /// Deterministically mapped to one or more [`ToolCall`]s without waking Needle.
    ToolCalls(Vec<ToolCall>),
}

/// Zero-LLM, sub-millisecond deterministic intent router for unambiguous,
/// high-frequency Siri commands.
///
/// Running this before Needle and the main LLM saves battery, cuts latency to
/// <1ms, and guarantees 100% precision on exact commands.
pub fn try_fast_route(query: &str) -> Option<FastRoute> {
    let expanded = expand_shorthand(query);
    let trimmed = expanded.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Support simple compound commands joined by " and then " / " and " / " then "
    // when every sub-clause is deterministically routable.
    if let Some(clauses) = split_compound_clauses(trimmed) {
        let mut combined_calls = Vec::new();
        let mut routable = 0;
        // Clauses that are requests of their own: at least three words
        // (not a fragment like "5 minutes" in "an hour and 5 minutes").
        let mut requests = 0;
        let count = clauses.len();
        for clause in clauses {
            if let Some(FastRoute::ToolCalls(calls)) = route_single_clause(clause) {
                combined_calls.extend(calls);
                routable += 1;
            } else if clause.split_whitespace().count() >= 3 {
                requests += 1;
            }
        }
        if routable == count && !combined_calls.is_empty() {
            return Some(FastRoute::ToolCalls(combined_calls));
        }
        // Two requests, only some of which are instant ("add dentist friday
        // at 2 and remind me thursday to confirm"): routing the whole message
        // as one would do just part of it. The tool model handles both.
        if routable > 0 && routable + requests == count {
            return None;
        }
    }

    route_single_clause(trimmed)
}

/// Whether `query` asks for two or more things ("pause the music and set a
/// timer"), as the instant router splits them.
pub fn is_compound(query: &str) -> bool {
    split_compound_clauses(query.trim()).is_some()
}

fn split_compound_clauses(query: &str) -> Option<Vec<&str>> {
    // Avoid splitting inside math ("2 and 3") or reminder titles ("buy bread and milk").
    let lower = query.to_ascii_lowercase();
    if lower.starts_with("remind me ") || lower.starts_with("remember ") {
        return None;
    }
    for sep in [" and then ", " then ", " and "] {
        if lower.contains(sep) {
            let parts: Vec<&str> = query
                .split(sep)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if parts.len() >= 2 && parts.len() <= 3 {
                return Some(parts);
            }
        }
    }
    None
}

/// Strips politeness and wake words that don't change the command:
/// "hey fern, can you skip this song please" -> "skip this song".
pub fn strip_politeness(query: &str) -> &str {
    const LEADING: [&str; 14] = [
        "hey fern, ",
        "hey fern ",
        "ok fern, ",
        "ok fern ",
        "fern, ",
        "fern ",
        "can you please ",
        "could you please ",
        "can you ",
        "could you ",
        "would you ",
        "will you ",
        "please ",
        "pls ",
    ];
    const TRAILING: [&str; 5] = [", please", " please", " pls", " for me", " thanks"];
    let mut q = query.trim().trim_end_matches(['?', '!', '.']);
    loop {
        let before = q.len();
        let lower = q.to_ascii_lowercase();
        if let Some(p) = LEADING.iter().find(|p| lower.starts_with(*p)) {
            q = q[p.len()..].trim_start();
        }
        let lower = q.to_ascii_lowercase();
        if let Some(t) = TRAILING.iter().find(|t| lower.ends_with(*t)) {
            q = q[..q.len() - t.len()]
                .trim_end()
                .trim_end_matches(['?', '!', '.', ',']);
        }
        if q.len() == before {
            return q;
        }
    }
}

fn route_single_clause(query: &str) -> Option<FastRoute> {
    let query = strip_politeness(query);
    // "20 minutes before the dentist" needs the calendar first: not instant.
    if super::relative::mentions_relative_time(query) {
        return None;
    }
    let norm = query
        .trim()
        .trim_end_matches(['?', '!', '.'])
        .to_ascii_lowercase();

    // 1. Instant local time / date queries (0% model usage, <0.1ms).
    if let Some(reply) = try_instant_datetime(&norm) {
        return Some(FastRoute::InstantReply(reply));
    }

    // 2. Volume controls.
    if let Some(call) = try_volume_route(&norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 3. Media controls.
    if let Some(call) = try_media_route(&norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 4. System state controls.
    if let Some(call) = try_system_state_route(&norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 5. Timers.
    if let Some(call) = try_timer_route(&norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 5b. Weather.
    if let Some(call) = try_weather_route(query.trim(), &norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 6a. Calendar event creation with a parseable date.
    if let Some(call) = try_calendar_create_route(query.trim()) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 6a'. Renaming an event or reminder ("rename dentist to orthodontist").
    if let Some(call) = try_rename_route(query.trim()) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 6a''. Moving or cancelling an event ("move my 3pm meeting to 4pm").
    if let Some(call) = try_calendar_change_route(query.trim()) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 6. Calendar queries.
    if let Some(call) = try_calendar_route(&norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 6b. Notes quick capture.
    if let Some(call) = try_notes_route(query.trim(), &norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 6c. Reminders, memory, alarms, screen, "where is my X", "who was/won".
    if let Some(call) = try_assistant_route(query.trim(), &norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 7. Reminders list / complete / delete / simple create.
    if let Some(call) = try_reminders_route(query.trim(), &norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 8. App launcher & Dark Mode.
    if let Some(call) = try_app_control_route(query.trim(), &norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 9. Apple Shortcuts.
    if let Some(call) = try_shortcuts_route(query.trim(), &norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 10. Local file search (Spotlight, locate, Windows Search).
    if let Some(call) = try_file_search_route(query.trim(), &norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 10b. Explicit web / Wikipedia lookups.
    if let Some(call) = try_lookup_route(query.trim(), &norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    // 11. Pure arithmetic / explicit calculator prefix.
    if let Some(call) = try_calculator_route(query.trim(), &norm) {
        return Some(FastRoute::ToolCalls(vec![call]));
    }

    None
}

fn try_instant_datetime(norm: &str) -> Option<String> {
    let now = Local::now();
    match norm {
        "what time is it" | "what's the time" | "whats the time" | "time" | "current time" => {
            Some(now.format("%-I:%M %p").to_string().to_ascii_lowercase())
        }
        "what date is it"
        | "what's the date"
        | "whats the date"
        | "what is today's date"
        | "what is todays date"
        | "what's the date today"
        | "whats the date today"
        | "what is the date today"
        | "what's today's date"
        | "whats todays date"
        | "today's date"
        | "todays date"
        | "date" => Some(
            now.format("%A, %B %-d, %Y")
                .to_string()
                .to_ascii_lowercase(),
        ),
        "what day is it" | "what day is today" | "what's today" => {
            Some(now.format("%A, %B %-d").to_string().to_ascii_lowercase())
        }
        "what month is it" | "what's the month" => {
            Some(now.format("%B").to_string().to_ascii_lowercase())
        }
        "what year is it" => Some(now.format("%Y").to_string()),
        _ => None,
    }
}

fn try_volume_route(norm: &str) -> Option<ToolCall> {
    match norm {
        "mute" | "mute audio" | "mute volume" | "mute the audio" | "mute the volume" => {
            return Some(ToolCall {
                name: "volume".to_owned(),
                arguments: json!({ "action": "mute" }),
            });
        }
        "unmute" | "unmute audio" | "unmute volume" | "unmute the audio" => {
            return Some(ToolCall {
                name: "volume".to_owned(),
                arguments: json!({ "action": "unmute" }),
            });
        }
        "volume up"
        | "turn it up"
        | "turn the volume up"
        | "turn up the volume"
        | "louder"
        | "raise the volume"
        | "increase volume"
        | "increase the volume"
        | "turn it up a bit"
        | "a bit louder"
        | "a little louder"
        | "make it louder"
        | "turn up the music"
        | "turn the music up"
        | "volume up a bit"
        | "turn the volume up a little"
        | "turn the volume up a bit"
        | "turn it up a little"
        | "crank it up"
        | "too quiet"
        | "it's too quiet"
        | "i can't hear it"
        | "i cant hear it" => {
            return Some(ToolCall {
                name: "volume".to_owned(),
                arguments: json!({ "action": "up" }),
            });
        }
        "volume down"
        | "turn it down"
        | "turn the volume down"
        | "turn down the volume"
        | "quieter"
        | "lower the volume"
        | "decrease volume"
        | "decrease the volume"
        | "turn it down a bit"
        | "a bit quieter"
        | "a little quieter"
        | "make it quieter"
        | "turn down the music"
        | "turn the music down"
        | "volume down a bit"
        | "turn the volume down a little"
        | "turn the volume down a bit"
        | "turn it down a little"
        | "lower it"
        | "too loud"
        | "it's too loud"
        | "its too loud" => {
            return Some(ToolCall {
                name: "volume".to_owned(),
                arguments: json!({ "action": "down" }),
            });
        }
        "volume" | "what's the volume" | "whats the volume" | "what is the volume"
        | "get volume" => {
            return Some(ToolCall {
                name: "volume".to_owned(),
                arguments: json!({ "action": "get" }),
            });
        }
        _ => {}
    }

    // "bump the volume to 65", "volume at 40 please": "volume" plus a number.
    if norm.contains("volume")
        && let Some(level) = norm
            .split(|c: char| !c.is_ascii_digit())
            .rfind(|w| !w.is_empty())
            .and_then(|n| n.parse::<u64>().ok())
            .filter(|n| *n <= 100)
        // "up to 70" names a level; "turn it up" alone is a step.
        && (norm.contains(" to ") || !norm.contains("up") && !norm.contains("down"))
    {
        return Some(ToolCall {
            name: "volume".to_owned(),
            arguments: json!({ "action": "set", "level": level }),
        });
    }

    for prefix in [
        "set volume to ",
        "set the volume to ",
        "volume to ",
        "volume ",
    ] {
        if let Some(rest) = norm.strip_prefix(prefix) {
            let num_str = rest
                .trim()
                .trim_end_matches("percent")
                .trim_end_matches('%')
                .trim();
            if let Ok(level) = num_str.parse::<u64>()
                && level <= 100
            {
                return Some(ToolCall {
                    name: "volume".to_owned(),
                    arguments: json!({ "action": "set", "level": level }),
                });
            }
        }
    }
    None
}

fn try_media_route(norm: &str) -> Option<ToolCall> {
    // Only name a player when the user did; otherwise the tool's configured default applies.
    let app = if norm.contains("spotify") {
        Some("Spotify")
    } else if norm.contains("apple music") || norm.contains(" in music") {
        Some("Music")
    } else {
        None
    };
    let stripped = norm
        .replace(" in spotify", "")
        .replace(" on spotify", "")
        .replace(" in apple music", "")
        .replace(" in music", "");
    let s = stripped.trim();

    let action = match s {
        "play pause" | "play/pause" => "play_pause",
        "play"
        | "play music"
        | "resume music"
        | "resume"
        | "resume the music"
        | "resume playing"
        | "resume playback"
        | "play the music"
        | "unpause"
        | "keep playing"
        | "play some music"
        | "play my music"
        | "put on some music"
        | "put some music on"
        | "put on music"
        | "play something"
        | "play some songs"
        | "start the music"
        | "start music"
        | "start playing music"
        | "can you play something"
        | "can you play some music"
        | "play a song" => "play",
        "pause" | "pause music" | "pause the music" | "pause it" | "pause this"
        | "stop the music" | "stop music" | "stop playing" | "pause playback" => "pause",
        "next"
        | "next song"
        | "next track"
        | "skip"
        | "skip song"
        | "skip track"
        | "skip to the next song"
        | "skip to the next track"
        | "next one"
        | "skip it"
        | "skip this"
        | "skip this song"
        | "skip this track"
        | "skip this one"
        | "play the next song"
        | "play next"
        | "play next track"
        | "play the next track"
        | "play next song" => "next",
        "previous"
        | "previous song"
        | "previous track"
        | "prev track"
        | "go back a song"
        | "last song"
        | "play the last song"
        | "play the previous song"
        | "back one song" => "previous",
        "what's playing"
        | "whats playing"
        | "what is playing"
        | "current song"
        | "current track"
        | "what song is this"
        | "what's this song"
        | "whats this song"
        | "what song is playing"
        | "who sings this"
        | "what is this song"
        | "name this song" => "current",
        // "play taylor swift", "put on my workout playlist", "play lofi":
        // play that, by name. Not "play a game" or "play with me".
        other => {
            let query = [
                "play ",
                "put on ",
                "listen to ",
                "can you play ",
                "i want to hear ",
            ]
            .iter()
            .find_map(|p| other.strip_prefix(p))?
            .trim()
            .trim_start_matches("some ")
            .trim();
            let not_music = ["game", "with me", "a joke", "pretend", "tag", "dead"]
                .iter()
                .any(|w| query.contains(w));
            if query.is_empty() || not_music {
                return None;
            }
            let mut arguments = json!({ "action": "play", "query": query });
            if let Some(app) = app {
                arguments["app"] = json!(app);
            }
            return Some(ToolCall {
                name: "media_control".to_owned(),
                arguments,
            });
        }
    };

    let arguments = match app {
        Some(app) => json!({ "action": action, "app": app }),
        None => json!({ "action": action }),
    };
    Some(ToolCall {
        name: "media_control".to_owned(),
        arguments,
    })
}

fn try_system_state_route(norm: &str) -> Option<ToolCall> {
    match norm {
        "lock screen" | "lock my screen" | "lock mac" | "lock the screen" | "lock computer"
        | "lock my computer" | "lock pc" => Some(ToolCall {
            name: "system_state".to_owned(),
            arguments: json!({ "action": "lock_screen" }),
        }),
        "sleep display"
        | "sleep screen"
        | "turn off display"
        | "turn off screen"
        | "put the display to sleep"
        | "put my display to sleep"
        | "put the screen to sleep"
        | "turn off the display"
        | "turn off the screen" => Some(ToolCall {
            name: "system_state".to_owned(),
            arguments: json!({ "action": "sleep_display" }),
        }),
        _ => None,
    }
}

fn try_timer_route(norm: &str) -> Option<ToolCall> {
    if matches!(
        norm,
        "list timers"
            | "active timers"
            | "show timers"
            | "what timers are running"
            | "timers"
            | "how much time is left"
            | "how much time is left on my timer"
            | "how much time is left on the timer"
            | "how long is left on my timer"
            | "time left on my timer"
            | "check my timer"
            | "check the timer"
    ) {
        return Some(ToolCall {
            name: "timer".to_owned(),
            arguments: json!({ "action": "list" }),
        });
    }

    if let Some(rest) = norm
        .strip_prefix("cancel timer ")
        .or_else(|| norm.strip_prefix("stop timer "))
    {
        let id_str = rest.trim().trim_start_matches('#');
        if let Ok(id) = id_str.parse::<u64>() {
            return Some(ToolCall {
                name: "timer".to_owned(),
                arguments: json!({ "action": "cancel", "id": id }),
            });
        }
    }

    // "set a 10 minute timer", "start a five minute timer for tea".
    for prefix in [
        "set a ",
        "set an ",
        "start a ",
        "start an ",
        "a ",
        "an ",
        "",
    ] {
        if let Some(rest) = norm.strip_prefix(prefix)
            && let Some((duration, label)) = rest
                .split_once(" timer")
                .or_else(|| rest.strip_suffix(" timer").map(|d| (d, "")))
            && let Some((secs, _)) = parse_timer_duration_and_label(duration)
        {
            let label = label.trim().trim_start_matches("for ").trim();
            return Some(ToolCall {
                name: "timer".to_owned(),
                arguments: json!({
                    "action": "set",
                    "seconds": secs,
                    "label": if label.is_empty() { "timer" } else { label },
                }),
            });
        }
    }

    if matches!(
        norm,
        "cancel my timer"
            | "cancel the timer"
            | "cancel timer"
            | "stop my timer"
            | "stop the timer"
            | "stop timer"
            | "kill the timer"
    ) {
        return Some(ToolCall {
            name: "timer".to_owned(),
            arguments: json!({ "action": "cancel" }),
        });
    }

    for prefix in [
        "i want a timer of ",
        "i want a timer for ",
        "i need a timer for ",
        "a timer of ",
        "a timer for ",
        "timer of ",
        "timer ",
        "set a timer for ",
        "set timer for ",
        "start a timer for ",
        "start timer for ",
        "timer for ",
        "start a countdown for ",
        "set a countdown for ",
        "a countdown for ",
        "countdown for ",
        "countdown of ",
    ] {
        if let Some(rest) = norm.strip_prefix(prefix)
            && let Some((secs, label)) = parse_timer_duration_and_label(rest)
        {
            return Some(ToolCall {
                name: "timer".to_owned(),
                arguments: json!({
                    "action": "set",
                    "seconds": secs,
                    "label": label,
                }),
            });
        }
    }

    None
}

/// The duration a request states, in seconds: "for ten minutes" -> 600,
/// "an hour and a half" -> 5400. `None` when it states none.
pub fn duration_in(text: &str) -> Option<u64> {
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    (0..words.len())
        .find_map(|i| parse_timer_duration_and_label(&words[i..].join(" ")).map(|(s, _)| s))
}

/// Parses `"10"`, `"ten"`, `"twenty-five"`, `"a"`/`"an"` (= 1) into a number.
fn parse_number_word(token: &str) -> Option<u64> {
    if let Ok(n) = token.parse::<u64>() {
        return Some(n);
    }
    let unit = |w: &str| -> Option<u64> {
        Some(match w {
            "a" | "an" | "one" => 1,
            "two" => 2,
            "three" => 3,
            "four" => 4,
            "five" => 5,
            "six" => 6,
            "seven" => 7,
            "eight" => 8,
            "nine" => 9,
            "ten" => 10,
            "eleven" => 11,
            "twelve" => 12,
            "thirteen" => 13,
            "fourteen" => 14,
            "fifteen" => 15,
            "sixteen" => 16,
            "seventeen" => 17,
            "eighteen" => 18,
            "nineteen" => 19,
            "twenty" => 20,
            "thirty" => 30,
            "forty" => 40,
            "fifty" => 50,
            "sixty" => 60,
            "ninety" => 90,
            _ => return None,
        })
    };
    match token.split_once('-') {
        Some((tens, ones)) => Some(unit(tens)? + unit(ones)?),
        None => unit(token),
    }
}

fn parse_timer_duration_and_label(input: &str) -> Option<(u64, String)> {
    // "half an hour" / "half a minute".
    let input =
        input
            .replacen("half an hour", "30 minutes", 1)
            .replacen("half a minute", "30 seconds", 1);
    let tokens: Vec<&str> = input.split_whitespace().collect();
    if tokens.len() < 2 {
        return None;
    }

    let mut total_secs = 0u64;
    let mut i = 0;
    while i + 1 < tokens.len() {
        let Some(n) = parse_number_word(tokens[i]) else {
            break;
        };
        // "seven and a half minutes" -> 7.5 minutes.
        let (half, unit_at) = if tokens.get(i + 1..i + 4) == Some(&["and", "a", "half"][..]) {
            (true, i + 4)
        } else {
            (false, i + 1)
        };
        let Some(unit) = tokens.get(unit_at) else {
            break;
        };
        let mult = match unit.trim_end_matches([',', '.']) {
            "s" | "sec" | "secs" | "second" | "seconds" => 1,
            "m" | "min" | "mins" | "minute" | "minutes" => 60,
            "h" | "hr" | "hrs" | "hour" | "hours" => 3600,
            _ => break,
        };
        total_secs += n * mult + if half { mult / 2 } else { 0 };
        i = unit_at + 1;
        if tokens.get(i).copied() == Some("and") {
            i += 1;
        }
    }

    if total_secs == 0 {
        return None;
    }

    let label = tokens[i..]
        .join(" ")
        .trim_start_matches("for ")
        .trim_start_matches("called ")
        .trim_start_matches("named ")
        .trim()
        .to_owned();

    Some((
        total_secs,
        if label.is_empty() {
            "timer".to_owned()
        } else {
            label
        },
    ))
}

fn try_weather_route(original: &str, norm: &str) -> Option<ToolCall> {
    let weather = |location: &str| ToolCall {
        name: "weather".to_owned(),
        arguments: json!({ "location": location }),
    };

    let here = norm
        .trim_end_matches(" today")
        .trim_end_matches(" right now")
        .trim_end_matches(" outside");
    if matches!(
        here,
        "weather"
            | "the weather"
            | "weather forecast"
            | "forecast"
            | "what's the weather"
            | "whats the weather"
            | "what is the weather"
            | "how's the weather"
            | "hows the weather"
            | "what's the weather like"
            | "whats the weather like"
            | "what is the weather like"
            | "what's the weather looking like"
            | "whats the weather looking like"
            | "what's the forecast"
            | "whats the forecast"
            | "is it going to rain"
            | "will it rain"
            | "how hot is it"
            | "how cold is it"
            | "how warm is it"
            | "what's the temperature"
            | "whats the temperature"
            | "what is the temperature"
            | "temperature"
    ) {
        return Some(weather(""));
    }

    // "is it going to rain", "will it be cold this weekend", "do I need an umbrella".
    const CONDITIONS: [&str; 12] = [
        "rain", "snow", "cold", "hot", "warm", "sunny", "windy", "storm", "umbrella", "jacket",
        "freezing", "humid",
    ];
    const ASKS: [&str; 7] = [
        "is it going to",
        "will it",
        "is it",
        "should i",
        "do i need",
        "will i need",
        "how cold",
    ];
    let mentions_condition = CONDITIONS
        .iter()
        .any(|c| norm.split_whitespace().any(|w| w.starts_with(c)));
    // "is there any rain coming in portland" -> weather for Portland.
    if mentions_condition && let Some(idx) = norm.rfind(" in ") {
        let place = original.trim().trim_end_matches(['?', '!', '.'])[idx + 4..]
            .trim()
            .trim_end_matches(" today")
            .trim_end_matches(" tomorrow")
            .trim_end_matches(" this week")
            .trim();
        if !place.is_empty() && place.split(' ').count() <= 3 {
            return Some(weather(place));
        }
    }
    if ASKS.iter().any(|a| norm.starts_with(a)) && mentions_condition {
        return Some(weather(""));
    }

    // Lowercasing is ASCII-only, so byte offsets match the original string.
    let original = original.trim().trim_end_matches(['?', '!', '.']);
    for prefix in [
        "weather in ",
        "weather for ",
        "forecast for ",
        "forecast in ",
        "the weather in ",
        "what's the weather in ",
        "whats the weather in ",
        "what is the weather in ",
        "what's the weather like in ",
        "whats the weather like in ",
        "how's the weather in ",
        "hows the weather in ",
        "what's the forecast for ",
        "whats the forecast for ",
    ] {
        if norm.starts_with(prefix) && original.len() > prefix.len() {
            let location = original[prefix.len()..]
                .trim()
                .trim_end_matches(" today")
                .trim_end_matches(" right now")
                .trim();
            if !location.is_empty() {
                return Some(weather(location));
            }
        }
    }
    None
}

fn try_calendar_route(norm: &str) -> Option<ToolCall> {
    const NOUNS: [&str; 9] = [
        "calendar",
        "schedule",
        "meeting",
        "event",
        "appointment",
        "agenda",
        "plans",
        "busy",
        "free",
    ];
    const QUESTION_STARTS: [&str; 15] = [
        "what",
        "what's",
        "whats",
        "do i have",
        "have i got",
        "any ",
        "show",
        "list",
        "my ",
        "am i",
        "calendar",
        "schedule",
        "upcoming",
        "today's",
        "tomorrow's",
    ];
    // Creating, moving, or cancelling events needs the full tool (dates, titles).
    const CHANGES: [&str; 8] = [
        "add ",
        "create ",
        "book ",
        "schedule a",
        "cancel ",
        "delete ",
        "remove ",
        "move ",
    ];
    // Schedule questions that only name a time ("anything this week?",
    // "what do I have tomorrow?", "what's going on this weekend?").
    if let Some(call) = schedule_question_route(norm) {
        return Some(call);
    }
    let mentions_calendar = NOUNS.iter().any(|n| norm.contains(n));
    let is_question = QUESTION_STARTS.iter().any(|q| norm.starts_with(q))
        || norm.starts_with("upcoming")
        || norm.ends_with("schedule");
    if !mentions_calendar || !is_question || CHANGES.iter().any(|c| norm.starts_with(c)) {
        return None;
    }
    // "schedule something for me" asks to create; "schedule for friday" asks to see.
    if let Some(rest) = norm.strip_prefix("schedule ")
        && calendar_span(rest).is_none()
        && named_day(rest).is_none()
    {
        return None;
    }
    // "free"/"busy" only count as calendar words in "am i free/busy ...".
    if !norm.starts_with("am i") && !NOUNS[..7].iter().any(|n| norm.contains(n)) {
        return None;
    }
    let arguments = if let Some(day) = named_day(norm) {
        json!({ "action": "day", "date": day })
    } else if norm.contains("tomorrow") {
        json!({ "action": "tomorrow" })
    } else if norm.contains("week") || norm.contains("upcoming") || norm.contains("next few days") {
        json!({ "action": "upcoming", "days": 7 })
    } else {
        json!({ "action": "today" })
    };
    Some(ToolCall {
        name: "calendar".to_owned(),
        arguments,
    })
}

/// Calendar arguments for a time phrase in `norm`, if it names one.
pub fn calendar_span(norm: &str) -> Option<serde_json::Value> {
    let has = |phrase: &str| {
        norm.split(|c: char| !c.is_alphanumeric() && c != '\'')
            .collect::<Vec<_>>()
            .join(" ")
            .contains(phrase)
    };
    if has("next week") {
        Some(json!({ "action": "upcoming", "days": 14 }))
    } else if let Some(day) = named_day(norm) {
        Some(json!({ "action": "day", "date": day }))
    } else if has("tomorrow") {
        Some(json!({ "action": "tomorrow" }))
    } else if has("this week")
        || has("weekend")
        || has("rest of the week")
        || has("the week")
        || has("next few days")
        || has("coming up")
        || has("upcoming")
    {
        Some(json!({ "action": "upcoming", "days": 7 }))
    } else if has("today")
        || has("tonight")
        || has("this morning")
        || has("this afternoon")
        || has("this evening")
        || has("later")
    {
        Some(json!({ "action": "today" }))
    } else {
        None
    }
}

/// A specific day named in the question: "friday", "next tuesday", "dec 20".
fn named_day(norm: &str) -> Option<String> {
    let words: Vec<&str> = norm
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    const DAYS: [&str; 7] = [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ];
    for (i, w) in words.iter().enumerate() {
        if DAYS.contains(w) {
            let next = i > 0 && words[i - 1] == "next";
            let day = if next {
                format!("next {w}")
            } else {
                (*w).to_owned()
            };
            return Some(day);
        }
        if let Some(n) = words.get(i + 1)
            && crate::tools::productivity::month_day(w, Some(n), chrono::Local::now().date_naive())
                .is_some()
        {
            return Some(format!("{w} {n}"));
        }
    }
    None
}

fn schedule_question_route(norm: &str) -> Option<ToolCall> {
    const STARTS: [&str; 21] = [
        "what's on ",
        "whats on ",
        "anything",
        "is there anything",
        "do i have anything",
        "do i have",
        "have i got",
        "what do i have",
        "what have i got",
        "what's going on",
        "whats going on",
        "what is going on",
        "what's happening",
        "whats happening",
        "what's planned",
        "whats planned",
        "what am i doing",
        "am i busy",
        "am i free",
        "any plans",
        "what are my plans",
    ];
    // "what's on friday" is a schedule question; "what's on tv" is not.
    if let Some(rest) = norm
        .strip_prefix("what's on ")
        .or_else(|| norm.strip_prefix("whats on "))
    {
        let first = rest.split_whitespace().next().unwrap_or("");
        let timeish = matches!(
            first,
            "today"
                | "tonight"
                | "tomorrow"
                | "this"
                | "next"
                | "the"
                | "for"
                | "monday"
                | "tuesday"
                | "wednesday"
                | "thursday"
                | "friday"
                | "saturday"
                | "sunday"
        ) || named_day(rest).is_some();
        if !timeish
            || rest.contains(" tv")
            || rest.starts_with("the tv")
            || rest.starts_with("the news")
        {
            return None;
        }
    }
    // Questions about the world, not the user's schedule.
    const NOT_SCHEDULE: [&str; 9] = [
        "news", "weather", "rain", "world", "stock", "market", "game", "score", "movie",
    ];
    if !STARTS.iter().any(|s| norm.starts_with(s)) || NOT_SCHEDULE.iter().any(|w| norm.contains(w))
    {
        return None;
    }
    Some(ToolCall {
        name: "calendar".to_owned(),
        arguments: calendar_span(norm)?,
    })
}

/// Routes short follow-ups to the tool the previous turn used: after a calendar
/// answer, "anything else this week?" or "what about tomorrow?" query the
/// calendar again; after weather, "what about in boston?" asks for Boston; after
/// reminders, "anything else?" lists them again.
pub fn follow_up_route(query: &str, previous_tool: &str) -> Option<ToolCall> {
    let norm = query
        .trim()
        .trim_end_matches(['?', '!', '.'])
        .to_ascii_lowercase();
    if norm.split_whitespace().count() > 8 {
        return None;
    }
    const STARTERS: [&str; 13] = [
        "anything",
        "what about",
        "how about",
        "and ",
        "what else",
        "any more",
        "anymore",
        "more ",
        "also",
        "else",
        "next",
        "and what about",
        "any others",
    ];
    // A follow-up asks about something ("and tomorrow?"); a request to add
    // or change something that mentions a day ("set up a meeting with jo
    // tomorrow") is a new request. Without a starter, only a short message
    // ("tomorrow?", "friday then") is a follow-up.
    let starter = STARTERS.iter().any(|s| norm.starts_with(s));
    let short_span = calendar_span(&norm).is_some() && norm.split_whitespace().count() <= 3;
    if !(starter || short_span) || asks_to_change(&norm) {
        return None;
    }
    let call = |name: &str, arguments: serde_json::Value| ToolCall {
        name: name.to_owned(),
        arguments,
    };
    match previous_tool {
        "calendar" => {
            let args = calendar_span(&norm).or_else(|| {
                (norm.contains("else") || norm.contains("more") || norm.contains("other"))
                    .then(|| json!({ "action": "upcoming", "days": 7 }))
            })?;
            Some(call("calendar", args))
        }
        "weather" => {
            let original = query.trim().trim_end_matches(['?', '!', '.']);
            let idx = norm.find(" in ").map(|i| i + 4).or_else(|| {
                ["what about ", "how about ", "and "]
                    .iter()
                    .find_map(|s| norm.starts_with(s).then_some(s.len()))
            })?;
            let location = original.get(idx..)?.trim();
            // "how about now", "and tomorrow?": a time, not a place.
            let is_time = matches!(
                location.to_ascii_lowercase().as_str(),
                "now"
                    | "right now"
                    | "today"
                    | "tonight"
                    | "tomorrow"
                    | "later"
                    | "this weekend"
                    | "the weekend"
                    | "this week"
                    | "next week"
                    | "this morning"
                    | "this afternoon"
                    | "this evening"
            ) || crate::tools::productivity::names_a_day(location);
            (!location.is_empty() && !is_time && calendar_span(&norm).is_none())
                .then(|| call("weather", json!({ "location": location })))
        }
        "reminders" if norm.contains("else") || norm.contains("more") || norm.contains("other") => {
            Some(call("reminders", json!({ "action": "list" })))
        }
        _ => None,
    }
}

/// "make a note that ...", "note: ...", "jot down ..." -> Notes.
fn try_notes_route(original: &str, norm: &str) -> Option<ToolCall> {
    let original = original.trim().trim_end_matches(['.', '!']);
    for prefix in [
        "make a note that ",
        "make a note to ",
        "make a note: ",
        "make a note ",
        "take a note that ",
        "take a note: ",
        "take a note ",
        "note that ",
        "note: ",
        "jot down ",
        "write down ",
    ] {
        if norm.starts_with(prefix) && original.len() > prefix.len() {
            let body = original[prefix.len()..].trim();
            if body.is_empty() {
                return None;
            }
            let title: String = body
                .split_whitespace()
                .take(6)
                .collect::<Vec<_>>()
                .join(" ");
            return Some(ToolCall {
                name: "notes".to_owned(),
                arguments: json!({ "title": title, "body": body }),
            });
        }
    }
    None
}

/// Reminders, memory, alarms, screen reading, "where is my X", and "who
/// was/won" lookups that Needle tends to miss.
fn try_assistant_route(original: &str, norm: &str) -> Option<ToolCall> {
    let call = |name: &str, arguments: serde_json::Value| {
        Some(ToolCall {
            name: name.to_owned(),
            arguments,
        })
    };
    // Lowercasing is ASCII-only, so byte offsets match the original string.
    let original = original.trim().trim_end_matches(['?', '!', '.']);
    let rest = |prefix: &str| {
        (norm.starts_with(prefix) && original.len() > prefix.len())
            .then(|| original[prefix.len()..].trim())
            .filter(|r| !r.is_empty())
    };

    // Alarms become timed reminders (with a notification).
    for prefix in [
        "set an alarm for ",
        "set alarm for ",
        "set an alarm at ",
        "wake me up at ",
        "wake me at ",
    ] {
        if let Some(when) = rest(prefix)
            && parse_datetime_input(when).is_ok()
        {
            return call(
                "reminders",
                json!({ "action": "create", "title": "Alarm", "due": when }),
            );
        }
    }

    // Memory.
    for prefix in [
        "remember that ",
        "remember my ",
        "don't forget that ",
        "store that ",
        "save that ",
        "note that my ",
    ] {
        if let Some(fact) = rest(prefix) {
            let fact = fact.trim_start_matches("my ");
            let (key, value) = match fact.split_once(" is ").or_else(|| fact.split_once(" are ")) {
                Some((k, v)) => (k.trim().to_owned(), v.trim().to_owned()),
                None => (
                    fact.split_whitespace()
                        .take(4)
                        .collect::<Vec<_>>()
                        .join(" "),
                    fact.to_owned(),
                ),
            };
            let key = key.to_lowercase().replace(' ', "_");
            return call(
                "memory",
                json!({ "action": "save", "key": key, "value": value }),
            );
        }
    }
    if matches!(
        norm,
        "what do you know about me"
            | "what do you remember"
            | "what do you remember about me"
            | "list my memories"
            | "show my memories"
    ) {
        return call("memory", json!({ "action": "list" }));
    }
    for prefix in [
        "forget my ",
        "forget that ",
        "forget about my ",
        "forget about ",
    ] {
        if let Some(key) = rest(prefix) {
            return call(
                "memory",
                json!({ "action": "delete", "key": key.to_lowercase() }),
            );
        }
    }

    // Reminders.
    if matches!(
        norm,
        "what reminders do i have"
            | "do i have any reminders"
            | "any reminders"
            | "my to do list"
            | "my todo list"
            | "my to-do list"
            | "what's on my to do list"
            | "whats on my to do list"
            | "what's on my todo list"
            | "whats on my todo list"
            | "what's on my to-do list"
            | "what's on my list"
            | "whats on my list"
            | "what do i need to do"
            | "what do i have to do"
    ) {
        return call("reminders", json!({ "action": "list" }));
    }
    for suffix in [
        " to my reminders",
        " to reminders",
        " to my to do list",
        " to my todo list",
        " to my to-do list",
        " to my list",
    ] {
        if let Some(inner) = norm
            .strip_prefix("add ")
            .and_then(|r| r.strip_suffix(suffix))
        {
            let title = original[4..4 + inner.len()].trim();
            if !title.is_empty() {
                return call("reminders", json!({ "action": "create", "title": title }));
            }
        }
    }
    if let Some(body) = rest("mark ") {
        let lower = body.to_ascii_lowercase();
        for sfx in [
            " as done",
            " as complete",
            " as completed",
            " done",
            " complete",
        ] {
            if lower.ends_with(sfx) {
                let title = body[..body.len() - sfx.len()].trim();
                if !title.is_empty() {
                    return call("reminders", json!({ "action": "complete", "title": title }));
                }
            }
        }
    }
    for prefix in [
        "delete the reminder about ",
        "delete the reminder to ",
        "remove the reminder about ",
        "remove the reminder to ",
        "cancel the reminder about ",
    ] {
        if let Some(title) = rest(prefix) {
            return call("reminders", json!({ "action": "delete", "title": title }));
        }
    }

    // Screen reading.
    if [
        "on my screen",
        "on the screen",
        "on my display",
        "on the display",
    ]
    .iter()
    .any(|p| norm.contains(p))
        || norm == "read my screen"
    {
        return call("screen_ocr", json!({}));
    }

    // Git status for the working directory.
    if matches!(
        norm,
        "git status"
            | "what branch am i on"
            | "which branch am i on"
            | "what branch is this"
            | "current branch"
            | "repo status"
            | "any uncommitted changes"
    ) {
        return call("git_status", json!({}));
    }

    // "search my files for taxes" / "where is my resume" / "find my lease pdf".
    for prefix in [
        "search my files for ",
        "search files for ",
        "look in my files for ",
    ] {
        if let Some(query) = rest(prefix) {
            return call("file_search", json!({ "query": query }));
        }
    }
    for prefix in ["where is my ", "where's my ", "wheres my ", "find my "] {
        if let Some(query) = rest(prefix) {
            return call("file_search", json!({ "query": query }));
        }
    }

    // "who was ada lovelace" -> Wikipedia; "who won the world series" -> web.
    for prefix in ["who was ", "who were ", "who is "] {
        if let Some(topic) = rest(prefix)
            && topic.split_whitespace().count() >= 2
            && !matches!(
                topic.to_ascii_lowercase().as_str(),
                "this song" | "singing this"
            )
        {
            return call("wikipedia", json!({ "topic": topic }));
        }
    }
    for prefix in ["who won ", "who's winning ", "who is winning "] {
        if rest(prefix).is_some() {
            return call("web_search", json!({ "query": original }));
        }
    }
    None
}

fn try_reminders_route(original: &str, norm: &str) -> Option<ToolCall> {
    if matches!(
        norm,
        "list reminders"
            | "list my reminders"
            | "show reminders"
            | "show my reminders"
            | "what are my reminders"
            | "my reminders"
            | "reminders"
    ) {
        return Some(ToolCall {
            name: "reminders".to_owned(),
            arguments: json!({ "action": "list" }),
        });
    }

    for prefix in ["complete reminder ", "finish reminder ", "check off "] {
        if let Some(rest) = norm.strip_prefix(prefix) {
            let title = rest.trim();
            if !title.is_empty() {
                return Some(ToolCall {
                    name: "reminders".to_owned(),
                    arguments: json!({ "action": "complete", "title": title }),
                });
            }
        }
    }

    for prefix in ["delete reminder ", "remove reminder "] {
        if let Some(rest) = norm.strip_prefix(prefix) {
            let title = rest.trim();
            if !title.is_empty() {
                return Some(ToolCall {
                    name: "reminders".to_owned(),
                    arguments: json!({ "action": "delete", "title": title }),
                });
            }
        }
    }

    // "remind me to buy milk" or "remind me to call mom tomorrow at 3pm"
    let lower_orig = original.to_ascii_lowercase();
    for prefix in ["remind me to ", "add reminder to ", "add reminder "] {
        if lower_orig.starts_with(prefix) {
            let body = original[prefix.len()..].trim().trim_end_matches(['.', '!']);
            if body.is_empty() {
                return None;
            }
            let (title, due) = split_reminder_title_and_due(body);
            if title.is_empty() {
                return None;
            }
            let mut args = json!({ "action": "create", "title": title });
            if let Some(due_str) = due {
                args["due"] = json!(due_str);
            }
            return Some(ToolCall {
                name: "reminders".to_owned(),
                arguments: args,
            });
        }
    }

    // "remind me tomorrow morning to water the plants" (time before the task).
    if lower_orig.starts_with("remind me ")
        && let Some(idx) = lower_orig.find(" to ")
    {
        let when = original["remind me ".len()..idx].trim();
        let title = original[idx + 4..].trim().trim_end_matches(['.', '!']);
        if !when.is_empty() && !title.is_empty() && parse_datetime_input(when).is_ok() {
            return Some(ToolCall {
                name: "reminders".to_owned(),
                arguments: json!({ "action": "create", "title": title, "due": when }),
            });
        }
    }

    None
}

/// Splits `"dentist appointment friday at 2pm"` into a title and the longest
/// trailing phrase that parses as a date/time (leading "on"/"at"/"for" dropped).
fn split_title_and_when(words: &[&str]) -> Option<(String, String)> {
    (1..words.len()).find_map(|i| {
        // The title must keep at least one real word ("schedule for tomorrow" has none).
        let title_words: Vec<&str> = words[..i]
            .iter()
            .copied()
            .filter(|w| {
                !matches!(
                    w.to_ascii_lowercase().as_str(),
                    "on" | "at" | "for" | "my" | "a" | "an" | "the"
                )
            })
            .collect();
        if title_words.is_empty() {
            return None;
        }
        let mut when = &words[i..];
        while let Some((first, rest)) = when.split_first()
            && matches!(first.to_ascii_lowercase().as_str(), "on" | "at" | "for")
            && !rest.is_empty()
        {
            when = rest;
        }
        let when = normalize_when(&when.join(" "))?;
        Some((words[..i].join(" "), when))
    })
}

/// The date/time as the parser accepts it, also trying the day first for
/// "8 pm tomorrow" / "noon on friday" ("tomorrow at 8 pm").
/// `when` as text the date parser accepts ("6:30 pm friday" -> "friday at
/// 6:30 pm"), or `None` if it isn't a date or time.
pub fn normalize_when(when: &str) -> Option<String> {
    if parse_datetime_input(when).is_ok() {
        return Some(when.to_owned());
    }
    let words: Vec<&str> = when.split_whitespace().collect();
    for day_len in [1, 2] {
        if words.len() <= day_len {
            continue;
        }
        let (time, day) = words.split_at(words.len() - day_len);
        let day: Vec<&str> = day
            .iter()
            .copied()
            .filter(|w| !w.eq_ignore_ascii_case("on"))
            .collect();
        if day.is_empty() {
            continue;
        }
        let candidate = format!("{} at {}", day.join(" "), time.join(" "));
        if parse_datetime_input(&candidate).is_ok() {
            return Some(candidate);
        }
    }
    None
}

/// "add dentist to my calendar friday at 2pm", "put lunch with Sam on my
/// calendar tomorrow at noon", "schedule standup monday at 9am".
fn try_calendar_create_route(original: &str) -> Option<ToolCall> {
    let original = original.trim().trim_end_matches(['.', '!']);
    let lower = original.to_ascii_lowercase();
    let words: Vec<&str> = original.split_whitespace().collect();
    let lower_words: Vec<String> = words.iter().map(|w| w.to_ascii_lowercase()).collect();

    let mut calendar_name: Option<String> = None;
    let (title, when) = if let Some(cal) = lower_words
        .iter()
        .position(|w| matches!(w.as_str(), "calendar" | "cal"))
        && matches!(
            lower_words.first().map(String::as_str),
            Some("add" | "put" | "schedule" | "create")
        )
        && let Some(prep) = (1..cal)
            .rev()
            .find(|&i| matches!(lower_words[i].as_str(), "to" | "on" | "in" | "into"))
        && prep + 1 < cal
        && matches!(lower_words[prep + 1].as_str(), "my" | "the")
        && cal - (prep + 2) <= 2
    {
        // "add X [when] to my [work] cal[endar] [when]": the calendar phrase
        // can sit before or after the time.
        if cal > prep + 2 {
            calendar_name = Some(words[prep + 2..cal].join(" "));
        }
        let body: Vec<&str> = words[1..prep]
            .iter()
            .chain(&words[cal + 1..])
            .copied()
            .collect();
        split_title_and_when(&body)?
    } else if lower.starts_with("schedule ") && !lower.starts_with("schedule a reminder") {
        split_title_and_when(&words[1..])?
    } else {
        return None;
    };

    let title = title
        .trim_start_matches("a ")
        .trim_start_matches("an ")
        .trim();
    if title.is_empty() {
        return None;
    }
    let mut arguments = json!({ "action": "create", "title": title, "start": when });
    if let Some(name) = calendar_name {
        arguments["calendar"] = json!(name);
    }
    Some(ToolCall {
        name: "calendar".to_owned(),
        arguments,
    })
}

fn split_reminder_title_and_due(body: &str) -> (String, Option<String>) {
    let lower = body.to_ascii_lowercase();
    // Of all the places the due time could start, take the earliest that
    // still parses: "call mom | at 7 in the evening", not "call mom at 7 |
    // in the evening".
    let mut best: Option<(usize, String)> = None;
    for marker in [
        " tomorrow ",
        " tomorrow",
        " tonight ",
        " tonight",
        " today ",
        " in ",
        " at ",
        " on ",
        " next ",
        " this ",
    ] {
        for (pos, _) in lower.match_indices(marker) {
            if best.as_ref().is_some_and(|(b, _)| *b <= pos) {
                continue;
            }
            let title = body[..pos].trim();
            let due_candidate = body[pos..]
                .trim()
                .trim_start_matches("at ")
                .trim_start_matches("on ")
                .trim();
            if !title.is_empty()
                && crate::tools::productivity::parse_datetime_input(due_candidate).is_ok()
            {
                best = Some((pos, due_candidate.to_owned()));
            }
        }
    }
    match best {
        Some((pos, due)) => (body[..pos].trim().to_owned(), Some(due)),
        None => (body.to_owned(), None),
    }
}

fn try_app_control_route(original: &str, norm: &str) -> Option<ToolCall> {
    // "flip my screen over to dark mode", "switch to light mode".
    if (norm.contains("dark mode") || norm.contains("light mode") || norm.contains("dark theme"))
        && !norm.contains('?')
        && !norm.starts_with("what")
        && !norm.starts_with("is ")
    {
        let mode = if norm.contains("toggle") {
            "toggle"
        } else if norm.contains("light mode") || norm.contains("off") || norm.contains("disable") {
            "off"
        } else {
            "on"
        };
        return Some(ToolCall {
            name: "app_control".to_owned(),
            arguments: json!({ "action": "dark_mode", "mode": mode }),
        });
    }
    match norm {
        "toggle dark mode" | "switch dark mode" | "dark mode" => {
            return Some(ToolCall {
                name: "app_control".to_owned(),
                arguments: json!({ "action": "dark_mode", "mode": "toggle" }),
            });
        }
        "dark mode on" | "enable dark mode" | "turn on dark mode" => {
            return Some(ToolCall {
                name: "app_control".to_owned(),
                arguments: json!({ "action": "dark_mode", "mode": "on" }),
            });
        }
        "dark mode off" | "disable dark mode" | "turn off dark mode" | "light mode"
        | "enable light mode" => {
            return Some(ToolCall {
                name: "app_control".to_owned(),
                arguments: json!({ "action": "dark_mode", "mode": "off" }),
            });
        }
        _ => {}
    }

    let lower_orig = original.to_ascii_lowercase();
    for prefix in ["open ", "launch ", "switch to "] {
        if lower_orig.starts_with(prefix) {
            let app = original[prefix.len()..].trim().trim_end_matches(['.', '!']);
            if !app.is_empty() && app.split_whitespace().count() <= 3 {
                return Some(ToolCall {
                    name: "app_control".to_owned(),
                    arguments: json!({ "action": "open", "app": app }),
                });
            }
        }
    }

    for prefix in ["quit ", "close app ", "close ", "kill "] {
        if lower_orig.starts_with(prefix) {
            let app = original[prefix.len()..].trim().trim_end_matches(['.', '!']);
            if !app.is_empty() && app.split_whitespace().count() <= 3 {
                return Some(ToolCall {
                    name: "app_control".to_owned(),
                    arguments: json!({ "action": "quit", "app": app }),
                });
            }
        }
    }

    None
}

fn try_shortcuts_route(original: &str, norm: &str) -> Option<ToolCall> {
    if matches!(norm, "list shortcuts" | "my shortcuts" | "show shortcuts") {
        return Some(ToolCall {
            name: "shortcuts".to_owned(),
            arguments: json!({ "action": "list" }),
        });
    }

    let lower_orig = original.to_ascii_lowercase();
    for prefix in ["run shortcut ", "shortcut "] {
        if lower_orig.starts_with(prefix) {
            let name = original[prefix.len()..].trim().trim_end_matches(['.', '!']);
            if !name.is_empty() {
                return Some(ToolCall {
                    name: "shortcuts".to_owned(),
                    arguments: json!({ "action": "run", "name": name }),
                });
            }
        }
    }
    None
}

fn try_file_search_route(original: &str, _norm: &str) -> Option<ToolCall> {
    let lower_orig = original.to_ascii_lowercase();
    for prefix in ["find file ", "find files ", "search files ", "spotlight "] {
        if lower_orig.starts_with(prefix) {
            let query = original[prefix.len()..]
                .trim()
                .trim_end_matches(['.', '?', '!']);
            if !query.is_empty() {
                return Some(ToolCall {
                    name: "file_search".to_owned(),
                    arguments: json!({ "query": query }),
                });
            }
        }
    }
    None
}

fn try_lookup_route(original: &str, norm: &str) -> Option<ToolCall> {
    let call = |name: &str, key: &str, value: &str| ToolCall {
        name: name.to_owned(),
        arguments: json!({ key: value }),
    };
    if matches!(
        norm,
        "news"
            | "the news"
            | "what's in the news"
            | "whats in the news"
            | "what's in the news today"
            | "whats in the news today"
            | "what's the news"
            | "whats the news"
            | "latest news"
            | "top news"
            | "headlines"
            | "today's headlines"
            | "todays headlines"
    ) {
        return Some(call("web_search", "query", "top news today"));
    }

    // Lowercasing is ASCII-only, so byte offsets match the original string.
    let original = original.trim().trim_end_matches(['?', '!', '.']);
    let rest_after = |prefix: &str| {
        (norm.starts_with(prefix) && original.len() > prefix.len())
            .then(|| original[prefix.len()..].trim())
            .filter(|r| !r.is_empty())
    };

    for suffix in [" on wikipedia", " in wikipedia"] {
        if let Some(topic) = norm.strip_suffix(suffix).and_then(|n| {
            ["look up ", "search ", "search for ", "find "]
                .iter()
                .find_map(|p| {
                    n.strip_prefix(p)
                        .map(|t| original[p.len()..t.len() + p.len()].trim())
                })
        }) && !topic.is_empty()
        {
            return Some(call("wikipedia", "topic", topic));
        }
    }
    for prefix in ["wikipedia ", "wiki "] {
        if let Some(topic) = rest_after(prefix) {
            return Some(call("wikipedia", "topic", topic));
        }
    }
    for prefix in [
        "search the web for ",
        "search the internet for ",
        "search online for ",
        "search web for ",
        "web search ",
        "look into ",
        "google ",
        "search for ",
        "look up ",
    ] {
        if let Some(query) = rest_after(prefix) {
            let query = query
                .trim_end_matches(" online")
                .trim_end_matches(" on the web")
                .trim();
            return Some(call("web_search", "query", query));
        }
    }
    None
}

fn try_calculator_route(original: &str, norm: &str) -> Option<ToolCall> {
    // Times are never math: "7-10 pm", "7 to 10", "8pm".
    if mentions_clock_time(norm) || (norm.contains("to") && time_range_in(norm).is_some()) {
        return None;
    }
    for prefix in ["calculate ", "calc ", "compute ", "evaluate "] {
        if norm.starts_with(prefix) {
            let expr = original[prefix.len()..].trim().trim_end_matches('?').trim();
            if !expr.is_empty() {
                return Some(ToolCall {
                    name: "calculator".to_owned(),
                    arguments: json!({ "expression": expr }),
                });
            }
        }
    }

    // Pure math expression: only digits, whitespace, parentheses, decimals, and math operators,
    // containing at least one digit and one operator.
    let has_digit = norm.bytes().any(|b| b.is_ascii_digit());
    let has_op = norm
        .bytes()
        .any(|b| matches!(b, b'+' | b'-' | b'*' | b'/' | b'^' | b'%'));
    let all_math = norm.bytes().all(|b| {
        b.is_ascii_digit()
            || b.is_ascii_whitespace()
            || matches!(
                b,
                b'+' | b'-' | b'*' | b'/' | b'^' | b'%' | b'.' | b'(' | b')'
            )
    });
    if has_digit && has_op && all_math {
        return Some(ToolCall {
            name: "calculator".to_owned(),
            arguments: json!({ "expression": original.trim() }),
        });
    }

    // Units, currencies, percentages, and conversions ("12cm + 34m", "what's 5 km
    // in miles", "15% of 84"): route only if the calculator can evaluate it.
    let mut expr = original.trim().trim_end_matches(['?', '!', '.']).trim();
    let lower = expr.to_ascii_lowercase();
    for prefix in [
        "what's ",
        "whats ",
        "what is ",
        "how much is ",
        "how many ",
        "how much is ",
        "calculate ",
        "convert ",
    ] {
        if lower.starts_with(prefix) {
            expr = expr[prefix.len()..].trim();
            break;
        }
    }
    let worded = math_words(expr);
    let expr = worded.as_str();
    let lower = expr.to_ascii_lowercase();
    let has_digit = lower.bytes().any(|b| b.is_ascii_digit());
    let has_op = lower
        .bytes()
        .any(|b| matches!(b, b'+' | b'-' | b'*' | b'/' | b'^' | b'%' | b'('))
        || [" in ", " to ", " of ", " as "]
            .iter()
            .any(|w| lower.contains(w));
    if has_digit && has_op && calculator_accepts(expr) {
        return Some(ToolCall {
            name: "calculator".to_owned(),
            arguments: json!({ "expression": expr }),
        });
    }

    None
}

/// Rewrites spoken math into calculator syntax: "12 times 37" -> "12 * 37",
/// "square root of 144" -> "sqrt(144)", "ounces in a pound" -> "1 pound in ounces".
fn math_words(expr: &str) -> String {
    let mut e = format!(" {} ", expr.trim().to_ascii_lowercase());
    for (from, to) in [
        (" multiplied by ", " * "),
        (" times ", " * "),
        (" divided by ", " / "),
        (" plus ", " + "),
        (" minus ", " - "),
        (" to the power of ", " ^ "),
        (" squared ", " ^ 2 "),
        (" cubed ", " ^ 3 "),
    ] {
        e = e.replace(from, to);
    }
    let mut e = e.trim().to_owned();
    // "pound" means weight unless the question is about money.
    let money = [
        "$", "£", "€", "dollar", "euro", "usd", "gbp", "eur", "sterling", "currency",
    ]
    .iter()
    .any(|m| e.contains(m));
    if !money {
        e = e
            .split(' ')
            .map(|w| match w {
                "pound" | "pounds" => "lb",
                w => w,
            })
            .collect::<Vec<_>>()
            .join(" ");
    }
    if let Some(rest) = e
        .strip_prefix("the square root of ")
        .or_else(|| e.strip_prefix("square root of "))
        .or_else(|| e.strip_prefix("sqrt of "))
    {
        e = format!("sqrt({})", rest.trim());
    }
    // "ounces in a pound" / "ounces are in a pound" (after "how many" is stripped).
    for sep in [" are in a ", " in a ", " are in an ", " in an ", " in one "] {
        if let Some((unit, of)) = e.split_once(sep)
            && !unit.chars().any(|c| c.is_ascii_digit())
        {
            e = format!("1 {} in {}", of.trim(), unit.trim());
            break;
        }
    }
    e
}

/// Whether the calculator engine can evaluate `expr` (cheap: microseconds).
fn calculator_accepts(expr: &str) -> bool {
    thread_local! {
        static CALC: crate::tools::CalculatorTool = crate::tools::CalculatorTool::new();
    }
    CALC.with(|calc| calc.eval_expression(expr).is_ok())
}

/// Converts an instant deterministic reply into a [`ToolExecution`] for uniform logging/history.
pub fn instant_execution(reply: String) -> ToolExecution {
    ToolExecution::read("instant", ToolOutput::Direct(reply))
}

/// The calendar named in `text`: "my work calendar" -> "work", "the family
/// cal" -> "family". `None` for a plain "my calendar".
pub fn calendar_name_in(text: &str) -> Option<String> {
    let words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-')
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect();
    let cal = words
        .iter()
        .rposition(|w| matches!(w.to_ascii_lowercase().as_str(), "calendar" | "cal"))?;
    let owner = (cal.saturating_sub(3)..cal)
        .rev()
        .find(|&i| matches!(words[i].to_ascii_lowercase().as_str(), "my" | "the"))?;
    (owner + 1 < cal).then(|| words[owner + 1..cal].join(" "))
}

/// Adds the calendar the user named to an LLM- or Needle-made calendar call
/// that left it out.
pub fn fill_calendar_name(mut call: ToolCall, text: &str) -> ToolCall {
    let action = call
        .arguments
        .get("action")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let missing = call
        .arguments
        .get("calendar")
        .and_then(serde_json::Value::as_str)
        .is_none_or(str::is_empty);
    if call.name == "calendar"
        && action == "create"
        && missing
        && let Some(name) = calendar_name_in(text)
        && let Some(args) = call.arguments.as_object_mut()
    {
        args.insert("calendar".to_owned(), json!(name));
    }
    call
}

/// Event words that mark a phrase as being about the calendar.
const EVENT_WORDS: [&str; 6] = [
    "meeting",
    "event",
    "appointment",
    "call",
    "class",
    "session",
];

/// Splits "3pm meeting" / "tomorrow's 3pm call" into (when, rest) when the
/// phrase starts with a time; otherwise `None`.
fn leading_time(phrase: &str) -> Option<String> {
    let words: Vec<&str> = phrase.split_whitespace().collect();
    let mut day: Option<&str> = None;
    let mut rest = &words[..];
    if let Some((first, tail)) = rest.split_first() {
        let first = first.trim_end_matches("'s");
        if matches!(first, "today" | "tomorrow" | "tonight") {
            day = Some(first);
            rest = tail;
        }
    }
    let time = rest.first()?;
    let time_ok = crate::tools::productivity::parse_datetime_input(time).is_ok()
        && time.chars().next().is_some_and(|c| c.is_ascii_digit())
        || matches!(*time, "noon" | "midnight");
    if !time_ok {
        return None;
    }
    // A trailing "tomorrow" / "on friday" also names the day.
    let tail: Vec<&str> = rest[1..].to_vec();
    let trailing_day = tail
        .iter()
        .position(|w| {
            matches!(
                *w,
                "tomorrow"
                    | "today"
                    | "monday"
                    | "tuesday"
                    | "wednesday"
                    | "thursday"
                    | "friday"
                    | "saturday"
                    | "sunday"
            )
        })
        .map(|i| tail[i]);
    Some(match day.or(trailing_day) {
        Some(d) => format!("{d} at {time}"),
        None => (*time).to_owned(),
    })
}

/// "cancel my 3pm meeting", "delete the dentist appointment", "move piano
/// practice to 7pm", "reschedule my 3pm call to friday at 4pm".
fn try_calendar_change_route(original: &str) -> Option<ToolCall> {
    let lower = original
        .trim()
        .trim_end_matches(['.', '!', '?'])
        .to_ascii_lowercase();
    if lower.contains("remind") || lower.contains("timer") || lower.contains("alarm") {
        return None;
    }
    let (verb, rest) = lower.split_once(' ')?;
    let rest = rest
        .trim_start_matches("my ")
        .trim_start_matches("the ")
        .trim();
    let rest = rest
        .trim_end_matches(" from my calendar")
        .trim_end_matches(" on my calendar")
        .trim_end_matches(" from the calendar")
        .trim();
    let is_event = |phrase: &str| {
        phrase
            .split_whitespace()
            .any(|w| EVENT_WORDS.contains(&w.trim_end_matches('s')))
            || lower.contains("calendar")
    };
    let target = event_target;
    let args = match verb {
        "cancel" | "delete" | "remove" => {
            if !is_event(rest) {
                return None;
            }
            let mut args = target(rest);
            args["action"] = json!("delete");
            args
        }
        "move" | "reschedule" | "push" | "shift" | "bump" | "delay" | "postpone" => {
            // "push the dentist back 15 minutes", "move my 3pm an hour later".
            if let Some((what, minutes)) = relative_move(verb, rest) {
                let mut args = target(what.trim());
                args["action"] = json!("move");
                args["shift_minutes"] = json!(minutes);
                return finish_calendar_args(args);
            }
            let rest = rest.trim_start_matches("back ").trim();
            let (what, when) = rest.rsplit_once(" to ")?;
            let when = when.trim();
            let when = normalize_when(when)?;
            // A bare "move X to 7pm" with no event word only for multi-word titles.
            if !is_event(what)
                && leading_time(what).is_none()
                && what.split_whitespace().count() < 2
            {
                return None;
            }
            // "move the piano practice from tomorrow to today": "from
            // tomorrow" says where it is now, not part of its title.
            let (what, from) = match what.rsplit_once(" from ") {
                Some((title, from))
                    if crate::tools::productivity::parse_datetime_input(from.trim()).is_ok() =>
                {
                    (title, Some(from.trim()))
                }
                _ => (what, None),
            };
            let mut args = target(what.trim());
            args["action"] = json!("move");
            args["new_start"] = json!(when);
            if let Some(from) = from
                && args.get("start").is_none()
                && crate::tools::productivity::has_clock_time(from)
            {
                args["start"] = json!(from);
            }
            args
        }
        _ => return None,
    };
    finish_calendar_args(args)
}

/// A calendar call, unless its title is empty or only a pronoun ("it").
fn finish_calendar_args(args: serde_json::Value) -> Option<ToolCall> {
    if args
        .get("title")
        .and_then(|t| t.as_str())
        .is_some_and(|t| t.is_empty() || is_pronoun(t))
    {
        return None;
    }
    Some(ToolCall {
        name: "calendar".to_owned(),
        arguments: args,
    })
}

/// Words that point back at something instead of naming it.
fn is_pronoun(phrase: &str) -> bool {
    matches!(
        phrase.trim(),
        "it" | "that" | "this" | "them" | "those" | "these" | "everything" | "all" | "one"
    )
}

/// Which event a phrase names: by start time ("3pm meeting") or by title
/// ("piano practice", event words like "meeting" dropped).
fn event_target(phrase: &str) -> serde_json::Value {
    match leading_time(phrase) {
        Some(when) => json!({ "start": when }),
        None => {
            let title = phrase
                .split_whitespace()
                .filter(|w| !EVENT_WORDS.contains(w))
                .collect::<Vec<_>>()
                .join(" ");
            json!({ "title": if title.is_empty() { phrase.to_owned() } else { title } })
        }
    }
}

/// Splits "dentist back 15 minutes" into ("dentist", 15). The direction comes
/// from "later"/"back" (+) or "earlier"/"up" (-), or from the verb ("delay",
/// "postpone"). `None` without both an amount and a direction.
fn relative_move<'a>(verb: &str, rest: &'a str) -> Option<(&'a str, i64)> {
    let (implied, body) = match rest.strip_prefix("back ") {
        Some(r) => (1, r.trim()),
        None if matches!(verb, "delay" | "postpone") => (1, rest),
        None => (0, rest),
    };
    let starts: Vec<usize> = body
        .char_indices()
        .filter(|&(i, c)| c == ' ' && i > 0)
        .map(|(i, _)| i)
        .collect();
    for i in starts {
        let (what, tail) = (body[..i].trim(), body[i..].trim());
        if let Some((dir, minutes)) = shift_parts(tail) {
            let dir = match (dir, implied) {
                (0, d) | (d, 0) => d,
                (d, i) if d == i => d,
                _ => return None,
            };
            if dir == 0 || minutes == 0 || what.is_empty() {
                return None;
            }
            return Some((what, dir * minutes));
        }
    }
    None
}

/// A relative shift in minutes: "back an hour" -> 60, "30 minutes later" ->
/// 30, "an hour earlier" -> -60, "up 15 minutes" -> -15. `None` when the
/// phrase lacks an amount or a direction ("back", "15 minutes"), or says more.
pub fn shift_minutes_in(phrase: &str) -> Option<i64> {
    shift_parts(phrase)
        .and_then(|(dir, minutes)| (dir != 0 && minutes != 0).then_some(dir * minutes))
}

/// (direction: 1 later, -1 earlier, 0 unsaid; minutes) for a phrase that is
/// only an amount of time plus direction words.
fn shift_parts(phrase: &str) -> Option<(i64, i64)> {
    let mut lower = format!(" {} ", phrase.trim().to_ascii_lowercase());
    for (from, to) in [
        (" an hour and a half ", " 90 minutes "),
        (" one and a half hours ", " 90 minutes "),
        (" 1.5 hours ", " 90 minutes "),
        (" a half hour ", " 30 minutes "),
        (" half an hour ", " 30 minutes "),
        (" a couple of hours ", " 2 hours "),
        (" a couple hours ", " 2 hours "),
        (" a few minutes ", " 5 minutes "),
    ] {
        lower = lower.replace(from, to);
    }
    let mut dir = 0;
    let mut rest = Vec::new();
    for w in lower.split_whitespace() {
        match w {
            "later" | "back" => {
                if dir < 0 {
                    return None;
                }
                dir = 1;
            }
            "earlier" | "up" | "sooner" => {
                if dir > 0 {
                    return None;
                }
                dir = -1;
            }
            "by" => {}
            w => rest.push(w),
        }
    }
    if rest.is_empty() {
        return None;
    }
    let (secs, label) = parse_timer_duration_and_label(&rest.join(" "))?;
    if label != "timer" || secs % 60 != 0 {
        return None;
    }
    Some((dir, secs as i64 / 60))
}

/// "rename dentist to orthodontist", "rename my 3pm meeting to standup",
/// "rename the call mom reminder to call dad".
fn try_rename_route(original: &str) -> Option<ToolCall> {
    let original = original.trim().trim_end_matches(['.', '!', '?']);
    // Lowercasing is ASCII-only, so byte offsets match the original string.
    let lower = original.to_ascii_lowercase();
    let rest = lower.strip_prefix("rename ")?;
    const NOT_EVENTS: [&str; 8] = [
        "note", "file", "folder", "shortcut", "playlist", "timer", "alarm", "list",
    ];
    if rest
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| NOT_EVENTS.contains(&w.trim_end_matches('s')))
        || rest.matches(" to ").count() != 1
    {
        return None;
    }
    let idx = rest.find(" to ")?;
    let new_title = original["rename ".len() + idx + 4..]
        .trim()
        .trim_matches(['"', '\'', '“', '”'])
        .trim();
    let what = rest[..idx]
        .trim()
        .trim_start_matches("my ")
        .trim_start_matches("the ")
        .trim();
    if new_title.is_empty() || what.is_empty() || is_pronoun(what) {
        return None;
    }
    if what.contains("reminder") {
        let title = what
            .trim_start_matches("reminder ")
            .trim_start_matches("to ")
            .trim_end_matches(" reminder")
            .trim();
        if title.is_empty() || title == "reminder" || is_pronoun(title) {
            return None;
        }
        return Some(ToolCall {
            name: "reminders".to_owned(),
            arguments: json!({ "action": "rename", "title": title, "new_title": new_title }),
        });
    }
    let what = what
        .trim_end_matches(" on my calendar")
        .trim_end_matches(" in my calendar")
        .trim();
    let mut args = event_target(what);
    args["action"] = json!("rename");
    args["new_title"] = json!(new_title);
    finish_calendar_args(args)
}

/// A clock time as said: "7", "7:30", "10pm", "7:30 p.m.", "19:00", "noon".
/// Returns (hour 0-23, minute, whether AM/PM is settled).
pub fn parse_clock(raw: &str) -> Option<(u32, u32, bool)> {
    let s = raw.trim().to_ascii_lowercase().replace('.', "");
    let s = s.trim();
    match s {
        "noon" => return Some((12, 0, true)),
        "midnight" => return Some((0, 0, true)),
        _ => {}
    }
    let (num, meridiem) = if let Some(n) = s.strip_suffix("am") {
        (n.trim(), Some(false))
    } else if let Some(n) = s.strip_suffix("pm") {
        (n.trim(), Some(true))
    } else {
        (s, None)
    };
    let digits = |t: &str| !t.is_empty() && t.len() <= 2 && t.bytes().all(|b| b.is_ascii_digit());
    let (h, m) = match num.split_once(':') {
        Some((h, m)) if digits(h) && m.len() == 2 && digits(m) => {
            (h.parse::<u32>().ok()?, m.parse::<u32>().ok()?)
        }
        None if digits(num) => (num.parse::<u32>().ok()?, 0),
        _ => return None,
    };
    if m >= 60 {
        return None;
    }
    match meridiem {
        Some(pm) => (1..=12)
            .contains(&h)
            .then(|| (h % 12 + if pm { 12 } else { 0 }, m, true)),
        None => (h <= 23).then_some((h, m, h > 12 || h == 0)),
    }
}

/// Whether the text says a clock time with AM/PM ("8pm", "7:30 am").
pub fn mentions_clock_time(text: &str) -> bool {
    let words: Vec<String> = text
        .to_ascii_lowercase()
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != ':')
                .replace('.', "")
        })
        .collect();
    words.iter().enumerate().any(|(i, w)| {
        let attached =
            (w.ends_with("am") || w.ends_with("pm")) && w.len() > 2 && parse_clock(w).is_some();
        let separate = matches!(w.as_str(), "am" | "pm")
            && i > 0
            && words[i - 1].ends_with(|c: char| c.is_ascii_digit());
        attached || separate
    })
}

/// A start-end time range: "7-10", "7 to 10 pm", "7:30to8", "7:30-8pm",
/// "from 7 to 10", "between 7 and 10". Returns the two times as said.
pub fn time_range_in(text: &str) -> Option<(String, String)> {
    let lower = text
        .trim()
        .trim_end_matches(['.', '!', '?'])
        .to_ascii_lowercase()
        .replace(['–', '—'], "-");
    let (body, between) = match lower.strip_prefix("between ") {
        Some(r) => (r.trim(), true),
        None => (lower.strip_prefix("from ").unwrap_or(&lower).trim(), false),
    };
    let seps: &[&str] = if between {
        &[" and ", " to ", "-"]
    } else {
        &[" to ", " until ", " till ", "-", "to"]
    };
    seps.iter().find_map(|sep| {
        let (a, b) = body.split_once(sep)?;
        (parse_clock(a).is_some() && parse_clock(b).is_some())
            .then(|| (a.trim().to_owned(), b.trim().to_owned()))
    })
}

/// Resolves a new start and end ("7", "10 pm") for an event that starts at
/// `original`. A trailing AM/PM covers both ends when it can ("7 to 10 pm" is
/// 7-10 PM); bare hours take the AM/PM nearest the event's time; the end
/// always comes after the start ("11 to 1" is 11 AM-1 PM).
pub fn resolve_time_range(
    start_raw: &str,
    end_raw: &str,
    original: chrono::NaiveDateTime,
) -> Result<(chrono::NaiveDateTime, chrono::NaiveDateTime), String> {
    use chrono::{NaiveDateTime, NaiveTime};
    let after = "the end time must be after the start time".to_owned();
    let options = |(h, m, settled): (u32, u32, bool)| -> Vec<NaiveTime> {
        let hours = if settled {
            vec![h]
        } else {
            vec![h % 12, h % 12 + 12]
        };
        hours
            .into_iter()
            .filter_map(|h| NaiveTime::from_hms_opt(h, m, 0))
            .collect()
    };
    let Some(start_clock) = parse_clock(start_raw) else {
        // A full date/time ("friday at 7pm", "2026-12-15 18:00").
        let start = crate::tools::productivity::resolve_time_near(start_raw, original)?;
        let end = match parse_clock(end_raw) {
            Some(clock) => [start.date(), start.date() + chrono::Duration::days(1)]
                .iter()
                .flat_map(|d| options(clock).into_iter().map(move |t| d.and_time(t)))
                .filter(|e| *e > start)
                .min()
                .ok_or_else(|| after.clone())?,
            None => parse_datetime_input(end_raw)?,
        };
        return if end > start {
            Ok((start, end))
        } else {
            Err(after)
        };
    };
    let end_clock =
        parse_clock(end_raw).ok_or_else(|| format!("can't read the end time '{end_raw}'"))?;
    let day = original.date();
    let at = |t: NaiveTime| -> NaiveDateTime { day.and_time(t) };
    let starts = options(start_clock);
    let ends = options(end_clock);
    if !start_clock.2 && end_clock.2 {
        // "7 to 10 pm": the latest start before the end.
        let end = at(ends[0]);
        let start = starts
            .iter()
            .map(|t| at(*t))
            .filter(|s| *s < end)
            .max()
            .ok_or(after)?;
        return Ok((start, end));
    }
    if start_clock.2 && end_clock.2 {
        let (start, mut end) = (at(starts[0]), at(ends[0]));
        if end <= start {
            // "10pm to 1am" ends the next day.
            end += chrono::Duration::days(1);
        }
        return Ok((start, end));
    }
    let mut starts = starts;
    starts.sort_by_key(|t| (*t - original.time()).num_minutes().abs());
    starts
        .iter()
        .find_map(|s| {
            let start = at(*s);
            ends.iter()
                .map(|t| at(*t))
                .filter(|e| *e > start)
                .min()
                .map(|end| (start, end))
        })
        .ok_or(after)
}

/// A follow-up asking for the same thing as it is now: "how about now?",
/// "and right now", "what about currently".
pub fn asks_for_now(query: &str) -> bool {
    let norm = query
        .trim()
        .trim_end_matches(['?', '!', '.'])
        .to_ascii_lowercase();
    let rest = [
        "what about ",
        "how about ",
        "and ",
        "what's it like ",
        "how is it ",
    ]
    .iter()
    .find_map(|p| norm.strip_prefix(p))
    .unwrap_or(&norm);
    matches!(
        rest.trim(),
        "now" | "right now" | "currently" | "at the moment"
    )
}

/// Texting shorthand spelled out and common typos fixed, word by word:
/// "what do i have tn" -> "what do i have tonight", "pls add it tmr" ->
/// "please add it tomorrow", "wendesday at 6" -> "wednesday at 6".
///
/// Nouns that often name things ("mtg", "appt") are left alone, so an event
/// added as "mtg with sam" keeps that title, and so is anything in quotes.
/// [`schedule_lookup`] spells those out too ("any mtgs tmr"). Typos are only
/// fixed for days, months, and scheduling words (see [`correct_typo`]).
pub fn expand_shorthand(text: &str) -> String {
    // A request can't start with the noun "ad" ("ad yoga to my calendar"),
    // and a message starting "its" means "it's" ("its too quiet").
    let text = match text.trim_start().split_once(' ') {
        Some((first, rest)) if first.eq_ignore_ascii_case("ad") && !rest.trim().is_empty() => {
            format!("add {rest}")
        }
        Some((first, rest)) if first.eq_ignore_ascii_case("its") && !rest.trim().is_empty() => {
            format!("it's {rest}")
        }
        _ => text.to_owned(),
    };
    // What follows "play" is a name ("the weeknd", "lofi"): spell-fixing it
    // would turn artists into words.
    let lower = text.trim_start().to_lowercase();
    let names_follow = ["play ", "put on ", "listen to "]
        .iter()
        .any(|p| lower.starts_with(p));
    expand_words(&text, false, !names_follow)
}

fn expand_words(text: &str, nouns: bool, typos: bool) -> String {
    const MAP: &[(&str, &str)] = &[
        ("tn", "tonight"),
        ("tonite", "tonight"),
        ("2nite", "tonight"),
        ("tmr", "tomorrow"),
        ("tmrw", "tomorrow"),
        ("tmrrw", "tomorrow"),
        ("tmw", "tomorrow"),
        ("2moro", "tomorrow"),
        ("2mrw", "tomorrow"),
        ("tomoro", "tomorrow"),
        ("tomorow", "tomorrow"),
        ("tommorow", "tomorrow"),
        ("tommorrow", "tomorrow"),
        ("tdy", "today"),
        ("2day", "today"),
        ("wk", "week"),
        ("wknd", "weekend"),
        ("rn", "right now"),
        ("pls", "please"),
        ("plz", "please"),
        ("ur", "your"),
        ("u", "you"),
        ("w/", "with"),
    ];
    const NOUNS: &[(&str, &str)] = &[
        ("mtg", "meeting"),
        ("mtgs", "meetings"),
        ("appt", "appointment"),
        ("appts", "appointments"),
    ];
    let mut changed = false;
    let mut quoted = false;
    let words: Vec<String> = text
        .split(' ')
        .map(|word| {
            let opens = word.starts_with(['\'', '"', '\u{201c}', '\u{2018}']);
            let closes = word
                .trim_end_matches(['?', '!', '.', ','])
                .ends_with(['\'', '"', '\u{201d}', '\u{2019}']);
            let in_quotes = quoted || opens;
            quoted = if opens {
                !(closes && word.chars().count() > 1)
            } else {
                quoted && !closes
            };
            if in_quotes {
                return word.to_owned();
            }
            let core = word.trim_end_matches(['?', '!', '.', ',']);
            let tail = &word[core.len()..];
            let found = MAP
                .iter()
                .chain(if nouns { NOUNS } else { &[] })
                .find(|(short, _)| core.eq_ignore_ascii_case(short))
                .map(|(_, long)| *long)
                .or_else(|| typos.then(|| correct_typo(core)).flatten());
            match found {
                Some(long) => {
                    changed = true;
                    format!("{long}{tail}")
                }
                None => word.to_owned(),
            }
        })
        .collect();
    if changed {
        words.join(" ")
    } else {
        text.to_owned()
    }
}

/// Words worth fixing when misspelled: days, months, and scheduling words,
/// where a typo would otherwise send a request past the instant router or the
/// schedule check. Deliberately left out: words a letter away from common
/// English ("march"/"match", "hours"/"tours", "remind"/"rewind").
const TYPO_VOCAB: &[&str] = &[
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "mondays",
    "tuesdays",
    "wednesdays",
    "thursdays",
    "fridays",
    "saturdays",
    "sundays",
    "january",
    "february",
    "april",
    "august",
    "september",
    "october",
    "november",
    "december",
    "today",
    "tonight",
    "tomorrow",
    "yesterday",
    "morning",
    "afternoon",
    "evening",
    "weekend",
    "minutes",
    "seconds",
    "reminder",
    "reminders",
    "calendar",
    "calendars",
    "schedule",
    "meeting",
    "meetings",
    "appointment",
    "appointments",
    "upcoming",
    "cancel",
    "delete",
    "reschedule",
    "volume",
    "weather",
];

/// Real words within a typo of [`TYPO_VOCAB`] that must stay as they are.
const TYPO_KEEP: &[&str] = &[
    "remainder",
    "remainders",
    "reminded",
    "melting",
    "meting",
    "mending",
    "minuted",
    "seconded",
    "scheduled",
    "schedules",
    "evenings",
    "mornings",
    "todays",
    "tomorrows",
    "weekends",
    "meetings",
    "minute",
    "second",
    "mourning",
    "augusta",
    "scheduler",
    "schedulers",
    "sundae",
    "sundaes",
];

/// The vocabulary word `word` is a typo of, if exactly one is close enough:
/// one edit for words of 5-7 letters, two for longer ones (a swap of two
/// neighboring letters counts as one). Shorter words are never changed.
pub fn correct_typo(word: &str) -> Option<&'static str> {
    let lower = word.to_ascii_lowercase();
    let len = lower.chars().count();
    if len < 5 || !lower.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    if TYPO_VOCAB.contains(&lower.as_str()) || TYPO_KEEP.contains(&lower.as_str()) {
        return None;
    }
    let budget = if len >= 8 { 2 } else { 1 };
    let mut best: Option<(usize, &'static str)> = None;
    let mut tie = false;
    for candidate in TYPO_VOCAB {
        // Typos rarely change the first letter, and it keeps matches tight.
        if candidate.as_bytes()[0] != lower.as_bytes()[0] {
            continue;
        }
        let d = edit_distance(&lower, candidate);
        if d == 0 || d > budget {
            continue;
        }
        match best {
            Some((bd, _)) if d > bd => {}
            Some((bd, _)) if d == bd => tie = true,
            _ => {
                best = Some((d, candidate));
                tie = false;
            }
        }
    }
    best.filter(|_| !tie).map(|(_, word)| word)
}

/// Edit distance counting insertions, deletions, substitutions, and swaps
/// of two neighboring letters (optimal string alignment).
/// Whether two words are the same but for a typo: at least four letters,
/// the same first letter, and one letter off (a swap counts as one): "opne"
/// and "open", "timr" and "timer", "remnd" and "remind".
pub fn near_word(a: &str, b: &str) -> bool {
    a.len() >= 4
        && b.len() >= 4
        && a.as_bytes()[0] == b.as_bytes()[0]
        && a.is_ascii()
        && b.is_ascii()
        && edit_distance(a, b) <= 1
}

/// Edits (insert, delete, substitute, swap two neighbors) from `a` to `b`.
pub fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<u8> = a.bytes().collect();
    let b: Vec<u8> = b.bytes().collect();
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in d[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            d[i][j] = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
            }
        }
    }
    d[a.len()][b.len()]
}

/// Whether a message asks to add or change something ("set up a meeting",
/// "move the dentist"), as opposed to asking about it.
pub fn asks_to_change(text: &str) -> bool {
    const CHANGES: &[&str] = &[
        "add",
        "create",
        "move",
        "cancel",
        "delete",
        "remove",
        "put",
        "book",
        "rename",
        "reschedule",
        "set",
        "change",
        "update",
        "push",
        "bump",
        "postpone",
        "plan",
    ];
    let norm = text.to_lowercase();
    norm.split(|c: char| !c.is_alphanumeric())
        .any(|w| CHANGES.contains(&w))
        || norm.trim_start().starts_with("schedule ")
}

/// Whether a message asks to change or remove something that already
/// exists ("move the gym to 8", "cancel the yoga"), as opposed to adding.
pub fn asks_to_edit(text: &str) -> bool {
    const EDITS: &[&str] = &[
        "move",
        "cancel",
        "delete",
        "remove",
        "rename",
        "reschedule",
        "change",
        "update",
        "push",
        "bump",
        "postpone",
        "shift",
        "pull",
    ];
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| EDITS.contains(&w))
}

/// For a question about the user's schedule ("what do i have tonight", "am i
/// free friday", "any meetings tomorrow?"), the calendar read that answers it.
/// Used when nothing else looked at the calendar, so the reply can't be made
/// up from the conversation.
pub fn schedule_lookup(query: &str) -> Option<ToolCall> {
    let norm = expand_words(query, true, true)
        .to_lowercase()
        .trim()
        .trim_end_matches(['?', '!', '.'])
        .to_owned();
    const ASKS: &[&str] = &[
        "what do i have",
        "what have i got",
        "do i have",
        "have i got",
        "am i free",
        "am i busy",
        "anything on",
        "anything going on",
        "what's on",
        "whats on",
        "what is on",
        "what's happening",
        "whats happening",
        "what's my schedule",
        "whats my schedule",
        "my schedule",
        "my calendar",
        "any meetings",
        "any appointments",
        "any plans",
        "what are my plans",
        "when is my",
        "when's my",
        "whens my",
    ];
    // Asking to change the calendar isn't a question about it.
    if asks_to_change(&norm) || !ASKS.iter().any(|a| norm.contains(a)) {
        return None;
    }
    let arguments = if let Some(day) = named_day(&norm) {
        json!({ "action": "day", "date": day })
    } else {
        calendar_span(&norm).unwrap_or_else(|| json!({ "action": "upcoming", "days": 2 }))
    };
    Some(ToolCall {
        name: "calendar".to_owned(),
        arguments,
    })
}
