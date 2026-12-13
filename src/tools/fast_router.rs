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
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Support simple compound commands joined by " and then " / " and " / " then "
    // when every sub-clause is deterministically routable.
    if let Some(clauses) = split_compound_clauses(trimmed) {
        let mut combined_calls = Vec::new();
        let mut all_routable = true;
        for clause in clauses {
            match route_single_clause(clause) {
                Some(FastRoute::ToolCalls(calls)) => combined_calls.extend(calls),
                _ => {
                    all_routable = false;
                    break;
                }
            }
        }
        if all_routable && !combined_calls.is_empty() {
            return Some(FastRoute::ToolCalls(combined_calls));
        }
    }

    route_single_clause(trimmed)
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

fn route_single_clause(query: &str) -> Option<FastRoute> {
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

    // 6. Calendar queries.
    if let Some(call) = try_calendar_route(&norm) {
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
        | "today's date"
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
        "volume" | "what's the volume" | "whats the volume" | "what is the volume"
        | "get volume" => {
            return Some(ToolCall {
                name: "volume".to_owned(),
                arguments: json!({ "action": "get" }),
            });
        }
        _ => {}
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
        "play" | "pause" | "play pause" | "play/pause" | "pause music" | "play music"
        | "resume music" => "play_pause",
        "next"
        | "next song"
        | "next track"
        | "skip"
        | "skip song"
        | "skip track"
        | "skip to the next song" => "next",
        "previous" | "previous song" | "previous track" | "prev track" | "go back a song" => {
            "previous"
        }
        "what's playing" | "whats playing" | "what is playing" | "current song"
        | "current track" => "current",
        _ => return None,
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
        "sleep display" | "sleep screen" | "turn off display" | "turn off screen" => {
            Some(ToolCall {
                name: "system_state".to_owned(),
                arguments: json!({ "action": "sleep_display" }),
            })
        }
        _ => None,
    }
}

fn try_timer_route(norm: &str) -> Option<ToolCall> {
    if matches!(
        norm,
        "list timers" | "active timers" | "show timers" | "what timers are running" | "timers"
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

    for prefix in [
        "set a timer for ",
        "set timer for ",
        "start a timer for ",
        "start timer for ",
        "timer for ",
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

fn parse_timer_duration_and_label(input: &str) -> Option<(u64, String)> {
    let tokens: Vec<&str> = input.split_whitespace().collect();
    if tokens.len() < 2 {
        return None;
    }

    let mut total_secs = 0u64;
    let mut i = 0;
    while i + 1 < tokens.len() {
        let Ok(n) = tokens[i].parse::<u64>() else {
            break;
        };
        let mult = match tokens[i + 1].trim_end_matches([',', '.']) {
            "s" | "sec" | "secs" | "second" | "seconds" => 1,
            "m" | "min" | "mins" | "minute" | "minutes" => 60,
            "h" | "hr" | "hrs" | "hour" | "hours" => 3600,
            _ => break,
        };
        total_secs += n * mult;
        i += 2;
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
    ) {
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
    match norm {
        "what's on my calendar today"
        | "whats on my calendar today"
        | "what is on my calendar today"
        | "calendar today"
        | "my schedule today"
        | "today's schedule"
        | "todays schedule"
        | "what's my schedule today" => Some(ToolCall {
            name: "calendar".to_owned(),
            arguments: json!({ "action": "today" }),
        }),
        "what's on my calendar tomorrow"
        | "whats on my calendar tomorrow"
        | "what is on my calendar tomorrow"
        | "calendar tomorrow"
        | "my schedule tomorrow"
        | "tomorrow's schedule"
        | "tomorrows schedule" => Some(ToolCall {
            name: "calendar".to_owned(),
            arguments: json!({ "action": "tomorrow" }),
        }),
        "upcoming events"
        | "upcoming calendar"
        | "what's on my calendar this week"
        | "whats on my calendar this week"
        | "my schedule this week" => Some(ToolCall {
            name: "calendar".to_owned(),
            arguments: json!({ "action": "upcoming", "days": 7 }),
        }),
        _ => None,
    }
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

    None
}

fn split_reminder_title_and_due(body: &str) -> (String, Option<String>) {
    let lower = body.to_ascii_lowercase();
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
    ] {
        if let Some(pos) = lower.rfind(marker) {
            let title = body[..pos].trim();
            let due_candidate = body[pos..]
                .trim()
                .trim_start_matches("at ")
                .trim_start_matches("on ")
                .trim();
            if !title.is_empty()
                && crate::tools::productivity::parse_datetime_input(due_candidate).is_ok()
            {
                return (title.to_owned(), Some(due_candidate.to_owned()));
            }
        }
    }
    (body.to_owned(), None)
}

fn try_app_control_route(original: &str, norm: &str) -> Option<ToolCall> {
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

    for prefix in ["quit ", "close app "] {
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

fn try_calculator_route(original: &str, norm: &str) -> Option<ToolCall> {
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

    None
}

/// Converts an instant deterministic reply into a [`ToolExecution`] for uniform logging/history.
pub fn instant_execution(reply: String) -> ToolExecution {
    ToolExecution {
        tool: "instant".to_owned(),
        output: ToolOutput::Direct(reply),
    }
}
