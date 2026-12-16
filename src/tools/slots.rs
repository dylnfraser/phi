//! Filling in a tool's arguments from the user's words, by the kind of value
//! each parameter holds (see [`ParamKind`]) instead of by per-tool patterns.
//!
//! Exact values go first, each through Fern's own parsers: the calendar name,
//! dates and times, durations, numbers, and listed choices. What's left of the
//! request then fills places ("in chicago") and text such as titles, songs,
//! and search words, after removing the words people use to ask for the tool.
//! Those come from the tool's own example requests ("remind me to ...",
//! "add ... to my calendar"), so a new tool gets them from its manifest.

use serde_json::{Map, Value};

use super::{
    Tool,
    fast_router::{
        calendar_name_in, duration_in, expand_shorthand, near_word, normalize_when,
        shift_minutes_in, strip_politeness,
    },
    manifest::{self, Manifest, ParamKind},
};

/// Arguments found in a request.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Filled {
    pub args: Map<String, Value>,
    /// Required parameters the request doesn't give.
    pub missing: Vec<String>,
}

/// Words dropped from the start of leftover text ("remind me *to* ...").
const LEADING_FILLER: &[&str] = &[
    "down", "off", "out", "the", "a", "an", "my", "me", "to", "for", "on", "at", "in", "of",
    "some", "please", "about", "called", "named", "that", "this", "up", "is", "are", "did", "do",
    "does", "i", "you", "can", "could", "would", "will", "and", "as", "with", "it", "any", "wanna",
    "want", "gonna", "need", "just", "hear", "listen", "let", "lets",
];
/// Words dropped from the end of leftover text ("call mom *for me*").
const TRAILING_FILLER: &[&str] = &[
    "the", "a", "an", "my", "to", "for", "on", "at", "in", "of", "please", "as", "about", "from",
    "and",
];
/// Prepositions that introduce a place ("weather *in* chicago").
const PLACE_WORDS: &[&str] = &["in", "for", "at", "near"];

struct Words {
    /// As the user wrote them (punctuation around words removed).
    raw: Vec<String>,
    /// Lowercase, without apostrophes or a possessive "'s".
    norm: Vec<String>,
    used: Vec<bool>,
    /// The word ended with a colon ("note:").
    colon: Vec<bool>,
}

impl Words {
    fn new(text: &str) -> Self {
        let colon = text
            .split_whitespace()
            .filter(|w| w.chars().any(char::is_alphanumeric))
            .map(|w| w.ends_with(':'))
            .collect();
        let raw: Vec<String> = text
            .split_whitespace()
            .filter(|w| w.chars().any(char::is_alphanumeric))
            .map(|w| {
                w.trim_matches(|c: char| {
                    !c.is_alphanumeric() && !matches!(c, ':' | '-' | '%' | '\'')
                })
                .trim_end_matches(':')
                .trim_matches('\'')
                .to_owned()
            })
            .collect();
        let norm = raw.iter().map(|w| normalize_word(w)).collect();
        let used = vec![false; raw.len()];
        Self {
            raw,
            norm,
            used,
            colon,
        }
    }

    fn join(&self, range: std::ops::Range<usize>) -> String {
        self.raw[range].join(" ")
    }

    fn use_range(&mut self, range: std::ops::Range<usize>) {
        for u in &mut self.used[range] {
            *u = true;
        }
    }

    /// Unused stretches of words, in order.
    fn free_runs(&self) -> Vec<std::ops::Range<usize>> {
        let mut runs = Vec::new();
        let mut start = None;
        for (i, used) in self.used.iter().enumerate() {
            match (used, start) {
                (false, None) => start = Some(i),
                (true, Some(s)) => {
                    runs.push(s..i);
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            runs.push(s..self.used.len());
        }
        runs
    }

    /// The unused text, as one string.
    fn free_text(&self) -> String {
        (0..self.raw.len())
            .filter(|&i| !self.used[i])
            .map(|i| self.raw[i].as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn normalize_word(w: &str) -> String {
    let lower = w.to_lowercase();
    let lower = lower.strip_suffix("'s").unwrap_or(&lower);
    lower.replace('\'', "")
}

/// The same word, allowing a typo ("remnd" for "remind").
fn same_word(a: &str, b: &str) -> bool {
    a == b || near_word(a, b)
}

/// How people ask for one tool: the word sequences its example requests open
/// and close with, and the words naming the tool itself.
struct Phrasing {
    /// The tool's example requests, as normalized words.
    examples: Vec<Vec<String>>,
    /// Words from the tool's id and description ("reminder", "event").
    names: Vec<String>,
}

impl Phrasing {
    fn new(tool: &dyn Tool, manifest: &Manifest) -> Self {
        let words = |t: &str| Words::new(&prepare(t)).norm;
        let examples = manifest
            .examples
            .iter()
            .filter(|e| e.prev_tool.is_none())
            .map(|e| words(&e.text))
            .collect();
        // The first sentence says what the tool works on ("calendar ...
        // events"); examples in parentheses or later sentences aren't names.
        let description = tool.schema().description();
        let first = description
            .split([':', ';'])
            .next()
            .and_then(|d| d.split(". ").next())
            .unwrap_or(description);
        let mut depth = 0;
        let outside: String = first
            .chars()
            .map(|c| {
                match c {
                    '(' => depth += 1,
                    ')' => depth -= 1,
                    _ => {}
                }
                if depth > 0 || c == ')' { ' ' } else { c }
            })
            .collect();
        let mut names: Vec<String> = tool
            .id()
            .split('_')
            .map(str::to_owned)
            .chain(
                outside
                    .split(|c: char| !c.is_alphanumeric())
                    .map(str::to_owned),
            )
            .map(|w| w.to_lowercase())
            .filter(|w| w.len() >= 4)
            .collect();
        let singulars: Vec<String> = names
            .iter()
            .filter_map(|w| w.strip_suffix('s').map(str::to_owned))
            .collect();
        names.extend(singulars);
        Self { examples, names }
    }

    /// How many leading words of `run` to drop as the way of asking.
    ///
    /// An opening two or more examples share ("remind me to") goes whole. One
    /// only a single example has may run into the start of that example's
    /// own title ("search the web for *rust* async tutorials" against "search
    /// the web for rust 2026 release notes"), so it goes whole only when the
    /// user's next word is filler ("don't let me forget | to water ..."), and
    /// otherwise up to its last filler word ("search the web for | rust ...").
    /// At least the first word goes when an example starts with it ("open").
    fn opening(&self, run: &[String]) -> usize {
        let matching = |e: &Vec<String>| {
            (0..run.len().min(e.len()))
                .take_while(|&i| same_word(&run[i], &e[i]))
                .count()
        };
        let shared = |len: usize| {
            self.examples
                .iter()
                .filter(|e| e.len() > len && matching(e) >= len)
                .count()
        };
        if let Some(len) = (2..run.len()).rev().find(|&len| shared(len) >= 2) {
            return len;
        }
        let single = self
            .examples
            .iter()
            .map(|e| matching(e).min(e.len().saturating_sub(1)))
            .max()
            .unwrap_or(0)
            .min(run.len().saturating_sub(1));
        if single == 0 {
            return 0;
        }
        let filler = |w: &String| LEADING_FILLER.contains(&w.as_str());
        if filler(&run[single]) {
            return single;
        }
        let last_filler = run[..single].iter().rposition(filler).map_or(0, |p| p + 1);
        last_filler.max(1)
    }

    /// Whether `word` names the tool ("calendar", "reminder", "wikipedia"),
    /// or abbreviates its name ("cal").
    fn names_tool(&self, word: &str) -> bool {
        self.names
            .iter()
            .any(|n| n == word || (word.len() >= 3 && n.len() >= 6 && n.starts_with(word)))
    }
}

/// Text as it's read for arguments: shorthand spelled out ("tmr" ->
/// "tomorrow"), without "please" or "hey fern".
fn prepare(text: &str) -> String {
    expand_shorthand(strip_politeness(text.trim()))
}

/// Fills `tool`'s parameters for `action` from `request`.
pub fn fill(tool: &dyn Tool, action: Option<&str>, request: &str) -> Filled {
    let manifest = manifest::for_tool(tool);
    let params = manifest.params_for(action);
    let schema = tool.schema().parameters();
    let mut words = Words::new(&prepare(request));
    let mut filled = Filled::default();
    let kind_of = |name: &str| manifest.kind(name);

    // Exact values first, in this order, so text can't claim their words.
    let order = |kind: Option<ParamKind>| match kind {
        Some(ParamKind::Duration) => 1,
        Some(ParamKind::Datetime | ParamKind::Date) => 2,
        Some(ParamKind::CalendarName) => 3,
        Some(ParamKind::Number) => 3,
        Some(ParamKind::Enum) => 4,
        Some(ParamKind::Place) => 6,
        _ => 7,
    };
    let mut ordered = params.clone();
    ordered.sort_by_key(|(name, _)| order(kind_of(name)));

    // A time said in passing ("weather in tokyo right now") isn't part of a
    // place or title, even when the tool takes no time.
    let takes_time = params.iter().any(|(n, _)| {
        matches!(
            kind_of(n),
            Some(ParamKind::Datetime | ParamKind::Date | ParamKind::Duration)
        )
    });
    let text_params: Vec<&str> = ordered
        .iter()
        .map(|(n, _)| *n)
        .filter(|n| order(kind_of(n)) == 7)
        .collect();

    for (name, _) in &ordered {
        let value = match kind_of(name) {
            Some(ParamKind::CalendarName) => calendar_name(&mut words),
            Some(ParamKind::Duration) if *name == "seconds" => duration(&mut words),
            Some(ParamKind::Duration) => shift(&mut words),
            Some(ParamKind::Datetime | ParamKind::Date) => when(&mut words).map(Value::String),
            Some(ParamKind::Number) => number(&mut words),
            Some(ParamKind::Enum) => choice(&mut words, &schema["properties"][*name]),
            Some(ParamKind::Place) => {
                if !takes_time {
                    when(&mut words);
                }
                place(&mut words)
            }
            _ => None,
        };
        if let Some(v) = value {
            filled.args.insert((*name).to_owned(), v);
        }
    }

    if !text_params.is_empty() {
        let phrasing = Phrasing::new(tool, &manifest);
        // Two titles ("rename the standup to team sync") split the text;
        // otherwise it all goes to the first text parameter.
        let free_texts = text_params
            .iter()
            .filter(|n| kind_of(n) == Some(ParamKind::FreeText))
            .count();
        let count = if free_texts >= 2 { 2 } else { 1 };
        let texts = leftover_text(&words, &phrasing, count);
        for (name, text) in text_params.iter().zip(texts) {
            filled.args.insert((*name).to_owned(), Value::String(text));
        }
    }

    filled.missing = params
        .iter()
        .filter(|(name, required)| *required && !filled.args.contains_key(*name))
        .map(|(name, _)| (*name).to_owned())
        .collect();
    filled
}

/// "to my work calendar", "on work": the calendar's name.
fn calendar_name(words: &mut Words) -> Option<Value> {
    let Some(name) = calendar_name_in(&words.free_text()) else {
        // "... to work": a last "to"/"on" and one word, nothing after them.
        let run = words
            .free_runs()
            .pop()
            .filter(|r| r.end == words.raw.len() && r.len() >= 2)?;
        let (prep, name) = (run.end - 2, run.end - 1);
        if !matches!(words.norm[prep].as_str(), "to" | "on")
            || LEADING_FILLER.contains(&words.norm[name].as_str())
            || matches!(words.norm[name].as_str(), "calendar" | "cal")
        {
            return None;
        }
        let value = words.raw[name].clone();
        words.use_range(prep..run.end);
        return Some(Value::String(value));
    };
    let lower = name.to_lowercase();
    let i = (0..words.raw.len()).find(|&i| !words.used[i] && words.norm[i] == lower)?;
    let mut start = i;
    while start > 0
        && !words.used[start - 1]
        && matches!(
            words.norm[start - 1].as_str(),
            "my" | "the" | "to" | "on" | "in"
        )
    {
        start -= 1;
    }
    let mut end = i + 1;
    if end < words.raw.len() && matches!(words.norm[end].as_str(), "calendar" | "cal") {
        end += 1;
    }
    words.use_range(start..end);
    Some(Value::String(name))
}

/// The longest stretch of unused words that is a date or time ("tomorrow at
/// noon", "friday at 2"), with a leading "at"/"on"/"to" ... included.
fn when(words: &mut Words) -> Option<String> {
    let value = longest_when(words)?;
    finish_when(words, value)
}

fn longest_when(words: &mut Words) -> Option<String> {
    const LEADS: &[&str] = &["at", "on", "for", "by", "to", "until", "from", "next to"];
    let mut best: Option<(std::ops::Range<usize>, String)> = None;
    for run in words.free_runs() {
        for start in run.clone() {
            for end in (start + 1..=run.end).rev() {
                if best.as_ref().is_some_and(|(b, _)| b.len() > end - start) {
                    break;
                }
                let mut s = start;
                while s < end && LEADS.contains(&words.norm[s].as_str()) {
                    s += 1;
                }
                if s == end
                    || words.norm[s..end]
                        .iter()
                        .all(|w| LEADING_FILLER.contains(&w.as_str()))
                {
                    continue;
                }
                let phrase = words.norm[s..end].join(" ");
                if let Some(normalized) = normalize_when(&phrase) {
                    let better = best.as_ref().is_none_or(|(b, _)| end - start > b.len());
                    if better {
                        best = Some((start..end, normalized));
                    }
                }
            }
        }
    }
    let (range, value) = best?;
    words.use_range(range);
    Some(value)
}

fn finish_when(words: &mut Words, value: String) -> Option<String> {
    // "at 6 to my work calendar tomorrow": a day and a time apart.
    if let Some(other) = when_span(words)
        && let Some(both) = [
            format!("{value} {}", other.1),
            format!("{} {value}", other.1),
        ]
        .iter()
        .find_map(|joined| normalize_when(joined))
        && both != value
    {
        words.use_range(other.0);
        return Some(both);
    }
    Some(value)
}

/// The longest unused date or time, without using it.
fn when_span(words: &Words) -> Option<(std::ops::Range<usize>, String)> {
    let mut copy = Words {
        raw: words.raw.clone(),
        norm: words.norm.clone(),
        used: words.used.clone(),
        colon: words.colon.clone(),
    };
    let before = copy.used.clone();
    let value = longest_when(&mut copy)?;
    let start = (0..before.len()).find(|&i| !before[i] && copy.used[i])?;
    let end = (start..before.len())
        .find(|&i| !copy.used[i] || before[i])
        .unwrap_or(before.len());
    Some((start..end, value))
}

fn is_number_word(w: &str) -> bool {
    w.chars().all(|c| c.is_ascii_digit())
        || matches!(
            w,
            "a" | "an"
                | "one"
                | "two"
                | "three"
                | "four"
                | "five"
                | "six"
                | "seven"
                | "eight"
                | "nine"
                | "ten"
                | "fifteen"
                | "twenty"
                | "thirty"
                | "forty"
                | "fifty"
                | "sixty"
                | "ninety"
                | "half"
        )
}

fn is_unit(w: &str) -> bool {
    let w = w.trim_end_matches('s');
    matches!(
        w,
        "sec" | "second" | "min" | "minute" | "hour" | "hr" | "h" | "m"
    ) || w.ends_with("min")
        || w.ends_with("sec")
}

/// Marks a number and its unit ("10 minutes", "an hour", "5min") as used.
fn use_amount(words: &mut Words) {
    for i in 0..words.raw.len() {
        let w = &words.norm[i];
        let glued = w.chars().next().is_some_and(|c| c.is_ascii_digit())
            && is_unit(w.trim_start_matches(|c: char| c.is_ascii_digit()));
        if glued {
            words.used[i] = true;
        } else if is_number_word(w) && words.norm.get(i + 1).is_some_and(|u| is_unit(u)) {
            words.used[i] = true;
            words.used[i + 1] = true;
            if i > 0 && words.norm[i - 1] == "for" {
                words.used[i - 1] = true;
            }
        }
    }
}

/// A length of time in seconds ("10 minutes" -> 600).
fn duration(words: &mut Words) -> Option<Value> {
    let seconds = duration_in(&words.free_text())?;
    use_amount(words);
    Some(Value::from(seconds))
}

/// A shift in minutes ("an hour later" -> 60, "30 minutes earlier" -> -30).
fn shift(words: &mut Words) -> Option<Value> {
    // The shift may come after other words ("push my 3pm *back an hour*").
    let free: Vec<usize> = (0..words.raw.len()).filter(|&i| !words.used[i]).collect();
    let minutes = (0..free.len()).find_map(|k| {
        let text: Vec<&str> = free[k..].iter().map(|&i| words.raw[i].as_str()).collect();
        shift_minutes_in(&text.join(" "))
    })?;
    use_amount(words);
    for i in 0..words.raw.len() {
        if matches!(
            words.norm[i].as_str(),
            "back" | "forward" | "later" | "earlier" | "ahead" | "by"
        ) {
            words.used[i] = true;
        }
    }
    Some(Value::from(minutes))
}

/// The first number said ("set volume to 30", "50 percent").
fn number(words: &mut Words) -> Option<Value> {
    let i = (0..words.raw.len())
        .find(|&i| !words.used[i] && words.norm[i].trim_end_matches('%').parse::<u64>().is_ok())?;
    let n: u64 = words.norm[i].trim_end_matches('%').parse().ok()?;
    words.used[i] = true;
    if words.norm.get(i + 1).is_some_and(|w| w == "percent") {
        words.used[i + 1] = true;
    }
    if i > 0 && matches!(words.norm[i - 1].as_str(), "to" | "at") {
        words.used[i - 1] = true;
    }
    Some(Value::from(n))
}

/// One of the parameter's listed values, if the user said it.
fn choice(words: &mut Words, property: &Value) -> Option<Value> {
    let options = property["enum"].as_array()?;
    for option in options.iter().filter_map(Value::as_str) {
        let wanted: Vec<String> = option.split(['_', ' ']).map(str::to_lowercase).collect();
        let n = wanted.len();
        let found = (0..words.raw.len().saturating_sub(n - 1)).find(|&i| {
            (0..n).all(|k| !words.used[i + k] && same_word(&words.norm[i + k], &wanted[k]))
        });
        if let Some(i) = found {
            words.use_range(i..i + n);
            return Some(Value::String(option.to_owned()));
        }
    }
    None
}

/// "in chicago", "for paris": the words after the last place preposition.
fn place(words: &mut Words) -> Option<Value> {
    for run in words.free_runs().into_iter().rev() {
        let Some(at) = run
            .clone()
            .rev()
            .find(|&i| PLACE_WORDS.contains(&words.norm[i].as_str()))
        else {
            continue;
        };
        // "tokyo right now", "paris today": the place ends before the time.
        let mut end = run.end;
        while end > at + 1 && {
            let w = words.norm[end - 1].as_str();
            TRAILING_FILLER.contains(&w)
                || matches!(
                    w,
                    "now"
                        | "right"
                        | "currently"
                        | "outside"
                        | "there"
                        | "weekend"
                        | "week"
                        | "this"
                        | "next"
                        | "later"
                )
                || normalize_when(w).is_some()
        } {
            end -= 1;
        }
        // "for" is more often a purpose than a place ("for my run", "for
        // track practice tomorrow what should i wear"): only "weather for
        // seattle", at the end, with no "my" or "the".
        let only_times_after = words.norm[run.end..].iter().all(|w| {
            TRAILING_FILLER.contains(&w.as_str())
                || matches!(w.as_str(), "now" | "right" | "at" | "on" | "this" | "next")
                || normalize_when(w).is_some()
                || crate::tools::fast_router::parse_clock(w).is_some()
        });
        let purpose = words.norm[at] == "for"
            && (!only_times_after
                || matches!(
                    words.norm[at + 1].as_str(),
                    "my" | "the"
                        | "a"
                        | "an"
                        | "our"
                        | "your"
                        | "his"
                        | "her"
                        | "their"
                        | "this"
                        | "that"
                ));
        if end > at + 1 && !purpose {
            let value = words.join(at + 1..end);
            words.use_range(at..run.end);
            return Some(Value::String(value));
        }
    }
    None
}

/// What's left of the request once the way of asking is removed: one text
/// for each of `count` text parameters. Two texts are split at " to "/" as "
/// ("rename the standup *to* team sync").
fn leftover_text(words: &Words, phrasing: &Phrasing, count: usize) -> Vec<String> {
    // "take a note: buy batteries": a short lead-in before a colon.
    let colon = (0..words.raw.len().min(5)).find(|&i| !words.used[i] && words.colon[i]);
    let mut best: Option<Vec<usize>> = None;
    for run in words.free_runs() {
        let run = match colon {
            Some(c) if run.contains(&c) => c + 1..run.end,
            _ => run,
        };
        let kept = trim_run(words, phrasing, run);
        if kept.len() > best.as_ref().map_or(0, Vec::len) {
            best = Some(kept);
        }
    }
    let Some(kept) = best else {
        return Vec::new();
    };
    let text = |idx: &[usize]| {
        idx.iter()
            .map(|&i| words.raw[i].as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };
    if count >= 2
        && let Some(split) = kept
            .iter()
            .rposition(|&i| matches!(words.norm[i].as_str(), "to" | "as" | "into"))
            .filter(|&p| p > 0 && p + 1 < kept.len())
    {
        let first = trim_indices(words, phrasing, &kept[..split]);
        let second = trim_indices(words, phrasing, &kept[split + 1..]);
        return [first, second]
            .into_iter()
            .filter(|t| !t.is_empty())
            .map(|t| text(&t))
            .collect();
    }
    vec![text(&kept)]
}

/// The run of word indices without the way of asking at either end.
fn trim_run(words: &Words, phrasing: &Phrasing, run: std::ops::Range<usize>) -> Vec<usize> {
    let idx: Vec<usize> = run.collect();
    trim_indices(words, phrasing, &idx)
}

fn trim_indices(words: &Words, phrasing: &Phrasing, idx: &[usize]) -> Vec<usize> {
    let mut idx = idx.to_vec();
    loop {
        let before = idx.len();
        // The way of asking first, as the examples have it ("i want to
        // listen to"), then filler and the tool's name.
        if !idx.is_empty() {
            let norm: Vec<String> = idx.iter().map(|&i| words.norm[i].clone()).collect();
            let drop = phrasing.opening(&norm);
            idx.drain(..drop);
        }
        while idx.first().is_some_and(|&i| {
            LEADING_FILLER.contains(&words.norm[i].as_str())
                || (idx.len() > 1 && phrasing.names_tool(&words.norm[i]))
        }) {
            idx.remove(0);
        }
        while idx.last().is_some_and(|&i| {
            TRAILING_FILLER.contains(&words.norm[i].as_str())
                || (idx.len() > 1 && phrasing.names_tool(&words.norm[i]))
                || words.norm[i] == "done"
        }) {
            idx.pop();
        }
        if idx.len() == before {
            return idx;
        }
    }
}

/// Drops optional arguments that should come from the user's words but
/// don't (a city the model added to "do i need a jacket"): the tool then
/// uses its default rather than something the user never said. Required ones
/// stay, for [`check_args`] to judge.
pub fn drop_unsaid(tool: &dyn Tool, mut args: Value, query: &str) -> Value {
    let manifest = manifest::for_tool(tool);
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let required: Vec<String> = manifest
        .params_for(action.as_deref())
        .iter()
        .filter(|(_, required)| *required)
        .map(|(name, _)| (*name).to_owned())
        .collect();
    let query = query.to_lowercase();
    let unsaid: Vec<String> = manifest
        .kinds
        .iter()
        .filter(|(name, kind)| {
            matches!(
                kind,
                ParamKind::Query
                    | ParamKind::Song
                    | ParamKind::Place
                    | ParamKind::Person
                    | ParamKind::App
            ) && !required.contains(name)
        })
        .filter_map(|(name, _)| {
            let value = args.get(name.as_str())?.as_str()?.to_lowercase();
            let said = value
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| w.len() >= 3)
                .any(|w| query.contains(w));
            (!value.trim().is_empty() && !said).then(|| name.clone())
        })
        .collect();
    if let Some(obj) = args.as_object_mut() {
        for name in unsaid {
            obj.remove(&name);
        }
    }
    args
}

/// Checks a call's arguments by their kinds, for tools without hand-written
/// checks: the action is one the schema lists; required parameters for it are
/// given; titles, search words, places, songs, names, and apps come from
/// `query` (the user's words); dates parse; listed choices are listed; numbers
/// are numbers. `None` when the tool's manifest declares no kinds or
/// parameters, so there's nothing to check by.
pub fn check_args(tool: &dyn Tool, args: &Value, query: &str) -> Option<bool> {
    use crate::tools::productivity::parse_datetime_input;
    let manifest = manifest::for_tool(tool);
    if manifest.kinds.is_empty() && manifest.params.is_empty() {
        return None;
    }
    let schema = tool.schema().parameters();
    let text = |k: &str| {
        args.get(k)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|v| !v.is_empty())
    };
    let action = text("action");
    if let Some(listed) = schema["properties"]["action"]["enum"].as_array()
        && !listed.iter().any(|a| a.as_str() == action)
    {
        return Some(false);
    }
    let given = |k: &str| args.get(k).is_some_and(|v| !v.is_null() && v != "");
    if manifest
        .params_for(action)
        .iter()
        .any(|(name, required)| *required && !given(name))
    {
        return Some(false);
    }
    let query = query.to_lowercase();
    let from_user = |value: &str| {
        value
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 3)
            .any(|w| query.contains(w))
    };
    for (name, kind) in &manifest.kinds {
        if !given(name) {
            continue;
        }
        let value = &args[name.as_str()];
        let ok = match kind {
            ParamKind::FreeText
            | ParamKind::Query
            | ParamKind::Song
            | ParamKind::Place
            | ParamKind::Person
            | ParamKind::App => text(name).is_some_and(from_user),
            ParamKind::Datetime | ParamKind::Date => text(name)
                .is_some_and(|v| parse_datetime_input(v).is_ok() || normalize_when(v).is_some()),
            ParamKind::Enum => match schema["properties"][name.as_str()]["enum"].as_array() {
                Some(listed) => listed.contains(value),
                None => true,
            },
            ParamKind::Number | ParamKind::Duration => {
                value.is_number()
                    || value
                        .as_str()
                        .is_some_and(|v| v.trim().parse::<f64>().is_ok())
            }
            ParamKind::Expression | ParamKind::CalendarName | ParamKind::Id => true,
        };
        if !ok {
            return Some(false);
        }
    }
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BoxFuture,
        tools::{ToolOutput, ToolSchema},
    };
    use serde_json::json;

    struct Stub(&'static str, ToolSchema);
    impl Tool for Stub {
        fn id(&self) -> &str {
            self.0
        }
        fn schema(&self) -> &ToolSchema {
            &self.1
        }
        fn execute(&self, _: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
            Box::pin(async { Ok(ToolOutput::Direct(String::new())) })
        }
    }

    fn stub(id: &'static str, description: &str, properties: Value) -> Stub {
        Stub(
            id,
            ToolSchema::new(
                id,
                description,
                json!({ "type": "object", "properties": properties }),
            ),
        )
    }

    #[test]
    fn fills_reminders_by_kind() {
        let tool = stub(
            "reminders",
            "Create or complete reminders.",
            json!({ "action": {}, "title": {}, "due": {} }),
        );
        let f = fill(&tool, Some("create"), "remind me tomorrow to buy milk");
        assert_eq!(f.args["title"], "buy milk");
        assert_eq!(f.args["due"], "tomorrow");
        assert!(f.missing.is_empty());
        let f = fill(&tool, Some("complete"), "mark buy milk as done");
        assert_eq!(f.args["title"], "buy milk");
    }

    #[test]
    fn fills_numbers_places_and_choices() {
        let volume = stub(
            "volume",
            "Change the volume.",
            json!({ "action": {}, "level": {} }),
        );
        assert_eq!(
            fill(&volume, Some("set"), "set volume to 50 percent").args["level"],
            50
        );
        let weather = stub("weather", "Get the weather.", json!({ "location": {} }));
        assert_eq!(
            fill(&weather, None, "what's it like in tokyo right now").args["location"],
            "tokyo"
        );
        assert!(
            fill(&weather, None, "is it raining")
                .args
                .get("location")
                .is_none()
        );
        let timer = stub(
            "timer",
            "Timers.",
            json!({ "action": {}, "seconds": {}, "label": {} }),
        );
        assert_eq!(
            fill(&timer, Some("set"), "set a timer for 10 minutes").args["seconds"],
            600
        );
    }

    #[test]
    fn checks_a_new_tools_calls_by_kind() {
        use crate::tools::manifest::{Manifest, ParamKind};
        let manifest = Manifest {
            kinds: [
                ("song".to_owned(), ParamKind::Song),
                ("when".to_owned(), ParamKind::Datetime),
            ]
            .into(),
            params: [("".to_owned(), vec!["song!".to_owned(), "when".to_owned()])].into(),
            ..Manifest::default()
        };
        let tool = Stub(
            "karaoke",
            ToolSchema::new(
                "karaoke",
                "Queue a karaoke song.",
                json!({ "type": "object" }),
            )
            .with_manifest(manifest),
        );
        let ask = "queue bohemian rhapsody for 9pm";
        assert_eq!(
            check_args(
                &tool,
                &json!({ "song": "bohemian rhapsody", "when": "9pm" }),
                ask
            ),
            Some(true)
        );
        // A song the user didn't say, a time that isn't one, nothing required.
        assert_eq!(
            check_args(&tool, &json!({ "song": "yesterday" }), ask),
            Some(false)
        );
        assert_eq!(
            check_args(
                &tool,
                &json!({ "song": "rhapsody", "when": "soonish" }),
                ask
            ),
            Some(false)
        );
        assert_eq!(check_args(&tool, &json!({}), ask), Some(false));
        // Without a manifest there's nothing to check by.
        let bare = stub("bare", "Something.", json!({}));
        assert_eq!(check_args(&bare, &json!({}), ask), None);
    }

    #[test]
    fn drops_optional_values_nobody_said() {
        let weather = stub("weather", "Get the weather.", json!({ "location": {} }));
        let args = drop_unsaid(
            &weather,
            json!({ "location": "ohio" }),
            "do i need a jacket",
        );
        assert_eq!(args, json!({}));
        let args = drop_unsaid(&weather, json!({ "location": "paris" }), "weather in paris");
        assert_eq!(args, json!({ "location": "paris" }));
    }

    #[test]
    fn says_what_is_missing() {
        let tool = stub(
            "calendar",
            "Calendar events.",
            json!({ "action": {}, "title": {}, "start": {}, "calendar": {} }),
        );
        let f = fill(&tool, Some("create"), "add a meeting");
        assert_eq!(f.missing, vec!["start".to_owned()]);
    }
}
