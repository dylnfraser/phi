//! Noticing lasting facts the user states in passing ("i live in denver",
//! "my sister's name is maya"), so Fern can offer to remember them without
//! being asked. Deliberately narrow: a wrong memory is worse than a missed
//! one, so only clear first-person statements about a known kind of personal
//! fact count, and passwords, money, and health details never do.

/// What Fern does with facts the user states in passing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Autosave {
    /// Offer to remember them ("want me to remember ...?").
    #[default]
    Ask,
    /// Save them, and say so.
    Quiet,
    /// Only remember what the user asks to.
    Off,
}

impl Autosave {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "ask" => Some(Self::Ask),
            "quiet" => Some(Self::Quiet),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::Quiet => "quiet",
            Self::Off => "off",
        }
    }
}

/// A fact the user stated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fact {
    /// The memory's name ("home city", "sister").
    pub key: String,
    pub value: String,
}

impl Fact {
    /// The fact as Fern would say it back: "your home city is denver".
    pub fn sentence(&self) -> String {
        format!("your {} is {}", self.key, self.value)
    }
}

/// Kinds of personal facts worth keeping, as said after "my".
const KEEPABLE: &[&str] = &[
    "name",
    "nickname",
    "birthday",
    "anniversary",
    "hometown",
    "home city",
    "home town",
    "address",
    "work",
    "job",
    "office",
    "school",
    "team",
    "gym",
    "doctor",
    "dentist",
    "therapist",
    "vet",
    "car",
    "bike",
    "sister",
    "brother",
    "mom",
    "mother",
    "dad",
    "father",
    "wife",
    "husband",
    "partner",
    "girlfriend",
    "boyfriend",
    "son",
    "daughter",
    "kids",
    "dog",
    "cat",
    "pet",
    "boss",
    "manager",
    "roommate",
    "best friend",
    "landlord",
    "coffee order",
    "usual",
    "shoe size",
    "size",
    "locker",
    "locker number",
    "timezone",
    "time zone",
    "diet",
    "pronouns",
    "major",
    "zodiac sign",
];

/// Words that make a statement off limits for saving on its own.
const SENSITIVE: &[&str] = &[
    "password",
    "passcode",
    "pin",
    "ssn",
    "social security",
    "credit card",
    "card number",
    "bank",
    "account number",
    "routing",
    "salary",
    "income",
    "debt",
    "loan",
    "diagnos",
    "medication",
    "medicine",
    "prescription",
    "allerg",
    "disease",
    "illness",
    "pregnan",
    "therapy",
    "depress",
    "anxiety",
    "symptom",
    "hiv",
    "cancer",
    "surgery",
    "secret",
];

/// Words that start a question or a request rather than a statement.
const NOT_STATEMENTS: &[&str] = &[
    "what", "where", "who", "when", "why", "how", "is", "are", "do", "does", "did", "can", "could",
    "would", "should", "will", "remind", "tell", "set", "add", "play", "open",
];

fn clean(text: &str) -> String {
    let mut t = text.trim().to_lowercase().replace(['’', '‘'], "'");
    for lead in [
        "oh ",
        "btw ",
        "by the way ",
        "fyi ",
        "just so you know ",
        "also ",
        "so ",
        "and ",
        "well ",
        "ok ",
        "okay ",
        "actually ",
    ] {
        if let Some(rest) = t.strip_prefix(lead) {
            t = rest.to_owned();
        }
    }
    t.trim_end_matches(['.', '!', ' ']).trim().to_owned()
}

/// A value as said: a few words, nothing that hedges or negates.
fn plain_value(value: &str) -> Option<String> {
    // Up to the end of the clause: "denver, what's the weather" -> "denver".
    let mut value = value
        .split([',', '.', ';', '!', '?'])
        .next()
        .unwrap_or(value);
    for joiner in [" and ", " but ", " so ", " because ", " which ", " who "] {
        value = value.split(joiner).next().unwrap_or(value);
    }
    // "alex update it": the ask isn't part of the value.
    for ask in SAVE_ASKS {
        value = value.split(&format!(" {ask}")).next().unwrap_or(value);
    }
    let value = value.trim().trim_matches(['"', '\'']).trim();
    // A passing state, not a lasting fact: "running late", "sick", "here".
    const PASSING: &[&str] = &[
        "late", "sick", "busy", "out", "away", "here", "on", "off", "down", "up", "dead", "broken",
        "tired", "fine", "ok", "okay", "great", "annoying", "back", "gone", "home", "ready",
    ];
    let first = value.split_whitespace().next().unwrap_or("");
    if first.ends_with("ing") || PASSING.contains(&first) {
        return None;
    }
    let words: Vec<&str> = value.split_whitespace().collect();
    if words.is_empty() || words.len() > 6 {
        return None;
    }
    let hedges = [
        "maybe", "probably", "not", "never", "kind of", "sort of", "i think",
    ];
    if hedges.iter().any(|h| value.contains(h)) {
        return None;
    }
    Some(value.to_owned())
}

/// Words that ask for a fact to be saved or changed, said around it ("my
/// name is alex, update it").
const SAVE_ASKS: &[&str] = &[
    "update it",
    "update that",
    "update this",
    "update my memory",
    "save it",
    "save that",
    "save this",
    "change it",
    "change that",
    "fix it",
    "fix that",
    "correct it",
    "correct that",
    "remember it",
    "remember that",
    "remember this",
    "please",
    "pls",
];

/// A fact the user plainly asks to have saved or changed: "my name is alex
/// update it", "update my name to alex", "change my home city to austin".
/// These are saved right away, not offered.
pub fn requested_fact(text: &str) -> Option<Fact> {
    if text.trim_end().ends_with('?') {
        return None;
    }
    let mut t = clean(text).replace(',', " ");
    t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    for lead in ["no ", "nope ", "actually "] {
        if let Some(rest) = t.strip_prefix(lead) {
            t = rest.to_owned();
        }
    }
    // "update my name to alex", "change my gym to crunch".
    for verb in ["update ", "change ", "set ", "fix ", "correct "] {
        if let Some((subject, value)) = t
            .strip_prefix(verb)
            .and_then(|r| r.strip_prefix("my "))
            .and_then(|r| r.split_once(" to "))
        {
            let subject = subject.trim();
            let keepable = KEEPABLE.contains(&subject) || subject.starts_with("favorite ");
            if keepable && !SENSITIVE.iter().any(|w| t.contains(w)) {
                return plain_value(value).map(|value| Fact {
                    key: subject.to_owned(),
                    value,
                });
            }
            return None;
        }
    }
    // A statement with an ask before or after it.
    let mut asked = false;
    loop {
        let before = t.len();
        for ask in SAVE_ASKS {
            if let Some(rest) = t.strip_suffix(ask) {
                t = rest.trim().to_owned();
            }
            if let Some(rest) = t.strip_prefix(&format!("{ask} ")) {
                t = rest.trim().to_owned();
            }
        }
        if t.len() == before {
            break;
        }
        asked = true;
    }
    let t = t.strip_prefix("that ").unwrap_or(&t);
    if !asked {
        return None;
    }
    stated_fact(t)
}

/// A correction of `said`, a value Fern just said back: "alex" (or "no,
/// it's alex") after "your name is alxe". Only a close respelling counts,
/// so an unrelated short reply isn't taken as one.
pub fn corrected_value(text: &str, said: &str) -> Option<String> {
    let mut t = clean(text).replace(',', " ");
    t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    for lead in [
        "no ",
        "nope ",
        "actually ",
        "it's ",
        "its ",
        "it is ",
        "spelled ",
    ] {
        if let Some(rest) = t.strip_prefix(lead) {
            t = rest.to_owned();
        }
    }
    let said = said.trim().to_lowercase();
    let words = t.split_whitespace().count();
    if t.len() < 2 || words == 0 || words > said.split_whitespace().count() + 1 || t == said {
        return None;
    }
    if !t
        .chars()
        .all(|c| c.is_alphanumeric() || c == ' ' || c == '-' || c == '\'')
    {
        return None;
    }
    let distance = crate::tools::fast_router::edit_distance(&t, &said);
    let allowed = (said.chars().count() / 3).clamp(1, 3);
    (distance <= allowed).then_some(t)
}

/// The memory a plain question asks for ("what's my name", "who is my
/// dentist", "when's my mom's birthday again"), with what it's called in the
/// answer: `(key, how it's said)`. Only the memory whose name matches the
/// question (every word of it, or one key holding them all); `keys` are the
/// saved memories' names.
pub fn asked_memory(text: &str, keys: &[String]) -> Option<(String, String)> {
    let t = clean(text);
    let t = t.trim_end_matches('?').trim();
    let subject = [
        "what's my ",
        "whats my ",
        "what is my ",
        "what was my ",
        "who's my ",
        "who is my ",
        "when's my ",
        "when is my ",
        "remind me what my ",
        "do you know my ",
        "do you remember my ",
        "tell me my ",
    ]
    .iter()
    .find_map(|lead| t.strip_prefix(lead))?;
    let subject = subject
        .trim_end_matches(" again")
        .trim_end_matches(" is")
        .trim_end_matches(" called")
        .trim();
    let subject = subject.strip_suffix("'s name").unwrap_or(subject).trim();
    if subject.is_empty() || subject.split_whitespace().count() > 4 {
        return None;
    }
    let words = |s: &str| -> Vec<String> {
        s.to_lowercase()
            .replace(['_', '-'], " ")
            .replace("'s", "")
            .split_whitespace()
            .filter(|w| *w != "my")
            .map(str::to_owned)
            .collect()
    };
    let wanted = words(subject);
    if let Some(key) = keys.iter().find(|k| words(k) == wanted) {
        return Some((key.clone(), subject.to_owned()));
    }
    let holding: Vec<&String> = keys
        .iter()
        .filter(|k| {
            let have = words(k);
            wanted.iter().all(|w| have.contains(w))
        })
        .collect();
    match holding.as_slice() {
        [key] => Some(((*key).clone(), words(key).join(" "))),
        _ => None,
    }
}

/// The fact `text` states, if it plainly states one worth keeping.
pub fn stated_fact(text: &str) -> Option<Fact> {
    if text.trim_end().ends_with('?') {
        return None;
    }
    let t = clean(text);
    let words: Vec<&str> = t.split_whitespace().collect();
    if words.is_empty() || words.len() > 14 {
        return None;
    }
    if NOT_STATEMENTS.contains(&words[0])
        || SENSITIVE.iter().any(|s| t.contains(s))
        || [
            " if ", "would ", "might ", "remember", "forget", "n't ", " not ",
        ]
        .iter()
        .any(|w| t.contains(w))
    {
        return None;
    }
    let fact = |key: &str, value: &str| {
        plain_value(value).map(|value| Fact {
            key: key.to_owned(),
            value,
        })
    };
    for (lead, key) in [
        ("i live in ", "home city"),
        ("i just moved to ", "home city"),
        ("i moved to ", "home city"),
        ("i work at ", "work"),
        ("i work for ", "work"),
        ("call me ", "name"),
        ("my name is ", "name"),
    ] {
        if let Some(rest) = t.strip_prefix(lead) {
            // "call me back later" isn't a name.
            if key == "name"
                && rest.split_whitespace().any(|w| {
                    matches!(
                        w,
                        "back"
                            | "later"
                            | "tomorrow"
                            | "tonight"
                            | "when"
                            | "after"
                            | "soon"
                            | "again"
                            | "in"
                            | "at"
                    )
                })
            {
                return None;
            }
            // "i live in denver now", "i work at acme as a designer".
            let rest = rest
                .trim_end_matches(" now")
                .split(" as ")
                .next()
                .unwrap_or(rest);
            return fact(key, rest);
        }
    }
    for diet in [
        "vegetarian",
        "vegan",
        "pescatarian",
        "gluten free",
        "kosher",
        "halal",
    ] {
        if t == format!("i'm {diet}") || t == format!("i am {diet}") || t == format!("im {diet}") {
            return fact("diet", diet);
        }
    }
    // "i have a dog named biscuit".
    if let Some(rest) = t
        .strip_prefix("i have a ")
        .or_else(|| t.strip_prefix("i have an "))
    {
        for joiner in [" named ", " called "] {
            if let Some((what, name)) = rest.split_once(joiner)
                && KEEPABLE.contains(&what.trim())
            {
                return fact(what.trim(), name);
            }
        }
    }
    // "my sister's name is maya", "my favorite band is boygenius".
    let rest = t.strip_prefix("my ")?;
    let (subject, value) = rest
        .split_once(" is ")
        .or_else(|| rest.split_once(" are "))?;
    let subject = subject.trim();
    let subject = subject.strip_suffix("'s name").unwrap_or(subject);
    let keepable = KEEPABLE.contains(&subject)
        || subject.starts_with("favorite ")
        || subject.starts_with("favourite ");
    if !keepable || subject.split_whitespace().count() > 3 {
        return None;
    }
    fact(subject, value)
}

/// A city the user says they're in right now ("it's freezing here in
/// denver", "back home in austin"): a strong hint about where home is.
pub fn place_hint(text: &str) -> Option<String> {
    if text.trim_end().ends_with('?') {
        return None;
    }
    let t = clean(text);
    for marker in ["here in ", "back home in ", "home in ", "at home in "] {
        if let Some(at) = t.find(marker) {
            let rest = &t[at + marker.len()..];
            // The city: up to two words, before any trailing clause.
            let city: Vec<&str> = rest
                .split([',', '.', '!'])
                .next()
                .unwrap_or("")
                .split_whitespace()
                .take_while(|w| {
                    !matches!(
                        *w,
                        "and" | "but" | "today" | "tonight" | "now" | "right" | "is" | "it"
                    )
                })
                .take(2)
                .collect();
            if !city.is_empty() && !city.iter().any(|w| ["the", "a", "my", "this"].contains(w)) {
                return Some(city.join(" "));
            }
        }
    }
    None
}

/// Evidence, gathered over time, for facts that are rarely said outright
/// (which city is home): candidates with a score, kept next to the memory
/// file. Nothing here is a memory until the user confirms it.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Hints {
    /// Fact name -> candidate value -> evidence.
    #[serde(default)]
    facts: std::collections::BTreeMap<String, std::collections::BTreeMap<String, Evidence>>,
}

#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
struct Evidence {
    score: u32,
    /// Days a weak hint already counted on (each counts once a day).
    #[serde(default)]
    days: Vec<String>,
}

/// Evidence needed before Fern asks about a candidate.
pub const HINT_THRESHOLD: u32 = 4;
/// A clear hint ("here in denver") and a weak one (a weather lookup).
pub const STRONG_HINT: u32 = 3;
/// Evidence for a different city than the saved home one before asking
/// about a move (twice a first guess: a trip shouldn't do it).
pub const MOVE_THRESHOLD: u32 = HINT_THRESHOLD * 2;
pub const WEAK_HINT: u32 = 1;

impl Hints {
    pub fn load(path: &std::path::Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &std::path::Path) {
        let _ = std::fs::write(path, serde_json::to_string(self).unwrap_or_default());
    }

    /// Adds `strength` to `value` as a candidate for `key` (weak hints once a
    /// day). Returns the candidate if it now has enough evidence to ask about.
    pub fn add(&mut self, key: &str, value: &str, strength: u32, day: &str) -> Option<String> {
        self.add_until(key, value, strength, day, HINT_THRESHOLD)
    }

    /// [`Self::add`], asking once the evidence reaches `threshold` (a move
    /// away from a saved home city needs more than a first guess).
    pub fn add_until(
        &mut self,
        key: &str,
        value: &str,
        strength: u32,
        day: &str,
        threshold: u32,
    ) -> Option<String> {
        let value = value.trim().to_lowercase();
        if value.is_empty() {
            return None;
        }
        let e = self
            .facts
            .entry(key.to_owned())
            .or_default()
            .entry(value.clone())
            .or_default();
        if strength < STRONG_HINT {
            if e.days.iter().any(|d| d == day) {
                return None;
            }
            e.days.push(day.to_owned());
            if e.days.len() > 30 {
                e.days.remove(0);
            }
        }
        e.score = e.score.saturating_add(strength);
        (e.score >= threshold).then_some(value)
    }

    /// Forgets the evidence for `key` (once it's settled either way).
    pub fn clear(&mut self, key: &str) {
        self.facts.remove(key);
    }
}

/// Whether `text` says yes to an offer ("yes", "sure", "go ahead").
pub fn says_yes(text: &str) -> bool {
    let t = clean(text);
    let t = t.trim_end_matches([' ', '!', '.']);
    [
        "yes",
        "y",
        "yeah",
        "yep",
        "yup",
        "sure",
        "ok",
        "okay",
        "please",
        "yes please",
        "please do",
        "go ahead",
        "do it",
        "sounds good",
        "sure thing",
        "of course",
        "definitely",
    ]
    .contains(&t)
}

/// Whether `text` turns an offer down ("no", "nah", "don't").
pub fn says_no(text: &str) -> bool {
    let t = clean(text);
    let t = t.trim_end_matches([' ', '!', '.']);
    [
        "no",
        "n",
        "nope",
        "nah",
        "no thanks",
        "no thank you",
        "don't",
        "dont",
        "please don't",
        "no need",
        "not now",
        "skip it",
    ]
    .contains(&t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv(text: &str) -> Option<(String, String)> {
        stated_fact(text).map(|f| (f.key, f.value))
    }

    #[test]
    fn notices_plain_personal_facts() {
        let pair = |k: &str, v: &str| Some((k.to_owned(), v.to_owned()));
        assert_eq!(kv("i live in denver"), pair("home city", "denver"));
        assert_eq!(
            kv("btw I just moved to Austin!"),
            pair("home city", "austin")
        );
        assert_eq!(kv("my sister's name is maya"), pair("sister", "maya"));
        assert_eq!(
            kv("my favorite band is boygenius"),
            pair("favorite band", "boygenius")
        );
        assert_eq!(kv("i have a dog named biscuit"), pair("dog", "biscuit"));
        assert_eq!(kv("i work at acme as a designer"), pair("work", "acme"));
        assert_eq!(kv("i'm vegetarian"), pair("diet", "vegetarian"));
        assert_eq!(kv("my birthday is may 3"), pair("birthday", "may 3"));
        assert_eq!(
            kv("i live in denver, what's the weather"),
            pair("home city", "denver")
        );
    }

    #[test]
    fn leaves_everything_else_alone() {
        for text in [
            "where do i live?",
            "my phone is dead",
            "my head is killing me",
            "my password is hunter2",
            "i'm allergic to peanuts",
            "my bank is chase",
            "if i lived in paris i'd eat croissants",
            "remember that my sister is maya",
            "my sister isn't coming",
            "my day is going great",
            "i live in a constant state of panic and dread about everything right now honestly",
            "set my volume to 30",
            "my favorite thing is probably pizza",
            "call me back later",
            "my doctor is running late",
        ] {
            assert_eq!(kv(text), None, "{text}");
        }
    }

    #[test]
    fn hears_where_the_user_is() {
        assert_eq!(
            place_hint("it's freezing here in denver today").as_deref(),
            Some("denver")
        );
        assert_eq!(
            place_hint("back home in new york, finally").as_deref(),
            Some("new york")
        );
        assert_eq!(place_hint("is it cold here in denver?"), None);
        assert_eq!(place_hint("here in the office it's loud"), None);
        assert_eq!(place_hint("i'm in denver"), None);
    }

    #[test]
    fn hints_add_up_before_asking() {
        let mut hints = Hints::default();
        // Weak hints count once a day.
        assert_eq!(
            hints.add("home city", "Denver", WEAK_HINT, "2026-12-14"),
            None
        );
        assert_eq!(
            hints.add("home city", "denver", WEAK_HINT, "2026-12-14"),
            None
        );
        assert_eq!(
            hints.add("home city", "denver", WEAK_HINT, "2026-12-15"),
            None
        );
        // A clear one tips it over.
        assert_eq!(
            hints
                .add("home city", "denver", STRONG_HINT, "2026-12-15")
                .as_deref(),
            Some("denver")
        );
        hints.clear("home city");
        assert_eq!(
            hints.add("home city", "denver", WEAK_HINT, "2026-12-16"),
            None
        );
    }

    #[test]
    fn hears_yes_and_no() {
        assert!(says_yes("yes please"));
        assert!(says_yes("Sure!"));
        assert!(!says_yes("yes but also set a timer"));
        assert!(says_no("nah"));
        assert!(says_no("no thanks."));
        assert!(!says_no("no, it's denver"));
    }
}
