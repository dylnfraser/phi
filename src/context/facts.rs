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
    let value = value.trim().trim_matches(['"', '\'', ',']).trim();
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
        ] {
            assert_eq!(kv(text), None, "{text}");
        }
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
