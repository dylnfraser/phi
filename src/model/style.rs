//! Reply style guards that small models don't reliably follow from the prompt
//! alone (emoji use).

/// When the assistant may use emoji.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmojiPolicy {
    /// Only when the user's own message contains an emoji.
    #[default]
    Mirror,
    /// Never: emoji are stripped from every reply.
    Never,
    /// Leave replies untouched.
    Allow,
}

impl EmojiPolicy {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mirror" | "" => Some(Self::Mirror),
            "never" | "off" | "none" | "false" => Some(Self::Never),
            "allow" | "on" | "true" => Some(Self::Allow),
            _ => None,
        }
    }

    /// Whether emoji should be stripped from the reply to `user_message`.
    pub fn strips_for(self, user_message: &str) -> bool {
        match self {
            Self::Allow => false,
            Self::Never => true,
            Self::Mirror => !user_message.chars().any(is_emoji),
        }
    }
}

/// Emoji and their joiners/modifiers (pictographs, dingbats, flags, variation
/// selectors, skin tones). Ordinary symbols like arrows and `°` are kept.
pub fn is_emoji(c: char) -> bool {
    matches!(
        c as u32,
        0x1F000..=0x1FAFF   // pictographs, emoticons, transport, flags, skin tones
            | 0x2600..=0x27BF // misc symbols & dingbats (☀ ✨ ✅)
            | 0x2B50..=0x2B55 // ⭐ ⭕
            | 0x231A..=0x231B | 0x23E9..=0x23FA // ⌚ ⏰ ⏳
            | 0xFE0F          // variation selector-16
            | 0x200D          // zero-width joiner
            | 0x20E3          // keycap
            | 0xE0020..=0xE007F // tag characters
    )
}

/// Removes emoji from streamed text. Spaces are held back until the next real
/// character arrives, so an emoji at the end of a chunk or reply doesn't leave a
/// dangling or doubled space behind.
#[derive(Debug, Default)]
pub struct EmojiStripper {
    pending_space: bool,
    started: bool,
}

impl EmojiStripper {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, chunk: &str) -> String {
        let mut out = String::with_capacity(chunk.len());
        for c in chunk.chars() {
            if is_emoji(c) {
                continue;
            }
            match c {
                ' ' => self.pending_space = self.started,
                '\n' => {
                    self.pending_space = false;
                    self.started = false;
                    out.push(c);
                }
                _ => {
                    if self.pending_space {
                        out.push(' ');
                        self.pending_space = false;
                    }
                    self.started = true;
                    out.push(c);
                }
            }
        }
        out
    }
}

/// Strips emoji from a complete reply.
pub fn strip_emoji(text: &str) -> String {
    let stripped = EmojiStripper::new().push(text);
    stripped
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        .trim_end()
        .to_owned()
}
