//! Examples learned from use (opt-in, `learn_from_log`): requests the tool
//! model had to work out, and that went through, become examples for that
//! tool, so the same wording is found by meaning (and may run without the
//! LLM) next time. A request undone right away becomes a counter-example
//! instead. Kept locally next to the memory file; read at startup.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// The most examples kept (oldest dropped first).
const MAX_LEARNED: usize = 500;

/// A request and the call it led to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LearnedExample {
    pub tool: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
}

/// Examples and counter-examples learned from use.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Learned {
    #[serde(default)]
    pub examples: Vec<LearnedExample>,
    /// Requests that turned out not to be for the tool (undone right away).
    #[serde(default)]
    pub counters: Vec<LearnedExample>,
}

impl Learned {
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) {
        let _ = std::fs::write(path, serde_json::to_string_pretty(self).unwrap_or_default());
    }

    /// Adds `example` (once; a later counter-example for it is dropped).
    pub fn add(&mut self, example: LearnedExample) {
        let same = |e: &LearnedExample| {
            e.tool == example.tool && e.text.eq_ignore_ascii_case(&example.text)
        };
        self.counters.retain(|e| !same(e));
        if !self.examples.iter().any(same) {
            self.examples.push(example);
        }
        if self.examples.len() > MAX_LEARNED {
            self.examples.remove(0);
        }
    }

    /// Turns `example` into a counter-example (it was undone right away).
    pub fn unlearn(&mut self, example: &LearnedExample) {
        let same = |e: &LearnedExample| {
            e.tool == example.tool && e.text.eq_ignore_ascii_case(&example.text)
        };
        self.examples.retain(|e| !same(e));
        if !self.counters.iter().any(same) {
            self.counters.push(example.clone());
        }
        if self.counters.len() > MAX_LEARNED {
            self.counters.remove(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ex(text: &str) -> LearnedExample {
        LearnedExample {
            tool: "volume".into(),
            text: text.into(),
            action: Some("down".into()),
        }
    }

    #[test]
    fn learns_and_unlearns() {
        let mut learned = Learned::default();
        learned.add(ex("dial it back"));
        learned.add(ex("Dial it back"));
        assert_eq!(learned.examples.len(), 1);
        learned.unlearn(&ex("dial it back"));
        assert!(learned.examples.is_empty());
        assert_eq!(learned.counters.len(), 1);
        // Learned again later: the counter-example goes.
        learned.add(ex("dial it back"));
        assert_eq!(learned.examples.len(), 1);
        assert!(learned.counters.is_empty());
    }
}
