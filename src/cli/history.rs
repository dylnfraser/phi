//! Input history shared by the full-screen UI and the plain REPL: one JSON
//! string per line in `input_history.jsonl`, next to the memory file.

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use crate::FernConfig;

/// Entries kept between sessions.
pub const HISTORY_LIMIT: usize = 1000;

/// Where input history is saved for `config`.
pub fn history_path(config: &FernConfig) -> PathBuf {
    config.memory_path.with_file_name("input_history.jsonl")
}

/// The most recent [`HISTORY_LIMIT`] entries, oldest first. A file that has
/// grown well past the limit is rewritten with just those.
pub fn load(path: &Path) -> Vec<String> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let entries: Vec<String> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<String>(l).ok())
        .collect();
    let skip = entries.len().saturating_sub(HISTORY_LIMIT);
    let kept = entries[skip..].to_vec();
    if skip > HISTORY_LIMIT {
        let text: String = kept
            .iter()
            .filter_map(|e| serde_json::to_string(e).ok())
            .map(|l| l + "\n")
            .collect();
        let _ = fs::write(path, text);
    }
    kept
}

/// Appends one entry (errors are ignored: history is a convenience).
pub fn append(path: &Path, entry: &str) {
    let Ok(line) = serde_json::to_string(entry) else {
        return;
    };
    if let Some(dir) = path.parent() {
        let _ = fs::create_dir_all(dir);
    }
    if let Ok(mut file) = fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{line}");
    }
}
