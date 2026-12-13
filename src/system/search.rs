//! Portable file search: a bounded breadth-first walk of the home directory.

use std::{
    collections::VecDeque,
    env, fs,
    path::{Path, PathBuf},
};

use super::SysResult;

/// Maximum directory depth below home.
const MAX_DEPTH: usize = 6;
/// Maximum directory entries inspected before giving up.
const MAX_ENTRIES: usize = 200_000;
/// Directory names never descended into.
const SKIP_DIRS: &[&str] = &[
    "node_modules",
    "target",
    "Library",
    "AppData",
    "__pycache__",
    "venv",
    ".venv",
];

/// Returns the user's home directory (`HOME` or `USERPROFILE`).
pub fn home_dir() -> Option<PathBuf> {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

/// Finds up to `limit` files under home whose name contains `query` (case-insensitive).
pub async fn walk_home(query: String, limit: usize) -> SysResult<Vec<PathBuf>> {
    let root = home_dir().ok_or("could not determine the home directory")?;
    tokio::task::spawn_blocking(move || Ok(walk(&root, &query, limit)))
        .await
        .map_err(|e| format!("file search failed: {e}"))?
}

/// Synchronous walk used by [`walk_home`]; exposed for tests.
pub fn walk(root: &Path, query: &str, limit: usize) -> Vec<PathBuf> {
    let needle = query.to_lowercase();
    let mut found = Vec::new();
    let mut queue = VecDeque::from([(root.to_path_buf(), 0usize)]);
    let mut seen = 0usize;

    while let Some((dir, depth)) = queue.pop_front() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            seen += 1;
            if seen > MAX_ENTRIES {
                return found;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                if depth < MAX_DEPTH
                    && !name.starts_with('.')
                    && !SKIP_DIRS.contains(&name.as_str())
                {
                    queue.push_back((entry.path(), depth + 1));
                }
            } else if name.to_lowercase().contains(&needle) {
                found.push(entry.path());
                if found.len() >= limit {
                    return found;
                }
            }
        }
    }
    found
}
