use std::sync::{Arc, RwLock};

/// Thread-safe, persistent background context that can be cheaply cloned
/// and updated concurrently from any task.
///
/// Uses [`std::sync::RwLock`] rather than an async mutex because reads are
/// frequent, short, and never held across `.await` points.
#[derive(Debug, Clone)]
pub struct Ambient {
    alias: String,
    data: Arc<RwLock<String>>,
}

impl Ambient {
    /// Creates a new ambient context entry with an identifying alias and initial value.
    pub fn new(alias: impl Into<String>, data: impl Into<String>) -> Self {
        Self {
            alias: alias.into(),
            data: Arc::new(RwLock::new(data.into())),
        }
    }

    /// Returns the unique alias for this ambient fact.
    pub fn alias(&self) -> &str {
        &self.alias
    }

    /// Reads the current value of this ambient fact.
    pub fn read(&self) -> String {
        self.data
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Replaces the stored value in place. Safe to call through a shared reference.
    pub fn refresh(&self, new_value: impl Into<String>) {
        let mut guard = self
            .data
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = new_value.into();
    }
}
