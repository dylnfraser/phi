use std::{
    future::Future,
    sync::RwLock,
    time::{Duration, Instant},
};

use crate::BoxFuture;

/// Asynchronous provider of ephemeral, live context (e.g., current time,
/// active window, battery state, clipboard).
pub trait ContextProvider: Send + Sync {
    /// Short identifier for this context field (e.g. `"time"`).
    fn alias(&self) -> &str;

    /// Fetches the current value for this provider.
    fn fetch(&self) -> BoxFuture<'_, String>;

    /// Whether this context is worth sending for `query`. Defaults to always;
    /// see [`Dynamic::with_keywords`] for keyword-gated providers.
    fn is_relevant(&self, _query: &str) -> bool {
        true
    }
}

enum ProviderKind {
    Sync(Box<dyn Fn() -> String + Send + Sync>),
    Async(Box<dyn Fn() -> BoxFuture<'static, String> + Send + Sync>),
}

/// Closure-backed [`ContextProvider`] supporting both synchronous and
/// asynchronous evaluators, with optional TTL caching to avoid redundant work
/// for slowly changing system state.
pub struct Dynamic {
    alias: String,
    kind: ProviderKind,
    ttl: Option<Duration>,
    cache: RwLock<Option<(Instant, String)>>,
    keywords: Option<Vec<String>>,
}

impl Dynamic {
    /// Creates a synchronous dynamic context provider.
    pub fn new<F>(alias: impl Into<String>, func: F) -> Self
    where
        F: Fn() -> String + Send + Sync + 'static,
    {
        Self {
            alias: alias.into(),
            kind: ProviderKind::Sync(Box::new(func)),
            ttl: None,
            cache: RwLock::new(None),
            keywords: None,
        }
    }

    /// Creates an asynchronous dynamic context provider.
    pub fn new_async<F, Fut>(alias: impl Into<String>, func: F) -> Self
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = String> + Send + 'static,
    {
        Self {
            alias: alias.into(),
            kind: ProviderKind::Async(Box::new(move || Box::pin(func()))),
            ttl: None,
            cache: RwLock::new(None),
            keywords: None,
        }
    }

    /// Only includes this context when the user's message mentions one of
    /// `keywords` (case-insensitive), so e.g. battery level isn't sent with
    /// every turn and the model doesn't bring it up unprompted.
    pub fn with_keywords<I, S>(mut self, keywords: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.keywords = Some(
            keywords
                .into_iter()
                .map(|k| k.into().to_lowercase())
                .collect(),
        );
        self
    }

    /// Caches fetched values for `ttl` before invoking the underlying provider again.
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }

    fn read_cached(&self) -> Option<String> {
        let ttl = self.ttl?;
        let guard = self
            .cache
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (ts, value) = guard.as_ref()?;
        if ts.elapsed() < ttl {
            Some(value.clone())
        } else {
            None
        }
    }

    fn write_cache(&self, value: &str) {
        if self.ttl.is_some() {
            let mut guard = self
                .cache
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = Some((Instant::now(), value.to_owned()));
        }
    }
}

impl ContextProvider for Dynamic {
    fn alias(&self) -> &str {
        &self.alias
    }

    fn is_relevant(&self, query: &str) -> bool {
        match &self.keywords {
            None => true,
            Some(words) => {
                // Whole-word match ("app" must not fire on "happen").
                let normalized: String = query
                    .to_lowercase()
                    .split(|c: char| !(c.is_alphanumeric() || c == '-'))
                    .filter(|w| !w.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                let padded = format!(" {normalized} ");
                words.iter().any(|w| padded.contains(&format!(" {w} ")))
            }
        }
    }

    fn fetch(&self) -> BoxFuture<'_, String> {
        Box::pin(async move {
            if let Some(cached) = self.read_cached() {
                return cached;
            }

            let raw = match &self.kind {
                ProviderKind::Sync(f) => f(),
                ProviderKind::Async(f) => f().await,
            };

            self.write_cache(&raw);
            raw
        })
    }
}
