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
        }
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
