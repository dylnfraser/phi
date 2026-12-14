use std::{borrow::Cow, time::Duration};

use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{BoxFuture, error::FernError};

/// Conversation participant role compatible with OpenAI chat completions APIs.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

/// Owned conversation message stored in history.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

/// Borrowed-or-owned message view used to serialize requests without cloning history.
#[derive(Clone, Debug, Serialize)]
pub struct MessageRef<'a> {
    pub role: Role,
    pub content: Cow<'a, str>,
}

/// Configuration for [`OpenAiCompatBackend`].
#[derive(Clone, Debug)]
pub struct BackendConfig {
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
    /// Cap generated completion tokens to prevent slow rambling on low/mid-end hardware.
    pub max_tokens: Option<u32>,
    /// Explicitly instruct `llama-server` to reuse the KV cache prefix across turns.
    pub cache_prompt: bool,
    /// Optional backend-specific top-level fields (e.g. `reasoning_effort`, `chat_template_kwargs`).
    pub extra_body: Map<String, Value>,
    /// How long to keep retrying while the server answers `503` (e.g. llama-server's
    /// "Loading model") before giving up. Zero disables the retry.
    pub loading_wait: Duration,
}

impl BackendConfig {
    /// Creates a default local `llama-server` configuration targeting
    /// `http://localhost:9931/v1/chat/completions`, tuned for low/mid-end devices.
    pub fn local(model: impl Into<String>) -> Self {
        let mut extra_body = Map::new();
        extra_body.insert(
            "reasoning_effort".to_owned(),
            Value::String("none".to_owned()),
        );
        extra_body.insert(
            "chat_template_kwargs".to_owned(),
            serde_json::json!({ "enable_thinking": false }),
        );

        Self {
            endpoint: "http://localhost:9931/v1/chat/completions".to_owned(),
            model: model.into(),
            api_key: None,
            connect_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(60),
            max_tokens: Some(384),
            cache_prompt: true,
            extra_body,
            loading_wait: Duration::from_secs(120),
        }
    }

    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    pub fn with_timeouts(mut self, connect: Duration, request: Duration) -> Self {
        self.connect_timeout = connect;
        self.request_timeout = request;
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: Option<u32>) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Sets how long to wait for a server that is still loading its model.
    pub fn with_loading_wait(mut self, wait: Duration) -> Self {
        self.loading_wait = wait;
        self
    }

    pub fn with_cache_prompt(mut self, cache_prompt: bool) -> Self {
        self.cache_prompt = cache_prompt;
        self
    }

    pub fn with_extra_body(mut self, extra_body: Map<String, Value>) -> Self {
        self.extra_body = extra_body;
        self
    }
}

/// Abstraction over chat completion providers (local `llama-server`, remote APIs, or mocks).
pub trait LlmBackend: Send + Sync {
    /// Completes a chat request and returns the full assistant reply.
    fn complete<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
    ) -> BoxFuture<'a, Result<String, FernError>>;

    /// Streams token deltas via `on_delta` as they arrive and returns the full reply.
    ///
    /// Default implementation falls back to [`LlmBackend::complete`] and emits the
    /// complete text in one delta.
    fn complete_stream<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
        on_delta: &'a mut (dyn FnMut(&str) + Send),
    ) -> BoxFuture<'a, Result<String, FernError>> {
        Box::pin(async move {
            let full = self.complete(messages).await?;
            if !full.is_empty() {
                on_delta(&full);
            }
            Ok(full)
        })
    }

    /// Pre-warms the backend's KV cache with the static system prompt prefix.
    ///
    /// Default implementation is a no-op for backends that do not support prefix caching.
    fn warmup_prefix<'a>(
        &'a self,
        _system_prompt: &'a str,
    ) -> BoxFuture<'a, Result<(), FernError>> {
        Box::pin(async { Ok(()) })
    }
}

/// OpenAI-compatible HTTP chat completions backend.
///
/// Configured with `no_proxy()` for low-latency localhost connections, explicit
/// timeouts, HTTP status validation, `cache_prompt: true`, `max_tokens` capping,
/// zero-clone request serialization, typed deserialization, and native SSE streaming.
pub struct OpenAiCompatBackend {
    client: Client,
    config: BackendConfig,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [MessageRef<'a>],
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    stream: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    cache_prompt: bool,
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

#[derive(Deserialize)]
struct StreamChunk {
    choices: Vec<StreamChoice>,
}

#[derive(Deserialize)]
struct StreamChoice {
    delta: StreamDelta,
}

#[derive(Deserialize)]
struct StreamDelta {
    content: Option<String>,
}

/// Parsed Server-Sent Event payload from an OpenAI-compatible stream.
#[derive(Debug, PartialEq, Eq)]
pub enum SseEvent {
    Delta(String),
    Done,
}

/// Parses a single line from an SSE stream (`data: ...`).
pub fn parse_sse_data_line(line: &str) -> Option<SseEvent> {
    let trimmed = line.trim();
    let payload = trimmed.strip_prefix("data:")?.trim();
    if payload.is_empty() {
        return None;
    }
    if payload == "[DONE]" {
        return Some(SseEvent::Done);
    }

    let chunk: StreamChunk = serde_json::from_str(payload).ok()?;
    let content = chunk
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.delta.content)?;
    if content.is_empty() {
        None
    } else {
        Some(SseEvent::Delta(content))
    }
}

impl OpenAiCompatBackend {
    /// Builds a new backend from `config`.
    pub fn new(config: BackendConfig) -> Result<Self, FernError> {
        let mut builder = Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout);

        if config.endpoint.starts_with("http://localhost")
            || config.endpoint.starts_with("http://127.0.0.1")
        {
            builder = builder.no_proxy();
        }

        let client = builder.build()?;
        Ok(Self { client, config })
    }

    pub fn config(&self) -> &BackendConfig {
        &self.config
    }

    fn post_request<T: Serialize>(&self, payload: &T) -> reqwest::RequestBuilder {
        let mut request = self.client.post(&self.config.endpoint).json(payload);
        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }
        request
    }

    /// Sends `payload`, retrying `503 Service Unavailable` (model still loading)
    /// for up to `loading_wait` when `wait_for_load` is set. Non-success statuses
    /// become [`FernError::ApiStatus`].
    async fn send<T: Serialize>(
        &self,
        payload: &T,
        wait_for_load: bool,
    ) -> Result<reqwest::Response, FernError> {
        let deadline = tokio::time::Instant::now() + self.config.loading_wait;
        loop {
            let response = self.post_request(payload).send().await?;
            let status = response.status();
            if status.is_success() {
                return Ok(response);
            }
            if wait_for_load
                && status == reqwest::StatusCode::SERVICE_UNAVAILABLE
                && tokio::time::Instant::now() < deadline
            {
                tokio::time::sleep(LOADING_RETRY_INTERVAL).await;
                continue;
            }
            let body = response.text().await.unwrap_or_default();
            return Err(FernError::ApiStatus {
                status: status.as_u16(),
                body,
            });
        }
    }

    /// Streams one completion, returning the full text. Errors after the first
    /// delta are reported as [`FernError::StreamInterrupted`].
    async fn stream_once(
        &self,
        payload: &ChatRequest<'_>,
        on_delta: &mut (dyn FnMut(&str) + Send),
    ) -> Result<String, StreamFailure> {
        let mut response = self
            .send(payload, true)
            .await
            .map_err(StreamFailure::Fatal)?;

        let mut full = String::new();
        let mut buffer = String::new();
        let mut done = false;

        while !done {
            let chunk = match response.chunk().await {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break,
                Err(err) if full.is_empty() => return Err(StreamFailure::BeforeOutput(err)),
                Err(err) => {
                    return Err(StreamFailure::Fatal(FernError::StreamInterrupted(
                        err.to_string(),
                    )));
                }
            };
            buffer.push_str(&String::from_utf8_lossy(&chunk));

            while let Some(newline_pos) = buffer.find('\n') {
                let line = buffer[..newline_pos].to_owned();
                buffer.drain(..=newline_pos);

                match parse_sse_data_line(&line) {
                    Some(SseEvent::Delta(delta)) => {
                        on_delta(&delta);
                        full.push_str(&delta);
                    }
                    Some(SseEvent::Done) => {
                        done = true;
                        break;
                    }
                    None => {}
                }
            }
        }

        if !done
            && !buffer.is_empty()
            && let Some(SseEvent::Delta(delta)) = parse_sse_data_line(&buffer)
        {
            on_delta(&delta);
            full.push_str(&delta);
        }

        Ok(full)
    }
}

/// Polling interval while waiting for a server that is still loading its model.
const LOADING_RETRY_INTERVAL: Duration = Duration::from_millis(500);

enum StreamFailure {
    /// The stream broke before any text arrived, so the request can be retried.
    BeforeOutput(reqwest::Error),
    Fatal(FernError),
}

impl LlmBackend for OpenAiCompatBackend {
    fn complete<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
    ) -> BoxFuture<'a, Result<String, FernError>> {
        Box::pin(async move {
            let payload = ChatRequest {
                model: &self.config.model,
                messages,
                max_tokens: self.config.max_tokens,
                stream: false,
                cache_prompt: self.config.cache_prompt,
                extra: &self.config.extra_body,
            };

            let response = self.send(&payload, true).await?;
            let parsed: ChatResponse = response.json().await?;
            parsed
                .choices
                .into_iter()
                .next()
                .and_then(|choice| choice.message.content)
                .ok_or(FernError::EmptyResponse)
        })
    }

    fn complete_stream<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
        on_delta: &'a mut (dyn FnMut(&str) + Send),
    ) -> BoxFuture<'a, Result<String, FernError>> {
        Box::pin(async move {
            let payload = ChatRequest {
                model: &self.config.model,
                messages,
                max_tokens: self.config.max_tokens,
                stream: true,
                cache_prompt: self.config.cache_prompt,
                extra: &self.config.extra_body,
            };

            // One retry if the stream drops before any text (e.g. a server
            // that just finished loading resets the first connection).
            match self.stream_once(&payload, on_delta).await {
                Ok(full) => Ok(full),
                Err(StreamFailure::BeforeOutput(_)) => {
                    match self.stream_once(&payload, on_delta).await {
                        Ok(full) => Ok(full),
                        Err(StreamFailure::BeforeOutput(err)) => {
                            Err(FernError::StreamInterrupted(err.to_string()))
                        }
                        Err(StreamFailure::Fatal(err)) => Err(err),
                    }
                }
                Err(StreamFailure::Fatal(err)) => Err(err),
            }
        })
    }

    fn warmup_prefix<'a>(&'a self, system_prompt: &'a str) -> BoxFuture<'a, Result<(), FernError>> {
        Box::pin(async move {
            let messages = [
                MessageRef {
                    role: Role::System,
                    content: Cow::Borrowed(system_prompt),
                },
                MessageRef {
                    role: Role::User,
                    content: Cow::Borrowed("."),
                },
            ];

            let payload = ChatRequest {
                model: &self.config.model,
                messages: &messages,
                max_tokens: Some(1),
                stream: false,
                cache_prompt: true,
                extra: &self.config.extra_body,
            };

            // Warmup is best-effort: don't block startup on a loading server.
            let response = self.send(&payload, false).await?;

            // Drain response body to keep connection reusable in the HTTP pool.
            let _ = response.bytes().await?;
            Ok(())
        })
    }
}
