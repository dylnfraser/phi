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
        // Templates name the switch differently: Qwen-style `enable_thinking`,
        // Gemma 4 `thinking`. Templates ignore the key they don't use.
        extra_body.insert(
            "chat_template_kwargs".to_owned(),
            serde_json::json!({ "enable_thinking": false, "thinking": false }),
        );
        // The switches alone don't stop Gemma 4 reasoning when a tool call is
        // required and the request is ambiguous (seconds of thought, then no
        // call); a zero thinking budget does.
        extra_body.insert("thinking_budget_tokens".to_owned(), serde_json::json!(0));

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

    /// Processes `messages` into the server's KV cache without generating a
    /// reply, so a following request that starts with the same messages only has
    /// to process what's new. Default: no-op.
    fn prefill<'a>(
        &'a self,
        _messages: &'a [MessageRef<'a>],
    ) -> BoxFuture<'a, Result<(), FernError>> {
        Box::pin(async { Ok(()) })
    }

    /// Asks the model to either call one of `tools` (OpenAI function format)
    /// or reply in text. `Ok(None)` means the backend doesn't support tool
    /// calling. Default: unsupported.
    fn complete_with_tools<'a>(
        &'a self,
        _messages: &'a [MessageRef<'a>],
        _tools: &'a Value,
    ) -> BoxFuture<'a, Result<Option<ToolTurn>, FernError>> {
        Box::pin(async { Ok(None) })
    }

    /// Like [`LlmBackend::complete_with_tools`], but the model must call one
    /// of `tools` (no text reply), which servers enforce with a grammar, so
    /// the call is always well formed. Offer a "nothing to do" function for
    /// the no case. Default: same as `complete_with_tools`.
    fn complete_with_required_tool<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
        tools: &'a Value,
    ) -> BoxFuture<'a, Result<Option<ToolTurn>, FernError>> {
        self.complete_with_tools(messages, tools)
    }

    /// Token usage reported for the most recent completion, if the server sent it.
    fn last_usage(&self) -> Option<TokenUsage> {
        None
    }

    /// The server's context window in tokens, if it can be discovered.
    fn context_window(&self) -> BoxFuture<'_, Option<u32>> {
        Box::pin(async { None })
    }

    /// Whether the server is reachable and ready.
    fn health(&self) -> BoxFuture<'_, BackendHealth> {
        Box::pin(async { BackendHealth::Unknown })
    }

    /// Model name sent with requests (shown in the UI).
    fn model_name(&self) -> &str {
        ""
    }
}

/// The model's answer to a request that offered tools.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolTurn {
    /// Text reply (often empty when tools are called).
    pub content: String,
    /// Requested calls, as tool name + arguments.
    pub calls: Vec<crate::tools::ToolCall>,
}

/// Prompt/completion token counts for one completion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

impl TokenUsage {
    /// Tokens occupying the context window after this turn.
    pub fn total(&self) -> u32 {
        self.prompt_tokens + self.completion_tokens
    }
}

/// Readiness of the LLM server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendHealth {
    Online,
    /// Reachable but still loading its model (HTTP 503).
    Loading,
    Offline,
    Unknown,
}

/// OpenAI-compatible HTTP chat completions backend.
///
/// Configured with `no_proxy()` for low-latency localhost connections, explicit
/// timeouts, HTTP status validation, `cache_prompt: true`, `max_tokens` capping,
/// zero-clone request serialization, typed deserialization, and native SSE streaming.
pub struct OpenAiCompatBackend {
    client: Client,
    config: BackendConfig,
    last_usage: std::sync::Mutex<Option<TokenUsage>>,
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
    /// Ask streaming servers to append a final chunk with token usage.
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<Value>,
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<UsagePayload>,
}

#[derive(Deserialize)]
struct UsagePayload {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
}

impl From<UsagePayload> for TokenUsage {
    fn from(u: UsagePayload) -> Self {
        Self {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
        }
    }
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

#[derive(Serialize)]
struct ToolChatRequest<'a> {
    #[serde(flatten)]
    base: ChatRequest<'a>,
    tools: &'a Value,
    tool_choice: &'static str,
    /// Lets one answer hold several calls ("add dentist friday and remind me
    /// thursday"); llama-server returns at most one without it.
    parallel_tool_calls: bool,
}

/// What a streamed tool-calling response has shown so far.
#[derive(Debug, PartialEq, Eq)]
pub enum ToolStream {
    /// Keep reading.
    More,
    /// The model is answering in text, not calling a tool: stop.
    Text,
    /// The model started reasoning before calling (thinking it was asked
    /// not to do): stop, it's slow and may run out of tokens.
    Reasoning,
    /// The stream ended.
    Done,
}

/// Assembles tool calls from streamed OpenAI-style deltas (a call's name and
/// arguments arrive in fragments, keyed by `index`).
#[derive(Debug, Default)]
pub struct ToolStreamParser {
    calls: Vec<(String, String)>,
    text: String,
}

impl ToolStreamParser {
    /// Feeds one SSE line (`data: {...}`).
    pub fn feed(&mut self, line: &str) -> ToolStream {
        let Some(payload) = line.trim().strip_prefix("data:").map(str::trim) else {
            return ToolStream::More;
        };
        if payload == "[DONE]" {
            return ToolStream::Done;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
            return ToolStream::More;
        };
        let Some(delta) = chunk.pointer("/choices/0/delta") else {
            return ToolStream::More;
        };
        if let Some(parts) = delta.get("tool_calls").and_then(Value::as_array) {
            for part in parts {
                let index = part.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                while self.calls.len() <= index {
                    self.calls.push((String::new(), String::new()));
                }
                let function = part.get("function");
                if let Some(name) = function.and_then(|f| f.get("name")).and_then(Value::as_str) {
                    self.calls[index].0.push_str(name);
                }
                match function.and_then(|f| f.get("arguments")) {
                    Some(Value::String(args)) => self.calls[index].1.push_str(args),
                    Some(other) if !other.is_null() => {
                        self.calls[index].1.push_str(&other.to_string())
                    }
                    _ => {}
                }
            }
        }
        if self.calls.is_empty()
            && delta
                .get("reasoning_content")
                .and_then(Value::as_str)
                .is_some_and(|r| !r.trim().is_empty())
        {
            return ToolStream::Reasoning;
        }
        if let Some(text) = delta.get("content").and_then(Value::as_str) {
            self.text.push_str(text);
            if self.calls.is_empty() && !self.text.trim().is_empty() {
                return ToolStream::Text;
            }
        }
        ToolStream::More
    }

    pub fn finish(self) -> ToolTurn {
        ToolTurn {
            content: self.text,
            calls: self
                .calls
                .into_iter()
                .filter(|(name, _)| !name.is_empty())
                .map(|(name, args)| crate::tools::ToolCall {
                    name,
                    arguments: parse_tool_arguments(Value::String(args)),
                })
                .collect(),
        }
    }
}

/// Parses an OpenAI tool-call `arguments` field (string or object).
fn parse_tool_arguments(raw: Value) -> Value {
    match raw {
        Value::String(s) if s.trim().is_empty() => Value::Object(Map::new()),
        Value::String(s) => serde_json::from_str(&s).unwrap_or(Value::Object(Map::new())),
        Value::Null => Value::Object(Map::new()),
        other => other,
    }
}

#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    #[serde(default)]
    usage: Option<UsagePayload>,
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
    /// Token usage (sent in a final chunk when `stream_options.include_usage` is set).
    Usage(TokenUsage),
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
        .and_then(|c| c.delta.content)
        .filter(|c| !c.is_empty());
    match (content, chunk.usage) {
        (Some(content), _) => Some(SseEvent::Delta(content)),
        (None, Some(usage)) => Some(SseEvent::Usage(usage.into())),
        (None, None) => None,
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
        Ok(Self {
            client,
            config,
            last_usage: std::sync::Mutex::new(None),
        })
    }

    /// Server root derived from the chat endpoint (`.../v1/chat/completions` -> `...`).
    fn base_url(&self) -> &str {
        let endpoint = self.config.endpoint.trim_end_matches('/');
        endpoint
            .strip_suffix("/chat/completions")
            .map(|b| b.strip_suffix("/v1").unwrap_or(b))
            .unwrap_or(endpoint)
    }

    fn set_usage(&self, usage: Option<TokenUsage>) {
        *self.last_usage.lock().unwrap_or_else(|p| p.into_inner()) = usage;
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
            let response = match self.post_request(payload).send().await {
                Ok(response) => response,
                Err(err) if err.is_connect() => {
                    return Err(FernError::BackendUnreachable(self.config.endpoint.clone()));
                }
                Err(err) => return Err(err.into()),
            };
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
                    Some(SseEvent::Usage(usage)) => self.set_usage(Some(usage)),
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
                stream_options: None,
                extra: &self.config.extra_body,
            };

            let response = self.send(&payload, true).await?;
            let parsed: ChatResponse = response.json().await?;
            self.set_usage(parsed.usage.map(Into::into));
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
                stream_options: Some(serde_json::json!({ "include_usage": true })),
                extra: &self.config.extra_body,
            };

            self.set_usage(None);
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

    fn complete_with_tools<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
        tools: &'a Value,
    ) -> BoxFuture<'a, Result<Option<ToolTurn>, FernError>> {
        Box::pin(self.tool_turn(messages, tools, "auto"))
    }

    fn complete_with_required_tool<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
        tools: &'a Value,
    ) -> BoxFuture<'a, Result<Option<ToolTurn>, FernError>> {
        Box::pin(async move {
            // Forcing a call sometimes makes the model reason first (seconds,
            // and it can run out of tokens before calling). The stream is cut
            // at the first reasoning token and the request asked as usual.
            match self.tool_turn(messages, tools, "required").await? {
                None => self.tool_turn(messages, tools, "auto").await,
                turn => Ok(turn),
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
                stream_options: None,
                extra: &self.config.extra_body,
            };

            // Warmup is best-effort: don't block startup on a loading server.
            let response = self.send(&payload, false).await?;

            // Drain response body to keep connection reusable in the HTTP pool.
            let _ = response.bytes().await?;
            Ok(())
        })
    }

    fn last_usage(&self) -> Option<TokenUsage> {
        *self.last_usage.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn prefill<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
    ) -> BoxFuture<'a, Result<(), FernError>> {
        Box::pin(async move {
            let payload = ChatRequest {
                model: &self.config.model,
                messages,
                max_tokens: Some(1),
                stream: false,
                cache_prompt: true,
                stream_options: None,
                extra: &self.config.extra_body,
            };
            // Best-effort: never wait for a loading server.
            let response = self.send(&payload, false).await?;
            let _ = response.bytes().await?;
            Ok(())
        })
    }

    fn context_window(&self) -> BoxFuture<'_, Option<u32>> {
        Box::pin(async move {
            // llama.cpp: GET /props -> default_generation_settings.n_ctx
            let url = format!("{}/props", self.base_url());
            let props: Value = self.client.get(&url).send().await.ok()?.json().await.ok()?;
            props
                .pointer("/default_generation_settings/n_ctx")
                .or_else(|| props.get("n_ctx"))
                .and_then(Value::as_u64)
                .map(|n| n as u32)
        })
    }

    fn health(&self) -> BoxFuture<'_, BackendHealth> {
        Box::pin(async move {
            let url = format!("{}/health", self.base_url());
            match self
                .client
                .get(&url)
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                Ok(r) if r.status().is_success() => BackendHealth::Online,
                Ok(r) if r.status() == reqwest::StatusCode::SERVICE_UNAVAILABLE => {
                    BackendHealth::Loading
                }
                // Servers without /health (hosted APIs) still answered.
                Ok(_) => BackendHealth::Online,
                Err(e) if e.is_connect() => BackendHealth::Offline,
                Err(_) => BackendHealth::Unknown,
            }
        })
    }

    fn model_name(&self) -> &str {
        &self.config.model
    }
}

impl OpenAiCompatBackend {
    /// One streamed tool-calling request (`tool_choice` "auto" or "required").
    async fn tool_turn(
        &self,
        messages: &[MessageRef<'_>],
        tools: &Value,
        tool_choice: &'static str,
    ) -> Result<Option<ToolTurn>, FernError> {
        // Streamed, so a plain-text answer can be cut off at its first
        // word: Fern only wants the call, and a text reply here would be
        // thrown away (it can take seconds to generate).
        let payload = ToolChatRequest {
            base: ChatRequest {
                model: &self.config.model,
                messages,
                max_tokens: Some(self.config.max_tokens.unwrap_or(384).min(160)),
                stream: true,
                cache_prompt: self.config.cache_prompt,
                stream_options: None,
                extra: &self.config.extra_body,
            },
            tools,
            tool_choice,
            parallel_tool_calls: true,
        };
        let mut response = self.send(&payload, true).await?;
        let mut parser = ToolStreamParser::default();
        let mut buffer = String::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|e| FernError::StreamInterrupted(e.to_string()))?
        {
            buffer.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = buffer.find('\n') {
                let line = buffer[..pos].to_owned();
                buffer.drain(..=pos);
                match parser.feed(&line) {
                    ToolStream::More => {}
                    // Dropping the response closes the connection, which
                    // stops the server generating.
                    ToolStream::Text | ToolStream::Done => return Ok(Some(parser.finish())),
                    // Only "required" requests are retried; for "auto",
                    // whatever was assembled is the answer.
                    ToolStream::Reasoning if tool_choice == "required" => return Ok(None),
                    ToolStream::Reasoning => return Ok(Some(parser.finish())),
                }
            }
        }
        if !buffer.is_empty() {
            parser.feed(&buffer);
        }
        Ok(Some(parser.finish()))
    }
}
