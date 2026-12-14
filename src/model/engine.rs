use std::{
    borrow::Cow, collections::BTreeMap, fmt::Write as _, future::Future, path::Path, sync::Arc,
    time::Instant,
};

use tokio::task::JoinSet;

use crate::{
    context::{Ambient, ContextProvider, MemoryStore},
    error::FernError,
    model::backend::{BackendConfig, LlmBackend, Message, MessageRef, OpenAiCompatBackend, Role},
    tools::{Needle, Tool, ToolExecution, follow_up_route, try_fast_route},
};

const DEFAULT_MAX_HISTORY_MESSAGES: usize = 40;

/// Tools whose instant answers are phrased conversationally by default: the
/// data-heavy ones. Math, timers, volume, media, and app control stay verbatim.
pub fn default_conversational_tools() -> Vec<String> {
    ["calendar", "reminders", "file_search", "memory", "notes"]
        .map(String::from)
        .to_vec()
}
/// Default approximate token budget for history so low-end devices running
/// `-c 2048` never trigger expensive context shifts.
const DEFAULT_MAX_HISTORY_TOKENS: usize = 1200;
const DEFAULT_MAX_TOOL_HOPS: usize = 3;
const DEFAULT_MAX_CORE_MEMORIES: usize = 15;
const DEFAULT_RETRIEVED_MEMORIES: usize = 5;
const DEFAULT_NEEDLE_WEIGHTS: &str = "weights/needle3.cact";

/// Per-turn latency and execution path telemetry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TurnMetrics {
    pub total_ms: u64,
    pub tool_ms: u64,
    pub llm_ttft_ms: Option<u64>,
    pub llm_total_ms: Option<u64>,
    pub used_llm: bool,
    pub tools_invoked: Vec<String>,
    /// Tokens reported by the LLM server for this turn (prompt + completion).
    pub usage: Option<crate::model::backend::TokenUsage>,
}

/// Cumulative session latency and zero-LLM battery-savings telemetry.
#[derive(Clone, Debug, Default)]
pub struct SessionStats {
    pub total_turns: u64,
    pub zero_llm_turns: u64,
    pub cumulative_ms: u64,
    pub last_turn: Option<TurnMetrics>,
}

impl SessionStats {
    /// Percentage of turns resolved completely without invoking the main LLM.
    pub fn zero_llm_pct(&self) -> f64 {
        if self.total_turns == 0 {
            0.0
        } else {
            (self.zero_llm_turns as f64 / self.total_turns as f64) * 100.0
        }
    }

    /// Average end-to-end turn latency in milliseconds.
    pub fn avg_turn_ms(&self) -> u64 {
        self.cumulative_ms
            .checked_div(self.total_turns)
            .unwrap_or(0)
    }

    fn record(&mut self, metrics: TurnMetrics) {
        self.total_turns += 1;
        if !metrics.used_llm {
            self.zero_llm_turns += 1;
        }
        self.cumulative_ms += metrics.total_ms;
        self.last_turn = Some(metrics);
    }
}

/// Coordinates ambient/dynamic context, Needle tool routing, conversation
/// history, and LLM completions.
///
/// Key optimizations for low- and mid-end devices:
/// - **KV-cache stability**: merges the system prompt and deterministically
///   sorted [`Ambient`] facts into a single leading `system` message, while
///   attaching ephemeral [`ContextProvider`] values and tool results to the
///   current `user` message only.
/// - **Zero-clone history serialization**: borrows history slices via [`MessageRef`].
/// - **Concurrency**: evaluates Needle tool routing and dynamic context providers
///   in parallel.
/// - **Tier-0 fast path**: bypasses the LLM completely when all matched tools
///   return `ToolOutput::Direct`.
/// - **SSE streaming & KV warmup**: supports token-by-token streaming via
///   [`Model::prompt_stream`] and startup prefix warming via [`Model::warmup`].
/// - **Token-budget & sliding-window history**: enforces both message-count and
///   estimated token caps while keeping user/assistant pairs aligned.
pub struct Model {
    backend: Arc<dyn LlmBackend>,
    system: String,
    history: Vec<Message>,
    max_history_messages: usize,
    max_history_tokens: usize,
    max_tool_hops: usize,
    ambient: BTreeMap<String, Ambient>,
    dynamic: Vec<Arc<dyn ContextProvider>>,
    memory_store: Option<MemoryStore>,
    needle: Needle,
    stats: SessionStats,
    /// Have the LLM phrase instant (direct) tool answers conversationally.
    conversational_direct: bool,
    /// Tools whose instant answers get phrased (`"all"` for every tool).
    conversational_tools: Vec<String>,
    emoji_policy: crate::model::style::EmojiPolicy,
}

impl Model {
    /// Creates a new `Model` using a local OpenAI-compatible backend and
    /// loading Needle weights from `weights/needle2.cact`.
    pub fn new(model: impl Into<String>, system: impl Into<String>) -> Result<Self, FernError> {
        let backend = OpenAiCompatBackend::new(BackendConfig::local(model))?;
        let needle = Needle::load(DEFAULT_NEEDLE_WEIGHTS)?;
        Ok(Self::with_components(Arc::new(backend), system, needle))
    }

    /// Creates a new `Model` with explicit [`BackendConfig`] and Needle weight path.
    pub fn from_config(
        config: BackendConfig,
        system: impl Into<String>,
        needle_weights: impl AsRef<Path>,
    ) -> Result<Self, FernError> {
        let backend = OpenAiCompatBackend::new(config)?;
        let needle = Needle::load(needle_weights)?;
        Ok(Self::with_components(Arc::new(backend), system, needle))
    }

    /// Creates a `Model` from an arbitrary [`LlmBackend`] and [`Needle`] instance
    /// (ideal for custom backends, multi-tier routing, or testing).
    pub fn with_components(
        backend: Arc<dyn LlmBackend>,
        system: impl Into<String>,
        needle: Needle,
    ) -> Self {
        Self {
            backend,
            system: system.into(),
            history: Vec::new(),
            max_history_messages: DEFAULT_MAX_HISTORY_MESSAGES,
            max_history_tokens: DEFAULT_MAX_HISTORY_TOKENS,
            max_tool_hops: DEFAULT_MAX_TOOL_HOPS,
            ambient: BTreeMap::new(),
            dynamic: Vec::new(),
            memory_store: None,
            needle,
            stats: SessionStats::default(),
            conversational_direct: false,
            conversational_tools: default_conversational_tools(),
            emoji_policy: crate::model::style::EmojiPolicy::default(),
        }
    }

    /// Sets the maximum number of messages retained in conversation history.
    /// Rounded down to an even number so user/assistant pairs stay aligned.
    pub fn with_max_history(mut self, max_messages: usize) -> Self {
        self.max_history_messages = max_messages - (max_messages % 2);
        self.trim_history();
        self
    }

    /// Sets the approximate token budget for retained conversation history.
    pub fn with_max_history_tokens(mut self, max_tokens: usize) -> Self {
        self.max_history_tokens = max_tokens;
        self.trim_history();
        self
    }

    /// Sets the maximum number of sequential tool hops allowed for compound queries.
    pub fn with_max_tool_hops(mut self, max_hops: usize) -> Self {
        self.max_tool_hops = max_hops.clamp(1, 5);
        self
    }

    /// Attaches a tiered [`MemoryStore`]: pins up to 15 `Core` facts in the static
    /// KV-cached system prompt and retrieves top relevant `Normal`/`Ephemeral` facts
    /// on-demand per query without bloating the system prompt.
    pub fn with_memory_store(mut self, store: MemoryStore) -> Self {
        for core_fact in store.core_ambient(DEFAULT_MAX_CORE_MEMORIES) {
            self.add_ambient(core_fact);
        }
        self.memory_store = Some(store);
        self
    }

    /// Registers a tool with the Needle intent router.
    pub fn register_tool(&mut self, tool: impl Tool + 'static) {
        self.needle.register_tool(tool);
    }

    /// Registers a pre-wrapped `Arc<dyn Tool>` with the Needle intent router.
    pub fn register_tool_arc(&mut self, tool: Arc<dyn Tool>) {
        self.needle.register_tool_arc(tool);
    }

    /// Adds or replaces an ambient fact (stored in deterministic alias order).
    pub fn add_ambient(&mut self, amb: Ambient) {
        self.ambient.insert(amb.alias().to_owned(), amb);
    }

    /// Removes an ambient fact by alias.
    pub fn remove_ambient(&mut self, alias: &str) -> Option<Ambient> {
        self.ambient.remove(alias)
    }

    /// Registers a dynamic context provider.
    pub fn add_dynamic(&mut self, provider: impl ContextProvider + 'static) {
        self.dynamic.push(Arc::new(provider));
    }

    /// Clears all conversation history.
    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    /// Returns a read-only view of the current conversation history.
    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// Returns a deterministic snapshot of all currently attached ambient facts.
    pub fn ambient_snapshot(&self) -> BTreeMap<String, String> {
        self.ambient
            .iter()
            .map(|(k, v)| (k.clone(), v.read()))
            .collect()
    }

    /// Returns the sorted names of all tools registered with Needle.
    pub fn tool_names(&self) -> Vec<String> {
        self.needle.tool_names()
    }

    /// Returns cumulative session latency & zero-LLM telemetry.
    /// When enabled, instant tool answers (calendar, timers, math, ...) are handed
    /// to the LLM to phrase as a natural reply instead of being returned verbatim.
    /// Falls back to the raw answer if the LLM is unreachable.
    pub fn with_conversational_replies(mut self, enabled: bool) -> Self {
        self.conversational_direct = enabled;
        self
    }

    /// Limits conversational phrasing to these tools' instant answers (`"all"`
    /// for every tool). Exact results like math or timer confirmations are
    /// better returned verbatim: faster, and the LLM can't alter them.
    pub fn with_conversational_tools(mut self, tools: Vec<String>) -> Self {
        self.conversational_tools = tools;
        self
    }

    pub fn set_conversational_tools(&mut self, tools: Vec<String>) {
        self.conversational_tools = tools;
    }

    /// Whether these instant answers should be phrased by the LLM.
    fn phrase_direct(&self, executions: &[ToolExecution]) -> bool {
        self.conversational_direct
            && executions.iter().any(|e| {
                self.conversational_tools
                    .iter()
                    .any(|t| t == "all" || *t == e.tool)
            })
    }

    /// Toggles conversational replies at runtime (see [`Model::with_conversational_replies`]).
    pub fn set_conversational_replies(&mut self, enabled: bool) {
        self.conversational_direct = enabled;
    }

    /// Sets when LLM replies may contain emoji (default: only if the user used one).
    pub fn with_emoji_policy(mut self, policy: crate::model::style::EmojiPolicy) -> Self {
        self.emoji_policy = policy;
        self
    }

    pub fn set_emoji_policy(&mut self, policy: crate::model::style::EmojiPolicy) {
        self.emoji_policy = policy;
    }

    pub fn conversational_replies(&self) -> bool {
        self.conversational_direct
    }

    /// Records an instant (no-LLM) turn and returns its answer.
    fn finish_direct(
        &mut self,
        req: &str,
        answer: String,
        turn_start: Instant,
        tool_ms: u64,
        tools_invoked: Vec<String>,
    ) -> String {
        self.record_turn(req, &answer);
        self.stats.record(TurnMetrics {
            total_ms: turn_start.elapsed().as_millis() as u64,
            tool_ms,
            llm_ttft_ms: None,
            llm_total_ms: None,
            used_llm: false,
            tools_invoked,
            usage: None,
        });
        answer
    }

    /// The LLM backend (model name, health, context window, token usage).
    pub fn backend(&self) -> &Arc<dyn LlmBackend> {
        &self.backend
    }

    /// Loaded Needle engine (`"v3"` or `"v2"`).
    pub fn needle_version(&self) -> &'static str {
        self.needle.engine_version()
    }

    /// Number of registered tools.
    pub fn tool_count(&self) -> usize {
        self.needle.tool_count()
    }

    /// Rough token estimate of the conversation history (system prompt excluded).
    pub fn estimated_history_tokens(&self) -> usize {
        self.history
            .iter()
            .map(|m| estimate_tokens(&m.content))
            .sum()
    }

    pub fn stats(&self) -> &SessionStats {
        &self.stats
    }

    /// Pre-warms the LLM backend's KV cache with the current `system + ambient`
    /// prompt prefix so the first user query achieves low Time-To-First-Token.
    pub async fn warmup(&self) -> Result<(), FernError> {
        self.warmup_task().await
    }

    /// Like [`Model::warmup`], but returns an owned future so callers can run it
    /// in the background (`tokio::spawn`) instead of delaying startup.
    pub fn warmup_task(&self) -> impl Future<Output = Result<(), FernError>> + Send + 'static {
        let backend = Arc::clone(&self.backend);
        let system_prompt = self.build_system_prompt();
        async move { backend.warmup_prefix(&system_prompt).await }
    }

    /// Runs tool routing and, when the query is headed for Needle (likely ending at
    /// the LLM), fetches live context and prefills the LLM's KV cache at the same
    /// time. Fast-routed queries skip both so instant answers stay zero-LLM.
    async fn tools_and_context(
        &self,
        req: &str,
    ) -> Result<(Vec<ToolExecution>, Option<Vec<(String, String)>>), FernError> {
        if try_fast_route(req).is_some() {
            return Ok((self.evaluate_tools_chained(req).await?, None));
        }
        // Headed for Needle (1-2 s): meanwhile fetch context and have the LLM
        // server process system + history + the user's words, so the final
        // request only needs to process tool results and context.
        let system_prompt = self.build_system_prompt();
        let prefill_messages = self.assemble_messages(&system_prompt, Cow::Borrowed(req));
        let (tools, context, _) = tokio::join!(
            self.evaluate_tools_chained(req),
            self.collect_dynamic(req),
            self.backend.prefill(&prefill_messages),
        );
        Ok((tools?, Some(context)))
    }

    /// Sends `req` through zero-LLM fast routing, conversation-aware Needle routing
    /// (with bounded multi-step chaining), and—only when needed—the LLM backend.
    pub async fn prompt(&mut self, req: &str) -> Result<String, FernError> {
        let turn_start = Instant::now();
        let (tool_executions, prefetched_context) = self.tools_and_context(req).await?;
        let tool_ms = turn_start.elapsed().as_millis() as u64;
        let tools_invoked: Vec<String> = tool_executions.iter().map(|e| e.tool.clone()).collect();

        // Tier-0 fast path: if tools ran and every tool returned Direct, skip
        // dynamic context subprocesses AND the LLM round-trip for max battery life.
        let mut direct_fallback = None;
        if !tool_executions.is_empty() && tool_executions.iter().all(|e| e.output.is_direct()) {
            let answer = format_direct_outputs(&tool_executions);
            if !self.phrase_direct(&tool_executions) {
                return Ok(self.finish_direct(req, answer, turn_start, tool_ms, tools_invoked));
            }
            direct_fallback = Some(answer);
        }

        let dynamic_values = match prefetched_context {
            Some(values) => values,
            None => self.collect_dynamic(req).await,
        };
        let relevant_memories = self.retrieve_memories(req);
        let system_prompt = self.build_system_prompt();
        let user_payload =
            build_user_payload(req, &dynamic_values, &relevant_memories, &tool_executions);
        let messages = self.assemble_messages(&system_prompt, user_payload);

        let llm_start = Instant::now();
        let result = self.backend.complete(&messages).await;
        drop(messages);
        let answer = match (result, direct_fallback) {
            (Ok(answer), _) => answer,
            // Conversational phrasing failed: the instant answer is still correct.
            (Err(_), Some(raw)) => {
                return Ok(self.finish_direct(req, raw, turn_start, tool_ms, tools_invoked));
            }
            (Err(err), None) => return Err(err),
        };
        let answer = if self.emoji_policy.strips_for(req) {
            crate::model::style::strip_emoji(&answer)
        } else {
            answer
        };
        let llm_ms = llm_start.elapsed().as_millis() as u64;
        self.record_turn(req, &answer);
        self.stats.record(TurnMetrics {
            total_ms: turn_start.elapsed().as_millis() as u64,
            tool_ms,
            llm_ttft_ms: Some(llm_ms),
            llm_total_ms: Some(llm_ms),
            used_llm: true,
            tools_invoked,
            usage: self.backend.last_usage(),
        });
        Ok(answer)
    }

    /// Streaming variant of [`Model::prompt`] that delivers token deltas to
    /// `on_token` as soon as they arrive (minimizing Time-To-First-Token on
    /// low/mid-end devices).
    pub async fn prompt_stream<F>(
        &mut self,
        req: &str,
        mut on_token: F,
    ) -> Result<String, FernError>
    where
        F: FnMut(&str) + Send,
    {
        let turn_start = Instant::now();
        let (tool_executions, prefetched_context) = self.tools_and_context(req).await?;
        let tool_ms = turn_start.elapsed().as_millis() as u64;
        let tools_invoked: Vec<String> = tool_executions.iter().map(|e| e.tool.clone()).collect();

        let mut direct_fallback = None;
        if !tool_executions.is_empty() && tool_executions.iter().all(|e| e.output.is_direct()) {
            let answer = format_direct_outputs(&tool_executions);
            if !self.phrase_direct(&tool_executions) {
                on_token(&answer);
                return Ok(self.finish_direct(req, answer, turn_start, tool_ms, tools_invoked));
            }
            direct_fallback = Some(answer);
        }

        let dynamic_values = match prefetched_context {
            Some(values) => values,
            None => self.collect_dynamic(req).await,
        };
        let relevant_memories = self.retrieve_memories(req);
        let system_prompt = self.build_system_prompt();
        let user_payload =
            build_user_payload(req, &dynamic_values, &relevant_memories, &tool_executions);
        let messages = self.assemble_messages(&system_prompt, user_payload);

        let llm_start = Instant::now();
        let mut ttft_ms: Option<u64> = None;
        let strip = self.emoji_policy.strips_for(req);
        let mut stripper = crate::model::style::EmojiStripper::new();
        let mut wrapped_cb = |delta: &str| {
            if ttft_ms.is_none() && !delta.is_empty() {
                ttft_ms = Some(llm_start.elapsed().as_millis() as u64);
            }
            if strip {
                let clean = stripper.push(delta);
                if !clean.is_empty() {
                    on_token(&clean);
                }
            } else {
                on_token(delta);
            }
        };

        let result = self
            .backend
            .complete_stream(&messages, &mut wrapped_cb)
            .await;
        drop(messages);
        let answer = match (result, direct_fallback) {
            (Ok(answer), _) => answer,
            // Conversational phrasing failed before any text: show the instant answer.
            (Err(_), Some(raw)) if ttft_ms.is_none() => {
                on_token(&raw);
                return Ok(self.finish_direct(req, raw, turn_start, tool_ms, tools_invoked));
            }
            (Err(err), _) => return Err(err),
        };
        let answer = if strip {
            crate::model::style::strip_emoji(&answer)
        } else {
            answer
        };
        let llm_total = llm_start.elapsed().as_millis() as u64;
        self.record_turn(req, &answer);
        self.stats.record(TurnMetrics {
            total_ms: turn_start.elapsed().as_millis() as u64,
            tool_ms,
            llm_ttft_ms: ttft_ms.or(Some(llm_total)),
            llm_total_ms: Some(llm_total),
            used_llm: true,
            tools_invoked,
            usage: self.backend.last_usage(),
        });
        Ok(answer)
    }

    /// Runs single-hop or bounded multi-step sequential tool routing ("X then Y"),
    /// passing prior turn context and intermediate tool results forward to Needle.
    async fn evaluate_tools_chained(&self, req: &str) -> Result<Vec<ToolExecution>, FernError> {
        let base_hint = self.last_turn_hint();

        // Check for explicit sequential multi-step chaining ("... and then ..." / "... then ...").
        let steps = split_chained_steps(req, self.max_tool_hops);
        if steps.len() <= 1 {
            if let Some(call) = self.follow_up_call(req) {
                let executions = self.needle.execute_calls(vec![call]).await?;
                if !executions.is_empty() {
                    return Ok(executions);
                }
            }
            return self
                .needle
                .evaluate_query_with_context(req, base_hint.as_deref())
                .await;
        }

        let mut all_executions = Vec::new();
        let mut rolling_hint = base_hint.unwrap_or_default();

        for step in steps {
            let hint_opt = (!rolling_hint.is_empty()).then_some(rolling_hint.as_str());
            let step_execs = self
                .needle
                .evaluate_query_with_context(step, hint_opt)
                .await?;
            for exec in &step_execs {
                if !rolling_hint.is_empty() {
                    rolling_hint.push_str(" | ");
                }
                let _ = write!(rolling_hint, "{}: {}", exec.tool, exec.output.as_str());
            }
            all_executions.extend(step_execs);
        }

        Ok(all_executions)
    }

    /// A short follow-up ("anything else this week?") to the tool the previous
    /// turn used, when the fast router doesn't already handle the query.
    fn follow_up_call(&self, req: &str) -> Option<crate::tools::ToolCall> {
        if self.history.is_empty() || try_fast_route(req).is_some() {
            return None;
        }
        let last = self.stats.last_turn.as_ref()?;
        last.tools_invoked
            .iter()
            .rev()
            .filter(|tool| tool.as_str() != "instant")
            .find_map(|tool| follow_up_route(req, tool))
    }

    fn retrieve_memories(&self, req: &str) -> Vec<(String, String)> {
        self.memory_store
            .as_ref()
            .map(|store| store.retrieve_relevant(req, DEFAULT_RETRIEVED_MEMORIES))
            .unwrap_or_default()
    }

    fn last_turn_hint(&self) -> Option<String> {
        if self.history.len() < 2 {
            return None;
        }
        let prev_user = &self.history[self.history.len() - 2].content;
        let prev_asst = &self.history[self.history.len() - 1].content;
        let u: String = prev_user.chars().take(120).collect();
        let a: String = prev_asst.chars().take(120).collect();
        Some(format!("user='{u}' assistant='{a}'"))
    }

    fn assemble_messages<'a>(
        &'a self,
        system_prompt: &'a str,
        user_payload: Cow<'a, str>,
    ) -> Vec<MessageRef<'a>> {
        let mut messages = Vec::with_capacity(self.history.len() + 2);
        messages.push(MessageRef {
            role: Role::System,
            content: Cow::Borrowed(system_prompt),
        });

        for msg in &self.history {
            messages.push(MessageRef {
                role: msg.role,
                content: Cow::Borrowed(&msg.content),
            });
        }

        messages.push(MessageRef {
            role: Role::User,
            content: user_payload,
        });
        messages
    }

    fn build_system_prompt(&self) -> String {
        if self.ambient.is_empty() {
            return self.system.clone();
        }

        let mut out = String::with_capacity(self.system.len() + self.ambient.len() * 48);
        out.push_str(&self.system);
        out.push_str("\n\n[ambient context]");
        for (alias, amb) in &self.ambient {
            let val = amb.read();
            let _ = write!(out, "\n{alias}: {val}");
        }
        out
    }

    /// Fetches the context providers relevant to `req` concurrently.
    async fn collect_dynamic(&self, req: &str) -> Vec<(String, String)> {
        let relevant: Vec<_> = self
            .dynamic
            .iter()
            .filter(|p| p.is_relevant(req))
            .cloned()
            .collect();
        if relevant.is_empty() {
            return Vec::new();
        }

        if relevant.len() == 1 {
            let p = &relevant[0];
            return vec![(p.alias().to_owned(), p.fetch().await)];
        }

        let mut join_set = JoinSet::new();
        for (idx, provider) in relevant.into_iter().enumerate() {
            join_set.spawn(async move {
                let alias = provider.alias().to_owned();
                let value = provider.fetch().await;
                (idx, alias, value)
            });
        }

        let mut results = Vec::new();
        while let Some(Ok(item)) = join_set.join_next().await {
            results.push(item);
        }
        results.sort_by_key(|(idx, _, _)| *idx);
        results.into_iter().map(|(_, a, v)| (a, v)).collect()
    }

    fn record_turn(&mut self, user_req: &str, assistant_reply: &str) {
        if self.max_history_messages == 0 || self.max_history_tokens == 0 {
            return;
        }
        self.history.push(Message {
            role: Role::User,
            content: user_req.to_owned(),
        });
        self.history.push(Message {
            role: Role::Assistant,
            content: assistant_reply.to_owned(),
        });
        self.trim_history();
    }

    fn trim_history(&mut self) {
        if self.history.len() > self.max_history_messages {
            let excess = self.history.len() - self.max_history_messages;
            let drop_count = excess + (excess % 2);
            self.history.drain(..drop_count.min(self.history.len()));
        }

        // Enforce estimated token budget while preserving user/assistant pairs.
        let mut total_tokens: usize = self
            .history
            .iter()
            .map(|m| estimate_tokens(&m.content))
            .sum();

        while total_tokens > self.max_history_tokens && self.history.len() >= 2 {
            let removed_user = estimate_tokens(&self.history[0].content);
            let removed_assistant = estimate_tokens(&self.history[1].content);
            self.history.drain(..2);
            total_tokens = total_tokens.saturating_sub(removed_user + removed_assistant);
        }
    }
}

/// Splits explicit multi-step sequential commands (`"X and then Y"` or `"X then Y"`)
/// into bounded hops (up to `max_hops`).
fn split_chained_steps(req: &str, max_hops: usize) -> Vec<&str> {
    if max_hops <= 1 {
        return vec![req];
    }
    let lower = req.to_ascii_lowercase();
    for sep in [" and then ", " then "] {
        if lower.contains(sep) {
            let parts: Vec<&str> = req
                .split(sep)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .take(max_hops)
                .collect();
            if parts.len() >= 2 {
                return parts;
            }
        }
    }
    vec![req]
}

/// Fast zero-dependency token count heuristic (~4 bytes per token + per-message framing).
pub fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4) + 4
}

fn format_direct_outputs(executions: &[ToolExecution]) -> String {
    if executions.len() == 1 {
        return executions[0].output.as_str().to_owned();
    }

    let mut out = String::new();
    for (idx, exec) in executions.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(exec.output.as_str());
    }
    out
}

/// The user turn sent to the LLM: the user's words first, then background,
/// memories, and tool results. Keeping the words first means a turn's prompt
/// starts the same whether or not tools ran, so the server can reuse the KV
/// cache from [`Model`]'s speculative prefill.
fn build_user_payload<'a>(
    req: &'a str,
    dynamic_values: &[(String, String)],
    relevant_memories: &[(String, String)],
    tool_executions: &[ToolExecution],
) -> Cow<'a, str> {
    if dynamic_values.is_empty() && relevant_memories.is_empty() && tool_executions.is_empty() {
        return Cow::Borrowed(req);
    }

    let mut out = String::with_capacity(req.len() + 160);
    out.push_str(req);

    if !tool_executions.is_empty() {
        out.push_str("\n\n[tool results] (answer the user from these; cite specifics)");
        for exec in tool_executions {
            let _ = write!(out, "\n{}: {}", exec.tool, exec.output.as_str());
        }
    }

    if !relevant_memories.is_empty() {
        out.push_str("\n\n[relevant memory]");
        for (alias, val) in relevant_memories {
            let _ = write!(out, "\n{alias}: {val}");
        }
    }

    if !dynamic_values.is_empty() {
        out.push_str("\n\n[background: use only if it answers the question; never bring it up]");
        for (alias, val) in dynamic_values {
            let _ = write!(out, "\n{alias}: {val}");
        }
    }

    Cow::Owned(out)
}
