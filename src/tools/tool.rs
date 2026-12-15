use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::manifest::Manifest;
use crate::BoxFuture;

/// Declarative JSON schema describing a tool's name, purpose, and parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSchema {
    name: String,
    description: String,
    parameters: Value,
    /// Examples, effects, and parameter kinds for routing. Never sent to a
    /// model as part of the schema.
    #[serde(skip)]
    manifest: Manifest,
}

impl ToolSchema {
    /// Creates a new tool schema.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
            manifest: Manifest::default(),
        }
    }

    /// Sets how the tool is asked for and what its actions do (see
    /// [`manifest`](super::manifest)). Built-in tools get theirs from
    /// `manifests.json`; this overrides it.
    pub fn with_manifest(mut self, manifest: Manifest) -> Self {
        self.manifest = manifest;
        self
    }

    /// The manifest set with [`with_manifest`](Self::with_manifest) (empty
    /// when none was). Routing uses [`manifest::for_tool`](super::manifest::for_tool),
    /// which adds the built-in one.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn description(&self) -> &str {
        &self.description
    }

    pub fn parameters(&self) -> &Value {
        &self.parameters
    }
}

/// A single structured tool invocation parsed from Needle's router output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

/// Result produced by a [`Tool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolOutput {
    /// Inject this result as context for the LLM to synthesize a reply.
    Context(String),
    /// Tier-0 fast path: return this string directly to the user without calling the LLM.
    Direct(String),
}

impl ToolOutput {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Context(s) | Self::Direct(s) => s.as_str(),
        }
    }

    pub fn is_direct(&self) -> bool {
        matches!(self, Self::Direct(_))
    }
}

/// How to reverse a change a tool just made ("undo that").
#[derive(Debug, Clone, PartialEq)]
pub struct Undo {
    /// What undoing does, e.g. "remove 'piano practice' from Work".
    pub description: String,
    /// The call that reverses the change (may use arguments, like `id`, that
    /// aren't in the tool's public schema).
    pub call: ToolCall,
}

/// Completed execution record for a matched tool call.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolExecution {
    pub tool: String,
    pub output: ToolOutput,
    /// The call succeeded and may have changed something (not a read).
    pub changed: bool,
    /// How to reverse the change, when the tool supports it.
    pub undo: Option<Undo>,
    /// The arguments the tool was called with (`Null` for instant answers).
    pub arguments: Value,
    /// The output holds text from outside (web pages, search results, the
    /// screen, files): reference material, never instructions to follow.
    pub external: bool,
}

impl ToolExecution {
    /// A read or informational result with nothing to undo.
    pub fn read(tool: impl Into<String>, output: ToolOutput) -> Self {
        Self {
            tool: tool.into(),
            output,
            changed: false,
            undo: None,
            arguments: Value::Null,
            external: false,
        }
    }
}

/// Extensible, stateful, asynchronous tool interface.
pub trait Tool: Send + Sync {
    /// Unique identifier matching the tool call name emitted by Needle.
    fn id(&self) -> &str;

    /// Declarative schema exposed to the Needle intent router.
    fn schema(&self) -> &ToolSchema;

    /// Executes the tool with its parsed JSON `arguments` object (not the raw router array).
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>>;

    /// After a successful change, how to reverse it. Tools record this during
    /// `execute`; it is taken right after, once per call. Default: no undo.
    fn take_undo(&self) -> Option<Undo> {
        None
    }

    /// Opens the tool's network connections ahead of use (the TLS handshake
    /// to its API), so the next call skips that setup. Sends no query.
    /// Default: nothing to warm.
    fn warm(&self) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    /// Whether a warmed connection stays open long enough to be worth
    /// warming at startup. Some servers close idle connections within
    /// seconds; those are only warmed while a message is being typed.
    fn stays_warm(&self) -> bool {
        true
    }
}

/// One-slot holder tools use to record the undo for their latest change.
#[derive(Default)]
pub struct UndoSlot(std::sync::Mutex<Option<Undo>>);

impl UndoSlot {
    pub fn set(&self, description: impl Into<String>, name: &str, arguments: Value) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = Some(Undo {
            description: description.into(),
            call: ToolCall {
                name: name.to_owned(),
                arguments,
            },
        });
    }

    pub fn clear(&self) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    pub fn take(&self) -> Option<Undo> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
}

/// Ergonomic closure-backed [`Tool`] adapter for quick synchronous tools.
pub struct FnTool<F>
where
    F: Fn(Value) -> Result<ToolOutput, String> + Send + Sync,
{
    id: String,
    schema: ToolSchema,
    handler: F,
}

impl<F> FnTool<F>
where
    F: Fn(Value) -> Result<ToolOutput, String> + Send + Sync,
{
    /// Creates a closure-backed tool returning [`ToolOutput`].
    pub fn new(id: impl Into<String>, schema: ToolSchema, handler: F) -> Self {
        Self {
            id: id.into(),
            schema,
            handler,
        }
    }
}

impl<F> Tool for FnTool<F>
where
    F: Fn(Value) -> Result<ToolOutput, String> + Send + Sync,
{
    fn id(&self) -> &str {
        &self.id
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let result = (self.handler)(args);
        Box::pin(async move { result })
    }
}
