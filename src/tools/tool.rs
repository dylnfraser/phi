use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::BoxFuture;

/// Declarative JSON schema describing a tool's name, purpose, and parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSchema {
    name: String,
    description: String,
    parameters: Value,
}

impl ToolSchema {
    /// Creates a new tool schema.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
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

/// Completed execution record for a matched tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolExecution {
    pub tool: String,
    pub output: ToolOutput,
}

/// Extensible, stateful, asynchronous tool interface.
pub trait Tool: Send + Sync {
    /// Unique identifier matching the tool call name emitted by Needle.
    fn id(&self) -> &str;

    /// Declarative schema exposed to the Needle intent router.
    fn schema(&self) -> &ToolSchema;

    /// Executes the tool with its parsed JSON `arguments` object (not the raw router array).
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>>;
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
