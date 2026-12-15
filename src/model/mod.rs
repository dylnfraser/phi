pub mod backend;
pub mod engine;
pub mod style;

pub use backend::{
    BackendConfig, BackendHealth, LlmBackend, Message, MessageRef, OpenAiCompatBackend, Role,
    TokenUsage, ToolTurn,
};
pub use engine::{ActionRouter, Model, SessionStats, ToolUse, TurnMetrics};
pub use style::{EmojiPolicy, strip_emoji};
