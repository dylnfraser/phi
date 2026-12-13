pub mod backend;
pub mod engine;

pub use backend::{BackendConfig, LlmBackend, Message, MessageRef, OpenAiCompatBackend, Role};
pub use engine::{Model, SessionStats, TurnMetrics};
