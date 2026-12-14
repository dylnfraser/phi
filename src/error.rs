use std::{fmt, path::PathBuf};

/// Unified error type for all Fern operations.
#[derive(Debug)]
pub enum FernError {
    /// Network or HTTP client error while talking to an LLM backend.
    Http(reqwest::Error),
    /// Non-success HTTP status returned by the LLM backend.
    ApiStatus { status: u16, body: String },
    /// The LLM backend returned a valid JSON payload with no assistant content.
    EmptyResponse,
    /// Nothing is listening at the LLM endpoint (server not started or crashed).
    BackendUnreachable(String),
    /// The streamed reply was cut off (server restarted, connection reset, timeout).
    StreamInterrupted(String),
    /// Failed to load Needle model weights from disk.
    NeedleLoad {
        path: PathBuf,
        source: std::io::Error,
    },
    /// A blocking background task panicked or was cancelled.
    TaskJoin(tokio::task::JoinError),
    /// A tool failed during execution.
    ToolExecution { tool: String, message: String },
    /// JSON serialization or deserialization failure.
    Serialization(serde_json::Error),
    /// Generic filesystem or I/O error.
    Io(std::io::Error),
}

impl fmt::Display for FernError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http(err) => write!(f, "http error: {err}"),
            Self::ApiStatus { status, body } => {
                write!(f, "llm backend returned status {status}: {body}")
            }
            Self::EmptyResponse => write!(f, "llm backend returned an empty response"),
            Self::BackendUnreachable(endpoint) => write!(
                f,
                "can't reach the llm server at {endpoint}; is llama-server running? (`fern --doctor` checks)"
            ),
            Self::StreamInterrupted(reason) => {
                write!(f, "llm reply was cut off ({reason}); try again")
            }
            Self::NeedleLoad { path, source } => {
                write!(
                    f,
                    "failed to load needle weights at '{}': {source}",
                    path.display()
                )
            }
            Self::TaskJoin(err) => write!(f, "background task failed: {err}"),
            Self::ToolExecution { tool, message } => {
                write!(f, "tool '{tool}' execution failed: {message}")
            }
            Self::Serialization(err) => write!(f, "json serialization error: {err}"),
            Self::Io(err) => write!(f, "i/o error: {err}"),
        }
    }
}

impl std::error::Error for FernError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Http(err) => Some(err),
            Self::NeedleLoad { source, .. } => Some(source),
            Self::TaskJoin(err) => Some(err),
            Self::Serialization(err) => Some(err),
            Self::Io(err) => Some(err),
            Self::ApiStatus { .. }
            | Self::EmptyResponse
            | Self::StreamInterrupted(_)
            | Self::BackendUnreachable(_)
            | Self::ToolExecution { .. } => None,
        }
    }
}

impl From<reqwest::Error> for FernError {
    fn from(err: reqwest::Error) -> Self {
        Self::Http(err)
    }
}

impl From<tokio::task::JoinError> for FernError {
    fn from(err: tokio::task::JoinError) -> Self {
        Self::TaskJoin(err)
    }
}

impl From<serde_json::Error> for FernError {
    fn from(err: serde_json::Error) -> Self {
        Self::Serialization(err)
    }
}

impl From<std::io::Error> for FernError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
