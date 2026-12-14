use std::{
    io::{self, Write},
    path::PathBuf,
    sync::Arc,
};

use serde_json::{Value, json};
use tokio::process::Command;

use crate::{
    BoxFuture,
    tools::{Tool, ToolOutput, ToolSchema},
};

/// Queries concise Git branch & working tree status in a repository.
pub struct GitStatusTool {
    schema: ToolSchema,
    default_repo: PathBuf,
}

impl GitStatusTool {
    pub fn new(default_repo: impl Into<PathBuf>) -> Self {
        Self {
            schema: ToolSchema::new(
                "git_status",
                "Inspect git branch and modified/untracked files in a repository.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Optional repository path (defaults to current workspace)"
                        }
                    }
                }),
            ),
            default_repo: default_repo.into(),
        }
    }
}

impl Tool for GitStatusTool {
    fn id(&self) -> &str {
        "git_status"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let repo_path = args
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| self.default_repo.clone());

        Box::pin(async move {
            let out = Command::new("git")
                .args(["status", "--short", "--branch"])
                .current_dir(&repo_path)
                .output()
                .await
                .map_err(|e| format!("failed to execute git: {e}"))?;

            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                Ok(ToolOutput::Context(if text.is_empty() {
                    "clean working tree".to_owned()
                } else {
                    text
                }))
            } else {
                Err(String::from_utf8_lossy(&out.stderr).trim().to_owned())
            }
        })
    }
}

/// Confirmation callback invoked before executing a shell command.
pub type ConfirmFn = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// App-wide approval prompt (set by full-screen UIs, which own the terminal).
fn confirm_handler() -> &'static std::sync::RwLock<Option<ConfirmFn>> {
    static HANDLER: std::sync::OnceLock<std::sync::RwLock<Option<ConfirmFn>>> =
        std::sync::OnceLock::new();
    HANDLER.get_or_init(|| std::sync::RwLock::new(None))
}

/// Routes [`ShellTool::interactive`] approvals through `handler` instead of a
/// stdin prompt (`None` restores the stdin prompt). The TUI installs one that
/// asks inside its input area.
pub fn set_confirm_handler(handler: Option<ConfirmFn>) {
    *confirm_handler().write().unwrap_or_else(|p| p.into_inner()) = handler;
}

/// Sandboxed shell command runner requiring explicit user confirmation before
/// execution and blocking destructive patterns.
pub struct ShellTool {
    schema: ToolSchema,
    confirm: ConfirmFn,
}

impl ShellTool {
    /// Creates a `ShellTool` that prompts the user on stdin/stdout for `[y/N]` confirmation.
    pub fn interactive() -> Self {
        Self::with_confirm(Arc::new(|cmd| {
            let handler = confirm_handler()
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            if let Some(handler) = handler {
                return handler(cmd);
            }
            eprint!("fern wants to run: `{cmd}` — allow? [y/N]: ");
            let _ = io::stderr().flush();
            let mut line = String::new();
            io::stdin().read_line(&mut line).is_ok()
                && matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
        }))
    }

    /// Creates a `ShellTool` with a custom confirmation callback (ideal for UIs or tests).
    pub fn with_confirm(confirm: ConfirmFn) -> Self {
        Self {
            schema: ToolSchema::new(
                "shell",
                "Run a local shell command after receiving explicit user confirmation.",
                json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to execute"
                        }
                    },
                    "required": ["command"]
                }),
            ),
            confirm,
        }
    }
}

/// Rejects obviously destructive shell patterns before even prompting the user.
pub fn is_blocked_command(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    const BLOCKED: &[&str] = &[
        "rm -rf /",
        "rm -rf ~",
        "mkfs",
        "dd if=",
        ":(){",
        "shutdown",
        "reboot",
        "diskutil erase",
    ];
    BLOCKED.iter().any(|pat| lower.contains(pat))
}

impl Tool for ShellTool {
    fn id(&self) -> &str {
        "shell"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let cmd = args
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();

        Box::pin(async move {
            if cmd.is_empty() {
                return Err("missing 'command'".to_owned());
            }
            if is_blocked_command(&cmd) {
                return Err(format!("blocked dangerous command: '{cmd}'"));
            }

            let confirm = Arc::clone(&self.confirm);
            let cmd_check = cmd.clone();
            let approved = tokio::task::spawn_blocking(move || confirm(&cmd_check))
                .await
                .unwrap_or(false);

            if !approved {
                return Ok(ToolOutput::Context(format!(
                    "user declined running command: {cmd}"
                )));
            }

            let out = Command::new("sh")
                .args(["-c", &cmd])
                .output()
                .await
                .map_err(|e| format!("failed to run command: {e}"))?;

            let stdout = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            if out.status.success() {
                let text = if stdout.is_empty() {
                    "(command succeeded with no output)".to_owned()
                } else {
                    stdout.chars().take(2000).collect()
                };
                Ok(ToolOutput::Context(text))
            } else {
                Err(format!(
                    "exit {}: {}",
                    out.status.code().unwrap_or(-1),
                    if stderr.is_empty() { stdout } else { stderr }
                ))
            }
        })
    }
}
