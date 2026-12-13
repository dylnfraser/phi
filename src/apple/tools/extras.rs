use serde_json::{Value, json};
use tokio::process::Command;

use crate::{
    BoxFuture,
    tools::{Tool, ToolOutput, ToolSchema},
};

/// Runs or lists macOS Apple Shortcuts via `/usr/bin/shortcuts`, unlocking
/// HomeKit scenes, Focus modes, VPNs, and any user-defined automation.
pub struct ShortcutsTool {
    schema: ToolSchema,
    direct: bool,
}

impl ShortcutsTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "shortcuts",
                "Run or list Apple Shortcuts on macOS (e.g. HomeKit lights/scenes, Focus modes, custom automations).",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["run", "list"],
                            "description": "Shortcuts action"
                        },
                        "name": {
                            "type": "string",
                            "description": "Exact name of the Shortcut to run (for 'run')"
                        }
                    },
                    "required": ["action"]
                }),
            ),
            direct: true,
        }
    }

    pub fn with_direct_response(mut self, direct: bool) -> Self {
        self.direct = direct;
        self
    }

    fn wrap(&self, text: String) -> ToolOutput {
        if self.direct {
            ToolOutput::Direct(text)
        } else {
            ToolOutput::Context(text)
        }
    }
}

impl Default for ShortcutsTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for ShortcutsTool {
    fn id(&self) -> &str {
        "shortcuts"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("list")
            .to_ascii_lowercase();
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();

        Box::pin(async move {
            match action.as_str() {
                "list" => {
                    let out = Command::new("shortcuts")
                        .arg("list")
                        .output()
                        .await
                        .map_err(|e| format!("failed to run shortcuts: {e}"))?;
                    if !out.status.success() {
                        return Err(String::from_utf8_lossy(&out.stderr).trim().to_owned());
                    }
                    let items: Vec<&str> = std::str::from_utf8(&out.stdout)
                        .unwrap_or("")
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty())
                        .take(30)
                        .collect();
                    if items.is_empty() {
                        Ok(self.wrap("no shortcuts found".to_owned()))
                    } else {
                        Ok(self.wrap(format!("shortcuts: {}", items.join(", "))))
                    }
                }
                "run" => {
                    if name.is_empty() {
                        return Err("shortcuts run requires 'name'".to_owned());
                    }
                    let out = Command::new("shortcuts")
                        .args(["run", &name])
                        .output()
                        .await
                        .map_err(|e| format!("failed to run shortcut '{name}': {e}"))?;
                    if !out.status.success() {
                        return Err(String::from_utf8_lossy(&out.stderr).trim().to_owned());
                    }
                    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                    if stdout.is_empty() {
                        Ok(self.wrap(format!("ran shortcut: {name}")))
                    } else {
                        Ok(self.wrap(stdout))
                    }
                }
                other => Err(format!("unknown shortcuts action '{other}'")),
            }
        })
    }
}
