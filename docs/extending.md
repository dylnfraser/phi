# Extending Fern

Fern is a library crate with a thin binary on top. Everything the binary wires up (tools, toolsets, OS backends, STT, hotkeys, the LLM backend) is a trait or a plain struct you can swap out.

---

## Add a tool

Implement [`Tool`](../src/tools/tool.rs). Return `ToolOutput::Direct` to answer without the LLM, or `ToolOutput::Context` to hand the text to the LLM.

```rust
use fern::{BoxFuture, Tool, ToolOutput, ToolSchema};
use serde_json::{Value, json};

pub struct DiceTool {
    schema: ToolSchema,
}

impl DiceTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "dice",
                "Roll an n-sided die.",
                json!({
                    "type": "object",
                    "properties": { "sides": { "type": "integer", "minimum": 2 } },
                    "required": ["sides"]
                }),
            ),
        }
    }
}

impl Tool for DiceTool {
    fn id(&self) -> &str {
        "dice"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        Box::pin(async move {
            let sides = args["sides"].as_u64().ok_or("missing 'sides'")?;
            let roll = 1 + (chrono::Utc::now().timestamp_subsec_nanos() as u64 % sides);
            Ok(ToolOutput::Direct(format!("rolled a {roll}")))
        })
    }
}
```

Register it on the model: `model.register_tool(DiceTool::new())`. For quick one-offs, `FnTool` wraps a closure.

If the tool needs instant routing for fixed phrases, add a pattern to [`fast_router.rs`](../src/tools/fast_router.rs). The router only uses a route when its tool is registered, so the pattern is harmless when the tool is turned off.

## Add a toolset

Toolsets live in [`toolsets.rs`](../src/toolsets.rs):

1. Add a variant to `Toolset` and to `Toolset::ALL`, with a `name()` and `description()`.
2. Return its tools from `toolset_tools`.
3. If it only works on some platforms, gate it in `Toolset::available()`. For compile-time gating, put the code behind a Cargo feature or `cfg(...)` the way the `apple` toolset uses `cfg(fern_macos)`.

Users can then list it in `toolsets = [...]`, and `fern --doctor` reports it.

## Support another OS or desktop

All system tools (`volume`, `media_control`, `system_state`, `app_control`, `file_search`, `screen_ocr`) delegate to [`SystemBackend`](../src/system/mod.rs). Every method has a default: unsupported actions report an error, and file search walks the home directory. Override only what your platform can do:

```rust
use std::{path::PathBuf, sync::Arc};

use fern::{BoxFuture, SystemBackend, VolumeTool, platform::run_cmd};

struct SwaySystem;

impl SystemBackend for SwaySystem {
    fn name(&self) -> &'static str {
        "sway"
    }

    fn capture_screen(&self, path: PathBuf) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move {
            let target = path.to_string_lossy().into_owned();
            run_cmd("grim", &[&target]).await.map(|_| ())
        })
    }
}

let backend: Arc<dyn SystemBackend> = Arc::new(SwaySystem);
model.register_tool(VolumeTool::new().with_backend(backend.clone()));
```

To make it the default for an OS, add a module under `src/system/` and return it from `default_backend()`.

Helpers in [`platform.rs`](../src/platform.rs) are useful here: `run`/`run_cmd` (run a command, return stdout or a readable error), `powershell` (base64-encoded scripts, so quoting is safe), `which`, `notify`, and `Os::current()`.

## Swap other components

| Component | Trait / type | Built-ins |
|---|---|---|
| LLM | `LlmBackend` | `OpenAiCompatBackend` (llama.cpp, Ollama, LM Studio, vLLM, hosted APIs) |
| Speech-to-text | `SttProvider` | `WhisperServerStt`, `WhisperCliStt` |
| Activation | `HotkeyTrigger` | `MacOsHotkeyTrigger`, `GlobalHotkeyTrigger`, `EnterKeyTrigger` (`start_trigger` picks one) |
| Live context | `ContextProvider` / `Dynamic` | time, macOS battery/Wi-Fi/clipboard |
| OCR | `OcrBackend` | Apple Vision, Tesseract |
| Calendar/Reminders | `AppleBackend` | EventKit, AppleScript |

## Using Fern as a library

`fern::build_tools(&config, &memory, workdir)` returns the configured tools, so an embedding app gets the same toolset behavior as the CLI:

```rust
let config = fern::FernConfig::load()?;
let memory = fern::MemoryStore::load(&config.memory_path)?;
let (tools, _skipped) = fern::build_tools(&config, &memory, std::env::current_dir()?);
for tool in tools {
    model.register_tool_arc(tool);
}
```
