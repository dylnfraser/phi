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

### Teach Fern how people ask for it

Fern finds tools by comparing a request with each tool's example requests, so give yours a [manifest](../src/tools/manifest.rs): 15–30 ways people would actually ask (slang, typos, indirect ones like "it's way too loud"), what each action does, and what kind of value each parameter holds. No keyword lists or router code are needed.

```rust
use fern::tools::manifest::{Effect, Example, Manifest, ParamKind};

let manifest = Manifest {
    examples: ["roll a d20", "roll a six sided die", "give me a random number from 1 to 12", "flip a die for me"]
        .map(|text| Example { text: text.into(), action: None, prev_tool: None })
        .to_vec(),
    // Requests that look similar but aren't for this tool.
    counter_examples: vec!["roll down the windows".into()],
    effect: Effect::Read,
    kinds: [("sides".to_owned(), ParamKind::Number)].into(),
    ..Manifest::default()
};
let schema = ToolSchema::new("dice", "Roll an n-sided die.", params).with_manifest(manifest);
```

List the parameters each action uses in `params`, most important first, with `!` on required ones (`params: [("roll".into(), vec!["sides!".into()])].into()`; tools without actions use the key `""`). With `kinds`, that's enough for Fern to fill a call's arguments from a request ([`slots::fill`](../src/tools/slots.rs)) and to check calls the model makes: values of text kinds (titles, search words, places, songs, names, apps) must come from the user's words, dates must parse, and choices must be listed. Optional values the user never said are dropped before the call runs.

For a tool with actions, `cues` can list words or phrases that clearly mean each one (`"cues": {"open": ["open", "launch"], "quit": ["close", "quit"]}` in `manifests.json`). When a request's words point to one action (the longest cue found as whole words wins; a tie counts as none), the fast path uses it instead of the action of the closest example: small embedding models often can't tell short verbs apart.

For tools with an `action` parameter, give each example its action (`Example { action: Some("up".into()), .. }`) and list actions whose effect differs from the tool's in `action_effects` (for example, `list` is `Effect::Read` on a tool that otherwise changes things). Follow-ups that only make sense after the tool ("more", "cancel it") set `prev_tool` to the tool's id. Built-in tools keep theirs in [`manifests.json`](../src/tools/manifests.json).

Check new examples with the [routing bench](routing-bench.md): its consistency test fails if an example's action isn't in the schema, or if an example copies one of the held-out test requests.

If the tool also needs instant routing for fixed phrases, add a pattern to [`fast_router.rs`](../src/tools/fast_router.rs). The router only uses a route when its tool is registered, so the pattern is harmless when the tool is turned off.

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

### Replacing the calendar tool

Fern reads the calendar's listings to resolve "cancel the second one" and "20 minutes before the dentist". A replacement tool with the id `calendar` should list events as `Title (YYYY-MM-DD HH:MM-HH:MM)`, joined by `"; "` (an end on another day is written in full: `Party (2026-12-15 22:00-2026-12-16 01:00)`). The end may be left out (`Title (YYYY-MM-DD HH:MM)`), but then "after the party" can't be worked out. [`relative::listing_time`](../src/tools/relative.rs) writes the time part.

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
