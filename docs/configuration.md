# Configuration Reference

Fern loads the first config file it finds, then applies environment overrides:

1. `./fern.toml`
2. User config file:
   - Windows: `%APPDATA%\fern\config.toml`
   - elsewhere: `$XDG_CONFIG_HOME/fern/config.toml`, else `~/.config/fern/config.toml`
3. `FERN_*` environment variables (always win)

Start from [`fern.example.toml`](../fern.example.toml). Unknown keys are ignored. Section headers (`[llm]`, etc.) are allowed for readability but don't change meaning. Lists can be TOML arrays (`["a", "b"]`) or comma-separated strings (`"a, b"`).

Run `fern --doctor` to see the effective toolsets, backends, and hotkey.

## Editing settings

- **`/config`** opens the settings editor: settings grouped by category with their current values and descriptions. Enter toggles on/off settings or edits text, ←/→ cycle choices, typing filters, Esc closes. Settings marked ↻ apply after a restart; the rest apply immediately.
- **`/config set <key> <value>`** does the same from the prompt (the `/` menu completes keys and shows current values).
- Both validate the value for the setting's type before saving, then update only that line of the config file, keeping your comments and other settings.
- **`fern --config-schema`** prints a JSON Schema of every setting, for editor autocomplete and validation. With [Taplo](https://taplo.tamasfe.dev/) / Even Better TOML, save it and point your config at it:
  ```bash
  fern --config-schema > ~/.config/fern/schema.json
  ```
  ```toml
  #:schema ./schema.json
  ```

---

## LLM backend

| Key | Env | Default | Description |
|---|---|---|---|
| `endpoint` | `FERN_ENDPOINT` | `http://localhost:9931/v1/chat/completions` | OpenAI-compatible chat completions URL. |
| `model` | `FERN_MODEL` | `ggml-org/gemma-4-E2B-it-GGUF:Q8_0` | Model name sent to the server. |
| `api_key` | `FERN_API_KEY` | none | Bearer token, if the server needs one. |
| `tool_endpoint` | `FERN_TOOL_ENDPOINT` | | Optional separate server for picking tools: a small, fast model while `endpoint` runs a larger one. Tool picks take ~0.2-0.8 s on a 2B model, and the main server pre-reads the conversation meanwhile. Empty: `endpoint` does both. |
| `tool_model` | `FERN_TOOL_MODEL` | | Model name for `tool_endpoint` (default: `model`). |
| `tool_api_key` | `FERN_TOOL_API_KEY` | | Bearer token for `tool_endpoint` (default: `api_key`). |
| `max_tokens` | `FERN_MAX_TOKENS` | `384` | Reply token cap (`0` = no cap). |
| `cache_prompt` | | `true` | Ask llama.cpp to reuse the KV cache across turns. |
| `connect_timeout_secs` | | `5` | |
| `request_timeout_secs` | | `60` | |
| `loading_wait_secs` | | `120` | How long to keep retrying while the server answers 503 "Loading model" (`0` = fail immediately). |
| `max_history_messages` | | `40` | Sliding window of past messages. |
| `max_history_tokens` | | `1200` | Estimated token budget for history. |

## Needle router

| Key | Env | Default | Description |
|---|---|---|---|
| `weights_path` | `FERN_WEIGHTS` | `weights/needle3.cact` (or `needle2.cact` if only v2 exists) | Needle weights. |
| `semantic_routing` | `FERN_SEMANTIC_ROUTING` | `true` | Find tools by meaning: a request is compared with each tool's example requests using a small embedding model, instead of by shared keywords. Ranks the tools offered to the LLM and to Needle v3, and decides (with keywords) whether a request needs a tool at all. Falls back to keywords when the model is missing; `fern --doctor` shows which is in use. Takes effect on the next start. |
| `semantic_model` | `FERN_SEMANTIC_MODEL` | `weights/potion-base-8M` | Folder of the Model2Vec embedding model (`model.safetensors`, `tokenizer.json`, `config.json`). |
| `needle_max_new_tokens` | | `96` | |
| `needle_top_k_tools` | | `3` | Tools shown to Needle per query (`0` = all). v2 ranks tools with its retrieval head; v3 ranks by keyword overlap and skips Needle entirely when no tool matches (small talk goes straight to the LLM). Fewer tools means a much shorter prompt: on an 8-core laptop v3 takes ~2-7 s with 5 tools vs ~15 s with all 18. |
| `action_router` | `FERN_ACTION_ROUTER` | `auto` | Who picks tools for requests the instant router doesn't catch. `auto`: the LLM when the server can call tools (about 1 s, accurate, sees the conversation, so "move it to 7" works); Needle, which runs locally, when the server is down or can't call tools. `llm`: only the LLM. `needle`: only Needle, to compare (the tool log records which router picked each call). Measured on an M3 MacBook Air: the LLM picks in about 1 s and gets nearly all requests right; Needle takes about 1.5 s and acts on fewer reworded requests (it passes rather than guessing wrong). |
| `llm_tool_calls` | `FERN_LLM_TOOL_CALLS` | `true` | For requests to do something that the instant router doesn't catch, offer the LLM the most relevant tools (it sees the conversation, so it can ask "what time?" and finish the job next turn). Its calls get the same argument checks. Also enables two model checks: edits in your own words to the event or reminder you just changed ("pm", "do thursday"), and questions that hint at your schedule ("am i slammed later") reading the calendar. Needs a server with tool calling (llama-server does); otherwise Needle handles requests and these checks are skipped. |
| `tool_log` | | `true` | Append every tool call (your request, the tool, its arguments, the result, whether it changed something) to `tool_log.jsonl` next to the memory file. Local only; handy for seeing exactly what ran. |
| `needle_validate_calls` | | `true` | Check every call by its arguments (required fields, parseable dates, valid choices, words you actually used) instead of Needle's confidence score, which rates many correct calls low. Unknown tools that change things fall back to the confidence check. |
| `needle_compact_schemas` | | `true` | Send Needle shorter tool descriptions (about 30% faster routing); calendar, reminders, timers, and memory keep their parameter details. |
| `tool_result_cache` | | `true` | Reuse recent read-only results: weather and web search 10 min, Wikipedia 1 day, calendar and reminder lists and file search 1 min. Changes through a tool clear its cache. |
| `learn_from_log` | | `false` | Learn from use: when the tool model had to work out a request and its one call went through, the request becomes an example for that tool (so it's found by meaning, and may run without the LLM, next time). Undo it right away and it becomes a counter-example instead. Kept in `learned_examples.json` next to the memory file (up to 500); read at startup. |
| `needle_confidence_threshold` | | `0.55` | v3 only: calls its confidence head scores below this are dropped and the query goes to the LLM (it reliably rejects calls with missing or misplaced arguments). The check costs about as much as routing itself, so it only runs for calls that change something (create, delete, play, open, ...); read-only calls (weather, search, listing the calendar) skip it. Routing decisions are also cached for 10 minutes, so repeated wording returns instantly. v2 weights have no usable confidence head and use keyword checks instead. |

## Tools

| Key | Env | Default | Description |
|---|---|---|---|
| `emoji` | `FERN_EMOJI` | `mirror` | When replies may contain emoji: `mirror` (only if your message has one), `never`, or `allow`. Enforced by Fern, since small models don't reliably follow "no emoji" instructions. |
| `chat_only` | `FERN_CHAT_ONLY` | `false` | Just the chat: hide the model and context gauge on the input box's bottom border, and the timing line under each reply. The status still appears while the server is loading or offline. |
| `theme` | `FERN_THEME` | `auto` | Terminal colors: `dark`, `light`, or `auto` (asks the terminal for its background color; falls back to `COLORFGBG`, then the system appearance in Terminal.app, then dark). Applies immediately. Input history is saved to `input_history.jsonl` next to the memory file. |
| `conversational_replies` | `FERN_CONVERSATIONAL_REPLIES` | `true` | Have the LLM phrase instant tool answers (calendar, timers, math, ...) as natural replies. Falls back to the raw answer if the LLM is unreachable. `false` keeps instant answers zero-LLM. |
| `conversational_tools` | `FERN_CONVERSATIONAL_TOOLS` | `["calendar", "reminders", "file_search", "memory", "notes"]` | Which tools' instant answers get phrased by the LLM (`all` for every tool). Exact results like math, timers, volume, and media stay verbatim by default: they're instant, and the LLM can't alter them. |
| `toolsets` | `FERN_TOOLSETS` | every toolset available on this platform | Any of `core`, `web`, `dev`, `system`, `apple`, `caldav` (`macos` is an alias for `apple`). Unknown or unavailable names are skipped with a warning. If two toolsets provide the same tool id, the later one wins. |
| `disabled_tools` | `FERN_DISABLED_TOOLS` | none | Tool ids to leave out, e.g. `["shell", "screen_ocr"]`. |
| `news_feeds` | | BBC, NPR, the Guardian | News feeds (RSS, Atom, or JSON Feed addresses) the `news` tool reads. The same story from several feeds is shown once. |
| `media_player` | `FERN_MEDIA_PLAYER` | macOS: `Music`; Linux: active MPRIS player | Default player for `media_control` when a request doesn't name one. On Linux this is a `playerctl` player name (`spotify`, `firefox`, `vlc`). Ignored on Windows. |
| `ocr_backend` | `FERN_OCR_BACKEND` | `auto` | `auto` (Apple Vision on macOS, built-in Windows OCR on Windows, else Tesseract), `vision`, `windows`, or `tesseract`. |
| `search_backend` | `FERN_SEARCH_BACKEND` | `duckduckgo` | `duckduckgo` (HTML results + Instant Answers, no key) or `searxng`. |
| `searxng_url` | `FERN_SEARXNG_URL` | none | Base URL of a SearXNG instance (JSON output must be enabled under `search.formats`). |
| `calendar_backend` | `FERN_CALENDAR_BACKEND` | `auto` | macOS: `auto` (EventKit when compiled in, else AppleScript), `native`, or `applescript`. |
| `reminders_backend` | `FERN_REMINDERS_BACKEND` | `auto` | Same values as `calendar_backend`. |

### CalDAV (`caldav` toolset)

Give Fern your CalDAV server and it finds your calendar and task list: it follows `.well-known/caldav` to your account, then your calendar home, and uses the first collection that holds events and the first that holds tasks (one that holds only them, when there is one). To pick specific collections, set their URLs instead. Use an app password where your provider offers one, and prefer the environment variable for it.

| Key | Env | Description |
|---|---|---|
| `caldav_server` | `FERN_CALDAV_SERVER` | Server to find your collections on, e.g. `caldav.fastmail.com`, `caldav.icloud.com`, or `https://cloud.example.com/remote.php/dav` (enables `calendar` and `reminders`). |
| `caldav_calendar_url` | `FERN_CALDAV_CALENDAR_URL` | Calendar collection (enables `calendar`), e.g. `https://caldav.fastmail.com/dav/calendars/user/you@fastmail.com/<id>/` or Nextcloud's `https://cloud.example.com/remote.php/dav/calendars/<user>/personal/`. |
| `caldav_tasks_url` | `FERN_CALDAV_TASKS_URL` | Task-list (VTODO) collection (enables `reminders`). |
| `caldav_username` | `FERN_CALDAV_USERNAME` | |
| `caldav_password` | `FERN_CALDAV_PASSWORD` | Password or app password. |

Times with a `TZID` are read as local wall-clock time (Fern doesn't bundle a timezone database); UTC times are converted exactly.

Tool ids: `calculator`, `memory`, `timer`, `weather`, `wikipedia`, `web_search`, `git_status`, `shell`, `volume`, `media_control`, `system_state`, `app_control`, `file_search`, `screen_ocr`, `shortcuts`, `calendar`, `reminders`, `notes`.

## Context & privacy

| Key | Env | Default | Description |
|---|---|---|---|
| `memory_path` | `FERN_MEMORY_PATH` | `<config dir>/memory.json` | Persistent memory store. |
| `memory_autosave` | | `ask` | Facts you mention in passing ("i live in denver", "my sister's name is maya"). `ask`: Fern offers to remember them, and a yes saves them (undo works); `quiet`: saved and mentioned; `off`: only when you ask. Facts you turn down aren't offered again. Passwords, money, and health details are never saved this way. |
| `screen_context` | | `true` | Let "this" mean the page open in your browser: "summarize this" reads it, "remind me about this tomorrow" titles the reminder after it and keeps the link in its notes. Read only when a request refers to it (Safari and Chromium browsers on macOS; the first use asks macOS for permission to control the browser). Incognito windows in Chromium browsers are skipped; Safari doesn't say which windows are private. |
| `screen_context_exclude` | | `[]` | Apps "this" never reads from, by name (`["1Password", "Messages"]`). |
| `context_providers` | `FERN_CONTEXT_PROVIDERS` | `["time", "battery", "network"]` | Live context available to LLM turns: any of `time`, `battery`, `network`, `clipboard`, `active_app`. Works on macOS, Linux, and Windows. Only `time` is always sent; the others are included only when your message is about them (battery/charging, wifi/internet, clipboard/copied, app/window), so the model doesn't bring them up unprompted. |
| `clipboard_context` | `FERN_CLIPBOARD_CONTEXT` | `false` | Shortcut for adding `clipboard` to `context_providers`. |

## Voice

| Key | Env | Default | Description |
|---|---|---|---|
| `hotkey` | `FERN_HOTKEY` | macOS: `option+space`; Linux/Windows: `ctrl+alt+space` | Daemon shortcut. macOS supports `option+space` and `cmd+shift+f`. Linux (X11) and Windows accept any combo like `super+shift+f` or `ctrl+alt+k`. `enter` always uses the Enter-key fallback. Where global hotkeys aren't possible (Wayland), bind `fern --listen` to a desktop shortcut instead. |
| `tts_enabled` | `FERN_TTS` | `false` | Speak replies in single-shot mode (toggle with `/speak` in the REPL). |
| `tts_voice` | `FERN_VOICE` | system default | `say -v` voice (macOS), `espeak-ng -v` voice (Linux), or SAPI voice name (Windows). |
| `tts_engine` | | `system` | `system` (the OS voice) or `caramel` (the Caramel-2 voice, if installed; see [caramel.md](caramel.md)). |
| `caramel_voice` | | `caramel-2-female` | `caramel-2-female` or `caramel-2-male`. |
| `caramel_quality` | | `best` | `fast`, `balanced`, `high`, or `best`: higher sounds smoother but starts speaking later ([caramel.md](caramel.md)). |
| `caramel_dir` | | `~/.local/share/fern/caramel-2` | Where Caramel-2 is installed. |
| `whisper_model_path` | `FERN_WHISPER_MODEL` | `weights/ggml-base.en.bin` | Model for `whisper-cli`. |
| `whisper_server_url` | `FERN_WHISPER_URL` | none | Use a running `whisper-server` instead of `whisper-cli`. |

---

## Cargo features (compile time)

Runtime settings choose between what was compiled in. Cargo features decide what gets compiled:

| Feature | Default | Effect |
|---|---|---|
| `macos` | on | Builds the `apple` toolset (Shortcuts, Calendar, Reminders, Notes). No-op off macOS. |
| `eventkit` | on | Native EventKit for Calendar & Reminders. Off: AppleScript only. |
| `vision` | on | Apple Vision OCR. Off: Tesseract only. |
| `hotkey` | on | Global hotkeys on Linux (X11) and Windows. Off: the daemon uses Enter. |
| `semantic` | on | Finding tools by meaning (Model2Vec). Off: tools are ranked by keywords. |

`cargo build --release --no-default-features` builds just the cross-platform core.
