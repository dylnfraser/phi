# Configuration Reference

Fern loads the first config file it finds, then applies environment overrides:

1. `./fern.toml`
2. User config file:
   - Windows: `%APPDATA%\fern\config.toml`
   - elsewhere: `$XDG_CONFIG_HOME/fern/config.toml`, else `~/.config/fern/config.toml`
3. `FERN_*` environment variables (always win)

Start from [`fern.example.toml`](../fern.example.toml). Unknown keys are ignored. Section headers (`[llm]`, etc.) are allowed for readability but don't change meaning. Lists can be TOML arrays (`["a", "b"]`) or comma-separated strings (`"a, b"`).

Run `fern --doctor` to see the effective toolsets, backends, and hotkey.

---

## LLM backend

| Key | Env | Default | Description |
|---|---|---|---|
| `endpoint` | `FERN_ENDPOINT` | `http://localhost:9931/v1/chat/completions` | OpenAI-compatible chat completions URL. |
| `model` | `FERN_MODEL` | `ggml-org/gemma-4-E2B-it-GGUF:Q8_0` | Model name sent to the server. |
| `api_key` | `FERN_API_KEY` | none | Bearer token, if the server needs one. |
| `max_tokens` | `FERN_MAX_TOKENS` | `384` | Reply token cap (`0` = no cap). |
| `cache_prompt` | | `true` | Ask llama.cpp to reuse the KV cache across turns. |
| `connect_timeout_secs` | | `5` | |
| `request_timeout_secs` | | `60` | |
| `max_history_messages` | | `40` | Sliding window of past messages. |
| `max_history_tokens` | | `1200` | Estimated token budget for history. |

## Needle router

| Key | Env | Default | Description |
|---|---|---|---|
| `weights_path` | `FERN_WEIGHTS` | `weights/needle3.cact` (or `needle2.cact` if only v2 exists) | Needle weights. |
| `needle_max_new_tokens` | | `96` | |
| `needle_top_k_tools` | | `5` | Tools shown to Needle per query (`0` = all). |
| `needle_confidence_threshold` | | `0.55` | Calls below this confidence go to the LLM. |

## Tools

| Key | Env | Default | Description |
|---|---|---|---|
| `toolsets` | `FERN_TOOLSETS` | every toolset available on this platform | Any of `core`, `web`, `dev`, `system`, `apple` (`macos` is an alias for `apple`). Unknown or unavailable names are skipped with a warning. |
| `disabled_tools` | `FERN_DISABLED_TOOLS` | none | Tool ids to leave out, e.g. `["shell", "screen_ocr"]`. |
| `media_player` | `FERN_MEDIA_PLAYER` | macOS: `Music`; Linux: active MPRIS player | Default player for `media_control` when a request doesn't name one. On Linux this is a `playerctl` player name (`spotify`, `firefox`, `vlc`). Ignored on Windows. |
| `ocr_backend` | `FERN_OCR_BACKEND` | `auto` | `auto` (Apple Vision when compiled in, else Tesseract), `vision`, or `tesseract`. |
| `calendar_backend` | `FERN_CALENDAR_BACKEND` | `auto` | macOS: `auto` (EventKit when compiled in, else AppleScript), `native`, or `applescript`. |
| `reminders_backend` | `FERN_REMINDERS_BACKEND` | `auto` | Same values as `calendar_backend`. |

Tool ids: `calculator`, `memory`, `timer`, `weather`, `wikipedia`, `web_search`, `git_status`, `shell`, `volume`, `media_control`, `system_state`, `app_control`, `file_search`, `screen_ocr`, `shortcuts`, `calendar`, `reminders`, `notes`.

## Context & privacy

| Key | Env | Default | Description |
|---|---|---|---|
| `memory_path` | `FERN_MEMORY_PATH` | `<config dir>/memory.json` | Persistent memory store. |
| `clipboard_context` | `FERN_CLIPBOARD_CONTEXT` | `false` | macOS: include clipboard text in LLM context. |

## Voice

| Key | Env | Default | Description |
|---|---|---|---|
| `hotkey` | `FERN_HOTKEY` | macOS: `option+space`; Linux/Windows: `ctrl+alt+space` | Daemon shortcut. macOS supports `option+space` and `cmd+shift+f`. Linux (X11) and Windows accept any combo like `super+shift+f` or `ctrl+alt+k`. `enter` always uses the Enter-key fallback. |
| `tts_enabled` | `FERN_TTS` | `false` | Speak replies in single-shot mode (toggle with `/speak` in the REPL). |
| `tts_voice` | `FERN_VOICE` | system default | `say -v` voice (macOS), `espeak-ng -v` voice (Linux), or SAPI voice name (Windows). |
| `whisper_model_path` | `FERN_WHISPER_MODEL` | `weights/ggml-base.en.bin` | Model for `whisper-cli`. |
| `whisper_server_url` | `FERN_WHISPER_URL` | none | Use a running `whisper-server` instead of `whisper-cli`. |

---

## Cargo features (compile time)

Runtime settings choose between what was compiled in. Cargo features decide what gets compiled:

| Feature | Default | Effect |
|---|---|---|
| `macos` | on | Builds the `apple` toolset and macOS context providers. No-op off macOS. |
| `eventkit` | on | Native EventKit for Calendar & Reminders. Off: AppleScript only. |
| `vision` | on | Apple Vision OCR. Off: Tesseract only. |
| `hotkey` | on | Global hotkeys on Linux (X11) and Windows. Off: the daemon uses Enter. |

`cargo build --release --no-default-features` builds just the cross-platform core.
