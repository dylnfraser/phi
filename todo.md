# Fern — Project TODOs

This checklist tracks concrete tasks and incremental milestones towards turning Fern into a full local-first Siri alternative.

---

## 1. Core Engine & Configuration

- [x] **Configurable Backend Settings**:
  - [x] Support custom endpoint, model name, timeouts, extra request body fields, and bearer tokens via `BackendConfig` / `OpenAiCompatBackend`.
  - [x] Load `FernConfig` from `./fern.toml` or the user config dir (`~/.config/fern`, `$XDG_CONFIG_HOME/fern`, `%APPDATA%\fern`) with `FERN_*` environment overrides (`FERN_ENDPOINT`, `FERN_MODEL`, `FERN_API_KEY`, `FERN_WEIGHTS`, `FERN_MAX_TOKENS`, etc.).
- [x] **Streaming Responses (SSE)**:
  - [x] Native SSE streaming (`Model::prompt_stream` / `OpenAiCompatBackend::complete_stream`) for real-time token delivery and lower perceived latency.
- [x] **Context Window & History Management**:
  - [x] Sliding window + estimated token-budget history trimming (`Model::with_max_history`, `Model::with_max_history_tokens`) with pair alignment.
  - [x] Conversation session reset (`Model::clear_history`).
- [x] **Error Handling & Resilience**:
  - [x] Unified `FernError` with HTTP status checking, explicit timeouts, and transactional history (failed turns do not corrupt history).
  - [x] Fail-fast error propagation when `needle2.cact` weights are missing or corrupted (`Needle::load`).
  - [x] Handle malformed JSON returns from Needle or LLM completions without panicking.

---

## 2. Interface & User Interaction

- [x] **Interactive CLI / REPL**:
  - [x] Interactive terminal REPL (`run_repl`) with ANSI prompt, streaming replies, and single-shot CLI mode (`fern "query"`).
  - [x] Slash commands: `/reset`, `/context`, `/tools`, `/remember`, `/forget`, `/speak`, `/listen`, `/help`, `/exit`.
- [x] **Global Hotkey & Activation**:
  - [x] Extensible `HotkeyTrigger` trait hook in `src/voice/mod.rs`.
  - [x] macOS `CGEventTap` global shortcut daemon (`MacOsHotkeyTrigger` for `Option + Space` / `Cmd + Shift + F`, launched via `fern --daemon`).
  - [x] Linux (X11) and Windows global hotkeys (`GlobalHotkeyTrigger`), Enter-key fallback (`EnterKeyTrigger`), chosen by `start_trigger`.
- [x] **Voice Pipeline (Speech-to-Text)**:
  - [x] Extensible `SttProvider` trait hook in `src/voice/mod.rs`.
  - [x] Local audio capture & transcription via `WhisperCliStt` (`sox`/`ffmpeg` + `whisper-cli` + `FERN_WHISPER_MODEL`).
  - [x] Zero-dependency RMS energy Voice Activity Detection (`VadDetector`), 16 kHz WAV writer (`write_wav_i16`), and wake-word detection (`WakeWordDetector` for `"Hey Fern"`).
- [x] **Speech Synthesis (Text-to-Speech)**:
  - [x] Local TTS (`TtsEngine`) with async playback & cancel: `say` (macOS), `espeak-ng`/`spd-say` (Linux), SAPI (Windows).
  - [x] Speech sanitizer (`sanitize_for_speech`) stripping URLs, fenced code blocks, inline backticks, and markdown links.

---

## 3. Context & Personal Knowledge

- [x] **Persistent Ambient Memory**:
  - [x] Atomic JSON persistence (`MemoryStore` at `~/.config/fern/memory.json`).
  - [x] Dynamic conversational save/list/delete via `MemoryTool` and REPL `/remember` & `/forget`.
- [x] **Dynamic macOS System Context**:
  - [x] Active focused app and window title (`macos::active_app_provider`).
  - [x] Battery level and charging status (`macos::battery_provider`).
  - [x] Network status / Wi-Fi SSID (`macos::network_provider`).
  - [x] Clipboard text reader with runtime privacy toggle (`macos::clipboard_provider`).

---

## 4. Siri Replacement Tools & Integrations

- [x] **System Automation & Control**:
  - [x] Volume and mute controls (`VolumeTool`).
  - [x] Media playback controls via Apple Music / Spotify (`MediaControlTool`).
  - [x] System states: sleep display & lock screen (`SystemStateTool`).
- [x] **Productivity & Apple Apps**:
  - [x] **Reminders & Tasks**: Create and list tasks via Apple Reminders (`RemindersTool`).
  - [x] **Calendar**: Query today's schedule via Apple Calendar (`CalendarTool`).
  - [x] **Timers & Alarms**: In-memory async Tokio timers with macOS notifications (`TimerTool`).
  - [x] **Notes**: Quick capture note-taking via Apple Notes (`NotesTool`).
- [x] **Information & Web Queries**:
  - [x] Weather tool via `wttr.in` (`WeatherTool`).
  - [x] Web search tool via DuckDuckGo Instant Answers (`WebSearchTool`).
  - [x] Wikipedia summary lookup (`WikipediaTool`).
- [x] **Developer & Shell Tools**:
  - [x] Sandboxed shell command runner with destructive blocklist and explicit user confirmation (`ShellTool`).
  - [x] Git status and repo quick lookup (`GitStatusTool`).

---

## 5. Architecture & Code Quality

- [x] Write integration and unit tests for:
  - [x] `Ambient` context thread safety and mutations.
  - [x] `Dynamic` context execution (sync, async, and TTL caching).
  - [x] `Needle` tool schema generation, parsing, trivial pre-filter, and concurrent multi-tool routing.
  - [x] `Abacus` calculator tool evaluations (`CalculatorTool`).
  - [x] `Model` KV-cache-friendly prompt assembly, SSE streaming, warmup, transactional history, and token-budget trimming.
  - [x] `FernConfig`, `MemoryStore`/`MemoryTool`, `sanitize_for_speech`, `parse_slash_command`, `TimerTool`, `ShellTool`, `HotkeyCombo`, `VadDetector`/`write_wav_i16`, `WakeWordDetector`, and `clean_whisper_transcript`.
- [x] Expose a clean library crate API (`lib.rs`) alongside the binary (`main.rs`).
- [x] Add CI workflow (`.github/workflows/ci.yml`) for `cargo fmt`, `cargo clippy`, and `cargo test`.

---

## 6. Cross-Platform & Modularity

- [x] Toolsets (`core`, `web`, `dev`, `system`, `apple`) selectable via `toolsets` / `disabled_tools` config.
- [x] Cargo features: `macos`, `eventkit`, `vision`, `hotkey`; `--no-default-features` builds a minimal core.
- [x] Native Calendar & Reminders via `eventkit-rs`; Apple Vision OCR via `objc2-vision` (no Swift, no helper binaries).
- [x] `SystemBackend` trait with macOS, Linux, and Windows backends (volume, media, lock/sleep, apps, dark mode, file search, screenshots).
- [x] OCR backend selection (`ocr_backend`: Apple Vision or Tesseract).
- [x] Desktop notifications and microphone capture per platform.
- [x] `fern --doctor` capability report.
- [x] rustls TLS (no OpenSSL dependency on Linux/Windows).
- [x] CI on macOS, Ubuntu, and Windows.
- [x] "What's playing?" on Windows (`GlobalSystemMediaTransportControlsSessionManager`).
- [x] Windows.Media.Ocr as a built-in Windows OCR backend (no Tesseract install).
- [x] KDE dark mode and display sleep on Wayland (KDE, GNOME, sway, Hyprland, wlopm).
- [x] `fern --listen` for desktop-shortcut activation where global hotkeys are unavailable (Wayland).
- [ ] Native Wayland global hotkeys (via `xdg-desktop-portal` GlobalShortcuts).
- [x] Cross-platform calendar/reminders via CalDAV (`caldav` toolset) behind the same tool ids.
- [ ] Ask `eventkit-rs` upstream to make `clap` optional (it is only used by their CLI binary).
- [x] Battery, network, clipboard, and active-window context providers on macOS, Linux, and Windows (`context_providers`).
- [x] Wait for llama-server while it loads the model (503 retry) and retry streams cut off before output.
- [x] Real web results (DuckDuckGo HTML + Instant Answers) with an optional SearXNG backend.
- [x] v2 Needle intent gating to stop unrelated side-effecting tool calls.
- [x] CalDAV collection auto-discovery (`.well-known/caldav`, principal lookup): `caldav_server`.
