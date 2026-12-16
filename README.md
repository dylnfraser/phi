# Fern 🌿

**Fern** is a lightweight, local-first personal intelligence and Siri alternative built in Rust. It runs on **macOS, Linux, and Windows** and is **zero-LLM-first**: common commands resolve in under a millisecond without touching a model, and a fast local LLM streams replies only when language generation is actually needed.

Everything is modular. Tools come in **toolsets** you switch on and off in `fern.toml`, OS integrations sit behind a pluggable `SystemBackend`, and Apple-specific features (EventKit, Vision, Shortcuts) are optional Cargo features that compile only on macOS. The only thing you run besides Fern is a local LLM server.

---

## How Fern Works

Fern routes every query through a cascading, KV-cache-friendly pipeline:

```
                            User Prompt
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────────┐
│ Tier -1 / Tier 0: Zero-LLM Fast Router (try_fast_route, <1ms)      │
│ • Instant local time/date, math, timers, volume, media, dark mode  │
│ • Apps, file search, lock/sleep, Shortcuts, Calendar & Reminders   │
│ • Compound "X and Y" & sequential "X then Y" chaining (≤3 hops)    │
└───────────────────────────────┬────────────────────────────────────┘
                                │ (if not handled deterministically)
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ Tool requests it misses: LLM tool calling (~1 s, sees the convo)   │
│ Server down or no tool calling: Needle 3 (V3Engine, local)         │
│ • Every call's arguments are checked against the user's words      │
│ • Concurrent multi-tool execution (JoinSet)                        │
│ • Changes are read back from the store before they're reported     │
└───────────────────────────────┬────────────────────────────────────┘
                                │
             ┌──────────────────┴──────────────────┐
             │ All matched tools returned Direct?  │
             ├── Yes ──▶ Instant Reply (0 LLM, skips dynamic ctx)
             └── No
                 │
                 ▼
┌────────────────────────────────────────────────────────────────────┐
│ Prompt Assembly (KV-Cache Optimized, Zero-Clone History)           │
│  ├─ [0]    System: Persona + Core Memory (BTreeMap, ≤15 facts)     │
│  ├─ [1..N] History: Borrowed MessageRef (msg + token budget)       │
│  └─ [N+1]  User: [live context] + [relevant memory] + [tools] + q  │
└───────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ LlmBackend (OpenAiCompatBackend — SSE Streaming + cache_prompt)    │
└───────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
      Transactional History Commit + TurnMetrics + Sentence TTS
```

### Key Architectural Highlights

- **Zero-LLM-First Battery Efficiency**: High-frequency commands (time, math, timers, volume, media, apps, dark mode, file search, shortcuts, calendar, reminders, memory) execute via `ToolOutput::Direct`, skipping dynamic context subprocesses and the LLM entirely.
- **Fern only says it did what it did**: calendar and reminder changes are read back from the store before Fern reports them ("added 'piano practice' on Work, Mon Dec 14, 6:00-7:00 PM"). If nothing changed, the LLM is told so, and a reply that still claims a change gets a correction appended. Every tool call, whether from the fast router, Needle, or the LLM, has its arguments checked first: required fields, parseable dates, and titles taken from the user's words.
- **Every change is checked after it's made**: volume (level and mute) is read back, apps are confirmed running or quit (macOS), dark mode is read back, playback reports the player's state or the new track, and memories are read back after saving. A change that didn't take is reported as a failure, never as done.
- **Undo**: "undo that" or "change it back" reverses the latest change (calendar adds, moves, and deletes; reminders; memories; timers; volume, including mute), up to 20 steps back. If the latest change can't be undone (say, opening an app), Fern says so instead of reversing an older one.
- **Three routers, each where it's best**: the instant router handles common phrasings in under a millisecond. Requests it misses go to the LLM with the most relevant tools; it sees the conversation, so "can you add an event?" → "what and when?" → "piano at 6 tomorrow, work calendar" works. Needle, which runs locally, takes over when the LLM server is down or can't call tools, so Fern keeps working offline (`action_router`: `auto`, `llm`, or `needle`).
- **Fast network tools**: web search, Wikipedia, and weather open their connections ahead of use (search and Wikipedia at startup; weather, whose server drops idle connections within seconds, as soon as your message mentions it), and a web search doesn't wait on DuckDuckGo's optional instant answer. The first weather check for a place asks wttr.in and notes its coordinates in the background; later checks for it go to Open-Meteo (~25-150 ms instead of ~550 ms+), falling back to wttr.in.
- **Tools found by meaning, not keywords**: each tool comes with example requests, what each action does (looks up, changes, or deletes), and what kind of value each parameter holds (`src/tools/manifests.json`). A small static embedding model (Model2Vec, ~30 MB, about 50 µs per request) compares a request with those examples, so "i can barely hear this" finds the volume and "scrap the gym session tomorrow" finds the calendar without either word being on a list. The same examples train a classifier, at startup in a fraction of a second, that tells requests that change something from ones that look something up, and teach how each tool is asked for, so arguments can be filled in generically: dates, durations, numbers, listed choices, and calendar names through Fern's own parsers, then places, titles, songs, and search words from what's left ("remind me tomorrow to *buy milk*", "play *not strong enough by boygenius*"). Tools without hand-written checks get their calls checked by parameter kind (titles and search words must be ones you said, dates must parse), and optional values you never said (a city the model added) are dropped. On held-out requests, the right tool is among the top 3 98% of the time (81% by keywords). The LLM is offered only the tools that fit (2.2 on average), and keyword ranking takes over if the model is missing (`semantic_routing`). See [docs/routing-bench.md](docs/routing-bench.md).
- **Tool picks that can't go astray**: the tool model must answer with a function call (the server enforces it), with a `no_tool` option, so small models can't write a call out as text. Thinking is switched off for every request (Gemma 4 otherwise deliberates for seconds when a request is ambiguous). Requests to change something ("cancel the yoga") are offered the calendar and reminders even when they share no words with them, and a tool used in the previous turn counts as what "it" means.
- **Fast tool picking**: tool requests are streamed and cut off the moment the model starts answering in text instead (~0.2 s instead of seconds), offer tools in a stable order so the server reuses its cache, and carry only the last few messages. Optionally point `tool_endpoint` at a small, fast model (e.g. Gemma E2B) while `endpoint` runs a larger one for replies; the main server pre-reads the conversation while the small one picks.
- **Dates the way people say them**: a time with no day means the next one ("6:30 pm" in the evening is tomorrow's); a bare hour from 1 to 7 means the evening ("piano at 6" is 6 PM; 8-11 stay morning, and an explicit am/pm always wins); parts of the day are understood ("6 in the morning", "tomorrow evening", "friday afternoon at 3"); today's weekday means today while the time is still ahead ("tuesday at 7pm" said on Tuesday morning) and next week otherwise; days the model adds on its own are dropped; "tmr", "dec 20", "1600", and "6:00 pm tomorrow" all parse. Misspelled days and scheduling words are fixed before routing ("wendesday", "tomrrow", "calender").
- **Answers about your schedule come from your calendar**: any question about it ("what do i have tn", "what about tmr", "am i free friday") reads the calendar that turn, even if the routers missed it, while remarks that only mention a time ("i'm so tired this morning") stay small talk; the LLM may only state events, times, and people that a tool returned in that same turn. Texting shorthand ("tn", "tmr", "wk", "pls") is understood everywhere, and "mtg"/"appt" in schedule questions; titles and quoted text keep your words.
- **"it" means the last thing you changed**: after adding or changing an event or reminder, these act on that exact item, instantly:
  - times and ranges: "update it to 7", "change it to 7:30to8", "7-10 pm", "6:30, move it", "at 6:30" (a bare time keeps its day, and "7" for a 6 PM event is 7 PM)
  - days: "add it to today", "move it to tomorrow", "friday instead", "move the piano practice from tomorrow to today" (a new day keeps the time)
  - relative moves: "push it back an hour", "make it 30 minutes earlier"
  - renames: "rename it to piano lesson", "call it standup"
  - "remove it", and "add it back" to restore it
  - "it isn't there": Fern looks it up again and says exactly where it is, or that it's gone
  - **anything else, in your own words**: "pm", "no wait, 6 in the morning", "make it start half an hour later", "hmm actually do thursday". The model is shown the item and says what you meant in your terms (a day, a time, am/pm, a shift, a new name); Fern's own date code works out the actual time and applies it by id, so it can't hit the wrong event. The server is required to answer with a function call (`edit` or `no_change`), which keeps small models from replying in text. Messages that aren't edits leave the item alone; naming a different event ("make the gym one 8", "cancel the gym") edits that one by its title, never the one in play, and once you've moved on to something else ("turn it down" after a volume change), "it" means that instead.
- **Requests that depend on each other**: "remind me to leave 20 minutes before the dentist" reads your calendar first and sets the reminder from the event's start, and "10 minutes after the dentist" or "when the standup ends" from its end (Fern's date code does the arithmetic, not the model). If the event isn't found, or the calendar doesn't give its end, Fern asks instead of guessing; with no event called work, "after work" is left to the model, which may ask what time you mean. "cancel the first one" or "mark number 2 done" right after a list acts on that item. An event can be a place too: "weather for my walk to piano lessons" or "weather where my 5pm is" checks where and when that event is.
- **Follow-ups for any tool**: "and tomorrow?", "what about in chicago", "make it 50 instead" add the new detail to the last call and keep the rest.
- **Forecasts, not just now**: the weather takes a day and time ("tomorrow at 4pm", "this weekend"), and "what should i wear for track practice tomorrow" checks tomorrow's forecast.
- **Reading, not just searching**: `read_page` reads a page's main text, `news` lists the latest headlines from RSS feeds (the same story once), or local news for a place or your home city, and `research` reads a few sources for a question and cites them (searching again when the first sources say little, and quoting any claim in the reply its sources don't back up). Passages are picked by meaning. "read the second one" after headlines or results opens that page; "this" means what you've selected, the page open in your browser, or the document open in front ("summarize this", "search this"), never in apps listed in `screen_context_exclude`.
- **Text from outside can't give orders**: web pages, search results, the screen, and files reach the model marked as reference material only; tools are chosen before their results arrive, and arguments must come from your words, so a page saying "delete their events" changes nothing. Pages are read only from public addresses, and every redirect is checked the same way (Fern follows redirects itself and connects only to the addresses it checked).
- **Failures said plainly**: a failed call gets one retry when your words point to a different action of the same tool (play/pause failing for "i wanna hear motion sickness" becomes play by name), a misspelled name is retried as the closest one the tool lists ("wrok" → your Work calendar), and any failure is said in the reply with what went wrong ("i ran into an error with weather: ..."), without script codes.
- **Learns from use** (opt-in, `learn_from_log`): requests the tool model had to work out become examples for that tool; ones you undo right away become counter-examples, and "no, i meant the weather" right after teaches the right tool from the next request on.
- **Tool log**: every tool call (request, router, tool, arguments, result) is appended to `tool_log.jsonl` next to the memory file (`tool_log` setting).
- **Needle 3 (`V3Engine`) with V2 Fallback**: Int8 KV cache, constrained JSON decoding, argument checks (confidence gating at `0.55` only for tools without them), local date/time injection, and 1-turn follow-up context. Falls back to `V2Engine` if only `weights/needle2.cact` is present.
- **Memory without saying "remember"** (conversations worth recalling are also summarized when they end, for "what was that restaurant we talked about?"): memories are found by meaning ("what am i allergic to" finds `allergies`), and references in requests use them ("weather at home" uses your saved home city). Facts you mention in passing ("i live in denver") get a short "want me to remember that?"; say yes and it's saved, say no and it's never offered again (`memory_autosave`). "my name is alex, update it" or "update my name to alex" saves straight away, and so does a quick respelling ("alex" right after "your name is alxe"). "what's my name" is answered from memory without the LLM. A different city that keeps coming up gets "did you move to austin?".
- **Tiered, TTL-Decaying Memory (`MemoryStore`)**:
  - `Core` memories (≤15) stay pinned in the static leading `system` prompt (100% KV-cache reuse).
  - `Normal` & `Ephemeral` memories support natural-language expiration (`"tomorrow at 6pm"`, `"in 2 hours"`), automatic expiry pruning, 30-day recency-decay retrieval, and `/memory stale` + `/memory prune`.
- **Modular Toolsets**: `core`, `web`, `dev`, `system`, and `apple`. Pick them with `toolsets = [...]`, drop single tools with `disabled_tools`. Unloaded tools are skipped by the fast router, so nothing breaks when a toolset is off.
- **Cross-Platform OS Control**: One `SystemBackend` trait with macOS, Linux, and Windows implementations drives volume, media, lock/sleep, apps, dark mode, file search, and screenshots. Implement the trait to support another desktop.
- **Optional Apple Ecosystem Hooks**: On macOS, Calendar & Reminders use **EventKit** in-process (via [`eventkit-rs`](https://crates.io/crates/eventkit-rs)) and screen reading uses **Apple Vision OCR** (via [`objc2-vision`](https://crates.io/crates/objc2-vision)). No Swift, no helper binaries. Each can be compiled out or switched to AppleScript.
- **Voice Pipeline**: Global push-to-talk hotkey on every desktop (`CGEventTap` on macOS, `global-hotkey` on Linux X11 and Windows, Enter-key fallback anywhere), RMS energy VAD + wake-word (`"Hey Fern"`), `whisper-server` or `whisper-cli` STT, and sentence-pipelined TTS (`say`, `espeak-ng`/`spd-say`, or Windows SAPI; on Apple Silicon, optionally the natural-sounding local [Caramel-2](docs/caramel.md) voice).
- **Telemetry & Diagnostics**: Per-turn latency, TTFT, generation speed, and zero-LLM hit rate (`/stats`, `GET /stats`), plus `fern --doctor` to see exactly which features and helper commands are available on your machine.

---

## Platform Support

| Capability | macOS | Linux | Windows |
|---|---|---|---|
| REPL, single-shot, HTTP server | ✅ | ✅ | ✅ |
| `core`, `web`, `dev` toolsets | ✅ | ✅ | ✅ |
| Volume / mute | ✅ AppleScript | ✅ `wpctl` / `pactl` / `amixer` | ✅ Core Audio |
| Media play/pause/next/previous | ✅ Music, Spotify | ✅ any MPRIS player (`playerctl`) | ✅ media keys |
| "What's playing?" | ✅ | ✅ | ✅ system media session |
| Lock screen / sleep display | ✅ | ✅ `loginctl`; `xset` (X11), KDE/GNOME/sway/Hyprland (Wayland) | ✅ |
| Open / quit apps | ✅ | ✅ `gtk-launch` / `pkill` | ✅ |
| Dark mode | ✅ | ✅ GNOME/GTK, KDE Plasma | ✅ |
| File search | ✅ Spotlight | ✅ `plocate`/`locate` | ✅ Windows Search |
| Screen OCR | ✅ Apple Vision or Tesseract | ✅ Tesseract | ✅ built-in Windows OCR or Tesseract |
| Calendar & Reminders | ✅ EventKit or CalDAV | ✅ CalDAV | ✅ CalDAV |
| Notes, Shortcuts | ✅ (`apple` toolset) | ❌ | ❌ |
| Global hotkey daemon | ✅ | ✅ X11; Wayland via `fern --listen` bound to a desktop shortcut | ✅ |
| Live context (battery, network, clipboard, active window) | ✅ | ✅ | ✅ |
| Desktop notifications (timers) | ✅ | ✅ `notify-send` | ✅ |
| Text-to-speech | ✅ `say` | ✅ `espeak-ng` / `spd-say` | ✅ SAPI |

File search always falls back to a bounded home-directory walk when no OS index is available, so it works everywhere. See [docs/platforms.md](docs/platforms.md) for per-OS setup and the optional packages each feature uses.

---

## Quick Start

1. **Install Rust** (2024 edition, 1.85+).
2. **Needle weights**: download Needle 3 (Apache-2.0, 35 MB) from [Cactus-Compute/needle3](https://huggingface.co/Cactus-Compute/needle3) into `weights/` (or set `FERN_WEIGHTS`; `weights/needle2.cact` is used as a fallback):
   ```bash
   mkdir -p weights && curl -fL -o weights/needle3.cact \
     https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/needle3.cact
   shasum -a 256 weights/needle3.cact  # c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38
   ```
3. **Start the local LLM server** (Homebrew `llama-server`; Gemma's small MTP draft model roughly doubles generation speed, and the output is unchanged):
   ```bash
   llama-server -hf ggml-org/gemma-4-E2B-it-GGUF:Q8_0 --port 9931 \
     -ngl 99 -fa on -c 4096 -np 1 --no-mmproj --cache-reuse 256 \
     --spec-type draft-mtp \
     -md "$(ls ~/.cache/huggingface/hub/models--ggml-org--gemma-4-E2B-it-GGUF/snapshots/*/mtp-gemma-4-E2B-it-Q8_0.gguf)"
   ```
   *Measured on an M3 MacBook Air: 57–62 tokens/s generation with `--spec-type draft-mtp`, vs 27 tok/s without it. Tip: `-np 2 --kv-unified` (instead of `-np 1`) gives tool picking and replies their own cached prompts in the same memory; in testing, the first reply after a tool-picking turn started ~250 ms sooner (about 0.1 s instead of 0.35 s). `-np 1` gives Fern's single conversation the whole context, and `--no-mmproj` skips the vision projector Fern doesn't use. Start once without `-md` so `-hf` downloads the model (the MTP draft file comes with it), or use `:Q4_0` on 8 GB machines.*
4. **Embedding model** (MIT, 30 MB) for finding tools by meaning; without it Fern ranks tools by keywords:
   ```bash
   mkdir -p weights/potion-base-8M && for f in config.json tokenizer.json model.safetensors; do
     curl -fL -o weights/potion-base-8M/$f \
       https://huggingface.co/minishlab/potion-base-8M/resolve/bf8b056651a2c21b8d2565580b8569da283cab23/$f
   done
   shasum -a 256 weights/potion-base-8M/model.safetensors  # f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2
   ```
5. **Check your setup**:
   ```bash
   cargo run --release -- --doctor
   ```
6. **Run Fern**:
   ```bash
   cargo run --release                  # Full-screen chat UI (or `-- --plain` for a line REPL)
   cargo run --release -- "2 + 2 * 10"  # Single-shot query
   cargo run --release -- --daemon      # Voice daemon (global hotkey or Enter)
   cargo run --release -- --listen      # One voice turn, then exit (bind to a desktop shortcut)
   cargo run --release -- --serve 9932  # Localhost HTTP API for scripts, launchers & Shortcuts
   ```

On macOS, the first Calendar/Reminders request shows the system permission prompt, the first screen read needs Screen Recording permission, and the hotkey daemon needs Accessibility permission.

> **Persistent STT:** run `whisper-server -m weights/ggml-base.en.bin --port 8178` and set `FERN_WHISPER_URL=http://127.0.0.1:8178/inference` to avoid reloading the Whisper model per utterance.
> **Portable builds:** [`.cargo/config.toml`](.cargo/config.toml) enables `-C target-cpu=native`. Use `RUSTFLAGS="" cargo build --release` for binaries that run on other CPUs.

---

## Toolsets & Built-In Tools

| Toolset | Tools | Platforms | Mode |
|---|---|---|---|
| `core` | `calculator` (`abacus`), `memory` (tiers & TTL), `timer` (async timers + desktop notifications), instant clock/date | all | Direct |
| `web` | `weather` (`wttr.in`), `wikipedia`, `web_search` (DuckDuckGo or SearXNG), `read_page` (a page's main text; public addresses only), `news` (headlines from RSS/Atom feeds), `research` (reads a few pages for a question and cites them) | all | LLM context |
| `dev` | `git_status`, `shell` (destructive blocklist + approval: a y/n prompt in the terminal UI) | all | LLM context |
| `system` | `volume`, `media_control`, `system_state`, `app_control`, `file_search`, `screen_ocr` | macOS, Linux, Windows | Direct (`screen_ocr`: LLM context) |
| `apple` | `shortcuts`, `calendar` (view a day or range; add, move, delete; find events by title or time), `reminders` (add, list, complete, reschedule, delete), `notes` (create, search, read, append) | macOS (`macos` feature) | Direct |
| `caldav` | `calendar` (view, add, move incl. time ranges, rename, delete; find events by title or time), `reminders` on any CalDAV server (Fastmail, Nextcloud, iCloud, ...) | all (needs `caldav_*` config) | Direct |

Timers are saved next to the memory file and re-armed when Fern starts again. Run `fern --doctor` to see exactly which tools and actions work on your machine, and which calendar backend is in use (CalDAV edits refuse repeating events; change those in your calendar app). Opening and quitting apps is confirmed on macOS, and on Linux and Windows when the app's process can be identified; otherwise it's reported as unconfirmed rather than done.

Every toolset available on the current platform loads by default (`caldav` adds tools only once a CalDAV URL is configured). `macos` is accepted as an alias for `apple`. If two loaded toolsets provide the same tool id, the one listed later wins, so a configured CalDAV account replaces the Apple calendar and reminders tools.

```toml
# fern.toml
toolsets = ["core", "web", "system"]   # leave out dev and apple
disabled_tools = ["screen_ocr"]
```

### Cargo Features

| Feature | Default | Adds |
|---|---|---|
| `macos` | ✅ | The `apple` toolset (Shortcuts, Calendar, Reminders, Notes). No-op on other OSes. |
| `eventkit` | ✅ | Native Calendar & Reminders via EventKit (implies `macos`). Without it, those tools use AppleScript. |
| `vision` | ✅ | On-device screen OCR via Apple Vision (implies `macos`). Without it, OCR uses Tesseract. |
| `hotkey` | ✅ | Global hotkey on Linux (X11) and Windows via `global-hotkey`. Without it, the daemon uses Enter. |
| `tui` | ✅ | Full-screen terminal UI (`ratatui`). Without it, `fern` uses the line REPL. |
| `semantic` | ✅ | Finds tools by meaning with a Model2Vec embedding model (`model2vec-rs`). Without it, tools are ranked by keywords. |

```bash
cargo build --release --no-default-features                 # minimal cross-platform core
cargo build --release --no-default-features --features macos # Apple toolset via AppleScript only
```

---

## Project Structure

```
src/
├── lib.rs                 # Public library API & BoxFuture alias
├── main.rs                # CLI entry point (REPL, single-shot, --daemon, --listen, --serve, --doctor)
├── config.rs              # FernConfig (fern.toml / user config + FERN_* env)
├── toolsets.rs            # Toolset registry (core/web/dev/system/apple) + build_tools
├── platform.rs            # Os detection, notifications, speech commands, PowerShell, `which`
├── error.rs               # Unified FernError enum
├── cli/
│   ├── tui.rs             # Full-screen chat UI (ratatui): chat, input box, status bar
│   ├── repl.rs            # Line REPL fallback & shared slash commands
│   ├── server.rs          # Zero-dep localhost HTTP API (/health, /prompt, /stats)
│   └── doctor.rs          # `fern --doctor` capability report
├── context/               # Ambient facts, live providers (system.rs), tiered MemoryStore + MemoryTool
├── system/                # Cross-platform OS control
│   ├── mod.rs             # SystemBackend trait, default_backend, output parsers
│   ├── macos.rs           # AppleScript, pmset, open, mdfind, screencapture
│   ├── linux.rs           # wpctl/pactl/amixer, playerctl, loginctl, gsettings, locate, grim/scrot
│   ├── windows.rs         # Core Audio, media keys, registry, Windows Search, CopyFromScreen
│   ├── search.rs          # Portable bounded home-directory file walk
│   └── ocr.rs             # OcrBackend (Apple Vision or Tesseract)
├── tools/
│   ├── tool.rs            # Async Tool trait, ToolSchema, ToolCall, ToolOutput, FnTool
│   ├── fast_router.rs     # Zero-LLM deterministic pattern router (<1ms)
│   ├── needle.rs          # Needle 3 + V2 fallback, confidence gating, follow-up context
│   ├── manifest.rs        # Tool manifests: example requests, effects, parameter kinds (manifests.json)
│   ├── semantic.rs        # Tool index: ranking by meaning, tool-or-chat margin (intents.json)
│   ├── heads.rs           # Small classifiers trained at startup (read or change)
│   ├── slots.rs           # Arguments filled and checked by parameter kind
│   ├── system.rs          # volume, media_control, system_state, app_control, file_search, screen_ocr
│   ├── caldav.rs          # CalDAV calendar & reminders (any server)
│   ├── calculator.rs, productivity.rs (timer, NL dates, fuzzy match), web.rs, dev.rs
├── apple/                 # Apple ecosystem (tools/context compile only with cfg(fern_macos))
│   ├── mod.rs             # AppleBackend (auto/native/applescript), osascript helpers
│   ├── eventkit.rs        # Native Calendar & Reminders (eventkit-rs)
│   ├── vision.rs          # Native OCR (objc2-vision)
│   └── tools/             # shortcuts, calendar, reminders, notes
├── model/                 # LlmBackend, OpenAiCompatBackend (SSE), Model orchestrator
└── voice/
    ├── hotkey.rs          # CGEventTap (macOS), global-hotkey (Linux/Windows), Enter fallback
    ├── vad.rs, stt.rs     # VAD, WAV writer, wake word, Whisper STT
    └── tts.rs             # TtsEngine (platform speech command), SentenceChunker
build.rs                   # Emits cfg(fern_macos) for macOS + `macos` feature
Info.plist                 # Calendar/Reminders usage strings embedded into the macOS binary
docs/                      # platforms.md, configuration.md, extending.md
tests/                     # core_tests.rs, caldav_tests.rs (all OSes), macos_tests.rs, needle_eval.rs,
                           # routing_bench.rs + data/routing.jsonl (labeled requests, held-out split)
```

---

## Terminal UI, Commands & Local HTTP API

### Terminal UI

Running `fern` in a terminal starts an inline chat. The conversation prints into your terminal's normal scrollback, so you scroll, search, and select with the terminal as usual; only the input box stays pinned at the bottom, with a status line in its border:

```
❯ what's on my calendar today?

  you've got riley's birthday today, and pilates at 8:30.
  ├─ calendar · today
  └─ 1.1s · 310 tok · 61 tok/s

· saved city: Springfield, OH

╭──────────────────────────────────────────────────────────────────╮
│ ask fern anything · / for commands                               │
╰ ● gemma-4-E2B-it · Q8_0 ─────────────────────────── ━━━━━━━━━━ 15% ╯
```

- **Replies stream in smoothly**, with a footer: one branch per tool call (the tool, its action and main argument, like `calendar · delete "piano"`, and `failed` if it errored), then the time and, for LLM replies, the tokens and generation speed (`548ms · 412 tok · 85 tok/s`). While you wait, the line above the input says what's happening ("checking your calendar", "searching the web"), or something a little sillier ("photosynthesizing", "consulting the moss") until a tool starts; the input box stays put while replies start and end.
- **Keep typing while Fern works:** messages you send during a reply are queued above the input and sent in order once it finishes. `esc` or `ctrl+c` stops the reply and puts queued messages back in the input box instead of sending them.
- **Links** in replies are underlined and clickable in terminals that support hyperlinks (iTerm, Ghostty, kitty, WezTerm), even when a URL wraps.
- **The input box grows** with your message, up to five lines.
- **Personality:** Fern answers like a quick, warm friend texting back: lowercase, short, no filler, no unprompted offers. Device context (battery, network, clipboard) is only shared with the model when you ask about it, and emoji are stripped unless you use them first (`emoji` setting).
- **Conversational replies** (on by default): instant answers from data-heavy tools (calendar, reminders, file search, memory, notes) are handed to the LLM to phrase naturally; exact results like math, timers, and volume stay verbatim and instant (`conversational_tools` setting). If the LLM is unreachable you get the raw answer instead. Turn it off with `/config set conversational_replies false` for raw, zero-LLM answers.
- **The status line**, in the input box's bottom border, shows server state (green online, yellow loading, red offline), the model, and a gauge of the context window in use (yellow past 60%, red past 85%). `chat_only` hides it unless the server needs attention.
- **Colors** follow your terminal's background (`theme`: `auto`, `dark`, `light`), with a 256-color fallback for terminals without 24-bit color.
- **Command menu:** type `/` to open it. Each entry shows the command, its arguments, a description, and its category and alias; it filters as you type and continues into subcommands (`/memory ` → list, set, delete…), setting keys with their current values (`/config set `), and memory keys (`/memory delete `). `↑`/`↓` select, `tab` completes, `enter` runs (or completes when arguments are needed), `esc` closes.
- **Settings editor:** `/config` opens an editor grouped by category. `↑`/`↓` move, `enter` toggles on/off settings or edits text, `←`/`→` cycle choices, typing filters, `esc` closes. Each setting shows its description and whether it applies immediately or after a restart (↻); changes are saved to your config file right away.
- **Resizing:** a taller or shorter window just moves the input area; your scrollback is kept. A narrower or wider window reprints the conversation wrapped to the new width (terminals reflow old lines unpredictably), which clears what was in scrollback before Fern started.
- **History:** what you send is saved to `input_history.jsonl` next to your memory file (the last 1,000 entries), so `↑`/`↓` work across restarts; `ctrl+r` searches it (type to filter, `ctrl+r` for older matches, `enter` to take one, `esc` to go back).
- **Keys:** `enter` send · `shift+enter`/`alt+enter`/`ctrl+j` newline · `↑`/`↓` history · `ctrl+r` search history · `tab` complete · `ctrl+u` delete to the start · `ctrl+c` stop the reply, then clear input, then quit · `esc` stop/clear. `/help` lists commands and keys.
- `fern --plain`, piped input, or a terminal that can't report its cursor position uses the line-based REPL instead. In a terminal it has line editing, `↑`/`↓` and `ctrl+r` over the same saved history, and shows what tool is running.

### Commands
| Command | Action |
|---|---|
| `/help` | List commands and keys |
| `/reset` | Clear conversation history |
| `/context` | Show pinned facts and history length |
| `/tools` | List registered tools |
| `/memory` | List saved memories (key, tier, value, expiry) |
| `/memory set <key> <value>` | Add or edit a memory (keeps an existing memory's tier and expiry) |
| `/memory delete <key>` | Delete a memory (`/forget <key>` also works) |
| `/remember <key> <fact>` | Save a `Core` fact that is always in context |
| `/memory review` | What Fern saved without being asked (facts you mentioned, conversation summaries), and the message each came from |
| `/memory stale` / `/memory prune` | Inspect or delete expired & stale (>90d) non-core memories |
| `/config` | Open the settings editor (lists settings in the plain REPL) |
| `/config set <key> <value>` | Change a setting and save it to that file (`conversational_replies` applies immediately; others on restart) |
| `/stats` | Turns, zero-LLM %, average latency, and last turn breakdown |
| `undo` (just type it) | Reverse the latest change: "undo", "undo that", "never mind, undo it" |
| `/speak` | Toggle spoken replies |
| `/listen` | Capture and transcribe a voice prompt |
| `/exit` | Quit Fern |

### Local HTTP API (`fern --serve 9932`)
- `GET  /health` → `{"status":"ok"}`
- `GET  /stats` → `{"total_turns":...,"zero_llm_turns":...,"zero_llm_pct":...,"avg_turn_ms":...}`
- `POST /prompt` with `{"query":"what is 15% of 84?"}` → `{"reply":"12.6","used_llm":false,"total_ms":1}`

---

## Configuration

Fern reads `./fern.toml`, else the user config file (`~/.config/fern/config.toml`, `$XDG_CONFIG_HOME/fern/config.toml`, or `%APPDATA%\fern\config.toml` on Windows), then applies `FERN_*` environment overrides. Copy [`fern.example.toml`](fern.example.toml) to get started; every option is documented in [docs/configuration.md](docs/configuration.md).

---

## Development & Testing

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --no-default-features -- -D warnings  # cross-platform core only
cargo test
# Benchmark real Needle routing + argument accuracy & latency against local weights (macOS):
cargo test --test needle_eval -- --ignored --nocapture
# Replay real multi-turn sessions against the running LLM server, with stand-in
# calendar and volume tools, checking the resulting state after every turn:
cargo test --release --test conversation_eval -- --ignored --nocapture
# Routing audit: 90 everyday requests through the instant router and Needle:
cargo test --release --test routing_audit -- --ignored --nocapture
```

CI runs format, clippy (default and no-default features), and tests on macOS, Ubuntu, and Windows. To add a tool, toolset, or OS backend, see [docs/extending.md](docs/extending.md).

---

## License

MIT or Apache-2.0.
