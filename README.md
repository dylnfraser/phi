# Phi

Phi is a personal assistant that runs on your own computer. Think Siri, but local. It's written in Rust and works on macOS, Linux, and Windows.

Simple requests ("set a timer for ten minutes", "turn it down", "what's 15% of 84") are handled by plain code in under a millisecond. Anything harder goes to a small language model on your machine. The only other thing you need to run is a local LLM server.

```
❯ what's on my calendar today?

  you've got riley's birthday today, and pilates at 8:30.
  ├─ calendar · today
  └─ 1.1s · 310 tok · 61 tok/s
```

Some things it does:

- Manages your calendar and reminders, and understands "push it back an hour" or "actually, friday instead".
- Reads changes back before saying they're done, so it doesn't claim to have added an event that isn't there. "undo that" works too.
- Controls volume, music, apps, and dark mode, and finds files.
- Checks the weather, reads the news, searches the web, and summarizes the page you're looking at.
- Remembers what you tell it, and forgets it when you ask.
- Listens and talks, if you want it to.

## How it works

Each request goes through up to three steps, and stops at the first one that can answer it:

1. The instant router matches common phrasings without using a model.
2. If that misses, the LLM picks a tool. If the server is down or can't call tools, [Needle](https://huggingface.co/Cactus-Compute/needle3), a tiny local model, does it instead. Either way, arguments are checked against what you actually said before anything runs.
3. If the result needs explaining, or you're just chatting, the LLM writes the reply.

[docs/how-it-works.md](docs/how-it-works.md) has the details.

## Getting started

1. Install Rust (2024 edition, 1.85+).
2. Needle weights: download Needle 3 (Apache-2.0, 35 MB) from [Cactus-Compute/needle3](https://huggingface.co/Cactus-Compute/needle3) into `weights/` (or set `PHI_WEIGHTS`; `weights/needle2.cact` is used as a fallback):
   ```bash
   mkdir -p weights && curl -fL -o weights/needle3.cact \
     https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/needle3.cact
   shasum -a 256 weights/needle3.cact  # c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38
   ```
3. Start the local LLM server (Homebrew `llama-server`; Gemma's small MTP draft model roughly doubles generation speed, and the output is unchanged):
   ```bash
   llama-server -hf ggml-org/gemma-4-E2B-it-GGUF:Q8_0 --port 9931 \
     -ngl 99 -fa on -c 4096 -np 1 --no-mmproj --cache-reuse 256 \
     --spec-type draft-mtp \
     -md "$(ls ~/.cache/huggingface/hub/models--ggml-org--gemma-4-E2B-it-GGUF/snapshots/*/mtp-gemma-4-E2B-it-Q8_0.gguf)"
   ```
   Run it once without `-md` first so `-hf` can download the model; the draft file comes with it. On an 8 GB machine use `:Q4_0`. An M3 MacBook Air does 57-62 tokens/s with the draft model and 27 without. There are more server tips in [docs/how-it-works.md](docs/how-it-works.md#llama-server-flags).
4. Embedding model (MIT, 30 MB) for finding tools by meaning; without it Phi ranks tools by keywords:
   ```bash
   mkdir -p weights/potion-base-8M && for f in config.json tokenizer.json model.safetensors; do
     curl -fL -o weights/potion-base-8M/$f \
       https://huggingface.co/minishlab/potion-base-8M/resolve/bf8b056651a2c21b8d2565580b8569da283cab23/$f
   done
   shasum -a 256 weights/potion-base-8M/model.safetensors  # f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2
   ```
5. Check your setup:
   ```bash
   cargo run --release -- --doctor
   ```
6. Run Phi:
   ```bash
   cargo run --release                  # Full-screen chat UI (or `-- --plain` for a line REPL)
   cargo run --release -- "2 + 2 * 10"  # Single-shot query
   cargo run --release -- --daemon      # Voice daemon (global hotkey or Enter)
   cargo run --release -- --listen      # One voice turn, then exit (bind to a desktop shortcut)
   cargo run --release -- --serve 9932  # Localhost HTTP API for scripts, launchers & Shortcuts
   ```

On macOS, the first Calendar/Reminders request shows the system permission prompt, the first screen read needs Screen Recording permission, and the hotkey daemon needs Accessibility permission.

To avoid reloading the Whisper model for every utterance, run `whisper-server -m weights/ggml-base.en.bin --port 8178` and set `PHI_WHISPER_URL=http://127.0.0.1:8178/inference`.

[`.cargo/config.toml`](.cargo/config.toml) enables `-C target-cpu=native`. Use `RUSTFLAGS="" cargo build --release` for binaries that run on other CPUs.

## Platforms

| Capability | macOS | Linux | Windows |
|---|---|---|---|
| REPL, single-shot, HTTP server | yes | yes | yes |
| `core`, `web`, `dev` toolsets | yes | yes | yes |
| Volume / mute | AppleScript | `wpctl` / `pactl` / `amixer` | Core Audio |
| Media play/pause/next/previous | Music, Spotify | any MPRIS player (`playerctl`) | media keys |
| "What's playing?" | yes | yes | system media session |
| Lock screen / sleep display | yes | `loginctl`; `xset` (X11), KDE/GNOME/sway/Hyprland (Wayland) | yes |
| Open / quit apps | yes | `gtk-launch` / `pkill` | yes |
| Dark mode | yes | GNOME/GTK, KDE Plasma | yes |
| File search | Spotlight | `plocate`/`locate` | Windows Search |
| Screen OCR | Apple Vision or Tesseract | Tesseract | built-in Windows OCR or Tesseract |
| Calendar & Reminders | EventKit or CalDAV | CalDAV | CalDAV |
| Notes, Shortcuts | yes (`apple` toolset) | no | no |
| Global hotkey daemon | yes | X11; Wayland via `phi --listen` bound to a desktop shortcut | yes |
| Live context (battery, network, clipboard, active window) | yes | yes | yes |
| Desktop notifications (timers) | yes | `notify-send` | yes |
| Text-to-speech | `say` | `espeak-ng` / `spd-say` | SAPI |

File search falls back to walking your home directory when there's no OS index. Per-OS setup and optional packages are in [docs/platforms.md](docs/platforms.md).

## Tools

| Toolset | Tools | Platforms | Mode |
|---|---|---|---|
| `core` | `calculator` (`abacus`), `memory` (tiers & TTL), `timer` (async timers + desktop notifications), instant clock/date | all | Direct |
| `web` | `weather` (`wttr.in`), `wikipedia`, `web_search` (DuckDuckGo or SearXNG), `read_page` (a page's main text; public addresses only), `news` (headlines from RSS/Atom feeds), `research` (reads a few pages for a question and cites them) | all | LLM context |
| `dev` | `git_status`, `shell` (destructive blocklist + approval: a y/n prompt in the terminal UI) | all | LLM context |
| `system` | `volume`, `media_control`, `system_state`, `app_control`, `file_search`, `screen_ocr` | macOS, Linux, Windows | Direct (`screen_ocr`: LLM context) |
| `apple` | `shortcuts`, `calendar` (view a day or range; add, move, delete; find events by title or time), `reminders` (add, list, complete, reschedule, delete), `notes` (create, search, read, append) | macOS (`macos` feature) | Direct |
| `caldav` | `calendar` (view, add, move incl. time ranges, rename, delete; find events by title or time), `reminders` on any CalDAV server (Fastmail, Nextcloud, iCloud, ...) | all (needs `caldav_*` config) | Direct |

Timers are saved next to the memory file and re-armed when Phi starts again. Run `phi --doctor` to see exactly which tools and actions work on your machine, and which calendar backend is in use (CalDAV edits refuse repeating events; change those in your calendar app). Opening and quitting apps is confirmed on macOS, and on Linux and Windows when the app's process can be identified; otherwise it's reported as unconfirmed rather than done.

Every toolset available on the current platform loads by default (`caldav` adds tools only once a CalDAV URL is configured). `macos` is accepted as an alias for `apple`. If two loaded toolsets provide the same tool id, the one listed later wins, so a configured CalDAV account replaces the Apple calendar and reminders tools.

```toml
# phi.toml
toolsets = ["core", "web", "system"]   # leave out dev and apple
disabled_tools = ["screen_ocr"]
```

## Commands

Run `phi` for the chat UI, or `phi --plain` for a basic prompt. Type `/` to see the commands. Keys and settings are covered in [docs/terminal.md](docs/terminal.md).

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
| `/memory review` | What Phi saved without being asked (facts you mentioned, conversation summaries), and the message each came from |
| `/memory stale` / `/memory prune` | Inspect or delete expired & stale (>90d) non-core memories |
| `/config` | Open the settings editor (lists settings in the plain REPL) |
| `/config set <key> <value>` | Change a setting and save it to that file (`conversational_replies` applies immediately; others on restart) |
| `/stats` | Turns, zero-LLM %, average latency, and last turn breakdown |
| `undo` (just type it) | Reverse the latest change: "undo", "undo that", "never mind, undo it" |
| `/speak` | Toggle spoken replies |
| `/listen` | Capture and transcribe a voice prompt |
| `/exit` | Quit Phi |

## HTTP API (`phi --serve 9932`)

- `GET  /health` → `{"status":"ok"}`
- `GET  /stats` → `{"total_turns":...,"zero_llm_turns":...,"zero_llm_pct":...,"avg_turn_ms":...}`
- `POST /prompt` with `{"query":"what is 15% of 84?"}` → `{"reply":"12.6","used_llm":false,"total_ms":1}`

## Configuration

Phi reads `./phi.toml`, else the user config file (`~/.config/phi/config.toml`, `$XDG_CONFIG_HOME/phi/config.toml`, or `%APPDATA%\phi\config.toml` on Windows), then applies `PHI_*` environment overrides. Copy [`phi.example.toml`](phi.example.toml) to get started; every option is documented in [docs/configuration.md](docs/configuration.md).

## Building and testing

| Feature | Default | Adds |
|---|---|---|
| `macos` | on | The `apple` toolset (Shortcuts, Calendar, Reminders, Notes). No-op on other OSes. |
| `eventkit` | on | Native Calendar & Reminders via EventKit (implies `macos`). Without it, those tools use AppleScript. |
| `vision` | on | On-device screen OCR via Apple Vision (implies `macos`). Without it, OCR uses Tesseract. |
| `hotkey` | on | Global hotkey on Linux (X11) and Windows via `global-hotkey`. Without it, the daemon uses Enter. |
| `tui` | on | Full-screen terminal UI (`ratatui`). Without it, `phi` uses the line REPL. |
| `semantic` | on | Finds tools by meaning with a Model2Vec embedding model (`model2vec-rs`). Without it, tools are ranked by keywords. |

```bash
cargo build --release --no-default-features                 # minimal cross-platform core
cargo build --release --no-default-features --features macos # Apple toolset via AppleScript only
```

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

## License

MIT or Apache-2.0.
