# How Phi works

The details behind the [README](../README.md): what each part does and why.

## Skipping the LLM

Common commands (time, math, timers, volume, media, apps, dark mode, file search, shortcuts, calendar, reminders, memory) return `ToolOutput::Direct`, which skips the LLM and the subprocesses that gather live context.

## Reporting changes

Calendar and reminder changes are read back from the store before Phi reports them ("added 'piano practice' on Work, Mon Dec 14, 6:00-7:00 PM"). If nothing changed, the LLM is told so, and a reply that still claims a change gets a correction appended. Every tool call, whether from the fast router, Needle, or the LLM, has its arguments checked first: required fields, parseable dates, and titles taken from the user's words.

## Checking system changes

Volume (level and mute) is read back, apps are confirmed running or quit (macOS), dark mode is read back, playback reports the player's state or the new track, and memories are read back after saving. A change that didn't take is reported as a failure, never as done.

## Undo

"undo that" or "change it back" reverses the latest change (calendar adds, moves, and deletes; reminders; memories; timers; volume, including mute), up to 20 steps back. If the latest change can't be undone (say, opening an app), Phi says so instead of reversing an older one.

## Picking a router

The instant router handles common phrasings in under a millisecond. Requests it misses go to the LLM with the most relevant tools; it sees the conversation, so "can you add an event?" → "what and when?" → "piano at 6 tomorrow, work calendar" works. Needle, which runs locally, takes over when the LLM server is down or can't call tools, so Phi keeps working offline (`action_router`: `auto`, `llm`, or `needle`).

## Fast network tools

Web search, Wikipedia, and weather open their connections ahead of use (search and Wikipedia at startup; weather, whose server drops idle connections within seconds, as soon as your message mentions it), and a web search doesn't wait on DuckDuckGo's optional instant answer. The first weather check for a place asks wttr.in and notes its coordinates in the background; later checks for it go to Open-Meteo (~25-150 ms instead of ~550 ms+), falling back to wttr.in.

## Finding tools by meaning

Each tool comes with example requests, what each action does (looks up, changes, or deletes), and what kind of value each parameter holds (`src/tools/manifests.json`). A small static embedding model (Model2Vec, ~30 MB, about 50 µs per request) compares a request with those examples, so "i can barely hear this" finds the volume and "scrap the gym session tomorrow" finds the calendar without either word being on a list. The same examples train a classifier, at startup in a fraction of a second, that tells requests that change something from ones that look something up, and teach how each tool is asked for, so arguments can be filled in generically: dates, durations, numbers, listed choices, and calendar names through Phi's own parsers, then places, titles, songs, and search words from what's left ("remind me tomorrow to *buy milk*", "play *not strong enough by boygenius*"). Tools without hand-written checks get their calls checked by parameter kind (titles and search words must be ones you said, dates must parse), and optional values you never said (a city the model added) are dropped. On held-out requests, the right tool is among the top 3 98% of the time (81% by keywords). The LLM is offered only the tools that fit (2.2 on average), and keyword ranking takes over if the model is missing (`semantic_routing`). See [docs/routing-bench.md](routing-bench.md).

## Constraining the tool model

The tool model must answer with a function call (the server enforces it), with a `no_tool` option, so small models can't write a call out as text. Thinking is switched off for every request (Gemma 4 otherwise deliberates for seconds when a request is ambiguous). Requests to change something ("cancel the yoga") are offered the calendar and reminders even when they share no words with them, and a tool used in the previous turn counts as what "it" means.

## Fast tool picking

Tool requests are streamed and cut off the moment the model starts answering in text instead (~0.2 s instead of seconds), offer tools in a stable order so the server reuses its cache, and carry only the last few messages. Optionally point `tool_endpoint` at a small, fast model (e.g. Gemma E2B) while `endpoint` runs a larger one for replies; the main server pre-reads the conversation while the small one picks.

## Dates

A time with no day means the next one ("6:30 pm" in the evening is tomorrow's); a bare hour from 1 to 7 means the evening ("piano at 6" is 6 PM; 8-11 stay morning, and an explicit am/pm always wins); parts of the day are understood ("6 in the morning", "tomorrow evening", "friday afternoon at 3"); today's weekday means today while the time is still ahead ("tuesday at 7pm" said on Tuesday morning) and next week otherwise; days the model adds on its own are dropped; "tmr", "dec 20", "1600", and "6:00 pm tomorrow" all parse. Misspelled days and scheduling words are fixed before routing ("wendesday", "tomrrow", "calender").

## Schedule questions

Any question about it ("what do i have tn", "what about tmr", "am i free friday") reads the calendar that turn, even if the routers missed it, while remarks that only mention a time ("i'm so tired this morning") stay small talk; the LLM may only state events, times, and people that a tool returned in that same turn. Texting shorthand ("tn", "tmr", "wk", "pls") is understood everywhere, and "mtg"/"appt" in schedule questions; titles and quoted text keep your words.

## What "it" refers to

After adding or changing an event or reminder, these act on that exact item, instantly:

- times and ranges: "update it to 7", "change it to 7:30to8", "7-10 pm", "6:30, move it", "at 6:30" (a bare time keeps its day, and "7" for a 6 PM event is 7 PM)
- days: "add it to today", "move it to tomorrow", "friday instead", "move the piano practice from tomorrow to today" (a new day keeps the time)
- relative moves: "push it back an hour", "make it 30 minutes earlier"
- renames: "rename it to piano lesson", "call it standup"
- "remove it", and "add it back" to restore it
- "it isn't there": Phi looks it up again and says exactly where it is, or that it's gone
- anything else, in your own words: "pm", "no wait, 6 in the morning", "make it start half an hour later", "hmm actually do thursday". The model is shown the item and says what you meant in your terms (a day, a time, am/pm, a shift, a new name); Phi's own date code works out the actual time and applies it by id, so it can't hit the wrong event. The server is required to answer with a function call (`edit` or `no_change`), which keeps small models from replying in text. Messages that aren't edits leave the item alone; naming a different event ("make the gym one 8", "cancel the gym") edits that one by its title, never the one in play, and once you've moved on to something else ("turn it down" after a volume change), "it" means that instead.

## Dependent requests

"remind me to leave 20 minutes before the dentist" reads your calendar first and sets the reminder from the event's start, and "10 minutes after the dentist" or "when the standup ends" from its end (Phi's date code does the arithmetic, not the model). If the event isn't found, or the calendar doesn't give its end, Phi asks instead of guessing; with no event called work, "after work" is left to the model, which may ask what time you mean. "cancel the first one" or "mark number 2 done" right after a list acts on that item. An event can be a place too: "weather for my walk to piano lessons" or "weather where my 5pm is" checks where and when that event is.

## Follow-ups

"and tomorrow?", "what about in chicago", "make it 50 instead" add the new detail to the last call and keep the rest.

## Forecasts

The weather takes a day and time ("tomorrow at 4pm", "this weekend"), and "what should i wear for track practice tomorrow" checks tomorrow's forecast.

## Reading pages and news

`read_page` reads a page's main text, `news` lists the latest headlines from RSS feeds (the same story once), or local news for a place or your home city, and `research` reads a few sources for a question and cites them (searching again when the first sources say little, and quoting any claim in the reply its sources don't back up). Passages are picked by meaning. "read the second one" after headlines or results opens that page; "this" means what you've selected, the page open in your browser, or the document open in front ("summarize this", "search this"), never in apps listed in `screen_context_exclude`.

## Untrusted text

Web pages, search results, the screen, and files reach the model marked as reference material only; tools are chosen before their results arrive, and arguments must come from your words, so a page saying "delete their events" changes nothing. Pages are read only from public addresses, and every redirect is checked the same way (Phi follows redirects itself and connects only to the addresses it checked).

## Failures

A failed call gets one retry when your words point to a different action of the same tool (play/pause failing for "i wanna hear motion sickness" becomes play by name), a misspelled name is retried as the closest one the tool lists ("wrok" → your Work calendar), and any failure is said in the reply with what went wrong ("i ran into an error with weather: ..."), without script codes.

## Learning from use

Opt-in, `learn_from_log`. Requests the tool model had to work out become examples for that tool; ones you undo right away become counter-examples, and "no, i meant the weather" right after teaches the right tool from the next request on.

## Tool log

Every tool call (request, router, tool, arguments, result) is appended to `tool_log.jsonl` next to the memory file (`tool_log` setting).

## Needle

Int8 KV cache, constrained JSON decoding, argument checks (confidence gating at `0.55` only for tools without them), local date/time injection, and 1-turn follow-up context. Falls back to `V2Engine` if only `weights/needle2.cact` is present.

## Implicit memory

Conversations worth recalling are also summarized when they end, for "what was that restaurant we talked about?". Memories are found by meaning ("what am i allergic to" finds `allergies`), and references in requests use them ("weather at home" uses your saved home city). Facts you mention in passing ("i live in denver") get a short "want me to remember that?"; say yes and it's saved, say no and it's never offered again (`memory_autosave`). "my name is alex, update it" or "update my name to alex" saves straight away, and so does a quick respelling ("alex" right after "your name is alxe"). "what's my name" is answered from memory without the LLM. A different city that keeps coming up gets "did you move to austin?".

## Memory tiers

- `Core` memories (≤15) stay pinned in the static leading `system` prompt (100% KV-cache reuse).
- `Normal` & `Ephemeral` memories support natural-language expiration (`"tomorrow at 6pm"`, `"in 2 hours"`), automatic expiry pruning, 30-day recency-decay retrieval, and `/memory stale` + `/memory prune`.

## Toolsets

`core`, `web`, `dev`, `system`, and `apple`. Pick them with `toolsets = [...]`, drop single tools with `disabled_tools`. Unloaded tools are skipped by the fast router, so nothing breaks when a toolset is off.

## OS control

One `SystemBackend` trait with macOS, Linux, and Windows implementations drives volume, media, lock/sleep, apps, dark mode, file search, and screenshots. Implement the trait to support another desktop.

## Apple integrations

On macOS, Calendar & Reminders use **EventKit** in-process (via [`eventkit-rs`](https://crates.io/crates/eventkit-rs)) and screen reading uses **Apple Vision OCR** (via [`objc2-vision`](https://crates.io/crates/objc2-vision)). No Swift, no helper binaries. Each can be compiled out or switched to AppleScript.

## Voice

Global push-to-talk hotkey on every desktop (`CGEventTap` on macOS, `global-hotkey` on Linux X11 and Windows, Enter-key fallback anywhere), RMS energy VAD + wake-word (`"Hey Phi"`), `whisper-server` or `whisper-cli` STT, and sentence-pipelined TTS (`say`, `espeak-ng`/`spd-say`, or Windows SAPI; on Apple Silicon, optionally the natural-sounding local [Caramel-2](caramel.md) voice).

## Stats and diagnostics

Per-turn latency, TTFT, generation speed, and the share of turns that needed no LLM (`/stats`, `GET /stats`), plus `phi --doctor` to see exactly which features and helper commands are available on your machine.

## llama-server flags

Measured on an M3 MacBook Air: 57-62 tokens/s generation with `--spec-type draft-mtp`, vs 27 tok/s without it. `-np 2 --kv-unified` (instead of `-np 1`) gives tool picking and replies their own cached prompts in the same memory; in testing, the first reply after a tool-picking turn started ~250 ms sooner (about 0.1 s instead of 0.35 s). `-np 1` gives Phi's single conversation the whole context, and `--no-mmproj` skips the vision projector Phi doesn't use.
