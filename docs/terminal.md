# Terminal UI

## Replies

Replies stream in smoothly, with a footer: one branch per tool call (the tool, its action and main argument, like `calendar · delete "piano"`, and `failed` if it errored), then the time and, for LLM replies, the tokens and generation speed (`548ms · 412 tok · 85 tok/s`). While you wait, the line above the input says what's happening ("checking your calendar", "searching the web"), or something a little sillier ("photosynthesizing", "consulting the moss") until a tool starts; the input box stays put while replies start and end.

## Queued messages

Messages you send during a reply are queued above the input and sent in order once it finishes. `esc` or `ctrl+c` stops the reply and puts queued messages back in the input box instead of sending them.

## Links

Links in replies are underlined and clickable in terminals that support hyperlinks (iTerm, Ghostty, kitty, WezTerm), even when a URL wraps.

## Input box

The input box grows with your message, up to five lines.

## Personality

Phi answers like a quick, warm friend texting back: lowercase, short, no filler, no unprompted offers. Device context (battery, network, clipboard) is only shared with the model when you ask about it, and emoji are stripped unless you use them first (`emoji` setting).

## Conversational replies

On by default. Instant answers from data-heavy tools (calendar, reminders, file search, memory, notes) are handed to the LLM to phrase naturally; exact results like math, timers, and volume stay verbatim and instant (`conversational_tools` setting). If the LLM is unreachable you get the raw answer instead. Turn it off with `/config set conversational_replies false` for raw answers.

## Status line

The status line, in the input box's bottom border, shows server state (green online, yellow loading, red offline), the model, and a gauge of the context window in use (yellow past 60%, red past 85%). `chat_only` hides it unless the server needs attention.

## Colors

Colors follow your terminal's background (`theme`: `auto`, `dark`, `light`), with a 256-color fallback for terminals without 24-bit color.

## Command menu

Type `/` to open it. Each entry shows the command, its arguments, a description, and its category and alias; it filters as you type and continues into subcommands (`/memory ` → list, set, delete…), setting keys with their current values (`/config set `), and memory keys (`/memory delete `). `↑`/`↓` select, `tab` completes, `enter` runs (or completes when arguments are needed), `esc` closes.

## Settings editor

`/config` opens an editor grouped by category. `↑`/`↓` move, `enter` toggles on/off settings or edits text, `←`/`→` cycle choices, typing filters, `esc` closes. Each setting shows its description and whether it applies immediately or after a restart (↻); changes are saved to your config file right away.

## Resizing

A taller or shorter window just moves the input area; your scrollback is kept. A narrower or wider window reprints the conversation wrapped to the new width (terminals reflow old lines unpredictably), which clears what was in scrollback before Phi started.

## History

What you send is saved to `input_history.jsonl` next to your memory file (the last 1,000 entries), so `↑`/`↓` work across restarts; `ctrl+r` searches it (type to filter, `ctrl+r` for older matches, `enter` to take one, `esc` to go back).

## Keys

`enter` send · `shift+enter`/`alt+enter`/`ctrl+j` newline · `↑`/`↓` history · `ctrl+r` search history · `tab` complete · `ctrl+u` delete to the start · `ctrl+c` stop the reply, then clear input, then quit · `esc` stop/clear. `/help` lists commands and keys.

`phi --plain`, piped input, or a terminal that can't report its cursor position uses the line-based REPL instead. In a terminal it has line editing, `↑`/`↓` and `ctrl+r` over the same saved history, and shows what tool is running.
