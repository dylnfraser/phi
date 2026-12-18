# Routing bench

[`tests/routing_bench.rs`](../tests/routing_bench.rs) measures each routing decision against the labeled requests in [`tests/data/routing.jsonl`](../tests/data/routing.jsonl): 253 requests from the routing and phrasing audits, the Needle eval, new indirect phrasings and near-misses, follow-ups after a tool, and real requests from the tool log.

Each row is `{request, expect, source, split, prev_tool?, args?}`. `expect` lists the calls the request should make (`tool` or `tool:action`, alternatives split by `|`); an empty list means no tool. `args`, on 71 rows, gives the expected arguments (alternatives split by `|`; `""` means the argument must be absent); dates and times are compared by what they parse to. 77 rows are held out (`split: "test"`): every real request from the log, plus every fifth row of the rest. Held-out rows are never used to write tool examples or tune thresholds; the consistency test fails if a tool example copies one.

```bash
cargo test --test routing_bench                                   # dataset and manifests agree with the tool schemas
cargo test --release --test routing_bench -- --ignored --nocapture # the report (needs weights/potion-base-8M)
```

## Results (held-out split, December 15, 2026, 21 tools)

Keyword ranking is `rank_tools_lexical`, which Fern used before; semantic is the [tool index](../src/tools/semantic.rs) with `potion-base-8M`, spelling fixes included.

| Decision | Keywords (before) | Now |
|---|---|---|
| Right tool ranked first | 73.8% | 84.6% |
| Right tool in the top 3 | 81.5% | 98.5% |
| Needs a tool or not | 84.4% | 94.8% |
| Small talk sent to the tool picker | 4 of 12 | 3 of 12 |
| Reads or changes something | 66.2% (`asks_to_change`) | 93.8% (classifier) |
| Action, when the tool is right | n/a | 81.8% (closest example's action) |
| Arguments, with the right tool and action | 16 of 19 (instant router) | 19 of 19 ([`slots::fill`](../src/tools/slots.rs)) |
| Run without the LLM (`direct` tools only) | n/a | 7 of 77, all 7 right |
| Time per request | ~115 µs | ~135 µs for all of the above |

"Needs a tool" is what `Needle::has_relevant_tools` decides: the request is closer to a tool's examples than to small talk (`src/tools/intents.json`), or it shares words with a tool and isn't clearly small talk. The three small-talk messages it sends to the tool picker are "im bored", "any tips for a free afternoon", and "what did i say 4 messages ago" (which looks like the research tool's "what do experts say about ...").

Building the index (embedding the tool examples and about 110 small-talk examples, training the read/change classifier) takes about 150 ms in a release build. Fern does it on a background thread at startup.

The training split is no longer a fair measure: some tool examples were written to cover phrasings from it. Use the held-out numbers.

### Memory (`tests/memory_bench.rs`)

16 memories, 30 questions worded differently from them; the threshold is picked on the even questions and reported on the odd ones.

| | Right memory first | Unrelated messages that pulled a memory in |
|---|---|---|
| Keywords (before) | 10 of 12 | 1 of 3 |
| By meaning | 12 of 12 | 0 of 3 |

### End to end, against the LLM server

- Phrasing audit: 74 of 74 (69 before tonight's news, research, and page rows).
- Conversation eval (113 turns in 17 sessions, including memory, outside-text injection, dependent reminders, and list references): 113 of 113 in the last two full runs. The LLM varies from run to run; the gym-renaming turns ("actually make the gym one 8") still fail now and then.

### Generated examples

531 more examples, written by Gemma 4 E2B (8–15 new phrasings per tool and action, from the manifest's own; copies of held-out requests removed), loaded with `FERN_EXTRA_EXAMPLES=<file>`. Held out, December 15:

| | Hand-written only | Plus generated |
|---|---|---|
| Right tool first | 83.1% | 84.6% |
| Right tool in the top 3 | 100% | 98.5% |
| Right action (when the tool is) | 81.4% | 70.5% |
| Small talk taken as a tool request | 3 of 12 | 4 of 12 |

The small model's phrasings blur which action is which: it wrote "Turn the volume up" for `set`, "Lower the volume please" for `mute`, and "Remind me to pay the electric bill" for completing a reminder. So they aren't used. Corrections from use (`learn_from_log`, "no, I meant ...") remain the way examples grow.

### Retiring the hand-written routes (`route_parity`)

A route can go once the generic fast path (`confident_call`, any tool) makes the same right call on every request the route gets right. As of December 18, 2026, of the 130 requests the remaining routes get right, the generic path makes the same call on 48, a wrong one on 3 ("add eggs to my reminders" as a list, "its too quiet" as volume down, "am i busy tonight" as tomorrow), and none on the rest. Manifest `cues` (words that clearly mean one action, like "launch" for open or "skip" for next) settle the action where the embedding can't tell short verbs apart: they took media controls from 9 to 11 of 16, timers from 5 to 6 of 6, and fixed "unpause" (read as pause before). The system state route (lock screen, sleep display) has been retired: the generic path makes the same call on every phrasing it knew, which `retired_routes_stay_covered` checks. The timer route stays: it still answers terse checks ("timers", "how much time is left"), cancels a timer by number ("cancel timer 2"), reads "seven and a half minutes", and keeps a label at the end ("for the pasta"), which the generic path doesn't. App control stays because of the tool, not the action: "launch safari" scores low and "open safari" ranks notes first, and app names aren't checked against installed apps, so loosening that would misfire on "open the pod bay doors".

## Small models as the tool picker

The phrasing audit with another model picking tools (`FERN_ENDPOINT` pointed at a second llama-server), December 15, 2026, M-series MacBook:

| Model | Right tools | Average per request |
|---|---|---|
| Gemma 4 E2B Q8_0 (default) | 69 of 69 | 256 ms |
| Qwen3-1.7B Q8_0 | 65 of 69 (both runs) | 339–443 ms |

Then with Gemma 4 E2B still writing replies and another model as the tool picker (`FERN_TOOL_ENDPOINT`, a second llama-server with `--jinja`), all Q8_0, December 15 (74 requests):

| Tool picker | Right tools | Average per request the picker handled |
|---|---|---|
| Gemma 4 E2B | 74 of 74 | 1.1 s |
| LFM2 1.2B Tool | 67 of 74 | 2.2 s |
| xLAM-2 1B fc-r | 61 of 74 | 2.8 s |
| Hammer 2.1 1.5B | 61 of 74 | 2.5 s |
| FunctionGemma 270M (not fine-tuned) | 61 of 74 | 1.4 s |

61 of 74 is what a picker that never calls a tool gets: xLAM-2, Hammer, and FunctionGemma made no calls llama-server could read (FunctionGemma ran on for thousands of tokens), so their formats would need their own parsing. LFM2 called tools but made a wrong change ("book lunch with ana next tuesday at noon" moved an event instead of creating one). Gemma 4 E2B stays.

Qwen3-1.7B created a reminder instead of moving one ("push the trash reminder to friday"), made no call for "wake me up in 20 minutes" or "set a timr for 3 min", and garbled a two-part request. Gemma 4 E2B stays the default.

## Where semantic ranking still misses

From the held-out split:

- "do i need a jacket today" ranks reminders over weather.
- "look up rust programming language on wikipedia" ranks web search first; naming the tool doesn't count for much.
- "and tomorrow?" after the weather ranks the calendar first, since the request alone is about days.
- "change it to 7:30to8" after the calendar ranks the calculator first.
- "whats my name" and "can you remember what my name is" aren't recognized as memory questions; [phase 10](../plan.md) covers this.
