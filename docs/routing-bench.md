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
- Conversation eval (112 turns in 17 sessions, including memory, outside-text injection, dependent reminders, and list references): 112 of 112 in one full run, 111 in the next ("i'm so tired this morning" read the calendar). The LLM varies from run to run; the gym-renaming turns ("actually make the gym one 8") still fail now and then.

## Small models as the tool picker

The phrasing audit with another model picking tools (`FERN_ENDPOINT` pointed at a second llama-server), December 15, 2026, M-series MacBook:

| Model | Right tools | Average per request |
|---|---|---|
| Gemma 4 E2B Q8_0 (default) | 69 of 69 | 256 ms |
| Qwen3-1.7B Q8_0 | 65 of 69 (both runs) | 339–443 ms |

Qwen3-1.7B created a reminder instead of moving one ("push the trash reminder to friday"), made no call for "wake me up in 20 minutes" or "set a timr for 3 min", and garbled a two-part request. Gemma 4 E2B stays the default.

## Where semantic ranking still misses

From the held-out split:

- "do i need a jacket today" ranks reminders over weather.
- "look up rust programming language on wikipedia" ranks web search first; naming the tool doesn't count for much.
- "and tomorrow?" after the weather ranks the calendar first, since the request alone is about days.
- "change it to 7:30to8" after the calendar ranks the calculator first.
- "whats my name" and "can you remember what my name is" aren't recognized as memory questions; [phase 10](../plan.md) covers this.
