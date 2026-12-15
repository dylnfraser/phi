# Routing bench

[`tests/routing_bench.rs`](../tests/routing_bench.rs) measures each routing decision against the labeled requests in [`tests/data/routing.jsonl`](../tests/data/routing.jsonl): 253 requests from the routing and phrasing audits, the Needle eval, new indirect phrasings and near-misses, follow-ups after a tool, and real requests from the tool log.

Each row is `{request, expect, source, split, prev_tool?, args?}`. `expect` lists the calls the request should make (`tool` or `tool:action`, alternatives split by `|`); an empty list means no tool. `args`, on 71 rows, gives the expected arguments (alternatives split by `|`; `""` means the argument must be absent); dates and times are compared by what they parse to. 77 rows are held out (`split: "test"`): every real request from the log, plus every fifth row of the rest. Held-out rows are never used to write tool examples or tune thresholds; the consistency test fails if a tool example copies one.

```bash
cargo test --test routing_bench                                   # dataset and manifests agree with the tool schemas
cargo test --release --test routing_bench -- --ignored --nocapture # the report (needs weights/potion-base-8M)
```

## Results (held-out split, December 15, 2026)

Keyword ranking is `rank_tools_lexical`, which Fern used before; semantic is the [tool index](../src/tools/semantic.rs) with `potion-base-8M`.

| Decision | Before | Now |
|---|---|---|
| Right tool ranked first | 73.8% (keywords) | 83.1% |
| Right tool in the top 3 | 81.5% | 98.5% |
| Right tool among those offered to the LLM (score cutoff, 2.2 tools on average) | 81.5% (top 3) | 95.4% |
| Needs a tool or not | 85.7% (keywords) | 96.1% (see below) |
| Small talk sent to the tool picker | 3 of 12 | 2 of 12 |
| Reads or changes something | 66.2% (`asks_to_change`) | 92.3% (classifier) |
| Action, when the tool is right | n/a | 83.7% (closest example's action) |
| Arguments, with the right tool and action | 16 of 19 (instant router; unhandled rows count as wrong) | 19 of 19 ([`slots::fill`](../src/tools/slots.rs)) |
| Time per request | ~110 µs | ~105 µs for all of the above |

"Needs a tool" is what `Needle::has_relevant_tools` decides: the request is closer to a tool's examples than to small talk (`src/tools/intents.json`), or it shares words with a tool and isn't clearly small talk ("ugh, long day" shares "day" with the calendar).

Building the index (embedding 322 tool examples and about 110 small-talk examples, training the read/change classifier) takes about 150 ms in a release build. Fern does it on a background thread at startup.

The training split is no longer a fair measure: some tool examples were written to cover phrasings from it ("throw on some …", "get rid of …"). Use the held-out numbers.

End to end, against the LLM server: the phrasing audit passes 69 of 69. The conversation eval varies from run to run because the LLM does. Over repeated runs it averaged about 1.9 failed turns per run with keyword ranking and 1.25 with semantic ranking and the offer cutoff. Small talk right after a calendar answer used to read the calendar about 2.7 times per run of the "small talk after the calendar" session; after making the schedule check choose between the calendar and `no_tool`, and skipping it for clear small talk, about 0.9 (mostly "any tips for a free afternoon", which may fairly go either way). Two turns fail regardless of these changes: "push the plants reminder to the evening" (every run) and, around midnight, the "two events with the same name" session.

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
