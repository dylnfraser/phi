# Routing bench

[`tests/routing_bench.rs`](../tests/routing_bench.rs) measures each routing decision against the labeled requests in [`tests/data/routing.jsonl`](../tests/data/routing.jsonl): 253 requests from the routing and phrasing audits, the Needle eval, new indirect phrasings and near-misses, follow-ups after a tool, and real requests from the tool log.

Each row is `{request, expect, source, split, prev_tool?}`. `expect` lists the calls the request should make (`tool` or `tool:action`, alternatives split by `|`); an empty list means no tool. 77 rows are held out (`split: "test"`): every real request from the log, plus every fifth row of the rest. Held-out rows are never used to write tool examples or tune thresholds; the consistency test fails if a tool example copies one.

```bash
cargo test --test routing_bench                                   # dataset and manifests agree with the tool schemas
cargo test --release --test routing_bench -- --ignored --nocapture # the report (needs weights/potion-base-8M)
```

## Results (held-out split, December 14, 2026)

Keyword ranking is `rank_tools_lexical`, which Fern used before; semantic is the [tool index](../src/tools/semantic.rs) with `potion-base-8M`.

| Decision | Keywords | Semantic |
|---|---|---|
| Right tool ranked first | 73.8% | 83.1% |
| Right tool in the top 3 | 81.5% | 98.5% |
| Right tool among those offered to the LLM (score cutoff, 2.2 tools on average) | 81.5% (top 3) | 95.4% |
| Needs a tool or not | 85.7% | 93.5% (keywords or nearest example) |
| Tool requests recognized as such | 87.7% (57/65) | 98.5% (64/65) |
| Small talk sent to the tool picker | 3 of 12 | 4 of 12 |
| Reads or changes something | 66.2% (`asks_to_change`) | 95.4% (classifier) |
| Action, when the tool is right | n/a | 81.4% |
| Time per request | ~110 µs | ~50 µs to rank, ~95 µs for all decisions |

Building the index (embedding 305 examples and 99 small-talk examples, training the read/change classifier) takes about 150 ms in a release build. Fern does it on a background thread at startup.

End to end, against the LLM server: the phrasing audit passes 69 of 69 either way. The conversation eval varies from run to run because the LLM does; over repeated runs it averaged about 1.9 failed turns per run with keyword ranking and 1.25 with semantic ranking and the offer cutoff. One turn ("push the plants reminder to the evening") fails in every run with either ranking.

## Where semantic ranking still misses

From the held-out split:

- "do i need a jacket today" ranks reminders over weather.
- "look up rust programming language on wikipedia" ranks web search first; naming the tool doesn't count for much.
- "and tomorrow?" after the weather ranks the calendar first, since the request alone is about days.
- "change it to 7:30to8" after the calendar ranks the calculator first.
- "whats my name" and "can you remember what my name is" aren't recognized as memory questions; [phase 10](../plan.md) covers this.
