//! Routing bench: measures each routing decision against the labeled requests
//! in `tests/data/routing.jsonl` (built from the audits, the evals, and real
//! requests from the tool log), on the training split and the held-out test
//! split separately. The test split is never used to write examples or tune
//! thresholds.
//!
//! `dataset_and_manifests_agree` runs with the normal tests. The report is
//! opt-in and needs `weights/potion-base-8M` (see docs/routing-bench.md):
//!
//! ```bash
//! cargo test --release --test routing_bench -- --ignored --nocapture
//! ```
#![cfg(fern_macos)]

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Instant,
};

use fern::{
    FastRoute, MemoryStore, Tool,
    tools::{
        follow_up_route, manifest,
        needle::rank_tools_lexical,
        semantic::{ToolIndex, load_embedder},
    },
    try_fast_route,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Row {
    request: String,
    /// `tool` or `tool:action`, alternatives split by `|`; empty = no tool.
    expect: Vec<String>,
    #[allow(dead_code)]
    source: String,
    split: String,
    #[serde(default)]
    prev_tool: Option<String>,
    /// Expected arguments: key (alternatives split by `|`) to value
    /// (alternatives split by `|`; `""` means the argument must be absent).
    #[serde(default)]
    args: serde_json::Map<String, Value>,
}

/// Whether `got` has the arguments `want` describes, for `tool`.
fn args_match(tool: &dyn Tool, want: &serde_json::Map<String, Value>, got: &Value) -> Vec<String> {
    use fern::tools::{manifest::ParamKind, productivity::parse_datetime_input};
    let m = manifest::for_tool(tool);
    let mut wrong = Vec::new();
    for (keys, expected) in want {
        let ok = keys.split('|').any(|key| {
            let value = got.get(key).filter(|v| !v.is_null() && *v != "");
            let alts: Vec<Value> = match expected {
                Value::String(s) => s.split('|').map(|a| Value::String(a.to_owned())).collect(),
                other => vec![other.clone()],
            };
            alts.iter().any(|alt| match (alt, value) {
                (Value::String(a), None) => a.is_empty(),
                (_, None) => false,
                (Value::Number(a), Some(v)) => v.as_f64() == a.as_f64(),
                (Value::String(a), Some(v)) => {
                    let v = v.as_str().map_or_else(|| v.to_string(), str::to_owned);
                    match m.kind(key) {
                        Some(ParamKind::Datetime | ParamKind::Date) => {
                            match (parse_datetime_input(a), parse_datetime_input(&v)) {
                                (Ok(x), Ok(y)) => x == y,
                                _ => words(a) == words(&v),
                            }
                        }
                        _ => !a.is_empty() && words(a) == words(&v),
                    }
                }
                _ => false,
            })
        });
        if !ok {
            wrong.push(format!(
                "{keys}={}",
                got.get(keys.split('|').next().unwrap())
                    .unwrap_or(&Value::Null)
            ));
        }
    }
    wrong
}

fn rows() -> Vec<Row> {
    include_str!("data/routing.jsonl")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{e}: {l}")))
        .collect()
}

fn tools() -> Vec<Arc<dyn Tool>> {
    let memory =
        MemoryStore::load(std::env::temp_dir().join("fern-routing-bench-mem.json")).unwrap();
    fern::build_tools(&fern::FernConfig::default(), &memory, ".".into()).0
}

/// `(tool, action)` alternatives for one expected call.
fn alternatives(want: &str) -> Vec<(&str, Option<&str>)> {
    want.split('|')
        .map(|alt| match alt.split_once(':') {
            Some((t, a)) => (t, Some(a)),
            None => (alt, None),
        })
        .collect()
}

fn call_matches(want: &str, tool: &str, args: &Value) -> bool {
    alternatives(want).iter().any(|(t, a)| {
        *t == tool
            && a.is_none_or(|a| {
                args["action"]
                    .as_str()
                    .or((tool == "notes").then_some("create"))
                    == Some(a)
            })
    })
}

fn schema_actions(tool: &dyn Tool) -> Vec<String> {
    tool.schema().parameters()["properties"]["action"]["enum"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn words(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == ' ')
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn dataset_and_manifests_agree() {
    let tools = tools();
    let by_id: BTreeMap<&str, &Arc<dyn Tool>> = tools.iter().map(|t| (t.id(), t)).collect();
    let mut problems = Vec::new();

    for row in rows() {
        assert!(
            row.split == "train" || row.split == "test",
            "{}",
            row.request
        );
        for want in &row.expect {
            for (t, a) in alternatives(want) {
                match by_id.get(t) {
                    None => problems.push(format!("{:?}: unknown tool {t}", row.request)),
                    Some(tool) => {
                        if let Some(a) = a
                            && !schema_actions(tool.as_ref()).iter().any(|x| x == a)
                        {
                            problems.push(format!("{:?}: {t} has no action {a}", row.request));
                        }
                    }
                }
            }
        }
    }

    let test: BTreeSet<String> = rows()
        .iter()
        .filter(|r| r.split == "test")
        .map(|r| words(&r.request))
        .collect();
    for tool in &tools {
        let id = tool.id();
        let Some(m) = manifest::builtin(id) else {
            problems.push(format!("{id}: no built-in manifest"));
            continue;
        };
        let actions = schema_actions(tool.as_ref());
        let props = &tool.schema().parameters()["properties"];
        for a in m.action_effects.keys() {
            if !actions.contains(a) {
                problems.push(format!("{id}: effect for unknown action {a}"));
            }
        }
        for k in m.kinds.keys() {
            if props.get(k).is_none() {
                problems.push(format!("{id}: kind for unknown parameter {k}"));
            }
        }
        for ex in &m.examples {
            if let Some(a) = &ex.action
                && !actions.contains(a)
            {
                problems.push(format!(
                    "{id}: example {:?} has unknown action {a}",
                    ex.text
                ));
            }
            if !actions.is_empty() && ex.action.is_none() && ex.prev_tool.is_none() {
                problems.push(format!("{id}: example {:?} needs an action", ex.text));
            }
            if test.contains(&words(&ex.text)) {
                problems.push(format!("{id}: example {:?} is a held-out request", ex.text));
            }
        }
    }
    for id in manifest::builtin_ids() {
        if !by_id.contains_key(id) && !matches!(id, "shortcuts" | "notes") {
            problems.push(format!("manifest for unregistered tool {id}"));
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

#[derive(Default)]
struct Tally {
    n: usize,
    hit: usize,
}

impl Tally {
    fn add(&mut self, ok: bool) {
        self.n += 1;
        self.hit += usize::from(ok);
    }
    fn pct(&self) -> String {
        if self.n == 0 {
            "    -".to_owned()
        } else {
            format!("{:5.1}%", 100.0 * self.hit as f64 / self.n as f64)
        }
    }
}

/// Every expected call's tool is among `got`.
fn tools_covered(row: &Row, got: &[String]) -> bool {
    row.expect.iter().all(|want| {
        alternatives(want)
            .iter()
            .any(|(t, _)| got.iter().any(|g| g == t))
    })
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs weights/potion-base-8M; run with --ignored --nocapture"]
async fn report() {
    let tools = tools();
    let by_id: BTreeMap<&str, &Arc<dyn Tool>> = tools.iter().map(|t| (t.id(), t)).collect();
    let model_dir = std::env::var("FERN_SEMANTIC_MODEL")
        .unwrap_or_else(|_| "weights/potion-base-8M".to_owned());
    let started = Instant::now();
    // FERN_EXTRA_EXAMPLES=<file>: more examples (learned or generated), in
    // `learned_examples.json` form, to see what they change.
    let extra = std::env::var("FERN_EXTRA_EXAMPLES")
        .map(|p| fern::tools::learned::Learned::load(std::path::Path::new(&p)))
        .unwrap_or_default();
    let index = ToolIndex::build_with(load_embedder(&model_dir).unwrap(), tools.iter(), &extra);
    println!(
        "index (embedding + training): {} examples from {} tools in {} ms\n",
        index.len(),
        tools.len(),
        started.elapsed().as_millis()
    );
    let rows = rows();

    // The "needs a tool" threshold for semantic scores, tuned on train only.
    let train_scores: Vec<(f32, bool)> = rows
        .iter()
        .filter(|r| r.split == "train")
        .map(|r| {
            let top = index.rank(&r.request, r.prev_tool.as_deref())[0].score;
            (top, !r.expect.is_empty())
        })
        .collect();
    let threshold = (20..=80)
        .map(|i| i as f32 / 100.0)
        .max_by_key(|&t| {
            train_scores
                .iter()
                .filter(|(s, needs)| (*s >= t) == *needs)
                .count()
        })
        .unwrap();
    // Where `TOOL_MARGIN` in semantic.rs comes from: the best margin on train.
    let train_margins: Vec<(f32, bool)> = rows
        .iter()
        .filter(|r| r.split == "train")
        .map(|r| {
            let q = index.embed(&r.request);
            (
                index.tool_margin(&q, r.prev_tool.as_deref()),
                !r.expect.is_empty(),
            )
        })
        .collect();
    let best_margin = (-30..=30)
        .map(|i| i as f32 / 100.0)
        .max_by_key(|&t| {
            train_margins
                .iter()
                .filter(|(s, needs)| (*s > t) == *needs)
                .count()
        })
        .unwrap();
    println!("semantic needs-tool threshold (tuned on train): {threshold:.2}");
    println!("best nearest-example margin on train: {best_margin:.2}\n");

    for split in ["train", "test"] {
        let rows: Vec<&Row> = rows.iter().filter(|r| r.split == split).collect();
        let mut m: BTreeMap<&str, Tally> = BTreeMap::new();
        let mut fast = (0usize, 0usize, 0usize); // handled, correct, false actions
        let mut misses: Vec<String> = Vec::new();
        let (mut lex_ns, mut sem_ns) = (0u128, 0u128);

        for row in &rows {
            let needs = !row.expect.is_empty();
            let single = (row.expect.len() == 1).then(|| row.expect[0].as_str());

            // Today's instant routes.
            let routed = match &row.prev_tool {
                Some(prev) => follow_up_route(&row.request, prev).map(|c| vec![c]),
                None => match try_fast_route(&row.request) {
                    Some(FastRoute::ToolCalls(calls)) => Some(calls),
                    Some(FastRoute::InstantReply(_)) => Some(vec![]),
                    None => None,
                },
            };
            if let Some(calls) = routed
                && !calls.is_empty()
            {
                fast.0 += 1;
                let ok = calls.len() == row.expect.len()
                    && row
                        .expect
                        .iter()
                        .zip(&calls)
                        .all(|(w, c)| call_matches(w, &c.name, &c.arguments));
                fast.1 += usize::from(ok);
                let wrong_change = !ok
                    && calls.iter().any(|c| {
                        by_id.get(c.name.as_str()).is_some_and(|t| {
                            manifest::effect_of(t.as_ref(), &c.arguments).changes()
                        })
                    });
                fast.2 += usize::from(wrong_change);
            }

            // Keyword ranking, as the tool picker uses it (plus the last tool).
            let t = Instant::now();
            let mut lex: Vec<String> = rank_tools_lexical(&row.request, tools.iter())
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            lex_ns += t.elapsed().as_nanos();
            let lex_any = !lex.is_empty();
            if let Some(prev) = &row.prev_tool
                && !lex.contains(prev)
            {
                lex.insert(lex.len().min(3), prev.clone());
            }

            let t = Instant::now();
            let query = index.embed(&row.request);
            let sem = index.rank_embedded(&query, row.prev_tool.as_deref());
            let head_change = index.change_probability(&query).unwrap() >= 0.5;
            let knn_any = index.looks_like_tool_request(&query, row.prev_tool.as_deref());
            // As `Needle::has_relevant_tools` decides it.
            let gate = knn_any
                || (lex_any && !index.reads_as_small_talk(&query, row.prev_tool.as_deref()));
            sem_ns += t.elapsed().as_nanos();
            let sem_ids: Vec<String> = sem.iter().map(|s| s.tool.clone()).collect();
            let sem_any = sem[0].score >= threshold;

            m.entry("needs tool: keywords")
                .or_default()
                .add(lex_any == needs);
            m.entry("needs tool: semantic")
                .or_default()
                .add(sem_any == needs);
            m.entry("needs tool: nearest")
                .or_default()
                .add(knn_any == needs);
            m.entry("needs tool: fern's gate")
                .or_default()
                .add(gate == needs);
            if needs && !gate {
                misses.push(format!(
                    "gate said chat  {:?}{}",
                    row.request,
                    row.prev_tool
                        .as_deref()
                        .map(|p| format!(" (after {p})"))
                        .unwrap_or_default()
                ));
            }
            if !needs {
                m.entry("chat flagged as tool: keywords")
                    .or_default()
                    .add(lex_any);
                m.entry("chat flagged as tool: semantic")
                    .or_default()
                    .add(sem_any);
                m.entry("chat flagged as tool: nearest")
                    .or_default()
                    .add(knn_any);
                m.entry("chat flagged as tool: fern's gate")
                    .or_default()
                    .add(gate);
                if gate {
                    misses.push(format!("gate said tool  {:?}", row.request));
                }
                continue;
            }
            // Read or change, for requests with one expected call.
            if let Some(want) = single {
                let (t, a) = alternatives(want)[0];
                if let Some(tool) = by_id.get(t) {
                    let changes = manifest::for_tool(tool.as_ref())
                        .effect_of_action(a)
                        .changes();
                    let kw = fern::tools::fast_router::asks_to_change(&row.request.to_lowercase());
                    m.entry("read/change: keywords")
                        .or_default()
                        .add(kw == changes);
                    m.entry("read/change: head")
                        .or_default()
                        .add(head_change == changes);
                }
            }
            let k = row.expect.len().max(1);
            m.entry("top-1 tool: keywords")
                .or_default()
                .add(tools_covered(row, &lex[..lex.len().min(k)]));
            m.entry("top-1 tool: semantic")
                .or_default()
                .add(tools_covered(row, &sem_ids[..k]));
            m.entry("top-3 recall: keywords")
                .or_default()
                .add(tools_covered(row, &lex[..lex.len().min(3 + k - 1)]));
            m.entry("top-3 recall: semantic")
                .or_default()
                .add(tools_covered(row, &sem_ids[..3 + k - 1]));
            if let Some(want) = single {
                let alts = alternatives(want);
                if alts.iter().any(|(_, a)| a.is_some())
                    && alts.iter().any(|(t, _)| *t == sem[0].tool)
                {
                    let ok = alts
                        .iter()
                        .any(|(t, a)| *t == sem[0].tool && *a == sem[0].action.as_deref());
                    m.entry("action (tool right): semantic")
                        .or_default()
                        .add(ok);
                }
            }
            if !tools_covered(row, &sem_ids[..3 + k - 1]) {
                misses.push(format!(
                    "not in top 3: want {} got {:?}  {:?}",
                    row.expect.join("+"),
                    &sem_ids[..3],
                    row.request
                ));
            }
            if !tools_covered(row, &sem_ids[..k]) {
                misses.push(format!(
                    "want {:<28} got {:<14} {:.2}  {:?}{}",
                    row.expect.join("+"),
                    sem[0].tool,
                    sem[0].score,
                    row.request,
                    row.prev_tool
                        .as_deref()
                        .map(|p| format!(" (after {p})"))
                        .unwrap_or_default()
                ));
            }
        }

        println!("== {split}: {} requests ==", rows.len());
        for (name, t) in &m {
            println!("  {name:<34} {} ({}/{})", t.pct(), t.hit, t.n);
        }
        println!(
            "  instant routes: handled {}, correct {}, wrong changes {}",
            fast.0, fast.1, fast.2
        );
        println!(
            "  avg time per request: keywords {:.1} µs, semantic {:.1} µs",
            lex_ns as f64 / rows.len() as f64 / 1000.0,
            sem_ns as f64 / rows.len() as f64 / 1000.0
        );
        // Arguments, with the right tool and action given: the slot filler,
        // and the instant router (which fills them when it handles a request).
        let (mut slot_ok, mut instant_ok, mut labeled) = (0, 0, 0);
        let mut slot_misses = Vec::new();
        for row in rows
            .iter()
            .filter(|r| !r.args.is_empty() && r.expect.len() == 1)
        {
            let alts = alternatives(&row.expect[0]);
            let (t, action) = alts[0];
            let Some(tool) = by_id.get(t) else { continue };
            labeled += 1;
            let filled = fern::tools::slots::fill(tool.as_ref(), action, &row.request);
            let got = Value::Object(filled.args.clone());
            let wrong = args_match(tool.as_ref(), &row.args, &got);
            if wrong.is_empty() {
                slot_ok += 1;
            } else {
                slot_misses.push(format!(
                    "{:<44} {}",
                    format!("{:?}", row.request),
                    wrong.join(", ")
                ));
            }
            if let Some(FastRoute::ToolCalls(calls)) = try_fast_route(&row.request)
                && calls.len() == 1
                && calls[0].name == t
                && args_match(tool.as_ref(), &row.args, &calls[0].arguments).is_empty()
            {
                instant_ok += 1;
            }
        }
        println!(
            "  arguments right (tool and action given): slots {slot_ok}/{labeled}, instant router {instant_ok}/{labeled}"
        );
        if split == "test" || std::env::var("BENCH_SHOW_TRAIN_MISSES").is_ok() {
            for miss in &slot_misses {
                println!("  SLOTS {miss}");
            }
        }
        if split == "test" || std::env::var("BENCH_SHOW_TRAIN_MISSES").is_ok() {
            for miss in &misses {
                println!("  MISS {miss}");
            }
        }
        println!();
    }
}

/// How the generic fast path (`Needle::confident_call`) would do at a few
/// thresholds, for every tool: calls made, right, and wrong (a wrong change is
/// one that changes something). The defaults are picked on train for no wrong
/// calls; each tool's `direct` flag is turned on only if it's never wrong.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs weights/potion-base-8M; run with --ignored --nocapture"]
async fn direct_calls() {
    use fern::tools::needle::DirectThresholds;
    let tools = tools();
    let mut needle = fern::Needle::without_engine()
        .with_embedder(load_embedder("weights/potion-base-8M").unwrap());
    for t in &tools {
        needle.register_tool_arc(Arc::clone(t));
    }
    let by_id: BTreeMap<&str, &Arc<dyn Tool>> = tools.iter().map(|t| (t.id(), t)).collect();
    let rows = rows();
    let judge = |row: &Row, call: &fern::ToolCall| -> bool {
        row.expect.len() == 1
            && call_matches(&row.expect[0], &call.name, &call.arguments)
            && by_id
                .get(call.name.as_str())
                .is_some_and(|t| args_match(t.as_ref(), &row.args, &call.arguments).is_empty())
    };
    let run_with = |split: &str, th: DirectThresholds, only_direct: bool| {
        let (mut made, mut right, mut wrong, mut wrong_changes) = (0, 0, 0, 0);
        let mut per_tool: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut misses = Vec::new();
        for row in rows.iter().filter(|r| r.split == split) {
            let Some(call) =
                needle.confident_call_for(&row.request, row.prev_tool.as_deref(), only_direct, th)
            else {
                continue;
            };
            made += 1;
            // Only calls the instant router wouldn't already make save an LLM call.
            let instant = match &row.prev_tool {
                Some(prev) => fern::tools::follow_up_route(&row.request, prev).is_some(),
                None => try_fast_route(&row.request).is_some(),
            };
            let ok = judge(row, &call);
            if ok && !instant {
                misses.push(format!(
                    "NEW {:?} -> {}{}",
                    row.request, call.name, call.arguments
                ));
            }
            let entry = per_tool.entry(call.name.clone()).or_default();
            entry.0 += 1;
            if ok {
                right += 1;
                entry.1 += 1;
            } else {
                wrong += 1;
                let changes = by_id
                    .get(call.name.as_str())
                    .is_some_and(|t| manifest::effect_of(t.as_ref(), &call.arguments).changes());
                wrong_changes += usize::from(changes);
                misses.push(format!(
                    "{:?} -> {}{} (want {:?})",
                    row.request, call.name, call.arguments, row.expect
                ));
            }
        }
        (made, right, wrong, wrong_changes, per_tool, misses)
    };
    let run = |split: &str, th: DirectThresholds| run_with(split, th, false);
    // What Fern does: only tools whose manifest says `direct`.
    for split in ["train", "test"] {
        let (made, right, wrong, wrong_changes, per_tool, _) =
            run_with(split, DirectThresholds::default(), true);
        println!(
            "fern {split}: made {made} without the LLM, right {right}, wrong {wrong} ({wrong_changes} changes) {per_tool:?}"
        );
    }
    let mut grid = Vec::new();
    for score in [0.5f32, 0.55, 0.6, 0.65, 0.7] {
        for margin in [0.0f32, 0.05, 0.1, 0.15, 0.2] {
            for action in [0.0f32, 0.03, 0.05, 0.1] {
                grid.push(DirectThresholds {
                    min_score: score,
                    min_margin: margin,
                    min_action_margin: action,
                });
            }
        }
    }
    // On train: the most right calls with none wrong.
    let best = grid
        .iter()
        .copied()
        .filter(|th| run("train", *th).2 == 0)
        .max_by_key(|th| run("train", *th).1);
    println!("best on train with no wrong calls: {best:?}");
    println!("default: {:?}", DirectThresholds::default());
    for (name, th) in [("default", DirectThresholds::default())]
        .into_iter()
        .chain(best.map(|b| ("best", b)))
    {
        for split in ["train", "test"] {
            let (made, right, wrong, wrong_changes, per_tool, misses) = run(split, th);
            let n = rows.iter().filter(|r| r.split == split).count();
            println!(
                "{name} {split}: made {made} of {n} without the LLM, right {right}, wrong {wrong} ({wrong_changes} changes)"
            );
            println!("   per tool (made, right): {per_tool:?}");
            for m in misses {
                if m.starts_with("NEW") {
                    println!("   {m}");
                } else {
                    println!("   WRONG {m}");
                }
            }
        }
    }
}

/// A failed call is retried with the action the request's closest example
/// has: play/pause failing for a named song becomes play with the song.
#[test]
#[ignore = "needs weights/potion-base-8M; run with --ignored"]
fn failed_calls_retry_with_the_right_action() {
    let mut needle = fern::Needle::without_engine()
        .with_embedder(load_embedder("weights/potion-base-8M").unwrap());
    for t in tools() {
        needle.register_tool_arc(t);
    }
    let failed = fern::ToolCall {
        name: "media_control".to_owned(),
        arguments: serde_json::json!({ "action": "play_pause", "app": "Spotify" }),
    };
    let retry = needle
        .retry_call("i wanna hear motion sickness by phoebe bridgers", &failed)
        .unwrap();
    assert_eq!(retry.arguments["action"], "play");
    assert_eq!(
        retry.arguments["query"],
        "motion sickness by phoebe bridgers"
    );
    // The same action again isn't a retry.
    let failed_play = fern::ToolCall {
        name: "media_control".to_owned(),
        arguments: serde_json::json!({ "action": "play", "query": "x" }),
    };
    assert!(
        needle
            .retry_call("play motion sickness", &failed_play)
            .is_none()
    );
}

#[test]
#[ignore = "needs weights/potion-base-8M; run with --ignored"]
fn misspellings_are_fixed_for_finding_tools() {
    let index = ToolIndex::build(
        load_embedder("weights/potion-base-8M").unwrap(),
        tools().iter(),
    );
    for (typed, read) in [
        ("opne safari", "open safari"),
        ("set a timr for 3 min", "set a timer for 3 min"),
        ("turn the volumn down", "turn the volume down"),
        ("remnd me to stretch", "remind me to stretch"),
        ("whats the wether", "whats the weather"),
        // Real words and names stay.
        ("quite loud in here", "quite loud in here"),
        ("play boygenius", "play boygenius"),
    ] {
        assert_eq!(index.corrected(typed), read, "{typed}");
    }
}

/// Whether each tool's hand-written instant route could be retired: on every
/// request (both splits) the route answers right, does the generic fast path
/// (`confident_call`, any tool) make the same right call, and is it ever wrong
/// where the route is right?
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs weights/potion-base-8M; run with --ignored --nocapture"]
async fn route_parity() {
    let tools = tools();
    let mut needle = fern::Needle::without_engine()
        .with_embedder(load_embedder("weights/potion-base-8M").unwrap());
    for t in &tools {
        needle.register_tool_arc(Arc::clone(t));
    }
    let by_id: BTreeMap<&str, &Arc<dyn Tool>> = tools.iter().map(|t| (t.id(), t)).collect();
    let judge = |row: &Row, call: &fern::ToolCall| -> bool {
        row.expect.len() == 1
            && call_matches(&row.expect[0], &call.name, &call.arguments)
            && by_id
                .get(call.name.as_str())
                .is_some_and(|t| args_match(t.as_ref(), &row.args, &call.arguments).is_empty())
    };
    // tool -> (route right, generic also right, generic wrong, generic none)
    let mut by_tool: BTreeMap<String, (usize, usize, usize, usize)> = BTreeMap::new();
    let mut notes = Vec::new();
    for row in rows().iter().filter(|r| r.prev_tool.is_none()) {
        let Some(FastRoute::ToolCalls(calls)) = try_fast_route(&row.request) else {
            continue;
        };
        let [call] = calls.as_slice() else { continue };
        if !judge(row, call) {
            continue;
        }
        let entry = by_tool.entry(call.name.clone()).or_default();
        entry.0 += 1;
        match needle.confident_call_for(&row.request, None, false, Default::default()) {
            Some(g) if judge(row, &g) => entry.1 += 1,
            Some(g) => {
                entry.2 += 1;
                notes.push(format!(
                    "WRONG {:?} -> {}{}",
                    row.request, g.name, g.arguments
                ));
            }
            None => {
                entry.3 += 1;
                notes.push(format!("none  {:?} ({})", row.request, call.name));
            }
        }
    }
    println!("tool: route right / generic same / generic wrong / generic none");
    for (tool, (r, same, wrong, none)) in &by_tool {
        println!("  {tool:<16} {r:>3} {same:>4} {wrong:>4} {none:>4}");
    }
    for n in notes {
        println!("  {n}");
    }
}

/// Passages that answer a question without sharing its words are found by
/// meaning.
#[test]
#[ignore = "needs weights/potion-base-8M; run with --ignored"]
fn passages_are_picked_by_meaning() {
    use fern::tools::reading::{Page, best_passages_with};
    let embedder = load_embedder("weights/potion-base-8M").unwrap();
    let page = Page {
        title: "t".into(),
        site: None,
        byline: None,
        published: None,
        paragraphs: vec![
            "Subscribe to our newsletter for weekly deals.".into(),
            "The battery lasts about nine hours on a single charge.".into(),
            "Shipping is free on orders over fifty dollars.".into(),
            "Our team has tested laptops since 2005.".into(),
        ],
    };
    let best = best_passages_with(
        &page,
        "how long can i use it before plugging in",
        1,
        Some(embedder.as_ref()),
    );
    assert_eq!(
        best,
        ["The battery lasts about nine hours on a single charge."]
    );
}

/// Routes retired in favor of the generic fast path: it makes the same call
/// on every phrasing the hand-written route knew.
#[test]
#[ignore = "needs weights/potion-base-8M; run with --ignored"]
fn retired_routes_stay_covered() {
    let mut needle = fern::Needle::without_engine()
        .with_embedder(load_embedder("weights/potion-base-8M").unwrap());
    for t in &tools() {
        needle.register_tool_arc(Arc::clone(t));
    }
    let lock = [
        "lock screen",
        "lock my screen",
        "lock mac",
        "lock the screen",
        "lock computer",
        "lock my computer",
        "lock pc",
        "please lock my computer",
    ];
    let sleep = [
        "sleep display",
        "sleep screen",
        "turn off display",
        "turn off screen",
        "put the display to sleep",
        "put my display to sleep",
        "put the screen to sleep",
        "turn off the display",
        "turn off the screen",
    ];
    let cases = lock
        .iter()
        .map(|q| (*q, "lock_screen"))
        .chain(sleep.iter().map(|q| (*q, "sleep_display")));
    for (q, action) in cases {
        let call = needle.confident_call(q, None);
        assert_eq!(
            call.map(|c| (c.name, c.arguments)),
            Some((
                "system_state".to_owned(),
                serde_json::json!({ "action": action })
            )),
            "{q}"
        );
    }
}
