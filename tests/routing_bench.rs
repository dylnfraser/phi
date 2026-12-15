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
    let index = ToolIndex::build(load_embedder(&model_dir).unwrap(), tools.iter());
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
