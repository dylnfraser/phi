//! Real Needle routing + argument accuracy & latency evaluation harness.
//!
//! Run locally with your loaded weights (`weights/needle3.cact` or `FERN_WEIGHTS`):
//! ```bash
//! cargo test --test needle_eval -- --ignored --nocapture
//! ```
//!
//! The eval set covers the macOS toolset, so it only builds with `cfg(fern_macos)`.
#![cfg(fern_macos)]

use std::{env, path::PathBuf, time::Instant};

use fern::{
    CalculatorTool, CalendarTool, MediaControlTool, MemoryStore, MemoryTool, Needle, NeedleConfig,
    NotesTool, RemindersTool, TimerTool, VolumeTool, WeatherTool, WebSearchTool, WikipediaTool,
};

struct EvalCase {
    query: &'static str,
    expected_tool: Option<&'static str>,
    /// Optional `(arg_key, expected_substring)` assertion on the extracted JSON arguments.
    expected_arg: Option<(&'static str, &'static str)>,
}

const EVAL_CASES: &[EvalCase] = &[
    EvalCase {
        query: "calculate 15% of 84",
        expected_tool: Some("calculator"),
        expected_arg: Some(("expression", "84")),
    },
    EvalCase {
        query: "convert 100 km/h to mph",
        expected_tool: Some("calculator"),
        expected_arg: Some(("expression", "100")),
    },
    EvalCase {
        query: "set a timer for 10 minutes",
        expected_tool: Some("timer"),
        expected_arg: Some(("seconds", "600")),
    },
    EvalCase {
        query: "set volume to 50 percent",
        expected_tool: Some("volume"),
        expected_arg: Some(("level", "50")),
    },
    EvalCase {
        query: "mute the audio",
        expected_tool: Some("volume"),
        expected_arg: Some(("action", "mute")),
    },
    EvalCase {
        query: "skip to the next song",
        expected_tool: Some("media_control"),
        expected_arg: Some(("action", "next")),
    },
    EvalCase {
        query: "remind me to buy milk tomorrow at 9am",
        expected_tool: Some("reminders"),
        expected_arg: Some(("title", "milk")),
    },
    EvalCase {
        query: "what is on my calendar today",
        expected_tool: Some("calendar"),
        expected_arg: Some(("action", "today")),
    },
    EvalCase {
        query: "what is the weather in toronto",
        expected_tool: Some("weather"),
        expected_arg: Some(("location", "toronto")),
    },
    EvalCase {
        query: "look up rust programming language on wikipedia",
        expected_tool: Some("wikipedia"),
        expected_arg: Some(("topic", "rust")),
    },
    EvalCase {
        query: "remember that my sister's birthday is june 4",
        expected_tool: Some("memory"),
        expected_arg: Some(("action", "save")),
    },
    EvalCase {
        query: "hello",
        expected_tool: None,
        expected_arg: None,
    },
    EvalCase {
        query: "thanks",
        expected_tool: None,
        expected_arg: None,
    },
    EvalCase {
        query: "tell me a short joke",
        expected_tool: None,
        expected_arg: None,
    },
];

#[tokio::test]
#[ignore = "requires local weights/needle3.cact or weights/needle2.cact"]
async fn eval_needle_routing_accuracy_and_latency() {
    let weights_path = env::var("FERN_WEIGHTS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let v3 = PathBuf::from("weights/needle3.cact");
            if v3.exists() {
                v3
            } else {
                PathBuf::from("weights/needle2.cact")
            }
        });

    let mut needle = Needle::load_with_config(&weights_path, NeedleConfig::default())
        .expect("failed to load needle weights");

    let tmp_mem = env::temp_dir().join("fern_eval_mem.json");
    let store = MemoryStore::load(&tmp_mem).unwrap();

    needle.register_tool(CalculatorTool::new());
    needle.register_tool(MemoryTool::new(store));
    needle.register_tool(VolumeTool::new());
    needle.register_tool(MediaControlTool::new());
    needle.register_tool(TimerTool::new().with_os_notifications(false));
    needle.register_tool(RemindersTool::new());
    needle.register_tool(CalendarTool::new());
    needle.register_tool(NotesTool::new());
    needle.register_tool(WeatherTool::new());
    needle.register_tool(WikipediaTool::new());
    needle.register_tool(WebSearchTool::new());

    println!(
        "\n=== Needle ({}) Eval — {} ({} tools) ===",
        needle.engine_version(),
        weights_path.display(),
        needle.tool_count()
    );

    let mut tool_passed = 0usize;
    let mut arg_passed = 0usize;
    let mut total_ms = 0u128;

    for case in EVAL_CASES {
        let start = Instant::now();
        let calls = needle.route_query(case.query).await.unwrap();
        let elapsed_ms = start.elapsed().as_millis();
        total_ms += elapsed_ms;

        let got_call = calls.first();
        let got_tool = got_call.map(|c| c.name.as_str());
        let tool_ok = got_tool == case.expected_tool;
        if tool_ok {
            tool_passed += 1;
        }

        let arg_ok = match (case.expected_arg, got_call) {
            (None, _) => tool_ok,
            (Some((key, substr)), Some(call)) if tool_ok => call
                .arguments
                .get(key)
                .map(|v| v.to_string().to_ascii_lowercase().contains(substr))
                .unwrap_or(false),
            _ => false,
        };
        if arg_ok {
            arg_passed += 1;
        }

        println!(
            "[{}] {:>4}ms | expected={:<14} got={:<14} | args_ok={:<5} | {}",
            if tool_ok && arg_ok { "PASS" } else { "MISS" },
            elapsed_ms,
            case.expected_tool.unwrap_or("none"),
            got_tool.unwrap_or("none"),
            arg_ok,
            case.query
        );
    }

    let avg_ms = total_ms / EVAL_CASES.len() as u128;
    let tool_pct = (tool_passed as f64 / EVAL_CASES.len() as f64) * 100.0;
    let arg_pct = (arg_passed as f64 / EVAL_CASES.len() as f64) * 100.0;
    println!(
        "=== Result: tool={tool_passed}/{} ({tool_pct:.1}%), args={arg_passed}/{} ({arg_pct:.1}%), avg {avg_ms}ms ===\n",
        EVAL_CASES.len(),
        EVAL_CASES.len()
    );

    let _ = std::fs::remove_file(&tmp_mem);
}
