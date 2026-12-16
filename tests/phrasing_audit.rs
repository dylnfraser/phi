//! Opt-in phrasing audit: everyday requests, sloppy and typo'd, through the
//! whole router (instant routes, the edit model, the LLM tool picker) against
//! the running LLM server, with stand-in tools that record calls instead of
//! acting. Checks which tool (and action) each request reaches; requests with
//! two things in them must reach both.
//!
//! Run: `cargo test --release --test phrasing_audit -- --ignored --nocapture`
#![cfg(fern_macos)]

use std::sync::{Arc, Mutex};

use fern::{BoxFuture, LlmBackend, Model, Needle, Tool, ToolOutput, ToolSchema};
use serde_json::Value;

/// Records every call; answers like the real tool would, briefly.
struct StandIn {
    id: String,
    schema: ToolSchema,
    calls: Arc<Mutex<Vec<(String, Value)>>>,
}

impl Tool for StandIn {
    fn id(&self) -> &str {
        &self.id
    }
    fn schema(&self) -> &ToolSchema {
        &self.schema
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        self.calls
            .lock()
            .unwrap()
            .push((self.id.clone(), args.clone()));
        Box::pin(async { Ok(ToolOutput::Direct("done".to_owned())) })
    }
}

/// One expected call: `tool` or `tool:action`, with alternatives split by `|`.
fn matches(expected: &str, tool: &str, args: &Value) -> bool {
    expected.split('|').any(|alt| match alt.split_once(':') {
        // A call without an action gets the tool's default (notes: create).
        Some((t, action)) => {
            let given = args["action"]
                .as_str()
                .or((tool == "notes").then_some("create"));
            t == tool && given == Some(action)
        }
        None => alt == tool,
    })
}

const CASES: &[(&str, &[&str])] = &[
    // calendar
    (
        "put dentist on my cal for friday at 2",
        &["calendar:create"],
    ),
    (
        "whats on my calendar tomorrow",
        &["calendar:tomorrow|calendar:day"],
    ),
    (
        "am i free thursday afternoon",
        &["calendar:day|calendar:upcoming"],
    ),
    ("cancel tomorrow's meeting with sam", &["calendar:delete"]),
    ("move my dentist appointment to 4", &["calendar:move"]),
    (
        "book lunch with ana next tuesday at noon",
        &["calendar:create"],
    ),
    (
        "whats my schedule look like this week",
        &["calendar:upcoming|calendar:day"],
    ),
    // reminders
    ("remind me to call mom at 6", &["reminders:create"]),
    (
        "remind me tmrw morning to take out the trash",
        &["reminders:create"],
    ),
    ("what are my reminders", &["reminders:list"]),
    ("mark call mom as done", &["reminders:complete"]),
    (
        "dont let me forget to water the plants tonight",
        &["reminders:create"],
    ),
    (
        "push the trash reminder to friday",
        &["reminders:reschedule"],
    ),
    // timer
    ("set a timer for 10 min", &["timer:set"]),
    ("timer 5 minutes", &["timer:set"]),
    ("how much time is left on my timer", &["timer:list"]),
    ("cancel the timer", &["timer:cancel"]),
    ("wake me up in 20 minutes", &["timer:set|reminders:create"]),
    // notes
    (
        "make a note that the wifi password is hunter2",
        &["notes:create|memory:save"],
    ),
    ("take a note: buy batteries", &["notes:create"]),
    (
        "what did i write in my notes about wifi",
        &["notes:search|notes:read"],
    ),
    // volume
    ("volume to 30", &["volume:set"]),
    ("louder", &["volume:up"]),
    ("turn it down a bit", &["volume:down"]),
    ("mute", &["volume:mute"]),
    ("its too quiet", &["volume:up"]),
    ("can you make it quieter", &["volume:down"]),
    // media
    ("play music", &["media_control:play"]),
    ("pause", &["media_control:pause"]),
    ("skip", &["media_control:next"]),
    ("whats this song", &["media_control:current"]),
    ("play some jazz", &["media_control:play"]),
    ("put on my chill playlist", &["media_control:play"]),
    ("can you put some tunes on", &["media_control:play"]),
    ("i want to listen to taylor swift", &["media_control:play"]),
    // apps and system
    ("open safari", &["app_control:open"]),
    ("quit slack", &["app_control:quit"]),
    ("turn on dark mode", &["app_control:dark_mode"]),
    ("lock my screen", &["system_state:lock_screen"]),
    ("put the display to sleep", &["system_state:sleep_display"]),
    // weather
    ("whats the weather", &["weather"]),
    ("is it gonna rain today", &["weather"]),
    ("weather in paris", &["weather"]),
    ("do i need a jacket", &["weather"]),
    // search and facts
    ("who is the ceo of nvidia", &["web_search|wikipedia"]),
    ("search for cheap flights to boston", &["web_search"]),
    ("whats the latest news", &["news|web_search"]),
    ("look up the population of japan", &["web_search|wikipedia"]),
    // reading the web
    ("catch me up on the news", &["news|web_search"]),
    ("any headlines about the election", &["news|web_search"]),
    (
        "what do reviewers say about standing desks vs sitting",
        &["research|web_search"],
    ),
    ("summarize this page", &["read_page"]),
    (
        "read https://example.com/guide and tell me the gist",
        &["read_page"],
    ),
    // math
    ("whats 15% of 84", &["calculator"]),
    ("convert 5 miles to km", &["calculator"]),
    ("how many cups in a liter", &["calculator"]),
    // memory
    (
        "remember that my sisters birthday is june 3",
        &["memory:save"],
    ),
    ("forget my sisters birthday", &["memory:delete"]),
    // files
    ("find my tax pdf", &["file_search"]),
    // typos
    ("remnd me to stretch at 5", &["reminders:create"]),
    ("set a timr for 3 min", &["timer:set"]),
    ("opne safari", &["app_control:open"]),
    ("whats the wether", &["weather"]),
    ("turn the volumn down", &["volume:down"]),
    // nothing to do
    ("hey", &[]),
    ("tell me a joke", &[]),
    ("im bored", &[]),
    ("thanks a lot", &[]),
    ("what should i make for dinner", &[]),
    ("ugh long day", &[]),
    // two things at once
    (
        "add dentist friday at 2 and remind me thursday to confirm",
        &["calendar:create", "reminders:create"],
    ),
    (
        "pause the music and set a timer for 5 minutes",
        &["media_control:pause", "timer:set"],
    ),
    (
        "turn down the volume and lock my screen",
        &["volume:down", "system_state:lock_screen"],
    ),
    (
        "whats the weather and whats on my calendar today",
        &["weather", "calendar:today|calendar:day"],
    ),
];

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the LLM server"]
async fn everyday_phrasings_reach_the_right_tools() {
    let config = fern::FernConfig::load().unwrap();
    let memory =
        fern::MemoryStore::load(std::env::temp_dir().join("fern-phrasing-audit-mem.json")).unwrap();
    let (real_tools, _) = fern::build_tools(&config, &memory, ".".into());
    let schemas: Vec<(String, ToolSchema)> = real_tools
        .iter()
        .map(|t| (t.id().to_owned(), t.schema().clone()))
        .collect();

    let mut failures = Vec::new();
    let mut multi = (0, 0);
    for (request, expected) in CASES {
        let backend: Arc<dyn LlmBackend> =
            Arc::new(fern::OpenAiCompatBackend::new(config.to_backend_config()).unwrap());
        let mut needle = Needle::without_engine();
        if let Some(embedder) = config.semantic_embedder() {
            needle = needle.with_embedder(embedder.unwrap());
        }
        // FERN_TOOL_ENDPOINT: another model picks the tools (as in Fern).
        let picker: Option<Arc<dyn LlmBackend>> = config.to_tool_backend_config().map(|cfg| {
            Arc::new(fern::OpenAiCompatBackend::new(cfg).unwrap()) as Arc<dyn LlmBackend>
        });
        let mut model = Model::with_components(backend, "you are a helpful assistant.", needle)
            .with_conversational_replies(false)
            .with_tool_backend(picker);
        let calls = Arc::new(Mutex::new(Vec::new()));
        for (id, schema) in &schemas {
            model.register_tool(StandIn {
                id: id.clone(),
                schema: schema.clone(),
                calls: Arc::clone(&calls),
            });
        }
        let started = std::time::Instant::now();
        let reply = model
            .prompt(request)
            .await
            .unwrap_or_else(|e| e.to_string());
        let ms = started.elapsed().as_millis();
        let made: Vec<(String, Value)> = calls.lock().unwrap().clone();

        let mut unmatched: Vec<&(String, Value)> = made.iter().collect();
        let mut ok = true;
        for want in *expected {
            match unmatched.iter().position(|(t, a)| matches(want, t, a)) {
                Some(i) => {
                    unmatched.remove(i);
                }
                None => ok = false,
            }
        }
        // Extra calls are wrong when nothing was wanted.
        if expected.is_empty() && !made.is_empty() {
            ok = false;
        }
        if expected.len() > 1 {
            multi.1 += 1;
            if ok {
                multi.0 += 1;
            }
        }
        let shown: Vec<String> = made.iter().map(|(t, a)| format!("{t}{a}")).collect();
        println!(
            "{} {ms:>5}ms  {request:<58} {}",
            if ok { "ok  " } else { "FAIL" },
            if shown.is_empty() {
                "-".to_owned()
            } else {
                shown.join(" + ")
            }
        );
        if !ok {
            failures.push(format!(
                "{request}: want {expected:?}, got {shown:?} (reply: {reply})"
            ));
        }
    }
    println!(
        "\n{} of {} requests reached the right tools ({} of {} with two things)",
        CASES.len() - failures.len(),
        CASES.len(),
        multi.0,
        multi.1
    );
    assert!(failures.is_empty(), "{failures:#?}");
}
