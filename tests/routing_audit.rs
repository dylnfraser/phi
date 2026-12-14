//! Routing coverage audit: ~90 everyday requests and the tool each should
//! reach, run through the fast router and real Needle weights. Reports what's
//! instant, what goes to Needle, and what's misrouted.
//!
//! ```bash
//! cargo test --release --test routing_audit -- --ignored --nocapture
//! ```
#![cfg(fern_macos)]

use fern::{FastRoute, try_fast_route};

const CASES: &[(&str, &str)] = &[
    // time/date (instant)
    ("what time is it", "instant"),
    ("what's the date today", "instant"),
    ("what day is it", "instant"),
    // math
    ("15% of 84", "calculator"),
    ("what's 12 times 37", "calculator"),
    ("convert 5 miles to km", "calculator"),
    ("how many ounces in a pound", "calculator"),
    ("square root of 144", "calculator"),
    ("100 usd in euros", "calculator"),
    // timers
    ("set a timer for 10 minutes", "timer"),
    ("timer 5 min", "timer"),
    ("start a 20 second timer", "timer"),
    ("how much time is left on my timer", "timer"),
    ("cancel my timer", "timer"),
    ("set an alarm for 7am", "reminders"),
    // weather
    ("what's the weather", "weather"),
    ("is it raining", "weather"),
    ("weather in chicago", "weather"),
    ("do i need a jacket today", "weather"),
    ("how hot is it outside", "weather"),
    ("what's the forecast for tomorrow", "weather"),
    // calendar
    ("what's on my calendar today", "calendar"),
    ("what meetings do i have tomorrow", "calendar"),
    ("am i free friday", "calendar"),
    ("anything this weekend", "calendar"),
    ("what's my next meeting", "calendar"),
    (
        "add lunch with sam to my calendar tomorrow at noon",
        "calendar",
    ),
    ("schedule a dentist appointment friday at 2pm", "calendar"),
    ("cancel my 3pm meeting", "calendar"),
    ("what do i have going on this week", "calendar"),
    // reminders
    ("what reminders do i have", "reminders"),
    ("show my reminders", "reminders"),
    ("any reminders", "reminders"),
    ("remind me to call mom at 5pm", "reminders"),
    ("remind me tomorrow to buy milk", "reminders"),
    ("add eggs to my reminders", "reminders"),
    ("what's on my to do list", "reminders"),
    ("mark buy milk as done", "reminders"),
    ("delete the reminder about milk", "reminders"),
    // notes
    ("make a note that the wifi password is hunter2", "notes"),
    ("take a note: buy a new charger", "notes"),
    ("jot down call the plumber", "notes"),
    // memory
    ("remember that my favorite color is green", "memory"),
    ("what do you know about me", "memory"),
    ("forget my favorite color", "memory"),
    // media
    ("play some music", "media_control"),
    ("pause", "media_control"),
    ("skip this song", "media_control"),
    ("go back a song", "media_control"),
    ("what song is this", "media_control"),
    ("play next track on spotify", "media_control"),
    ("resume the music", "media_control"),
    // volume
    ("turn it up", "volume"),
    ("set volume to 30", "volume"),
    ("mute", "volume"),
    ("what's the volume", "volume"),
    ("turn the volume down a little", "volume"),
    // system
    ("lock my screen", "system_state"),
    ("put the display to sleep", "system_state"),
    ("turn on dark mode", "app_control"),
    ("open spotify", "app_control"),
    ("quit slack", "app_control"),
    ("launch safari", "app_control"),
    ("close chrome", "app_control"),
    // files / screen
    ("find my lease pdf", "file_search"),
    ("where is my resume", "file_search"),
    ("search my files for taxes", "file_search"),
    ("what's on my screen", "screen_ocr"),
    ("read the error on my screen", "screen_ocr"),
    // web
    ("search the web for rust 2026 release notes", "web_search"),
    ("google best pizza near me", "web_search"),
    ("what's in the news", "web_search"),
    ("look up ada lovelace on wikipedia", "wikipedia"),
    ("who was ada lovelace", "wikipedia"),
    ("who won the world series", "web_search"),
    // dev / shortcuts
    ("git status", "git_status"),
    ("what branch am i on", "git_status"),
    ("run shortcut morning routine", "shortcuts"),
    // chat (no tool)
    ("hi", "none"),
    ("thanks", "none"),
    ("how are you", "none"),
    ("tell me a joke", "none"),
    ("what's the meaning of life", "none"),
    ("write me a haiku about rain", "none"),
    ("ugh long day", "none"),
    ("explain quantum computing simply", "none"),
    ("what should i make for dinner", "none"),
    ("i'm bored", "none"),
    ("good morning", "none"),
    ("you're funny", "none"),
];

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs Needle weights; run with --ignored"]
async fn audit() {
    let config = fern::FernConfig::load().unwrap();
    let memory = fern::MemoryStore::load(std::env::temp_dir().join("fern_audit_mem.json")).unwrap();
    let (tools, _) = fern::build_tools(&config, &memory, ".".into());
    let mut needle =
        fern::Needle::load_with_config(&config.weights_path, config.to_needle_config()).unwrap();
    for t in tools {
        needle.register_tool_arc(t);
    }
    let (mut fast_ok, mut needle_ok, mut wrong, mut total_needle_ms) = (0, 0, vec![], 0u128);
    for (q, want) in CASES {
        let fast = match try_fast_route(q) {
            Some(FastRoute::InstantReply(_)) => Some("instant".to_owned()),
            Some(FastRoute::ToolCalls(c)) if needle.tool_names().contains(&c[0].name) => {
                Some(c[0].name.clone())
            }
            _ => None,
        };
        let (got, how, ms) = if let Some(f) = fast {
            (f, "fast", 0)
        } else {
            let t = std::time::Instant::now();
            let calls = needle.route_query(q).await.unwrap();
            let ms = t.elapsed().as_millis();
            total_needle_ms += ms;
            (
                calls
                    .first()
                    .map(|c| c.name.clone())
                    .unwrap_or_else(|| "none".into()),
                "needle",
                ms,
            )
        };
        let ok = got == *want;
        match (ok, how) {
            (true, "fast") => fast_ok += 1,
            (true, _) => needle_ok += 1,
            _ => wrong.push(format!("{how:<6} {ms:>5}ms {q:?}: want {want}, got {got}")),
        }
    }
    println!(
        "AUDIT {} cases: fast-correct {fast_ok}, needle-correct {needle_ok}, wrong {} (needle time {}ms)",
        CASES.len(),
        wrong.len(),
        total_needle_ms
    );
    for w in &wrong {
        println!("WRONG {w}");
    }
}
