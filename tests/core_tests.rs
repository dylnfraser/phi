use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use fern::{
    Ambient, AppLauncherTool, BackendConfig, BoxFuture, CalculatorTool, ContextProvider, Dynamic,
    FastRoute, FernConfig, FernError, FnTool, HotkeyCombo, LlmBackend, MemoryEntry, MemoryStore,
    MemoryTier, MemoryTool, Message, MessageRef, Model, ModifierFlags, Needle, NeedleConfig, Role,
    SentenceChunker, ShellTool, SlashCommand, TimerTool, Tool, ToolCall, ToolOutput, ToolSchema,
    VadConfig, VadDetector, VadEvent, VolumeTool, WakeWordDetector, build_whisper_multipart_body,
    clean_whisper_transcript, dispatch_http_request, fuzzy_match_title,
    model::backend::{SseEvent, parse_sse_data_line},
    parse_slash_command, sanitize_for_speech,
    tools::{
        dev::is_blocked_command,
        needle::{is_trivial_query, parse_tool_calls},
        productivity::{format_duration, parse_datetime_from},
    },
    try_fast_route,
    voice::keycode,
    write_wav_i16,
};
use serde_json::{Value, json};

/// Recording mock backend for testing prompt assembly, history management, and error handling.
struct MockBackend {
    calls: Mutex<Vec<Vec<Message>>>,
    prefills: Mutex<Vec<Vec<Message>>>,
    warmups: Mutex<Vec<String>>,
    fail_next: Mutex<bool>,
    reply: String,
    /// Calls to return from the next tool-calling request.
    tool_calls: Mutex<Vec<ToolCall>>,
    /// Tool names offered in each tool-calling request.
    tool_offers: Mutex<Vec<Vec<String>>>,
    /// Messages sent with each tool-calling request.
    tool_message_counts: Mutex<Vec<usize>>,
    /// The last message of each tool-calling request (the user's request).
    tool_requests: Mutex<Vec<String>>,
}

impl MockBackend {
    fn new(reply: impl Into<String>) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            prefills: Mutex::new(Vec::new()),
            warmups: Mutex::new(Vec::new()),
            fail_next: Mutex::new(false),
            reply: reply.into(),
            tool_calls: Mutex::new(Vec::new()),
            tool_offers: Mutex::new(Vec::new()),
            tool_message_counts: Mutex::new(Vec::new()),
            tool_requests: Mutex::new(Vec::new()),
        }
    }

    fn set_fail_next(&self, fail: bool) {
        *self.fail_next.lock().unwrap() = fail;
    }

    fn captured_calls(&self) -> Vec<Vec<Message>> {
        self.calls.lock().unwrap().clone()
    }

    fn captured_warmups(&self) -> Vec<String> {
        self.warmups.lock().unwrap().clone()
    }
}

impl LlmBackend for MockBackend {
    fn complete<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
    ) -> BoxFuture<'a, Result<String, FernError>> {
        let snapshot: Vec<Message> = messages
            .iter()
            .map(|m| Message {
                role: m.role,
                content: m.content.as_ref().to_owned(),
            })
            .collect();
        self.calls.lock().unwrap().push(snapshot);

        let should_fail = {
            let mut flag = self.fail_next.lock().unwrap();
            let prev = *flag;
            *flag = false;
            prev
        };

        let reply = self.reply.clone();
        Box::pin(async move {
            if should_fail {
                Err(FernError::ApiStatus {
                    status: 503,
                    body: "server unavailable".to_owned(),
                })
            } else {
                Ok(reply)
            }
        })
    }

    fn prefill<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
    ) -> BoxFuture<'a, Result<(), FernError>> {
        let owned: Vec<Message> = messages
            .iter()
            .map(|m| Message {
                role: m.role,
                content: m.content.to_string(),
            })
            .collect();
        self.prefills.lock().unwrap().push(owned);
        Box::pin(async { Ok(()) })
    }

    fn warmup_prefix<'a>(&'a self, system_prompt: &'a str) -> BoxFuture<'a, Result<(), FernError>> {
        self.warmups.lock().unwrap().push(system_prompt.to_owned());
        Box::pin(async { Ok(()) })
    }

    fn complete_with_tools<'a>(
        &'a self,
        messages: &'a [MessageRef<'a>],
        tools: &'a Value,
    ) -> BoxFuture<'a, Result<Option<fern::model::ToolTurn>, FernError>> {
        self.tool_message_counts
            .lock()
            .unwrap()
            .push(messages.len());
        if let Some(last) = messages.last() {
            self.tool_requests
                .lock()
                .unwrap()
                .push(last.content.to_string());
        }
        let names: Vec<String> = tools
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
            .map(str::to_owned)
            .collect();
        self.tool_offers.lock().unwrap().push(names);
        let calls = std::mem::take(&mut *self.tool_calls.lock().unwrap());
        Box::pin(async move {
            Ok(Some(fern::model::ToolTurn {
                content: String::new(),
                calls,
            }))
        })
    }
}

#[test]
fn ambient_shared_reads_and_refresh() {
    let amb = Ambient::new("user", "alex");
    let handle = amb.clone();
    assert_eq!(amb.alias(), "user");
    assert_eq!(amb.read(), "alex");

    // Refresh via shared &self reference through a cloned handle.
    handle.refresh("alex smith");
    assert_eq!(amb.read(), "alex smith");
}

#[tokio::test]
async fn dynamic_sync_async_and_ttl_caching() {
    let counter = Arc::new(AtomicUsize::new(0));
    let c1 = Arc::clone(&counter);

    let cached = Dynamic::new("ticks", move || {
        let n = c1.fetch_add(1, Ordering::SeqCst) + 1;
        format!("tick-{n}")
    })
    .with_ttl(Duration::from_secs(60));

    assert_eq!(cached.alias(), "ticks");
    assert_eq!(cached.fetch().await, "tick-1");
    assert_eq!(cached.fetch().await, "tick-1");
    assert_eq!(counter.load(Ordering::SeqCst), 1);

    let async_provider = Dynamic::new_async("async_val", || async { "live-ok".to_owned() });
    assert_eq!(async_provider.fetch().await, "live-ok");
}

#[tokio::test]
async fn calculator_tool_eval_and_modes() {
    let calc = CalculatorTool::new();
    let res = calc
        .execute(json!({ "expression": "2 + 2 * 10" }))
        .await
        .unwrap();
    assert_eq!(
        res,
        ToolOutput::Context("eval result: 2 + 2 * 10 = 22".to_owned())
    );

    let direct_calc = CalculatorTool::new().with_direct_response(true);
    let direct_res = direct_calc
        .execute(json!({ "expression": "100 + 23" }))
        .await
        .unwrap();
    assert_eq!(direct_res, ToolOutput::Direct("123".to_owned()));

    let empty_err = calc.execute(json!({ "expression": "   " })).await;
    assert!(empty_err.is_err());
}

#[test]
fn needle_schema_is_deterministic_and_cached() {
    let mut needle = Needle::without_engine();
    needle.register_tool(FnTool::new(
        "zeta",
        ToolSchema::new("zeta", "last alphabetically", json!({"type": "object"})),
        |_| Ok(ToolOutput::Context("z".to_owned())),
    ));
    needle.register_tool(FnTool::new(
        "alpha",
        ToolSchema::new("alpha", "first alphabetically", json!({"type": "object"})),
        |_| Ok(ToolOutput::Context("a".to_owned())),
    ));

    let s1 = needle.schema_json();
    let s2 = needle.schema_json();
    // Same Arc allocation returned from cache.
    assert!(Arc::ptr_eq(&s1, &s2));

    let parsed: Vec<Value> = serde_json::from_str(&s1).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0]["name"], "alpha");
    assert_eq!(parsed[1]["name"], "zeta");
}

#[test]
fn parse_tool_calls_handles_array_single_and_malformed() {
    assert!(parse_tool_calls("").is_empty());
    assert!(parse_tool_calls("[]").is_empty());
    assert!(parse_tool_calls("not json").is_empty());

    let single = parse_tool_calls(r#"{"name":"calculator","arguments":{"expression":"1+1"}}"#);
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].name, "calculator");

    let multi = parse_tool_calls(
        r#"[{"name":"calculator","arguments":{"expression":"1+1"}},{"name":"calculator","arguments":{"expression":"2+2"}}]"#,
    );
    assert_eq!(multi.len(), 2);
    assert_eq!(multi[1].arguments["expression"], "2+2");
}

#[tokio::test]
async fn needle_executes_multiple_tools_concurrently_in_order() {
    let mut needle = Needle::without_engine();
    needle.register_tool(CalculatorTool::new().with_direct_response(true));

    let calls = vec![
        ToolCall {
            name: "calculator".to_owned(),
            arguments: json!({ "expression": "10 + 5" }),
        },
        ToolCall {
            name: "calculator".to_owned(),
            arguments: json!({ "expression": "3 * 7" }),
        },
    ];

    let results = needle.execute_calls(calls).await.unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].output, ToolOutput::Direct("15".to_owned()));
    assert_eq!(results[1].output, ToolOutput::Direct("21".to_owned()));
}

#[test]
fn needle_load_fails_fast_on_missing_weights() {
    let err = Needle::load("weights/does_not_exist.cact")
        .err()
        .expect("missing weights should return an error");
    assert!(matches!(err, FernError::NeedleLoad { .. }));
}

#[tokio::test]
async fn model_builds_kv_cache_friendly_messages_and_avoids_noise() {
    let backend = Arc::new(MockBackend::new("hey there"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "you are fern",
        Needle::without_engine(),
    );

    // Insert out of alphabetical order to verify deterministic BTreeMap sorting.
    model.add_ambient(Ambient::new("location", "toronto"));
    model.add_ambient(Ambient::new("name", "alex"));
    model.add_dynamic(Dynamic::new("time", || "2026-12-13".to_owned()));

    let reply = model.prompt("hello").await.unwrap();
    assert_eq!(reply, "hey there");

    let calls = backend.captured_calls();
    assert_eq!(calls.len(), 1);
    let msgs = &calls[0];

    // Strict [System, User] alternation — no trailing System messages and no "no tool found" noise.
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0].role, Role::System);
    assert_eq!(
        msgs[0].content,
        "you are fern\n\n[ambient context]\nlocation: toronto\nname: alex"
    );
    assert_eq!(msgs[1].role, Role::User);
    assert_eq!(
        msgs[1].content,
        "hello\n\n[background: use only if it answers the question; never bring it up]\ntime: 2026-12-13"
    );
    assert!(!msgs[1].content.contains("no tool found"));
}

#[tokio::test]
async fn model_history_is_transactional_and_trimmed_by_sliding_window() {
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_max_history(4);

    // Turn 1 succeeds.
    model.prompt("turn 1").await.unwrap();
    assert_eq!(model.history().len(), 2);

    // Turn 2 fails — history must remain clean with no orphaned User message.
    backend.set_fail_next(true);
    let err = model.prompt("turn 2 failed").await;
    assert!(matches!(err, Err(FernError::ApiStatus { status: 503, .. })));
    assert_eq!(model.history().len(), 2);
    assert_eq!(model.history()[0].content, "turn 1");

    // Turn 2 & Turn 3 succeed — sliding window caps history at 4 messages (2 pairs).
    model.prompt("turn 2").await.unwrap();
    model.prompt("turn 3").await.unwrap();
    assert_eq!(model.history().len(), 4);
    assert_eq!(model.history()[0].role, Role::User);
    assert_eq!(model.history()[0].content, "turn 2");
    assert_eq!(model.history()[2].content, "turn 3");
}

#[test]
fn trivial_query_prefilter_skips_greetings_only() {
    assert!(is_trivial_query("hello"));
    assert!(is_trivial_query("  Hey! "));
    assert!(is_trivial_query("Thanks."));
    assert!(!is_trivial_query("calculate 2+2"));
    assert!(!is_trivial_query("what time is it"));
    assert!(!is_trivial_query("hello, set a timer for 5 minutes"));
}

#[test]
fn sse_parser_handles_deltas_done_and_noise() {
    assert_eq!(parse_sse_data_line(""), None);
    assert_eq!(parse_sse_data_line(": keep-alive"), None);
    assert_eq!(parse_sse_data_line("data: [DONE]"), Some(SseEvent::Done));
    assert_eq!(
        parse_sse_data_line(r#"data: {"choices":[{"delta":{"content":"hey"}}]}"#),
        Some(SseEvent::Delta("hey".to_owned()))
    );
    assert_eq!(
        parse_sse_data_line(r#"data: {"choices":[{"delta":{"content":""}}]}"#),
        None
    );
    assert_eq!(parse_sse_data_line("data: {malformed"), None);
}

#[tokio::test]
async fn model_streaming_warmup_and_token_budget() {
    let backend = Arc::new(MockBackend::new("short reply"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_max_history_tokens(35);

    model.add_ambient(Ambient::new("name", "alex"));
    model.warmup().await.unwrap();
    let warmups = backend.captured_warmups();
    assert_eq!(warmups.len(), 1);
    assert!(warmups[0].contains("name: alex"));

    let mut streamed = String::new();
    let reply = model
        .prompt_stream("first question", |delta| streamed.push_str(delta))
        .await
        .unwrap();
    assert_eq!(reply, "short reply");
    assert_eq!(streamed, "short reply");

    // A long second turn should evict the first pair to stay under the 30-token budget.
    let long_prompt = "a".repeat(80);
    model.prompt(&long_prompt).await.unwrap();
    assert_eq!(model.history().len(), 2);
    assert_eq!(model.history()[0].content, long_prompt);

    // Verify BackendConfig low/mid-end defaults.
    let cfg = BackendConfig::local("test-model");
    assert!(cfg.cache_prompt);
    assert_eq!(cfg.max_tokens, Some(384));
}

#[test]
fn config_parses_toml_and_builds_backend_and_needle_configs() {
    let raw = r#"
        # Fern config
        [backend]
        endpoint = "http://127.0.0.1:8080/v1/chat/completions" # inline comment
        model = 'local-gemma-q4'
        api_key = "secret-token"
        max_tokens = 256
        cache_prompt = false

        [needle]
        needle_max_new_tokens = 64
        needle_top_k_tools = 3
        tts_enabled = true
        tts_voice = "Samantha"
    "#;

    let cfg = FernConfig::from_toml_str(raw);
    assert_eq!(cfg.endpoint, "http://127.0.0.1:8080/v1/chat/completions");
    assert_eq!(cfg.model, "local-gemma-q4");
    assert_eq!(cfg.api_key.as_deref(), Some("secret-token"));
    assert_eq!(cfg.max_tokens, Some(256));
    assert!(!cfg.cache_prompt);
    assert_eq!(cfg.needle_max_new_tokens, 64);
    assert_eq!(cfg.needle_top_k_tools, Some(3));
    assert!(cfg.tts_enabled);
    assert_eq!(cfg.tts_voice.as_deref(), Some("Samantha"));

    let backend_cfg = cfg.to_backend_config();
    assert_eq!(backend_cfg.endpoint, cfg.endpoint);
    assert_eq!(backend_cfg.api_key.as_deref(), Some("secret-token"));
    assert_eq!(cfg.to_needle_config().max_new_tokens, 64);
}

#[tokio::test]
async fn memory_store_persists_atomically_and_memory_tool_works() {
    let tmp_path =
        std::env::temp_dir().join(format!("fern_test_memory_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&tmp_path);

    let store = MemoryStore::load(&tmp_path).unwrap();
    let tool = MemoryTool::new(store.clone());

    let save_res = tool
        .execute(json!({
            "action": "save",
            "key": "sister_birthday",
            "value": "June 4"
        }))
        .await
        .unwrap();
    assert!(save_res.as_str().contains("sister_birthday"));

    // Reload from disk to verify persistence.
    let reloaded = MemoryStore::load(&tmp_path).unwrap();
    assert_eq!(reloaded.get("sister_birthday").as_deref(), Some("June 4"));
    assert_eq!(reloaded.to_ambient().len(), 1);

    let list_res = tool.execute(json!({ "action": "list" })).await.unwrap();
    assert!(list_res.as_str().contains("June 4"));

    tool.execute(json!({
        "action": "delete",
        "key": "sister_birthday"
    }))
    .await
    .unwrap();
    assert!(
        MemoryStore::load(&tmp_path)
            .unwrap()
            .get("sister_birthday")
            .is_none()
    );

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn speech_sanitizer_strips_urls_code_and_markdown_links() {
    let raw = "check [the docs](https://example.com/docs) or visit https://rust-lang.org\n```rust\nfn main() {}\n```\nuse `cargo test` next.";
    let cleaned = sanitize_for_speech(raw);
    assert_eq!(cleaned, "check the docs or visit use cargo test next.");
}

#[test]
fn slash_command_parser_covers_all_repl_commands() {
    assert_eq!(parse_slash_command("hello"), None);
    assert_eq!(parse_slash_command("/reset"), Some(SlashCommand::Reset));
    assert_eq!(parse_slash_command("/context"), Some(SlashCommand::Context));
    assert_eq!(parse_slash_command("/tools"), Some(SlashCommand::Tools));
    assert_eq!(parse_slash_command("/speak"), Some(SlashCommand::Speak));
    assert_eq!(parse_slash_command("/help"), Some(SlashCommand::Help));
    assert_eq!(parse_slash_command("/exit"), Some(SlashCommand::Exit));
    assert_eq!(
        parse_slash_command("/remember city Toronto"),
        Some(SlashCommand::Remember {
            key: "city".to_owned(),
            value: "Toronto".to_owned(),
        })
    );
    assert_eq!(
        parse_slash_command("/forget city"),
        Some(SlashCommand::Forget {
            key: "city".to_owned(),
        })
    );
}

#[test]
fn duration_formatter() {
    assert_eq!(format_duration(45), "45s");
    assert_eq!(format_duration(600), "10m");
    assert_eq!(format_duration(3930), "1h 5m 30s");
}

#[tokio::test]
async fn timer_tool_sets_lists_and_cancels() {
    let timer = TimerTool::new().with_os_notifications(false);
    let set_res = timer
        .execute(json!({ "action": "set", "seconds": 60, "label": "tea" }))
        .await
        .unwrap();
    assert!(set_res.is_direct());
    assert_eq!(set_res.as_str(), "tea timer set for 1 minute");
    assert_eq!(timer.active_count(), 1);

    let list_res = timer.execute(json!({ "action": "list" })).await.unwrap();
    assert_eq!(list_res.as_str(), "tea timer: 1 minute left");

    let cancel_res = timer
        .execute(json!({ "action": "cancel", "id": 1 }))
        .await
        .unwrap();
    assert_eq!(cancel_res.as_str(), "cancelled the tea timer");
    assert_eq!(timer.active_count(), 0);
}

#[tokio::test]
async fn shell_tool_blocks_dangerous_and_honors_confirmation() {
    assert!(is_blocked_command("rm -rf /"));
    assert!(!is_blocked_command("echo hello"));

    let deny_shell = ShellTool::with_confirm(Arc::new(|_| false));
    let blocked = deny_shell.execute(json!({ "command": "rm -rf /" })).await;
    assert!(blocked.is_err());

    let declined = deny_shell
        .execute(json!({ "command": "echo hi" }))
        .await
        .unwrap();
    assert!(declined.as_str().contains("declined"));

    let allow_shell = ShellTool::with_confirm(Arc::new(|_| true));
    let ok = allow_shell
        .execute(json!({ "command": "echo fern-ok" }))
        .await
        .unwrap();
    assert_eq!(ok, ToolOutput::Context("fern-ok".to_owned()));
}

#[test]
fn hotkey_combo_parsing_and_matching() {
    let opt_space = HotkeyCombo::parse("option+space").unwrap();
    assert_eq!(opt_space, HotkeyCombo::option_space());
    assert!(opt_space.matches(keycode::SPACE, ModifierFlags::OPTION));
    assert!(!opt_space.matches(keycode::SPACE, ModifierFlags::COMMAND));

    let cmd_shift_f = HotkeyCombo::parse("cmd+shift+f").unwrap();
    assert_eq!(cmd_shift_f, HotkeyCombo::cmd_shift_f());
    assert!(cmd_shift_f.matches(keycode::F, ModifierFlags::COMMAND | ModifierFlags::SHIFT));
    assert_eq!(HotkeyCombo::parse("invalid+key"), None);
}

#[test]
fn vad_segments_speech_and_writes_valid_wav() {
    let mut vad = VadDetector::new(VadConfig {
        energy_threshold: 0.1,
        min_speech_frames: 2,
        silence_frames_to_end: 2,
        max_utterance_samples: 10_000,
    });

    let silent = vec![0i16; 160];
    let loud = vec![12_000i16; 160];

    assert_eq!(vad.push_frame(&silent), VadEvent::None);
    assert_eq!(vad.push_frame(&loud), VadEvent::None);
    assert_eq!(vad.push_frame(&loud), VadEvent::SpeechStart);
    assert_eq!(vad.push_frame(&silent), VadEvent::None);

    let end = vad.push_frame(&silent);
    let VadEvent::SpeechEnd(samples) = end else {
        panic!("expected SpeechEnd");
    };
    assert_eq!(samples.len(), 160 * 4);

    let wav_path = std::env::temp_dir().join(format!("fern_vad_test_{}.wav", std::process::id()));
    write_wav_i16(&wav_path, &samples, 16_000).unwrap();
    let bytes = std::fs::read(&wav_path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(bytes.len(), 44 + samples.len() * 2);
    let _ = std::fs::remove_file(&wav_path);
}

#[test]
fn wake_word_detector_and_whisper_transcript_cleanup() {
    let wake = WakeWordDetector::default_fern();
    assert_eq!(
        wake.strip_wake_word("Hey Fern, what time is it?")
            .as_deref(),
        Some("what time is it?")
    );
    assert_eq!(
        wake.strip_wake_word("fern: set a timer for 5 min")
            .as_deref(),
        Some("set a timer for 5 min")
    );
    assert_eq!(wake.strip_wake_word("ferns are green"), None);
    assert_eq!(wake.strip_wake_word("what is 2 + 2"), None);

    let cleaned =
        clean_whisper_transcript("[BLANK_AUDIO]\n  hello world  \n[MUSIC]\n  how are you ");
    assert_eq!(cleaned, "hello world how are you");
    assert_eq!(parse_slash_command("/listen"), Some(SlashCommand::Listen));
}

#[test]
fn natural_language_datetime_parser_handles_relative_and_colloquial_inputs() {
    // Anchor: Sunday, 2026-12-13 15:00:00
    let now = chrono::NaiveDate::from_ymd_opt(2026, 12, 13)
        .unwrap()
        .and_hms_opt(15, 0, 0)
        .unwrap();

    assert_eq!(
        parse_datetime_from("in 20 minutes", now).unwrap(),
        now + chrono::Duration::minutes(20)
    );
    assert_eq!(
        parse_datetime_from("in 1 hour 30 mins", now).unwrap(),
        now + chrono::Duration::minutes(90)
    );
    assert_eq!(
        parse_datetime_from("tomorrow at 3pm", now).unwrap(),
        chrono::NaiveDate::from_ymd_opt(2026, 12, 14)
            .unwrap()
            .and_hms_opt(15, 0, 0)
            .unwrap()
    );
    assert_eq!(
        parse_datetime_from("tonight at 8:30pm", now).unwrap(),
        chrono::NaiveDate::from_ymd_opt(2026, 12, 13)
            .unwrap()
            .and_hms_opt(20, 30, 0)
            .unwrap()
    );
    assert_eq!(
        parse_datetime_from("friday at 10am", now).unwrap(),
        chrono::NaiveDate::from_ymd_opt(2026, 12, 18)
            .unwrap()
            .and_hms_opt(10, 0, 0)
            .unwrap()
    );
    assert_eq!(
        parse_datetime_from("noon", now).unwrap(),
        chrono::NaiveDate::from_ymd_opt(2026, 12, 13)
            .unwrap()
            .and_hms_opt(12, 0, 0)
            .unwrap()
    );
}

#[test]
fn sentence_chunker_pipelines_streamed_deltas_and_preserves_decimals() {
    let mut chunker = SentenceChunker::new();
    assert!(chunker.push("pi is 3.14").is_empty());
    assert!(chunker.push(" approximately.").is_empty());
    let first = chunker.push(" Next sentence! ");
    assert_eq!(first, vec!["pi is 3.14 approximately.", "Next sentence!"]);
    assert!(chunker.push("Final tail").is_empty());
    assert_eq!(chunker.finish().as_deref(), Some("Final tail"));
    assert_eq!(chunker.finish(), None);
}

#[test]
fn needle3_defaults_and_whisper_multipart_builder() {
    let cfg = NeedleConfig::default();
    assert!(cfg.int8_kv);
    assert!(cfg.inject_datetime);
    assert_eq!(cfg.confidence_threshold, Some(0.55));
    assert_eq!(Needle::without_engine().engine_version(), "none");

    let body = build_whisper_multipart_body("testbound", b"RIFFDATA");
    let as_str = String::from_utf8_lossy(&body);
    assert!(as_str.contains("--testbound\r\n"));
    assert!(as_str.contains("filename=\"audio.wav\""));
    assert!(as_str.contains("RIFFDATA"));
    assert!(as_str.contains("--testbound--\r\n"));
}

#[test]
fn fuzzy_title_matching_handles_partial_and_case_insensitive_queries() {
    let items = vec![
        "Buy milk from Trader Joe's".to_owned(),
        "Call dentist about cleaning".to_owned(),
        "Quarterly tax filing".to_owned(),
    ];

    assert_eq!(
        fuzzy_match_title("buy milk", &items),
        Some("Buy milk from Trader Joe's")
    );
    assert_eq!(
        fuzzy_match_title("dentist", &items),
        Some("Call dentist about cleaning")
    );
    assert_eq!(
        fuzzy_match_title("tax filing", &items),
        Some("Quarterly tax filing")
    );
    assert_eq!(fuzzy_match_title("book flights", &items), None);
}

#[tokio::test]
async fn zero_llm_fast_router_and_chained_tools_never_wake_llm() {
    assert!(matches!(
        try_fast_route("what time is it?"),
        Some(FastRoute::InstantReply(_))
    ));
    assert!(matches!(
        try_fast_route("set volume to 50% and set a timer for 5 minutes"),
        Some(FastRoute::ToolCalls(calls)) if calls.len() == 2
    ));

    let backend = Arc::new(MockBackend::new("llm should not be called"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    model.register_tool(CalculatorTool::new().with_direct_response(true));
    model.register_tool(TimerTool::new().with_os_notifications(false));

    // 1. Instant local time: 0 LLM calls.
    let time_reply = model.prompt("what time is it").await.unwrap();
    assert!(!time_reply.is_empty());

    // 2. Pure math via fast-router + Direct Abacus: 0 LLM calls.
    let math_reply = model.prompt("2 + 2 * 10").await.unwrap();
    assert_eq!(math_reply, "22");

    // 3. Chained multi-step command ("X then Y"): 0 LLM calls.
    let chained = model
        .prompt("set a timer for 10 minutes called pasta then list timers")
        .await
        .unwrap();
    assert!(chained.contains("pasta"));
    assert!(
        chained.contains("pasta timer set for 10 minutes"),
        "{chained}"
    );
    assert!(
        chained.contains("pasta timer: 10 minutes left"),
        "{chained}"
    );

    // Confirm the LLM backend was never invoked for any of the three queries!
    assert_eq!(backend.captured_calls().len(), 0);
}

#[tokio::test]
async fn memory_tiers_ttl_expiry_staleness_and_retrieval() {
    let tmp_path =
        std::env::temp_dir().join(format!("fern_test_tiered_mem_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&tmp_path);

    // 1. Verify backward-compatible loading of legacy flat JSON ("key": "value").
    std::fs::write(&tmp_path, r#"{"user_name": "alex"}"#).unwrap();
    let store = MemoryStore::load(&tmp_path).unwrap();
    assert_eq!(store.get("user_name").as_deref(), Some("alex"));
    assert_eq!(store.core_ambient(10).len(), 1);

    // 2. Add a Normal fact and an already-expired Ephemeral fact.
    let now = chrono::Local::now().timestamp();
    store
        .set_with_options(
            "wifi_guest",
            "password is fern-guest-42",
            MemoryTier::Normal,
            None,
        )
        .unwrap();
    store
        .set_with_options(
            "old_flight",
            "flight to NYC at 6pm",
            MemoryTier::Ephemeral,
            Some(now - 60),
        )
        .unwrap();

    // Expired fact is invisible and pruned on reload.
    assert_eq!(store.get("old_flight"), None);
    let reloaded = MemoryStore::load(&tmp_path).unwrap();
    assert!(!reloaded.entries_snapshot().contains_key("old_flight"));

    // 3. Model::with_memory_store pins Core in System and retrieves Normal into User only when relevant.
    let backend = Arc::new(MockBackend::new("got it"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "you are fern",
        Needle::without_engine(),
    )
    .with_memory_store(reloaded.clone());

    model
        .prompt("what is the guest wifi password")
        .await
        .unwrap();
    let calls = backend.captured_calls();
    assert_eq!(calls[0][0].role, Role::System);
    assert!(calls[0][0].content.contains("user_name: alex"));
    assert!(!calls[0][0].content.contains("fern-guest-42"));
    assert!(calls[0][1].content.contains("[relevant memory]"));
    assert!(calls[0][1].content.contains("fern-guest-42"));

    // 4. Stale pruning deletes old Normal entries while preserving Core entries.
    let mut entries = reloaded.entries_snapshot();
    entries.insert(
        "ancient_note".to_owned(),
        MemoryEntry {
            value: "old dentist address".to_owned(),
            tier: MemoryTier::Normal,
            created_at: now - 200 * 86_400,
            updated_at: now - 200 * 86_400,
            last_accessed_at: now - 200 * 86_400,
            expires_at: None,
            access_count: 0,
            learned_from: None,
        },
    );
    std::fs::write(&tmp_path, serde_json::to_string_pretty(&entries).unwrap()).unwrap();
    let stale_store = MemoryStore::load(&tmp_path).unwrap();
    assert_eq!(stale_store.stale_entries(90).len(), 1);
    assert_eq!(stale_store.prune_stale(90).unwrap(), 1);
    assert!(stale_store.get("ancient_note").is_none());
    assert_eq!(stale_store.get("user_name").as_deref(), Some("alex"));

    assert_eq!(
        parse_slash_command("/memory stale"),
        Some(SlashCommand::MemoryStale)
    );
    assert_eq!(
        parse_slash_command("/memory prune"),
        Some(SlashCommand::MemoryPrune)
    );

    let _ = std::fs::remove_file(&tmp_path);
}

#[tokio::test]
async fn macos_extras_fast_routes_telemetry_and_local_http_server() {
    assert!(matches!(
        try_fast_route("open Safari"),
        Some(FastRoute::ToolCalls(c)) if c[0].name == "app_control" && c[0].arguments["app"] == "Safari"
    ));
    assert!(matches!(
        try_fast_route("toggle dark mode"),
        Some(FastRoute::ToolCalls(c)) if c[0].name == "app_control" && c[0].arguments["action"] == "dark_mode"
    ));
    assert!(matches!(
        try_fast_route("run shortcut Morning Routine"),
        Some(FastRoute::ToolCalls(c)) if c[0].name == "shortcuts" && c[0].arguments["name"] == "Morning Routine"
    ));
    assert!(matches!(
        try_fast_route("find file lease.pdf"),
        Some(FastRoute::ToolCalls(c)) if c[0].name == "file_search" && c[0].arguments["query"] == "lease.pdf"
    ));
    assert_eq!(parse_slash_command("/stats"), Some(SlashCommand::Stats));

    let backend = Arc::new(MockBackend::new("llm reply"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    model.register_tool(CalculatorTool::new().with_direct_response(true));

    // Test local HTTP dispatch (/health, /prompt zero-LLM, /stats, 404).
    let (status, body) = dispatch_http_request("GET /health HTTP/1.1\r\n\r\n", &mut model).await;
    assert_eq!(status, "200 OK");
    assert!(body.contains("\"ok\""));

    let req =
        "POST /prompt HTTP/1.1\r\nContent-Type: application/json\r\n\r\n{\"query\":\"10 * 5\"}";
    let (status, body) = dispatch_http_request(req, &mut model).await;
    assert_eq!(status, "200 OK");
    let parsed: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["reply"], "50");
    assert_eq!(parsed["used_llm"], false);

    let (status, stats_body) =
        dispatch_http_request("GET /stats HTTP/1.1\r\n\r\n", &mut model).await;
    assert_eq!(status, "200 OK");
    let stats_json: Value = serde_json::from_str(&stats_body).unwrap();
    assert_eq!(stats_json["total_turns"], 1);
    assert_eq!(stats_json["zero_llm_turns"], 1);

    let (status, _) = dispatch_http_request("GET /nope HTTP/1.1\r\n\r\n", &mut model).await;
    assert_eq!(status, "404 Not Found");
}

#[test]
fn config_selects_toolsets_and_backends() {
    use fern::{AppleBackend, Toolset};

    let cfg = FernConfig::from_toml_str(
        r#"
        toolsets = ["core", "web"]
        disabled_tools = "weather, wikipedia"
        calendar_backend = "applescript"
        reminders_backend = "native"
        "#,
    );
    assert_eq!(cfg.toolsets, vec!["core", "web"]);
    assert_eq!(cfg.disabled_tools, vec!["weather", "wikipedia"]);
    assert_eq!(cfg.calendar_backend, AppleBackend::AppleScript);
    assert_eq!(cfg.reminders_backend, AppleBackend::Native);
    assert!(!cfg.tool_enabled("weather"));
    assert!(cfg.tool_enabled("calculator"));

    assert_eq!(Toolset::parse("MacOS"), Some(Toolset::Apple));
    assert_eq!(Toolset::parse("system"), Some(Toolset::System));
    assert_eq!(Toolset::parse("nope"), None);
    assert_eq!(Toolset::Apple.available(), cfg!(fern_macos));
    assert!(Toolset::System.available());
    assert!(FernConfig::default().toolsets.contains(&"core".to_owned()));

    assert_eq!(AppleBackend::Auto.use_native(false), Ok(false));
    assert_eq!(AppleBackend::Auto.use_native(true), Ok(true));
    assert!(AppleBackend::Native.use_native(false).is_err());
    assert_eq!(AppleBackend::AppleScript.use_native(true), Ok(false));
}

#[test]
fn build_tools_honors_toolsets_and_disabled_tools() {
    let tmp = std::env::temp_dir().join("fern_toolsets_test_mem.json");
    let memory = MemoryStore::load(&tmp).unwrap();
    let cfg = FernConfig::from_toml_str(
        r#"
        toolsets = ["core", "web", "bogus", "macos", "system"]
        disabled_tools = ["web_search", "screen_ocr"]
        "#,
    );
    let (tools, skipped) = fern::build_tools(&cfg, &memory, ".".into());
    let ids: Vec<&str> = tools.iter().map(|t| t.id()).collect();

    assert!(ids.contains(&"calculator"));
    assert!(ids.contains(&"timer"));
    assert!(ids.contains(&"weather"));
    assert!(!ids.contains(&"web_search"));
    assert!(!ids.contains(&"shell"));
    assert_eq!(ids.contains(&"calendar"), cfg!(fern_macos));
    assert!(ids.contains(&"volume"));
    assert!(ids.contains(&"file_search"));
    assert!(!ids.contains(&"screen_ocr"));

    let mut expected_skipped = vec!["bogus".to_owned()];
    if !cfg!(fern_macos) {
        expected_skipped.push("macos".to_owned());
    }
    assert_eq!(skipped, expected_skipped);
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn system_output_parsers_and_helpers() {
    use fern::{
        platform::base64,
        system::{parse_percent, parse_wpctl_volume, search::walk},
    };

    assert_eq!(parse_wpctl_volume("Volume: 0.45"), Some(45));
    assert_eq!(parse_wpctl_volume("Volume: 1.00 [MUTED]"), Some(100));
    assert_eq!(parse_wpctl_volume("garbage"), None);
    assert_eq!(
        parse_percent("Volume: front-left: 29491 /  45% / -20.81 dB"),
        Some(45)
    );
    assert_eq!(
        parse_percent("  Front Left: Playback 65536 [100%] [on]"),
        Some(100)
    );
    assert_eq!(parse_percent("no percent here"), None);

    assert_eq!(base64(b""), "");
    assert_eq!(base64(b"f"), "Zg==");
    assert_eq!(base64(b"fo"), "Zm8=");
    assert_eq!(base64(b"foo"), "Zm9v");
    assert_eq!(base64(b"hello world"), "aGVsbG8gd29ybGQ=");

    let root = std::env::temp_dir().join(format!("fern_walk_test_{}", std::process::id()));
    let nested = root.join("docs").join("taxes");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::create_dir_all(root.join(".hidden")).unwrap();
    std::fs::create_dir_all(root.join("node_modules")).unwrap();
    std::fs::write(nested.join("Tax-Return-2026.pdf"), b"").unwrap();
    std::fs::write(root.join(".hidden").join("tax.pdf"), b"").unwrap();
    std::fs::write(root.join("node_modules").join("tax.js"), b"").unwrap();
    let found = walk(&root, "TAX", 10);
    assert_eq!(found, vec![nested.join("Tax-Return-2026.pdf")]);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn ocr_backend_and_fast_routes_are_platform_neutral() {
    use fern::OcrBackend;

    assert_eq!(OcrBackend::parse("tesseract"), Some(OcrBackend::Tesseract));
    assert_eq!(OcrBackend::parse("vision"), Some(OcrBackend::Vision));
    assert_eq!(OcrBackend::parse("bogus"), None);
    assert_eq!(OcrBackend::Tesseract.resolve(), OcrBackend::Tesseract);
    let auto = OcrBackend::Auto.resolve();
    assert_ne!(auto, OcrBackend::Auto);

    let cfg = FernConfig::from_toml_str("ocr_backend = \"tesseract\"\nmedia_player = \"vlc\"");
    assert_eq!(cfg.ocr_backend, OcrBackend::Tesseract);
    assert_eq!(cfg.media_player.as_deref(), Some("vlc"));

    // Media routes only name a player when the user did.
    assert!(matches!(
        try_fast_route("next song"),
        Some(FastRoute::ToolCalls(c)) if c[0].name == "media_control" && c[0].arguments.get("app").is_none()
    ));
    assert!(matches!(
        try_fast_route("next song on spotify"),
        Some(FastRoute::ToolCalls(c)) if c[0].arguments["app"] == "Spotify"
    ));
}

#[test]
fn doctor_report_lists_toolsets_and_platform() {
    let cfg = FernConfig::from_toml_str("toolsets = [\"core\"]\ndisabled_tools = [\"timer\"]");
    let report = fern::doctor_report(&cfg, Some(false));
    assert!(report.contains(fern::Os::current().name()));
    assert!(report.contains("core    enabled"));
    assert!(report.contains("web     available, not enabled"));
    assert!(report.contains("disabled tools: timer"));
    assert!(report.contains("not reachable"));
}

#[tokio::test]
async fn enter_trigger_selected_explicitly() {
    let (_trigger, how) = fern::start_trigger(Some("enter"));
    assert_eq!(how, "press Enter");
}

#[test]
fn example_config_parses_to_documented_defaults() {
    let cfg = FernConfig::from_toml_str(include_str!("../fern.example.toml"));
    let defaults = FernConfig::default();
    assert_eq!(
        cfg.toolsets,
        vec!["core", "web", "dev", "system", "apple", "caldav"]
    );
    assert!(cfg.disabled_tools.is_empty());
    assert_eq!(cfg.loading_wait_secs, defaults.loading_wait_secs);
    assert_eq!(cfg.search_backend, defaults.search_backend);
    assert_eq!(cfg.context_providers, defaults.context_providers);
    assert!(cfg.caldav_config().is_none());
    assert_eq!(cfg.endpoint, defaults.endpoint);
    assert_eq!(cfg.model, defaults.model);
    assert_eq!(cfg.max_tokens, defaults.max_tokens);
    assert_eq!(cfg.ocr_backend, defaults.ocr_backend);
    assert_eq!(cfg.calendar_backend, defaults.calendar_backend);
    assert_eq!(cfg.media_player, None);
    assert_eq!(cfg.hotkey, None);
}

#[test]
fn weather_fast_routes_extract_location() {
    let location = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) if c[0].name == "weather" => {
            Some(c[0].arguments["location"].as_str().unwrap().to_owned())
        }
        _ => None,
    };
    assert_eq!(
        location("whats the weather looking like").as_deref(),
        Some("")
    );
    assert_eq!(location("What's the weather today?").as_deref(), Some(""));
    assert_eq!(location("weather in Toronto").as_deref(), Some("Toronto"));
    assert_eq!(
        location("what's the weather like in New York today?").as_deref(),
        Some("New York")
    );
    assert_eq!(location("weatherproof jackets"), None);
}

/// Serves canned HTTP responses in order, one per connection.
async fn serve_canned(responses: Vec<(u16, &'static str)>) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        for (status, body) in responses {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 16 * 1024];
            let _ = sock.read(&mut buf).await;
            let reason = if status == 200 {
                "OK"
            } else {
                "Service Unavailable"
            };
            let resp = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });
    format!("http://127.0.0.1:{}/v1/chat/completions", addr.port())
}

#[tokio::test]
async fn backend_waits_while_model_loads() {
    use fern::{MessageRef, OpenAiCompatBackend, Role};
    use std::borrow::Cow;

    let loading = r#"{"error":{"message":"Loading model","code":503}}"#;
    let ok = r#"{"choices":[{"message":{"role":"assistant","content":"hey"}}]}"#;
    let endpoint = serve_canned(vec![(503, loading), (503, loading), (200, ok)]).await;
    let backend = OpenAiCompatBackend::new(
        BackendConfig::local("m")
            .with_endpoint(&endpoint)
            .with_loading_wait(Duration::from_secs(10)),
    )
    .unwrap();
    let msgs = [MessageRef {
        role: Role::User,
        content: Cow::Borrowed("hi"),
    }];
    assert_eq!(backend.complete(&msgs).await.unwrap(), "hey");

    // With waiting disabled, the 503 surfaces immediately.
    let endpoint = serve_canned(vec![(503, loading)]).await;
    let backend = OpenAiCompatBackend::new(
        BackendConfig::local("m")
            .with_endpoint(&endpoint)
            .with_loading_wait(Duration::ZERO),
    )
    .unwrap();
    assert!(matches!(
        backend.complete(&msgs).await,
        Err(FernError::ApiStatus { status: 503, .. })
    ));
}

#[test]
fn ddg_html_parser_skips_ads_and_decodes_links() {
    use fern::tools::web::{
        SearchBackend, decode_html_entities, format_search_results, parse_ddg_html,
    };

    let html = r##"
      <div class="result results_links result--ad"><a class="result__a" href="https://duckduckgo.com/y.js?ad_provider=x">Buy Stuff</a>
        <a class="result__snippet" href="#">An ad</a></div>
      <div class="result"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fthis-week-in-rust.org%2F&amp;rut=abc">This Week in <b>Rust</b></a>
        <a class="result__snippet" href="x">Get the latest <b>news</b> &amp; updates &#x27;weekly&#x27;</a></div>
      <div class="result"><a class="result__a" href="https://blog.rust-lang.org/">Rust Blog</a></div>
    "##;
    let results = parse_ddg_html(html, 5);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].title, "This Week in Rust");
    assert_eq!(results[0].url, "https://this-week-in-rust.org/");
    assert_eq!(results[0].snippet, "Get the latest news & updates 'weekly'");
    assert_eq!(results[1].url, "https://blog.rust-lang.org/");
    assert_eq!(results[1].snippet, "");
    assert_eq!(parse_ddg_html(html, 1).len(), 1);

    assert_eq!(
        decode_html_entities("a &lt;b&gt; &#39;c&#39; &bogus; &"),
        "a <b> 'c' &bogus; &"
    );
    let text = format_search_results("rust", Some("Rust: a language"), &results);
    assert!(text.starts_with("instant answer: Rust: a language\n1. This Week in Rust"));
    assert_eq!(
        format_search_results("zzz", None, &[]),
        "no web results found for 'zzz'"
    );

    assert_eq!(
        SearchBackend::parse("ddg", None),
        Some(SearchBackend::DuckDuckGo)
    );
    assert_eq!(
        SearchBackend::parse("searxng", Some("http://localhost:8888/")),
        Some(SearchBackend::SearXng {
            base_url: "http://localhost:8888".to_owned()
        })
    );
    assert_eq!(SearchBackend::parse("searxng", None), None);
    let cfg = FernConfig::from_toml_str("search_backend = \"searxng\"");
    assert_eq!(cfg.search_backend(), SearchBackend::DuckDuckGo);
}

#[test]
fn v2_intent_gate_blocks_unrelated_side_effects() {
    use fern::tools::needle::v2_intent_plausible;

    assert!(!v2_intent_plausible(
        "reminders",
        "who won the world series"
    ));
    assert!(!v2_intent_plausible(
        "file_search",
        "look up the population of canada"
    ));
    assert!(v2_intent_plausible("reminders", "remind me to call mom"));
    assert!(v2_intent_plausible("calendar", "what meetings do I have"));
    assert!(v2_intent_plausible("weather", "will it rain tomorrow"));
    assert!(v2_intent_plausible(
        "web_search",
        "who won the world series"
    ));
    assert!(v2_intent_plausible("my_custom_tool", "anything"));
}

#[test]
fn lookup_and_relative_volume_fast_routes() {
    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    assert_eq!(
        route("search the web for Rust news"),
        Some(("web_search".to_owned(), json!({ "query": "Rust news" })))
    );
    assert_eq!(
        route("google best pizza in NYC"),
        Some((
            "web_search".to_owned(),
            json!({ "query": "best pizza in NYC" })
        ))
    );
    assert_eq!(
        route("look up Ada Lovelace on Wikipedia"),
        Some(("wikipedia".to_owned(), json!({ "topic": "Ada Lovelace" })))
    );
    assert_eq!(
        route("what's in the news today?"),
        Some((
            "web_search".to_owned(),
            json!({ "query": "top news today" })
        ))
    );
    assert_eq!(
        route("turn it up"),
        Some(("volume".to_owned(), json!({ "action": "up" })))
    );
    assert_eq!(
        route("quieter"),
        Some(("volume".to_owned(), json!({ "action": "down" })))
    );
    // "find file" still goes to file search, not web search.
    assert_eq!(
        route("find file lease.pdf").map(|r| r.0).as_deref(),
        Some("file_search")
    );
}

#[test]
fn caldav_toolset_loads_when_configured_and_overrides_apple() {
    let tmp = std::env::temp_dir().join("fern_caldav_toolset_mem.json");
    let memory = MemoryStore::load(&tmp).unwrap();

    let unconfigured = FernConfig::from_toml_str("toolsets = [\"caldav\"]");
    let (tools, skipped) = fern::build_tools(&unconfigured, &memory, ".".into());
    assert!(tools.is_empty() && skipped.is_empty());

    let cfg = FernConfig::from_toml_str(
        r#"
        toolsets = ["apple", "caldav"]
        caldav_calendar_url = "https://dav.example.com/cal/personal/"
        caldav_username = "me"
        "#,
    );
    let (tools, _) = fern::build_tools(&cfg, &memory, ".".into());
    let calendars: Vec<_> = tools.iter().filter(|t| t.id() == "calendar").collect();
    assert_eq!(
        calendars.len(),
        1,
        "duplicate tool ids must be deduplicated"
    );
    assert!(
        calendars[0]
            .schema()
            .description()
            .to_lowercase()
            .contains("calendar")
            && !calendars[0]
                .schema()
                .description()
                .contains("Apple Calendar")
    );
    // No tasks URL: the Apple reminders tool (macOS) is kept, no CalDAV one added.
    assert_eq!(
        tools.iter().filter(|t| t.id() == "reminders").count(),
        usize::from(cfg!(fern_macos))
    );
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn context_provider_parsers_and_selection() {
    use fern::context::system::{
        build_providers, linux_battery, parse_netsh_ssid, parse_nmcli_ssid, parse_windows_battery,
    };

    assert_eq!(
        parse_nmcli_ssid("no:Other\nyes:Home\\:5G\n"),
        Some("Home:5G".to_owned())
    );
    assert_eq!(parse_nmcli_ssid("no:Other\n"), None);
    let netsh = "    Name                   : Wi-Fi\n    SSID                   : CoffeeShop\n    BSSID                  : aa:bb:cc:dd:ee:ff\n";
    assert_eq!(parse_netsh_ssid(netsh), Some("CoffeeShop".to_owned()));
    assert_eq!(parse_windows_battery("84 1"), "84%, discharging");
    assert_eq!(parse_windows_battery("100 2"), "100%, on ac power");
    assert_eq!(parse_windows_battery(""), "no battery (ac power)");

    let root = std::env::temp_dir().join(format!("fern_psu_{}", std::process::id()));
    std::fs::create_dir_all(root.join("AC")).unwrap();
    assert_eq!(linux_battery(&root), "no battery (ac power)");
    std::fs::create_dir_all(root.join("BAT0")).unwrap();
    std::fs::write(root.join("BAT0/capacity"), "73\n").unwrap();
    std::fs::write(root.join("BAT0/status"), "Charging\n").unwrap();
    assert_eq!(linux_battery(&root), "73%, charging");
    std::fs::remove_dir_all(&root).unwrap();

    let (providers, unknown) = build_providers(&["time".into(), "battery".into(), "bogus".into()]);
    assert_eq!(providers.len(), 2);
    assert_eq!(unknown, vec!["bogus".to_owned()]);

    let cfg = FernConfig::from_toml_str("context_providers = [\"time\"]\nclipboard_context = true");
    assert_eq!(cfg.effective_context_providers(), vec!["time", "clipboard"]);
    assert_eq!(
        FernConfig::default().effective_context_providers(),
        vec!["time", "battery", "network"]
    );
}

#[test]
fn timer_routes_understand_number_words() {
    let secs = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) if c[0].name == "timer" => c[0].arguments["seconds"].as_u64(),
        _ => None,
    };
    assert_eq!(secs("set a timer for ten minutes"), Some(600));
    assert_eq!(secs("set a timer for twenty-five minutes"), Some(1500));
    assert_eq!(secs("timer for an hour and 5 minutes"), Some(3900));
    assert_eq!(secs("set a timer for half an hour"), Some(1800));
    assert_eq!(secs("set a 10 minute timer"), Some(600));
    assert_eq!(secs("start a five minute timer for tea"), Some(300));
    assert_eq!(secs("set a timer for 90 seconds"), Some(90));
    assert_eq!(secs("set a timer"), None);
}

#[test]
fn v3_lexical_tool_ranking() {
    use fern::tools::needle::rank_tools_lexical;
    use std::sync::Arc;

    let tmp = std::env::temp_dir().join("fern_rank_mem.json");
    let memory = MemoryStore::load(&tmp).unwrap();
    let (tools, _) = fern::build_tools(&FernConfig::default(), &memory, ".".into());
    let tools: Vec<Arc<dyn Tool>> = tools;
    let top = |q: &str| {
        rank_tools_lexical(q, tools.iter())
            .first()
            .map(|(id, _)| id.clone())
    };
    assert_eq!(top("set a timer for ten minutes").as_deref(), Some("timer"));
    assert_eq!(top("will it rain tomorrow").as_deref(), Some("weather"));
    assert_eq!(top("turn the volume down a bit").as_deref(), Some("volume"));
    assert!(rank_tools_lexical("tell me a joke", tools.iter()).is_empty());
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn calendar_notes_weather_and_smalltalk_routes() {
    use fern::tools::needle::is_trivial_query;
    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    assert_eq!(
        route("what meetings do I have tomorrow"),
        Some(("calendar".to_owned(), json!({ "action": "tomorrow" })))
    );
    assert_eq!(
        route("do I have any meetings today?"),
        Some(("calendar".to_owned(), json!({ "action": "today" })))
    );
    assert_eq!(
        route("am I free tomorrow"),
        Some(("calendar".to_owned(), json!({ "action": "tomorrow" })))
    );
    assert_eq!(
        route("what's on my schedule this week"),
        Some((
            "calendar".to_owned(),
            json!({ "action": "upcoming", "days": 7 })
        ))
    );
    assert_eq!(
        route("schedule a meeting with Sam tomorrow at 3pm"),
        Some((
            "calendar".to_owned(),
            json!({ "action": "create", "title": "meeting with Sam", "start": "tomorrow at 3pm" })
        ))
    );
    assert_eq!(
        route("schedule for tomorrow"),
        Some(("calendar".to_owned(), json!({ "action": "tomorrow" })))
    );
    assert_eq!(route("what's free software"), None);

    assert_eq!(
        route("make a note that the wifi password is hunter2"),
        Some((
            "notes".to_owned(),
            json!({ "title": "the wifi password is hunter2", "body": "the wifi password is hunter2" })
        ))
    );
    assert_eq!(
        route("is it going to be cold this weekend")
            .map(|r| r.0)
            .as_deref(),
        Some("weather")
    );
    assert_eq!(
        route("do I need an umbrella today?")
            .map(|r| r.0)
            .as_deref(),
        Some("weather")
    );
    assert!(is_trivial_query("How are you doing today?"));
}

#[test]
fn create_routes_parse_dates_before_routing() {
    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    assert_eq!(
        route("remind me tomorrow morning to water the plants"),
        Some((
            "reminders".to_owned(),
            json!({ "action": "create", "title": "water the plants", "due": "tomorrow morning" })
        ))
    );
    assert_eq!(
        route("add Dentist appointment to my calendar friday at 2pm"),
        Some((
            "calendar".to_owned(),
            json!({ "action": "create", "title": "Dentist appointment", "start": "friday at 2pm" })
        ))
    );
    assert_eq!(
        route("schedule standup with Priya on monday at 9am"),
        Some((
            "calendar".to_owned(),
            json!({ "action": "create", "title": "standup with Priya", "start": "monday at 9am" })
        ))
    );
    // Unparseable dates fall through to Needle/LLM instead of guessing.
    assert_eq!(route("schedule a chat with the team sometime soon"), None);
    assert_eq!(route("remind me about the thing to do"), None);
}

#[test]
fn unit_and_conversion_math_routes_to_calculator() {
    use fern::tools::calculator::tidy_number;
    let expr = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) if c[0].name == "calculator" => {
            c[0].arguments["expression"].as_str().map(str::to_owned)
        }
        _ => None,
    };
    assert_eq!(expr("12cm+34m").as_deref(), Some("12cm+34m"));
    assert_eq!(
        expr("whats 25m + 10cm * 2342").as_deref(),
        Some("25m + 10cm * 2342")
    );
    assert_eq!(
        expr("what's 5 km in miles?").as_deref(),
        Some("5 km in miles")
    );
    assert_eq!(
        expr("convert 100 usd to eur").as_deref(),
        Some("100 usd to eur")
    );
    assert_eq!(expr("what is 15% of 84").as_deref(), Some("15% of 84"));
    assert_eq!(expr("what is love"), None);
    assert_eq!(expr("i have 3 apples in my bag"), None);
    assert_eq!(expr("10 minutes"), None);

    assert_eq!(tidy_number("259.20000000000005 m"), "259.2 m");
    assert_eq!(tidy_number("3.1068559611866697 mi"), "3.106856 mi");
    assert_eq!(tidy_number("86.28 EUR"), "86.28 EUR");
    assert_eq!(tidy_number("3412 cm"), "3412 cm");
    assert_eq!(tidy_number("-0.5"), "-0.5");
}

#[tokio::test]
async fn unreachable_backend_has_actionable_error() {
    use fern::{MessageRef, OpenAiCompatBackend, Role};
    use std::borrow::Cow;

    // Bind then drop a listener so the port is (almost certainly) closed.
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let endpoint = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let backend =
        OpenAiCompatBackend::new(BackendConfig::local("m").with_endpoint(&endpoint)).unwrap();
    let msgs = [MessageRef {
        role: Role::User,
        content: Cow::Borrowed("hi"),
    }];
    let err = backend.complete(&msgs).await.unwrap_err();
    assert!(matches!(err, FernError::BackendUnreachable(_)), "{err:?}");
    assert!(err.to_string().contains("is llama-server running"));
}

#[test]
fn read_only_calls_skip_confidence_but_side_effects_do_not() {
    use fern::tools::needle::is_read_only_call;
    let call = |name: &str, args: serde_json::Value| ToolCall {
        name: name.to_owned(),
        arguments: args,
    };
    assert!(is_read_only_call(&call(
        "weather",
        json!({ "location": "" })
    )));
    assert!(is_read_only_call(&call(
        "calendar",
        json!({ "action": "tomorrow" })
    )));
    assert!(is_read_only_call(&call(
        "media_control",
        json!({ "action": "current" })
    )));
    assert!(!is_read_only_call(&call(
        "calendar",
        json!({ "action": "create" })
    )));
    assert!(!is_read_only_call(&call(
        "reminders",
        json!({ "action": "delete" })
    )));
    assert!(!is_read_only_call(&call(
        "media_control",
        json!({ "action": "play_pause" })
    )));
    assert!(!is_read_only_call(&call(
        "shell",
        json!({ "command": "ls" })
    )));
    assert!(!is_read_only_call(&call("my_custom_tool", json!({}))));
}

#[tokio::test]
async fn conversational_replies_phrase_instant_answers_with_fallback() {
    let make = |conversational: bool, backend: &Arc<MockBackend>| {
        let mut model = Model::with_components(
            Arc::clone(backend) as Arc<dyn LlmBackend>,
            "sys",
            Needle::without_engine(),
        )
        .with_conversational_replies(conversational)
        // The calculator is exempt by default; opt every tool in for this test.
        .with_conversational_tools(vec!["all".into()]);
        model.register_tool(CalculatorTool::new().with_direct_response(true));
        model
    };

    // On: the calculator result goes to the LLM as tool context.
    let backend = Arc::new(MockBackend::new("that's 3412 cm"));
    let mut model = make(true, &backend);
    assert_eq!(model.prompt("12cm+34m").await.unwrap(), "that's 3412 cm");
    let calls = backend.captured_calls();
    assert_eq!(calls.len(), 1);
    let user = &calls[0].last().unwrap().content;
    assert!(
        user.contains("[tool results]") && user.contains("3412 cm"),
        "{user}"
    );
    assert!(model.stats().last_turn.as_ref().unwrap().used_llm);

    // LLM failure: the instant answer is still returned.
    backend.set_fail_next(true);
    assert_eq!(model.prompt("12cm+34m").await.unwrap(), "3412 cm");
    assert!(!model.stats().last_turn.as_ref().unwrap().used_llm);

    // Off: raw instant answer, no LLM call.
    let backend = Arc::new(MockBackend::new("unused"));
    let mut model = make(false, &backend);
    assert_eq!(model.prompt("12cm+34m").await.unwrap(), "3412 cm");
    assert!(backend.captured_calls().is_empty());
    assert!(FernConfig::default().conversational_replies);
}

#[test]
fn config_set_saves_and_preserves_other_lines() {
    let dir = std::env::temp_dir().join(format!("fern_cfg_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("fern.toml");
    std::fs::write(
        &path,
        "# my settings\nmodel = \"old\"\ntts_enabled = true\n",
    )
    .unwrap();

    let mut cfg = FernConfig::from_toml_str(&std::fs::read_to_string(&path).unwrap());
    cfg.set_and_save(&path, "model", "ggml-org/gemma-4-E2B-it-GGUF:Q4_0")
        .unwrap();
    cfg.set_and_save(&path, "conversational_replies", "false")
        .unwrap();
    cfg.set_and_save(&path, "toolsets", "[\"core\", \"web\"]")
        .unwrap();
    assert!(cfg.set_and_save(&path, "bogus_key", "1").is_err());

    let saved = std::fs::read_to_string(&path).unwrap();
    assert_eq!(
        saved,
        "# my settings\nmodel = \"ggml-org/gemma-4-E2B-it-GGUF:Q4_0\"\ntts_enabled = true\nconversational_replies = false\ntoolsets = [\"core\", \"web\"]\n"
    );
    let reloaded = FernConfig::from_toml_str(&saved);
    assert_eq!(reloaded.model, "ggml-org/gemma-4-E2B-it-GGUF:Q4_0");
    assert!(!reloaded.conversational_replies && !cfg.conversational_replies);
    assert_eq!(reloaded.toolsets, vec!["core", "web"]);
    let shown = cfg.display_entries();
    assert!(shown.iter().any(|(k, v)| *k == "api_key" && v == "(unset)"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn memory_and_config_commands_parse_and_apply() {
    use fern::cli::apply_command;

    assert_eq!(
        parse_slash_command("/memory"),
        Some(SlashCommand::MemoryList)
    );
    assert_eq!(
        parse_slash_command("/memory set city Springfield, OH"),
        Some(SlashCommand::MemorySet {
            key: "city".into(),
            value: "Springfield, OH".into()
        })
    );
    assert_eq!(
        parse_slash_command("/memory delete city"),
        Some(SlashCommand::Forget { key: "city".into() })
    );
    assert_eq!(parse_slash_command("/config"), Some(SlashCommand::Config));
    assert_eq!(
        parse_slash_command("/config set tts_enabled true"),
        Some(SlashCommand::ConfigSet {
            key: "tts_enabled".into(),
            value: "true".into()
        })
    );
    assert!(matches!(
        parse_slash_command("/memory set onlykey"),
        Some(SlashCommand::Unknown(_))
    ));

    let tmp = std::env::temp_dir().join(format!("fern_memcmd_{}.json", std::process::id()));
    let memory = MemoryStore::load(&tmp).unwrap();
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        backend as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    let mut config = FernConfig::default();
    let mut run = |cmd: SlashCommand| {
        apply_command(&mut model, &memory, &mut config, &cmd)
            .unwrap()
            .unwrap()
            .join("\n")
    };

    assert!(run(SlashCommand::MemoryList).contains("no memories saved"));
    run(SlashCommand::MemorySet {
        key: "city".into(),
        value: "Springfield".into(),
    });
    run(SlashCommand::MemorySet {
        key: "city".into(),
        value: "Springfield, OH".into(),
    });
    let listed = run(SlashCommand::MemoryList);
    assert!(
        listed.contains("city") && listed.contains("normal") && listed.contains("Springfield, OH"),
        "{listed}"
    );
    run(SlashCommand::Forget { key: "city".into() });
    assert!(run(SlashCommand::MemoryList).contains("no memories saved"));
    assert!(run(SlashCommand::Config).contains("conversational_replies"));
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn schedule_questions_and_follow_ups_route_to_the_calendar() {
    use fern::tools::follow_up_route;
    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    let week = json!({ "action": "upcoming", "days": 7 });
    assert_eq!(
        route("anything this week?"),
        Some(("calendar".to_owned(), week.clone()))
    );
    assert_eq!(
        route("what do I have tomorrow"),
        Some(("calendar".to_owned(), json!({ "action": "tomorrow" })))
    );
    assert_eq!(
        route("what's going on this weekend"),
        Some(("calendar".to_owned(), week.clone()))
    );
    assert_eq!(route("what's going on in the news today"), None);
    assert_eq!(route("anything else"), None);

    let follow = |q: &str, prev: &str| follow_up_route(q, prev).map(|c| (c.name, c.arguments));
    assert_eq!(
        follow("anything else this week", "calendar"),
        Some(("calendar".into(), week.clone()))
    );
    assert_eq!(
        follow("what about tomorrow?", "calendar"),
        Some(("calendar".into(), json!({ "action": "tomorrow" })))
    );
    assert_eq!(
        follow("and next week", "calendar"),
        Some((
            "calendar".into(),
            json!({ "action": "upcoming", "days": 14 })
        ))
    );
    assert_eq!(
        follow("anything else?", "calendar"),
        Some(("calendar".into(), week))
    );
    assert_eq!(
        follow("what about in Boston?", "weather"),
        Some(("weather".into(), json!({ "location": "Boston" })))
    );
    assert_eq!(
        follow("anything else", "reminders"),
        Some(("reminders".into(), json!({ "action": "list" })))
    );
    assert_eq!(follow("tell me a joke", "calendar"), None);
    assert_eq!(follow("anything else this week", "calculator"), None);
}

#[tokio::test]
async fn follow_up_reuses_the_previous_turns_tool() {
    let seen = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
    let seen_tool = Arc::clone(&seen);
    let calendar = FnTool::new(
        "calendar",
        ToolSchema::new(
            "calendar",
            "Check your schedule",
            json!({ "type": "object" }),
        ),
        move |args: serde_json::Value| {
            seen_tool.lock().unwrap().push(args.clone());
            Ok(ToolOutput::Direct(format!("events: {}", args["action"])))
        },
    );
    let backend = Arc::new(MockBackend::new("you have dinner thursday"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_conversational_replies(true);
    model.register_tool(calendar);

    model.prompt("what's on my calendar today").await.unwrap();
    model.prompt("anything else this week").await.unwrap();
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2, "{seen:?}");
    assert_eq!(seen[1], json!({ "action": "upcoming", "days": 7 }));
    // The LLM answered from the calendar data, not from nothing.
    let last_call = backend.captured_calls().pop().unwrap();
    assert!(
        last_call
            .last()
            .unwrap()
            .content
            .contains("events: \"upcoming\"")
    );
}

#[tokio::test]
async fn context_is_only_sent_when_relevant() {
    let battery = Dynamic::new("battery", || "12%, discharging".to_owned())
        .with_keywords(["battery", "charge", "charging"]);
    let app = Dynamic::new("active_app", || "Safari".to_owned()).with_keywords(["app"]);
    let time = Dynamic::new("time", || "noon".to_owned());
    assert!(!battery.is_relevant("hey whats up"));
    assert!(battery.is_relevant("how's my Battery?"));
    assert!(battery.is_relevant("am I charging"));
    assert!(!app.is_relevant("what happened today"));
    assert!(app.is_relevant("which app is open"));
    assert!(time.is_relevant("anything"));

    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    model.add_dynamic(time);
    model.add_dynamic(battery);
    model.prompt("tell me something fun").await.unwrap();
    model.prompt("is my battery ok").await.unwrap();
    let calls = backend.captured_calls();
    let first = &calls[0].last().unwrap().content;
    let second = &calls[1].last().unwrap().content;
    assert!(
        first.contains("time: noon") && !first.contains("battery"),
        "{first}"
    );
    assert!(second.contains("battery: 12%"), "{second}");
}

#[test]
fn emoji_policy_and_stripping() {
    use fern::{
        EmojiPolicy,
        model::style::{EmojiStripper, strip_emoji},
    };

    assert_eq!(strip_emoji("sounds fun 🎉 enjoy ✨"), "sounds fun enjoy");
    assert_eq!(strip_emoji("👋 hey there"), "hey there");
    assert_eq!(strip_emoji("51°f → nice ☀️"), "51°f → nice");
    assert_eq!(strip_emoji("👍🏽 done"), "done");

    // Streaming: emoji split across chunks and the spaces they leave behind.
    let mut s = EmojiStripper::new();
    let out: String = ["nice ", "🎉", " see you ", "😊", " soon"]
        .iter()
        .map(|c| s.push(c))
        .collect();
    assert_eq!(out, "nice see you soon");

    assert!(EmojiPolicy::Mirror.strips_for("hey"));
    assert!(!EmojiPolicy::Mirror.strips_for("hey 😄"));
    assert!(EmojiPolicy::Never.strips_for("hey 😄"));
    assert!(!EmojiPolicy::Allow.strips_for("hey"));
    assert_eq!(EmojiPolicy::parse("never"), Some(EmojiPolicy::Never));
    assert_eq!(FernConfig::default().emoji, EmojiPolicy::Mirror);
}

#[tokio::test]
async fn replies_lose_emoji_unless_the_user_used_one() {
    let backend = Arc::new(MockBackend::new("have fun tonight 🎉"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    assert_eq!(
        model.prompt("going out later").await.unwrap(),
        "have fun tonight"
    );
    let mut streamed = String::new();
    let answer = model
        .prompt_stream("going out later", |d| streamed.push_str(d))
        .await
        .unwrap();
    assert_eq!(
        (answer.as_str(), streamed.as_str()),
        ("have fun tonight", "have fun tonight")
    );
    assert_eq!(
        model.prompt("going out later 🥳").await.unwrap(),
        "have fun tonight 🎉"
    );
}

#[test]
fn settings_registry_matches_the_config() {
    use fern::settings::{SETTINGS, SettingKind, find, validate};

    let cfg = FernConfig::default();
    for spec in SETTINGS {
        // Every registered key loads from TOML and reads back.
        let mut probe = cfg.clone();
        let sample = match spec.kind {
            SettingKind::Bool => "true".to_owned(),
            SettingKind::Choice(options) => options[options.len() - 1].to_owned(),
            SettingKind::Number => "3".to_owned(),
            SettingKind::List => "core, web".to_owned(),
            SettingKind::Text | SettingKind::Secret => "x".to_owned(),
        };
        assert!(
            probe.apply_pair(spec.key, &sample),
            "apply_pair rejects {}",
            spec.key
        );
        assert!(
            cfg.raw_value(spec.key).is_some(),
            "raw_value missing {}",
            spec.key
        );
        assert!(
            validate(spec, &sample).is_ok(),
            "{} rejects {sample}",
            spec.key
        );
    }
    // Secrets are never displayed.
    let mut secret = cfg.clone();
    secret.apply_pair("caldav_password", "hunter2");
    assert_eq!(secret.display_value("caldav_password"), "(set)");
    assert_eq!(secret.raw_value("caldav_password").as_deref(), Some(""));

    // Bad values are rejected before anything is written.
    let emoji = find("emoji").unwrap();
    assert!(validate(emoji, "maybe").is_err());
    assert!(validate(find("tts_enabled").unwrap(), "yes").is_err());
    assert!(validate(find("max_tokens").unwrap(), "lots").is_err());
    let path = std::env::temp_dir().join(format!("fern_cfg_validate_{}.toml", std::process::id()));
    let mut cfg2 = cfg.clone();
    assert!(cfg2.set_and_save(&path, "emoji", "maybe").is_err());
    assert!(!path.exists(), "nothing is written for invalid values");

    let schema = fern::settings::json_schema();
    assert_eq!(
        schema["properties"].as_object().unwrap().len(),
        SETTINGS.len()
    );
}

#[tokio::test]
async fn exact_results_stay_verbatim_by_default() {
    let backend = Arc::new(MockBackend::new("12cm plus 34m is 352cm"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_conversational_replies(true);
    model.register_tool(CalculatorTool::new().with_direct_response(true));
    // Math isn't in the default conversational tools: exact answer, no LLM call.
    assert_eq!(model.prompt("12cm+34m").await.unwrap(), "3412 cm");
    assert!(backend.captured_calls().is_empty());
    assert!(
        !FernConfig::default()
            .conversational_tools
            .contains(&"calculator".to_owned())
    );
    assert!(
        FernConfig::default()
            .conversational_tools
            .contains(&"calendar".to_owned())
    );
    let cfg = FernConfig::from_toml_str("conversational_tools = [\"calculator\", \"timer\"]");
    assert_eq!(cfg.conversational_tools, vec!["calculator", "timer"]);
}

#[test]
fn politeness_and_media_phrasings_route_instantly() {
    use fern::tools::fast_router::strip_politeness;
    assert_eq!(
        strip_politeness("hey fern, can you skip this song please?"),
        "skip this song"
    );
    assert_eq!(
        strip_politeness("Could you turn it down a bit for me"),
        "turn it down a bit"
    );
    assert_eq!(strip_politeness("please"), "please");
    assert_eq!(strip_politeness("what's the weather"), "what's the weather");

    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => {
            Some((c[0].name.clone(), c[0].arguments["action"].clone()))
        }
        _ => None,
    };
    for (q, tool, action) in [
        ("skip this song", "media_control", "next"),
        ("can you skip this song please", "media_control", "next"),
        ("next one", "media_control", "next"),
        ("pause the music", "media_control", "pause"),
        ("what song is this?", "media_control", "current"),
        ("turn it down a bit", "volume", "down"),
        ("it's too loud", "volume", "down"),
        ("fern, set a timer for ten minutes", "timer", "set"),
    ] {
        assert_eq!(route(q), Some((tool.to_owned(), json!(action))), "{q}");
    }
}

#[tokio::test]
async fn needle_bound_turns_prefill_the_llm_cache_with_a_matching_prefix() {
    let backend = Arc::new(MockBackend::new("sure"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    model.add_dynamic(Dynamic::new("time", || "noon".to_owned()));

    // Fast-routed: no prefill (instant answers stay zero-LLM).
    model.register_tool(CalculatorTool::new().with_direct_response(true));
    model.prompt("2 + 2").await.unwrap();
    assert!(backend.prefills.lock().unwrap().is_empty());

    // Headed for Needle: prefill system + history + the user's words.
    model.prompt("tell me something interesting").await.unwrap();
    let prefills = backend.prefills.lock().unwrap().clone();
    assert_eq!(prefills.len(), 1);
    let pre = &prefills[0];
    assert_eq!(pre.last().unwrap().content, "tell me something interesting");
    // The real request starts with exactly the prefilled messages' text.
    let real = backend.captured_calls().pop().unwrap();
    assert_eq!(pre.len(), real.len());
    for (p, r) in pre.iter().zip(&real) {
        assert!(
            r.content.starts_with(&p.content),
            "{:?} vs {:?}",
            p.content,
            r.content
        );
    }
}

#[test]
fn audit_gaps_route_instantly() {
    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::InstantReply(_)) => Some(("instant".to_owned(), json!(null))),
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        None => None,
    };
    let tool = |q: &str| route(q).map(|r| r.0);
    for (q, want) in [
        ("what's the date today", "instant"),
        ("what's 12 times 37", "calculator"),
        ("how many ounces in a pound", "calculator"),
        ("square root of 144", "calculator"),
        ("timer 5 min", "timer"),
        ("cancel my timer", "timer"),
        ("set an alarm for 7am", "reminders"),
        ("how hot is it outside", "weather"),
        ("what reminders do i have", "reminders"),
        ("any reminders", "reminders"),
        ("what's on my to do list", "reminders"),
        ("add eggs to my reminders", "reminders"),
        ("mark buy milk as done", "reminders"),
        ("delete the reminder about milk", "reminders"),
        ("remember that my favorite color is green", "memory"),
        ("what do you know about me", "memory"),
        ("forget my favorite color", "memory"),
        ("resume the music", "media_control"),
        ("turn the volume down a little", "volume"),
        ("close chrome", "app_control"),
        ("where is my resume", "file_search"),
        ("read the error on my screen", "screen_ocr"),
        ("who was ada lovelace", "wikipedia"),
        ("who won the world series", "web_search"),
    ] {
        assert_eq!(tool(q).as_deref(), Some(want), "{q}");
    }
    assert_eq!(
        route("remember that my favorite color is green").unwrap().1,
        json!({ "action": "save", "key": "favorite_color", "value": "green" })
    );
    assert_eq!(
        route("add eggs to my reminders").unwrap().1,
        json!({ "action": "create", "title": "eggs" })
    );
    assert_eq!(
        route("cancel my timer").unwrap().1,
        json!({ "action": "cancel" })
    );
    // Still not a schedule/tool question.
    assert_eq!(tool("who is this"), None);
    assert_eq!(tool("tell me a joke"), None);
}

#[tokio::test]
async fn timer_cancel_without_id_and_fuzzy_forget() {
    let timer = TimerTool::new().with_os_notifications(false);
    assert_eq!(
        timer
            .execute(json!({ "action": "cancel" }))
            .await
            .unwrap()
            .as_str(),
        "no active timers"
    );
    timer
        .execute(json!({ "action": "set", "seconds": 600, "label": "pasta" }))
        .await
        .unwrap();
    let out = timer.execute(json!({ "action": "cancel" })).await.unwrap();
    assert!(out.as_str().contains("pasta"), "{}", out.as_str());
    assert_eq!(timer.active_count(), 0);

    let tmp = std::env::temp_dir().join(format!("fern_forget_{}.json", std::process::id()));
    let store = MemoryStore::load(&tmp).unwrap();
    store.set("favorite_color", "green").unwrap();
    let tool = MemoryTool::new(store.clone());
    let out = tool
        .execute(json!({ "action": "delete", "key": "favorite color" }))
        .await
        .unwrap();
    assert_eq!(out.as_str(), "forgot favorite color");
    assert!(store.get("favorite_color").is_none());
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn read_only_tool_results_are_cached_and_invalidated() {
    let weather_runs = Arc::new(AtomicUsize::new(0));
    let w = Arc::clone(&weather_runs);
    let weather = FnTool::new(
        "weather",
        ToolSchema::new("weather", "Weather", json!({ "type": "object" })),
        move |_args: serde_json::Value| {
            let n = w.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(ToolOutput::Context(format!("sunny #{n}")))
        },
    );
    let cal_runs = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&cal_runs);
    let calendar = FnTool::new(
        "calendar",
        ToolSchema::new("calendar", "Calendar", json!({ "type": "object" })),
        move |args: serde_json::Value| {
            c.fetch_add(1, Ordering::SeqCst);
            if args["action"] == "explode" {
                return Err("boom".to_owned());
            }
            Ok(ToolOutput::Direct(format!("ok {}", args["action"])))
        },
    );
    let mut needle = Needle::without_engine();
    needle.register_tool(weather);
    needle.register_tool(calendar);
    let call = |name: &str, args: serde_json::Value| ToolCall {
        name: name.to_owned(),
        arguments: args,
    };

    let first = needle
        .execute_calls(vec![call("weather", json!({ "location": "nyc" }))])
        .await
        .unwrap();
    let again = needle
        .execute_calls(vec![call("weather", json!({ "location": "nyc" }))])
        .await
        .unwrap();
    assert_eq!(first[0].output.as_str(), again[0].output.as_str());
    assert_eq!(
        weather_runs.load(Ordering::SeqCst),
        1,
        "second ask is served from cache"
    );
    needle
        .execute_calls(vec![call("weather", json!({ "location": "boston" }))])
        .await
        .unwrap();
    assert_eq!(
        weather_runs.load(Ordering::SeqCst),
        2,
        "different arguments miss"
    );

    // Listing is cached until a change goes through the calendar tool.
    let today = || call("calendar", json!({ "action": "today" }));
    needle.execute_calls(vec![today()]).await.unwrap();
    needle.execute_calls(vec![today()]).await.unwrap();
    assert_eq!(cal_runs.load(Ordering::SeqCst), 1);
    needle
        .execute_calls(vec![call("calendar", json!({ "action": "create" }))])
        .await
        .unwrap();
    needle.execute_calls(vec![today()]).await.unwrap();
    assert_eq!(
        cal_runs.load(Ordering::SeqCst),
        3,
        "create clears the calendar cache"
    );
    // Errors aren't cached.
    let before = cal_runs.load(Ordering::SeqCst);
    needle
        .execute_calls(vec![call("calendar", json!({ "action": "explode" }))])
        .await
        .unwrap();
    needle
        .execute_calls(vec![call("calendar", json!({ "action": "explode" }))])
        .await
        .unwrap();
    assert_eq!(cal_runs.load(Ordering::SeqCst), before + 2);

    assert!(FernConfig::default().tool_result_cache);
}

#[test]
fn needle_calls_are_validated_by_their_arguments() {
    use fern::tools::needle::validate_call;
    let call = |name: &str, args: serde_json::Value| ToolCall {
        name: name.to_owned(),
        arguments: args,
    };
    // Correct calls the confidence head scored low (0.03-0.41) are accepted.
    assert_eq!(
        validate_call(
            &call(
                "reminders",
                json!({ "action": "create", "title": "dentist", "due": "next tuesday at 3pm" })
            ),
            "could you put a reminder in for the dentist next tuesday at 3pm"
        ),
        Some(true)
    );
    assert_eq!(
        validate_call(
            &call(
                "app_control",
                json!({ "action": "open", "app": "visual studio code" })
            ),
            "fire up visual studio code"
        ),
        Some(true)
    );
    assert_eq!(
        validate_call(
            &call("media_control", json!({ "action": "pause" })),
            "hit pause on whatever's playing"
        ),
        Some(true)
    );
    // Bad calls are rejected: missing title, invented title, unparseable date,
    // and "display" is not a request to play music.
    assert_eq!(
        validate_call(
            &call(
                "calendar",
                json!({ "action": "create", "calendar": "dentist", "start": "14:00" })
            ),
            "add dentist appointment to my calendar friday at 2pm"
        ),
        Some(false)
    );
    assert_eq!(
        validate_call(
            &call(
                "reminders",
                json!({ "action": "create", "title": "World Series" })
            ),
            "who won the world series reminder"
        ),
        Some(true),
        "grounded titles pass"
    );
    assert_eq!(
        validate_call(
            &call(
                "reminders",
                json!({ "action": "create", "title": "buy flowers" })
            ),
            "remind me about it"
        ),
        Some(false)
    );
    assert_eq!(
        validate_call(
            &call(
                "calendar",
                json!({ "action": "create", "title": "lunch", "start": "whenever" })
            ),
            "add lunch to my calendar"
        ),
        Some(false)
    );
    assert_eq!(
        validate_call(
            &call("media_control", json!({ "action": "play_pause" })),
            "what was that last error on the display"
        ),
        Some(false)
    );
    assert_eq!(
        validate_call(&call("my_custom_tool", json!({})), "anything"),
        None
    );
}

#[test]
fn paraphrases_route_instantly() {
    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    let tool = |q: &str| route(q).map(|r| r.0);
    assert_eq!(
        route("bump the volume to 65").unwrap().1,
        json!({ "action": "set", "level": 65 })
    );
    assert_eq!(
        route("i want a timer of seven and a half minutes")
            .unwrap()
            .1["seconds"],
        json!(450)
    );
    assert_eq!(
        route("is there any rain coming in portland").unwrap().1,
        json!({ "location": "portland" })
    );
    assert_eq!(
        route("store that my wifi password is hunter2").unwrap().1["value"],
        json!("hunter2")
    );
    for (q, want) in [
        ("what was that last error on the display", "screen_ocr"),
        (
            "look into the history of the roman empire online",
            "web_search",
        ),
        ("how much time is left on my timer", "timer"),
        ("play next track on spotify", "media_control"),
        ("find my lease pdf", "file_search"),
        ("search my files for taxes", "file_search"),
        ("git status", "git_status"),
        ("what branch am i on", "git_status"),
    ] {
        assert_eq!(tool(q).as_deref(), Some(want), "{q}");
    }
}

#[test]
fn calendar_adds_route_with_a_named_calendar_in_any_order() {
    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    for q in [
        "add piano practice at 8 pm tomorrow to my work cal",
        "add piano practice tomorrow at 8pm to my work calendar",
        "put piano practice on my work calendar tomorrow at 8pm",
    ] {
        let (tool, args) = route(q).unwrap_or_else(|| panic!("no route for {q:?}"));
        assert_eq!(tool, "calendar", "{q}");
        assert_eq!(args["action"], "create", "{q}");
        assert_eq!(args["title"], "piano practice", "{q}");
        assert_eq!(args["calendar"], "work", "{q}");
        assert!(
            fern::tools::productivity::parse_datetime_input(args["start"].as_str().unwrap())
                .is_ok(),
            "{q}: {args}"
        );
    }
    let (_, args) = route("add dentist to my calendar friday at 2pm").unwrap();
    assert!(args.get("calendar").is_none(), "{args}");
}

#[tokio::test]
async fn retries_reroute_the_last_request_and_unrun_actions_are_flagged() {
    use fern::model::engine::is_retry_request;
    for q in [
        "try again",
        "it isn't added",
        "It’s not added.",
        "nope, it didn't work",
    ] {
        assert!(is_retry_request(q), "{q}");
    }
    assert!(!is_retry_request("try again tomorrow to call mom"));

    let backend = Arc::new(MockBackend::new("i couldn't add that."));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    // An action request that no tool handled: the LLM is told nothing ran.
    model
        .prompt("add piano practice to my band thing")
        .await
        .unwrap();
    let calls = backend.captured_calls();
    let user = &calls.last().unwrap().last().unwrap().content;
    assert!(user.contains("[nothing was added"), "{user}");

    // Small talk isn't flagged.
    model.prompt("how's it going").await.unwrap();
    let calls = backend.captured_calls();
    assert!(
        !calls
            .last()
            .unwrap()
            .last()
            .unwrap()
            .content
            .contains("[nothing was added")
    );

    // "try again" after a turn where nothing ran re-routes the earlier request.
    model.prompt("12 * 3").await.unwrap(); // no calculator yet: nothing runs
    model.register_tool(CalculatorTool::new().with_direct_response(true));
    assert_eq!(model.prompt("try again").await.unwrap(), "36");
    // A turn where a tool ran is never repeated.
    let before = backend.captured_calls().len();
    model.prompt("it didn't work").await.unwrap();
    let calls = backend.captured_calls();
    assert_eq!(calls.len(), before + 1, "went to the LLM, not the tool");
}

/// A stand-in calendar that records the calls it gets (no real calendar touched).
fn recording_calendar(seen: Arc<Mutex<Vec<Value>>>) -> impl Tool {
    FnTool::new(
        "calendar",
        ToolSchema::new(
            "calendar",
            "Check the schedule or create, move, or delete calendar events.",
            json!({
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["today", "day", "create", "move", "delete"] },
                    "title": { "type": "string" },
                    "start": { "type": "string" },
                    "calendar": { "type": "string" }
                },
                "required": ["action"]
            }),
        ),
        move |args| {
            seen.lock().unwrap().push(args.clone());
            Ok(ToolOutput::Direct(format!(
                "added '{}' on Work, Mon Dec 14, 6:00-7:00 PM",
                args["title"].as_str().unwrap_or("")
            )))
        },
    )
}

#[tokio::test]
async fn the_llm_can_call_tools_across_turns_with_checked_arguments() {
    let backend = Arc::new(MockBackend::new("what time, and what should it be called?"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    let seen = Arc::new(Mutex::new(Vec::new()));
    model.register_tool(recording_calendar(Arc::clone(&seen)));

    // Turn 1: nothing to call yet; the LLM asks for details.
    model
        .prompt("can you add a calendar event for me")
        .await
        .unwrap();
    assert!(seen.lock().unwrap().is_empty());

    // Turn 2: the answer to its question; the LLM calls the calendar.
    *backend.tool_calls.lock().unwrap() = vec![ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "create", "title": "piano practice", "start": "tomorrow at 6pm" }),
    }];
    let reply = model
        .prompt("piano practice at 6 pm tomorrow. add it to my work calendar")
        .await
        .unwrap();
    let calls = seen.lock().unwrap().clone();
    assert_eq!(calls.len(), 1, "{calls:?}");
    // The calendar the user named is filled in even though the LLM left it out.
    assert_eq!(calls[0]["calendar"], "work");
    assert!(reply.starts_with("added 'piano practice'"), "{reply}");
    let offers = backend.tool_offers.lock().unwrap().clone();
    assert!(
        offers.iter().all(|o| o.contains(&"calendar".to_owned())),
        "{offers:?}"
    );
}

#[tokio::test]
async fn invented_calls_are_rejected_and_false_claims_are_corrected() {
    let backend = Arc::new(MockBackend::new("done! i've added it to your calendar."));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    let seen = Arc::new(Mutex::new(Vec::new()));
    model.register_tool(recording_calendar(Arc::clone(&seen)));
    // The LLM invents a title the user never said: the call is dropped...
    *backend.tool_calls.lock().unwrap() = vec![ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "create", "title": "dinner with sam", "start": "friday at 7pm" }),
    }];
    let reply = model
        .prompt("can you add something to my calendar")
        .await
        .unwrap();
    assert!(seen.lock().unwrap().is_empty());
    // ...and its claim that it worked is corrected.
    assert!(
        reply.ends_with("(heads up: i didn't actually change anything.)"),
        "{reply}"
    );

    use fern::model::engine::{claims_change, is_undo_request};
    assert!(claims_change("Added piano practice for tomorrow at 6 pm."));
    assert!(claims_change("it is added now. check your calendar."));
    assert!(!claims_change("what time should i add it?"));
    // Questions without their "?", as small models write them.
    assert!(!claims_change("what should i set the event for tomorrow"));
    assert!(!claims_change("should i put it on your work calendar"));
    assert!(claims_change("moved piano to 7:00"));
    assert!(!claims_change("you have pilates tomorrow at 8:30 am."));
    for q in [
        "undo",
        "undo that",
        "never mind, undo that",
        "Undo it please",
    ] {
        assert!(is_undo_request(q), "{q}");
    }
    assert!(!is_undo_request("how do i undo a git commit"));
}

#[tokio::test]
async fn undo_reverses_the_latest_changes() {
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    let path = std::env::temp_dir().join(format!("fern_undo_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let store = MemoryStore::load(&path).unwrap();
    model.register_tool(MemoryTool::new(store.clone()));
    let timers = Arc::new(TimerTool::new().with_os_notifications(false));
    model.register_tool_arc(Arc::clone(&timers) as Arc<dyn Tool>);

    model
        .prompt("remember that my locker code is 4512")
        .await
        .unwrap();
    assert_eq!(store.get("locker_code").as_deref(), Some("4512"));
    model.prompt("set a timer for 10 minutes").await.unwrap();
    assert_eq!(timers.active_count(), 1);

    // Newest first: the timer, then the memory.
    let reply = model.prompt("undo that").await.unwrap();
    assert!(reply.starts_with("undone: cancelled the timer"), "{reply}");
    assert_eq!(timers.active_count(), 0);
    let reply = model.prompt("undo").await.unwrap();
    assert_eq!(reply, "undone: forgot locker code");
    assert_eq!(store.get("locker_code"), None);
    assert_eq!(
        model.prompt("undo").await.unwrap(),
        "there's nothing to undo"
    );

    // Overwriting a memory undoes back to the old value.
    model
        .prompt("remember that my locker code is 4512")
        .await
        .unwrap();
    model
        .prompt("remember that my locker code is 9000")
        .await
        .unwrap();
    model.prompt("undo").await.unwrap();
    assert_eq!(store.get("locker_code").as_deref(), Some("4512"));
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn timers_survive_a_restart() {
    let path = std::env::temp_dir().join(format!("fern_timers_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let first = TimerTool::new()
        .with_os_notifications(false)
        .with_persistence(&path);
    first
        .execute(json!({ "action": "set", "seconds": 600, "label": "tea" }))
        .await
        .unwrap();
    drop(first);
    let second = TimerTool::new()
        .with_os_notifications(false)
        .with_persistence(&path);
    assert_eq!(second.active_count(), 1);
    let listed = second.execute(json!({ "action": "list" })).await.unwrap();
    assert!(listed.as_str().starts_with("tea timer: "), "{listed:?}");
    second.execute(json!({ "action": "cancel" })).await.unwrap();
    let third = TimerTool::new()
        .with_os_notifications(false)
        .with_persistence(&path);
    assert_eq!(third.active_count(), 0);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn days_moves_and_cancellations_route_instantly() {
    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    let args = |q: &str| route(q).unwrap_or_else(|| panic!("no route for {q:?}")).1;
    assert_eq!(
        args("what's on friday"),
        json!({ "action": "day", "date": "friday" })
    );
    assert_eq!(
        args("what's on my calendar friday"),
        json!({ "action": "day", "date": "friday" })
    );
    assert_eq!(
        args("anything on dec 20"),
        json!({ "action": "day", "date": "dec 20" })
    );
    assert_eq!(
        args("move my 3pm meeting to 4pm"),
        json!({ "action": "move", "start": "3pm", "new_start": "4pm" })
    );
    assert_eq!(
        args("reschedule tomorrow's 3pm call to friday at 4pm"),
        json!({ "action": "move", "start": "tomorrow at 3pm", "new_start": "friday at 4pm" })
    );
    assert_eq!(
        args("cancel my 3pm meeting"),
        json!({ "action": "delete", "start": "3pm" })
    );
    assert_eq!(
        args("move piano practice to 7pm"),
        json!({ "action": "move", "title": "piano practice", "new_start": "7pm" })
    );
    assert!(route("what's on tv tonight").is_none());
    assert!(route("move on").is_none());
    assert_eq!(route("cancel my timer").unwrap().0, "timer");

    let now = parse_datetime_from("2026-12-13 12:00", chrono_now()).unwrap();
    let at = |s: &str| parse_datetime_from(s, now).unwrap().to_string();
    assert_eq!(at("dec 20"), "2026-12-20 09:00:00");
    assert_eq!(at("december 20th at 3pm"), "2026-12-20 15:00:00");
    assert_eq!(at("20 dec"), "2026-12-20 09:00:00");
    assert_eq!(at("jan 3"), "2027-01-03 09:00:00");
    assert_eq!(at("on friday"), "2026-12-18 09:00:00");

    use fern::tools::needle::validate_call;
    let call = |args: Value| ToolCall {
        name: "calendar".to_owned(),
        arguments: args,
    };
    assert_eq!(
        validate_call(
            &call(json!({ "action": "delete", "start": "tomorrow at 3pm" })),
            "cancel my 3pm meeting tomorrow"
        ),
        Some(true)
    );
    assert_eq!(
        validate_call(
            &call(json!({ "action": "move", "title": "piano practice" })),
            "move piano practice on my calendar"
        ),
        Some(false),
        "a move needs a new time"
    );
}

fn chrono_now() -> chrono::NaiveDateTime {
    chrono::NaiveDate::from_ymd_opt(2026, 12, 13)
        .unwrap()
        .and_hms_opt(12, 0, 0)
        .unwrap()
}

#[tokio::test]
async fn unfinished_requests_stay_open_and_every_false_claim_is_corrected() {
    // The user's report: "add a calendar event please" -> question -> a
    // statement reply -> "piano at 6:00 pm tomorrow" claimed without a call.
    let backend = Arc::new(MockBackend::new("i need the specific date for tomorrow."));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    let seen = Arc::new(Mutex::new(Vec::new()));
    model.register_tool(recording_calendar(Arc::clone(&seen)));
    model.prompt("add a calendar event please").await.unwrap();
    model
        .prompt("piano at 1600 tomorrow to my work cal")
        .await
        .unwrap();
    let offers_before = backend.tool_offers.lock().unwrap().len();
    // Fern's last reply ended in "." not "?", but the request is still open.
    *backend.tool_calls.lock().unwrap() = vec![ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "create", "title": "piano", "start": "6:00 pm tomorrow" }),
    }];
    model.prompt("piano at 6:00 pm tomorrow").await.unwrap();
    assert_eq!(backend.tool_offers.lock().unwrap().len(), offers_before + 1);
    let calls = seen.lock().unwrap().clone();
    assert_eq!(calls.len(), 1, "{calls:?}");

    // A claim with no change is corrected even in an ordinary chat turn.
    let backend = Arc::new(MockBackend::new("added piano at 6pm tomorrow."));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    let reply = model.prompt("piano at 6:00 pm tomorrow").await.unwrap();
    assert!(
        reply.ends_with("didn't actually change anything.)"),
        "{reply}"
    );

    use fern::model::engine::claims_change;
    assert!(claims_change("added piano at 6pm tomorrow."));
    assert!(claims_change("ok, it's on your calendar now"));
    assert!(claims_change("you're all set!"));
    assert!(!claims_change("i forgot to ask, how was your day?"));
    assert!(!claims_change("set an alarm so you don't miss it."));
    assert!(!claims_change("you have piano scheduled at 6pm."));

    let now = chrono_now();
    let at = |s: &str| parse_datetime_from(s, now).unwrap().to_string();
    assert_eq!(at("1600 tomorrow"), "2026-12-14 16:00:00");
    assert_eq!(at("6:00 pm tomorrow"), "2026-12-14 18:00:00");
    assert_eq!(at("8 pm on friday"), "2026-12-18 20:00:00");
    assert_eq!(at("tomorrow at 0930"), "2026-12-14 09:30:00");
}

/// A stand-in OS: setting the volume to 0 mutes (as macOS does), and it can be
/// told to ignore commands, to check that failures are reported.
#[derive(Default)]
struct FakeSystem {
    level: Mutex<u8>,
    muted: Mutex<bool>,
    dark: Mutex<bool>,
    running: Mutex<Vec<String>>,
    ignore_commands: bool,
}

impl fern::SystemBackend for FakeSystem {
    fn name(&self) -> &'static str {
        "fake"
    }
    fn get_volume(&self) -> BoxFuture<'_, Result<u8, String>> {
        let v = *self.level.lock().unwrap();
        Box::pin(async move { Ok(v) })
    }
    fn set_volume(&self, level: u8) -> BoxFuture<'_, Result<(), String>> {
        if !self.ignore_commands {
            *self.level.lock().unwrap() = level;
            if level == 0 {
                *self.muted.lock().unwrap() = true;
            }
        }
        Box::pin(async { Ok(()) })
    }
    fn set_muted(&self, muted: bool) -> BoxFuture<'_, Result<(), String>> {
        if !self.ignore_commands {
            *self.muted.lock().unwrap() = muted;
        }
        Box::pin(async { Ok(()) })
    }
    fn get_muted(&self) -> BoxFuture<'_, Result<bool, String>> {
        let m = *self.muted.lock().unwrap();
        Box::pin(async move { Ok(m) })
    }
    fn set_dark_mode(&self, dark: Option<bool>) -> BoxFuture<'_, Result<(), String>> {
        if !self.ignore_commands {
            let mut d = self.dark.lock().unwrap();
            *d = dark.unwrap_or(!*d);
        }
        Box::pin(async { Ok(()) })
    }
    fn get_dark_mode(&self) -> BoxFuture<'_, Result<bool, String>> {
        let d = *self.dark.lock().unwrap();
        Box::pin(async move { Ok(d) })
    }
    fn open_app(&self, app: String) -> BoxFuture<'_, Result<(), String>> {
        if !self.ignore_commands {
            self.running.lock().unwrap().push(app);
        }
        Box::pin(async { Ok(()) })
    }
    fn quit_app(&self, app: String) -> BoxFuture<'_, Result<(), String>> {
        if !self.ignore_commands {
            self.running.lock().unwrap().retain(|a| *a != app);
        }
        Box::pin(async { Ok(()) })
    }
    fn is_app_running(&self, app: String) -> BoxFuture<'_, Result<bool, String>> {
        let r = self.running.lock().unwrap().contains(&app);
        Box::pin(async move { Ok(r) })
    }
}

#[tokio::test]
async fn system_changes_are_confirmed_and_change_it_back_restores_them() {
    let os = Arc::new(FakeSystem::default());
    *os.level.lock().unwrap() = 40;
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    model.register_tool(
        VolumeTool::new().with_backend(Arc::clone(&os) as Arc<dyn fern::SystemBackend>),
    );
    model.register_tool(
        AppLauncherTool::new().with_backend(Arc::clone(&os) as Arc<dyn fern::SystemBackend>),
    );

    // The reported case: 0 (which mutes), then "change it back".
    assert_eq!(
        model.prompt("set my volume to 0").await.unwrap(),
        "volume set to 0%"
    );
    assert!(*os.muted.lock().unwrap());
    let reply = model.prompt("change it back").await.unwrap();
    assert_eq!(reply, "undone: put the volume back to 40%");
    assert_eq!(*os.level.lock().unwrap(), 40);
    assert!(!*os.muted.lock().unwrap(), "back to 40% and audible");

    // Turning it up from 0 unmutes, and the reply is the level read back.
    model.prompt("set my volume to 0").await.unwrap();
    assert_eq!(
        model.prompt("set volume to 65").await.unwrap(),
        "volume set to 65%"
    );
    assert!(!*os.muted.lock().unwrap());

    // An app that opened can't be undone: undo says so rather than reversing
    // the older volume change.
    model.prompt("open safari").await.unwrap();
    let reply = model.prompt("undo that").await.unwrap();
    assert!(
        reply.starts_with("i can't undo the last change (opened safari"),
        "{reply}"
    );
    assert_eq!(*os.level.lock().unwrap(), 65);

    // A dark mode switch reports the state read back.
    let tool = AppLauncherTool::new().with_backend(Arc::clone(&os) as Arc<dyn fern::SystemBackend>);
    let out = tool
        .execute(json!({ "action": "dark_mode", "mode": "on" }))
        .await
        .unwrap();
    assert_eq!(out.as_str(), "dark mode is on");
}

#[tokio::test]
async fn system_changes_that_dont_happen_are_reported_as_failures() {
    let os = Arc::new(FakeSystem {
        ignore_commands: true,
        ..FakeSystem::default()
    });
    *os.level.lock().unwrap() = 20;
    let sys = Arc::clone(&os) as Arc<dyn fern::SystemBackend>;
    let volume = VolumeTool::new().with_backend(Arc::clone(&sys));
    let err = volume
        .execute(json!({ "action": "set", "level": 50 }))
        .await
        .unwrap_err();
    assert_eq!(err, "tried to set the volume to 50%, but it's at 20%");
    let apps = AppLauncherTool::new().with_backend(Arc::clone(&sys));
    let err = apps
        .execute(json!({ "action": "open", "app": "Safari" }))
        .await
        .unwrap_err();
    assert_eq!(err, "asked to open Safari, but it isn't running");
    let err = apps
        .execute(json!({ "action": "dark_mode", "mode": "on" }))
        .await
        .unwrap_err();
    assert!(err.contains("didn't change"), "{err}");

    // Levels and amounts from the LLM or Needle must come from the user's words.
    use fern::tools::needle::validate_call;
    let vol = |level: u64| ToolCall {
        name: "volume".to_owned(),
        arguments: json!({ "action": "set", "level": level }),
    };
    assert_eq!(
        validate_call(&vol(100), "change the volume back"),
        Some(false)
    );
    assert_eq!(
        validate_call(&vol(100), "turn the volume all the way up to max"),
        Some(true)
    );
    assert_eq!(validate_call(&vol(65), "bump the volume to 65"), Some(true));
    let timer = ToolCall {
        name: "timer".to_owned(),
        arguments: json!({ "action": "set", "seconds": 300 }),
    };
    assert_eq!(validate_call(&timer, "start a timer"), Some(false));
    assert_eq!(
        validate_call(&timer, "start a timer for five minutes"),
        Some(true)
    );
}

/// A stand-in calendar that keeps events by id and records undo like the real one.
struct ItemCalendar {
    schema: ToolSchema,
    events: Mutex<Vec<(String, String, String)>>, // (id, title, start)
    calls: Mutex<Vec<Value>>,
    undo: fern::tools::UndoSlot,
}

impl ItemCalendar {
    fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "calendar",
                "Create, move, or delete calendar events.",
                json!({ "type": "object", "properties": { "action": { "type": "string" } } }),
            ),
            events: Mutex::new(Vec::new()),
            calls: Mutex::new(Vec::new()),
            undo: fern::tools::UndoSlot::default(),
        }
    }
}

impl Tool for ItemCalendar {
    fn id(&self) -> &str {
        "calendar"
    }
    fn schema(&self) -> &ToolSchema {
        &self.schema
    }
    fn take_undo(&self) -> Option<fern::tools::Undo> {
        self.undo.take()
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        self.calls.lock().unwrap().push(args.clone());
        let mut events = self.events.lock().unwrap();
        let out = match args["action"].as_str().unwrap_or("") {
            "create" => {
                let id = format!("e{}", events.len() + 1);
                let title = args["title"].as_str().unwrap_or("").to_owned();
                events.push((
                    id.clone(),
                    title.clone(),
                    args["start"].as_str().unwrap_or("").to_owned(),
                ));
                self.undo.set(
                    format!("removed '{title}'"),
                    "calendar",
                    json!({ "action": "delete", "id": id }),
                );
                Ok(ToolOutput::Direct(format!("added '{title}' on Work")))
            }
            "move" => match events.iter_mut().find(|e| {
                Some(e.0.as_str()) == args["id"].as_str()
                    || args["title"].as_str().is_some_and(|t| e.1.contains(t))
            }) {
                Some(e) => {
                    e.2 = match (args["new_start"].as_str(), args["new_end"].as_str()) {
                        (Some(s), Some(end)) => format!("{s}-{end}"),
                        (Some(s), None) => s.to_owned(),
                        _ => format!(
                            "{} {:+} min",
                            e.2,
                            args["shift_minutes"].as_i64().unwrap_or(0)
                        ),
                    };
                    self.undo.set(
                        "moved back",
                        "calendar",
                        json!({ "action": "move", "id": e.0 }),
                    );
                    Ok(ToolOutput::Direct(format!("moved '{}' to {}", e.1, e.2)))
                }
                None => Err("that event no longer exists".to_owned()),
            },
            "rename" => match events.iter_mut().find(|e| {
                Some(e.0.as_str()) == args["id"].as_str()
                    || args["title"].as_str().is_some_and(|t| e.1.contains(t))
            }) {
                Some(e) => {
                    let old = std::mem::replace(
                        &mut e.1,
                        args["new_title"].as_str().unwrap_or("").to_owned(),
                    );
                    self.undo.set(
                        format!("renamed '{}' back to '{old}'", e.1),
                        "calendar",
                        json!({ "action": "rename", "id": e.0, "new_title": old }),
                    );
                    Ok(ToolOutput::Direct(format!(
                        "renamed '{old}' to '{}' on Work",
                        e.1
                    )))
                }
                None => Err("that event no longer exists".to_owned()),
            },
            "check" => Ok(ToolOutput::Direct(
                match events
                    .iter()
                    .find(|e| Some(e.0.as_str()) == args["id"].as_str())
                {
                    Some(e) => format!("'{}' is on Work, {}", e.1, e.2),
                    None => "that event no longer exists in your calendar".to_owned(),
                },
            )),
            "delete" => match events
                .iter()
                .position(|e| Some(e.0.as_str()) == args["id"].as_str())
            {
                Some(i) => {
                    let e = events.remove(i);
                    self.undo.set(
                        "restored",
                        "calendar",
                        json!({ "action": "create", "title": e.1 }),
                    );
                    Ok(ToolOutput::Direct(format!("deleted '{}'", e.1)))
                }
                None => Err("that event no longer exists".to_owned()),
            },
            _ => Ok(ToolOutput::Direct("events".to_owned())),
        };
        Box::pin(async move { out })
    }
}

#[tokio::test]
async fn it_refers_to_the_item_just_changed_and_changes_are_shown_verbatim() {
    let backend = Arc::new(MockBackend::new(
        "updated the piano practice time to 7 pm tomorrow.",
    ));
    let log = std::env::temp_dir().join(format!("fern_tool_log_{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&log);
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_conversational_replies(true)
    .with_tool_log(Some(log.clone()));
    let calendar = Arc::new(ItemCalendar::new());
    model.register_tool_arc(Arc::clone(&calendar) as Arc<dyn Tool>);

    // The reported session.
    let r1 = model
        .prompt("add piano practice at 6 pm tomorrow to my work calendar")
        .await
        .unwrap();
    let r2 = model.prompt("actually update it to 7").await.unwrap();
    let r3 = model.prompt("remove it").await.unwrap();
    // Confirmations are the tool's own words, not the LLM's (no LLM calls).
    assert_eq!(r1, "added 'piano practice' on Work");
    assert_eq!(r2, "moved 'piano practice' to 7");
    assert_eq!(r3, "deleted 'piano practice'");
    assert!(
        backend.captured_calls().is_empty(),
        "no LLM phrasing for changes"
    );
    let calls = calendar.calls.lock().unwrap().clone();
    assert_eq!(
        calls[1],
        json!({ "action": "move", "id": "e1", "new_start": "7" })
    );
    assert_eq!(calls[2], json!({ "action": "delete", "id": "e1" }));
    assert!(calendar.events.lock().unwrap().is_empty());
    // Nothing left to refer to: "remove it" no longer routes to the old id.
    model.prompt("remove it").await.unwrap();
    assert_eq!(calendar.calls.lock().unwrap().len(), 3);

    // Every tool call is in the log.
    let logged = std::fs::read_to_string(&log).unwrap();
    let lines: Vec<Value> = logged
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3, "{logged}");
    assert_eq!(lines[1]["request"], "actually update it to 7");
    assert_eq!(lines[2]["arguments"]["action"], "delete");
    assert_eq!(lines[2]["changed"], true);
    let _ = std::fs::remove_file(&log);

    // Bare times keep the item's day and pick the nearer AM/PM.
    use fern::tools::productivity::resolve_time_near;
    let six_pm = chrono::NaiveDate::from_ymd_opt(2026, 12, 14)
        .unwrap()
        .and_hms_opt(18, 0, 0)
        .unwrap();
    let near = |s: &str| resolve_time_near(s, six_pm).unwrap().to_string();
    assert_eq!(near("7"), "2026-12-14 19:00:00");
    assert_eq!(near("7:30"), "2026-12-14 19:30:00");
    assert_eq!(near("7am"), "2026-12-14 07:00:00");
    assert_eq!(near("1600"), "2026-12-14 16:00:00");
    assert_eq!(near("noon"), "2026-12-14 12:00:00");
}

#[tokio::test]
async fn the_action_router_setting_picks_who_chooses_tools() {
    let log = std::env::temp_dir().join(format!("fern_router_log_{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&log);
    let call = || ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "create", "title": "dentist", "start": "friday at 2pm" }),
    };

    // auto: the LLM's valid call is used (Needle has nothing here).
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_tool_log(Some(log.clone()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    model.register_tool(recording_calendar(Arc::clone(&seen)));
    *backend.tool_calls.lock().unwrap() = vec![call()];
    model
        .prompt("i need to see the dentist friday at 2pm, put it on my calendar")
        .await
        .unwrap();
    assert_eq!(seen.lock().unwrap().len(), 1);
    let logged = std::fs::read_to_string(&log).unwrap();
    assert!(logged.contains("\"router\":\"llm\""), "{logged}");

    // needle: the LLM is never asked to pick tools.
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_action_router(fern::model::ActionRouter::Needle);
    model.register_tool(recording_calendar(Arc::new(Mutex::new(Vec::new()))));
    *backend.tool_calls.lock().unwrap() = vec![call()];
    model
        .prompt("i need to see the dentist friday at 2pm, put it on my calendar")
        .await
        .unwrap();
    assert!(backend.tool_offers.lock().unwrap().is_empty());

    use fern::model::ActionRouter;
    assert_eq!(ActionRouter::parse("LLM"), Some(ActionRouter::Llm));
    assert_eq!(ActionRouter::parse("auto"), Some(ActionRouter::Auto));
    assert_eq!(ActionRouter::parse("both"), None);
    let cfg = FernConfig::from_toml_str("action_router = \"needle\"");
    assert_eq!(cfg.action_router, ActionRouter::Needle);
    let _ = std::fs::remove_file(&log);
}

#[test]
fn more_action_phrasings_route_instantly_and_timer_lengths_must_match() {
    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    assert_eq!(
        route("please start a countdown for ten minutes").unwrap().1["seconds"],
        json!(600)
    );
    assert_eq!(
        route("crank the volume up to 70").unwrap().1,
        json!({ "action": "set", "level": 70 })
    );
    assert_eq!(
        route("flip my screen over to dark mode").unwrap().1,
        json!({ "action": "dark_mode", "mode": "on" })
    );
    assert_eq!(
        route("switch to light mode").unwrap().1["mode"],
        json!("off")
    );
    assert!(route("is dark mode better for your eyes?").is_none());
    assert_ne!(route("turn it up").unwrap().1["action"], json!("set"));

    use fern::tools::{fast_router::duration_in, needle::validate_call};
    assert_eq!(duration_in("set a timer for 10 minutes"), Some(600));
    assert_eq!(duration_in("hello there"), None);
    let timer = |secs: u64| ToolCall {
        name: "timer".to_owned(),
        arguments: json!({ "action": "set", "seconds": secs }),
    };
    assert_eq!(
        validate_call(&timer(10), "set a timer for 10 minutes"),
        Some(false)
    );
    assert_eq!(
        validate_call(&timer(600), "set a timer for 10 minutes"),
        Some(true)
    );
}

#[test]
fn streamed_tool_calls_are_assembled_and_text_answers_stop_early() {
    use fern::model::backend::{ToolStream, ToolStreamParser};
    let mut p = ToolStreamParser::default();
    for line in [
        r#"data: {"choices":[{"delta":{"role":"assistant","content":null}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"timer","arguments":""}}]}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"action\":\"set\","}}]}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"seconds\":720}"}}]}}]}"#,
    ] {
        assert_eq!(p.feed(line), ToolStream::More);
    }
    assert_eq!(p.feed("data: [DONE]"), ToolStream::Done);
    let turn = p.finish();
    assert_eq!(turn.calls.len(), 1);
    assert_eq!(turn.calls[0].name, "timer");
    assert_eq!(
        turn.calls[0].arguments,
        json!({ "action": "set", "seconds": 720 })
    );

    // A text answer stops at its first word (whitespace alone doesn't count).
    let mut p = ToolStreamParser::default();
    assert_eq!(
        p.feed(r#"data: {"choices":[{"delta":{"content":"\n"}}]}"#),
        ToolStream::More
    );
    assert_eq!(
        p.feed(r#"data: {"choices":[{"delta":{"content":"Here"}}]}"#),
        ToolStream::Text
    );
    assert!(p.finish().calls.is_empty());

    use fern::tools::productivity::with_day;
    assert_eq!(with_day("2pm", Some("thursday")), "thursday at 2pm");
    assert_eq!(
        with_day("tomorrow at 2pm", Some("thursday")),
        "tomorrow at 2pm"
    );
    assert_eq!(with_day("2pm", None), "2pm");
}

#[tokio::test]
async fn a_separate_tool_server_picks_tools_while_the_main_one_prereads() {
    let main = Arc::new(MockBackend::new("sure"));
    let picker = Arc::new(MockBackend::new("unused"));
    let mut model = Model::with_components(
        Arc::clone(&main) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_tool_backend(Some(Arc::clone(&picker) as Arc<dyn LlmBackend>));
    let seen = Arc::new(Mutex::new(Vec::new()));
    model.register_tool(recording_calendar(Arc::clone(&seen)));
    *picker.tool_calls.lock().unwrap() = vec![ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "create", "title": "dentist", "start": "friday at 2pm" }),
    }];
    model
        .prompt("i need to see the dentist friday at 2pm, put it on my calendar")
        .await
        .unwrap();
    assert_eq!(seen.lock().unwrap().len(), 1);
    assert_eq!(
        picker.tool_offers.lock().unwrap().len(),
        1,
        "the tool server picked"
    );
    assert!(
        main.tool_offers.lock().unwrap().is_empty(),
        "the main server didn't"
    );
    assert_eq!(
        main.prefills.lock().unwrap().len(),
        1,
        "the main server pre-read meanwhile"
    );

    // Tool requests carry only the last few messages, however long the chat.
    for i in 0..6 {
        model
            .prompt(&format!("add note number {i} to my calendar list"))
            .await
            .unwrap();
    }
    let counts = picker.tool_message_counts.lock().unwrap().clone();
    assert!(counts.iter().all(|&n| n <= 8), "{counts:?}");
}

/// A model with the stand-in calendar, phrasing instant answers through the
/// LLM (so verbatim replies prove no LLM call was made).
fn item_model() -> (Arc<MockBackend>, Model, Arc<ItemCalendar>) {
    let backend = Arc::new(MockBackend::new("llm reply"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_conversational_replies(true);
    let calendar = Arc::new(ItemCalendar::new());
    model.register_tool_arc(Arc::clone(&calendar) as Arc<dyn Tool>);
    (backend, model, calendar)
}

const ADD_PIANO: &str = "add piano practice at 6 pm tomorrow to my work calendar";

#[tokio::test]
async fn disputing_a_change_looks_the_item_up_again() {
    let (backend, mut model, calendar) = item_model();
    model.prompt(ADD_PIANO).await.unwrap();
    let reply = model.prompt("i don't see it").await.unwrap();
    assert_eq!(reply, "'piano practice' is on Work, 6 pm tomorrow");
    let calls = calendar.calls.lock().unwrap().clone();
    assert_eq!(calls[1], json!({ "action": "check", "id": "e1" }));
    // A lookup isn't a change: nothing new to undo, and no LLM call.
    assert_eq!(model.undo_history().len(), 1);
    assert!(backend.captured_calls().is_empty());

    // Gone from the store (deleted elsewhere): said plainly.
    calendar.events.lock().unwrap().clear();
    let reply = model.prompt("it's not there").await.unwrap();
    assert_eq!(reply, "that event no longer exists in your calendar");
    assert!(backend.captured_calls().is_empty());

    use fern::tools::needle::{is_read_only_call, result_ttl};
    let check = ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "check", "id": "e1" }),
    };
    assert!(is_read_only_call(&check));
    assert!(result_ttl(&check).is_none(), "re-checks are never cached");
    let check = ToolCall {
        name: "reminders".to_owned(),
        arguments: json!({ "action": "check", "id": "r1" }),
    };
    assert!(is_read_only_call(&check));
}

#[tokio::test]
async fn rename_by_it_and_by_title_with_undo() {
    let (backend, mut model, calendar) = item_model();
    model.prompt(ADD_PIANO).await.unwrap();
    let reply = model.prompt("rename it to Piano Lesson").await.unwrap();
    assert_eq!(reply, "renamed 'piano practice' to 'Piano Lesson' on Work");
    assert_eq!(
        calendar.calls.lock().unwrap()[1],
        json!({ "action": "rename", "id": "e1", "new_title": "Piano Lesson" })
    );
    let reply = model.prompt("undo").await.unwrap();
    assert_eq!(
        reply,
        "undone: renamed 'Piano Lesson' back to 'piano practice'"
    );
    assert_eq!(calendar.events.lock().unwrap()[0].1, "piano practice");
    assert!(backend.captured_calls().is_empty());

    // By title, through the instant router.
    let reply = model
        .prompt("rename piano practice to piano recital")
        .await
        .unwrap();
    assert_eq!(reply, "renamed 'piano practice' to 'piano recital' on Work");

    use fern::model::engine::rename_follow_up;
    for (q, want) in [
        ("call it piano lesson", Some("piano lesson")),
        (
            "actually, change the name to Piano Lesson",
            Some("Piano Lesson"),
        ),
        (
            "can you rename that to \"band practice\"?",
            Some("band practice"),
        ),
        ("change its title to gym instead", Some("gym")),
        ("call it a day", None),
        ("rename it", None),
        ("move it to 7", None),
    ] {
        assert_eq!(rename_follow_up(q).as_deref(), want, "{q}");
    }

    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    assert_eq!(
        route("rename dentist to Orthodontist").unwrap(),
        (
            "calendar".to_owned(),
            json!({ "action": "rename", "title": "dentist", "new_title": "Orthodontist" })
        )
    );
    assert_eq!(
        route("rename my 3pm meeting to standup").unwrap().1,
        json!({ "action": "rename", "start": "3pm", "new_title": "standup" })
    );
    assert_eq!(
        route("rename the call mom reminder to call dad").unwrap(),
        (
            "reminders".to_owned(),
            json!({ "action": "rename", "title": "call mom", "new_title": "call dad" })
        )
    );
    assert!(route("rename my notes file to taxes").is_none());
    assert!(route("rename it to taxes").is_none());
    assert!(route("rename trip to paris to vacation").is_none());
}

#[tokio::test]
async fn relative_moves_by_it_and_by_title() {
    let (backend, mut model, calendar) = item_model();
    model.prompt(ADD_PIANO).await.unwrap();
    model.prompt("push it back an hour").await.unwrap();
    model.prompt("make it 30 minutes earlier").await.unwrap();
    model.prompt("delay it by 15 minutes").await.unwrap();
    let calls = calendar.calls.lock().unwrap().clone();
    assert_eq!(
        calls[1],
        json!({ "action": "move", "id": "e1", "shift_minutes": 60 })
    );
    assert_eq!(
        calls[2],
        json!({ "action": "move", "id": "e1", "shift_minutes": -30 })
    );
    assert_eq!(
        calls[3],
        json!({ "action": "move", "id": "e1", "shift_minutes": 15 })
    );
    assert!(backend.captured_calls().is_empty());
    // No amount: no guess (and "15 minutes" alone isn't a start time).
    model.prompt("push it back").await.unwrap();
    model.prompt("push it 15 minutes").await.unwrap();
    assert_eq!(calendar.calls.lock().unwrap().len(), 4);

    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some(c[0].arguments.clone()),
        _ => None,
    };
    assert_eq!(
        route("push the dentist back 15 minutes").unwrap(),
        json!({ "action": "move", "title": "dentist", "shift_minutes": 15 })
    );
    assert_eq!(
        route("move my 3pm meeting an hour earlier").unwrap(),
        json!({ "action": "move", "start": "3pm", "shift_minutes": -60 })
    );
    assert_eq!(
        route("move piano practice 30 minutes later").unwrap(),
        json!({ "action": "move", "title": "piano practice", "shift_minutes": 30 })
    );
    assert_eq!(
        route("postpone standup by half an hour").unwrap(),
        json!({ "action": "move", "title": "standup", "shift_minutes": 30 })
    );
    assert!(route("push the dentist back").is_none());
    assert!(route("push it back an hour").is_none());
    assert_eq!(
        route("move piano practice to 7pm").unwrap()["new_start"],
        "7pm"
    );

    use fern::tools::fast_router::shift_minutes_in;
    assert_eq!(shift_minutes_in("back an hour"), Some(60));
    assert_eq!(shift_minutes_in("an hour and a half later"), Some(90));
    assert_eq!(shift_minutes_in("up by 20 minutes"), Some(-20));
    assert_eq!(shift_minutes_in("back"), None);
    assert_eq!(shift_minutes_in("15 minutes"), None);
    assert_eq!(shift_minutes_in("back 15 minutes earlier"), None);
}

#[tokio::test]
async fn time_ranges_set_the_start_and_end() {
    let (backend, mut model, calendar) = item_model();
    model.prompt(ADD_PIANO).await.unwrap();
    for q in [
        "change it to 7:30to8",
        "change to 7-10",
        "change it to 7 to 10 pm i mean",
        "7-10 pm",
        "change it to 8",
        "8pm",
    ] {
        model.prompt(q).await.unwrap();
    }
    let calls = calendar.calls.lock().unwrap().clone();
    let moves: Vec<Value> = calls[1..].to_vec();
    assert_eq!(
        moves,
        vec![
            json!({ "action": "move", "id": "e1", "new_start": "7:30", "new_end": "8" }),
            json!({ "action": "move", "id": "e1", "new_start": "7", "new_end": "10" }),
            json!({ "action": "move", "id": "e1", "new_start": "7", "new_end": "10 pm" }),
            json!({ "action": "move", "id": "e1", "new_start": "7", "new_end": "10 pm" }),
            json!({ "action": "move", "id": "e1", "new_start": "8" }),
            json!({ "action": "move", "id": "e1", "new_start": "8pm" }),
        ]
    );
    assert!(backend.captured_calls().is_empty());

    // Times are never math.
    for q in ["7-10 pm", "7 to 10", "8pm"] {
        assert!(
            !matches!(try_fast_route(q), Some(FastRoute::ToolCalls(c)) if c[0].name == "calculator"),
            "{q}"
        );
    }
    assert!(
        matches!(try_fast_route("12 * 3"), Some(FastRoute::ToolCalls(c)) if c[0].name == "calculator")
    );

    use fern::tools::fast_router::{resolve_time_range, time_range_in};
    let pair = |a: &str, b: &str| Some((a.to_owned(), b.to_owned()));
    assert_eq!(time_range_in("7-10"), pair("7", "10"));
    assert_eq!(time_range_in("7 to 10 pm"), pair("7", "10 pm"));
    assert_eq!(time_range_in("7:30to8"), pair("7:30", "8"));
    assert_eq!(time_range_in("7:30-8pm"), pair("7:30", "8pm"));
    assert_eq!(time_range_in("from 7 to 10"), pair("7", "10"));
    assert_eq!(time_range_in("between 7 and 10"), pair("7", "10"));
    assert_eq!(time_range_in("friday"), None);
    assert_eq!(time_range_in("5 miles to km"), None);

    let six_pm = chrono::NaiveDate::from_ymd_opt(2026, 12, 15)
        .unwrap()
        .and_hms_opt(18, 0, 0)
        .unwrap();
    let range = |a: &str, b: &str| {
        let (s, e) = resolve_time_range(a, b, six_pm).unwrap();
        format!("{}-{}", s.format("%H:%M"), e.format("%H:%M"))
    };
    assert_eq!(range("7", "10"), "19:00-22:00");
    assert_eq!(range("7", "10 pm"), "19:00-22:00");
    assert_eq!(range("7:30", "8"), "19:30-20:00");
    assert_eq!(range("7:30", "8pm"), "19:30-20:00");
    assert_eq!(range("11", "1"), "11:00-13:00");
    assert_eq!(range("11", "1pm"), "11:00-13:00");
    assert_eq!(range("9am", "5pm"), "09:00-17:00");
    assert_eq!(range("2026-12-15 18:00", "2026-12-15 19:00"), "18:00-19:00");
    assert!(
        resolve_time_range("8pm", "7pm", six_pm).is_ok(),
        "ends the next day"
    );
}

#[test]
fn new_calendar_params_are_validated() {
    use fern::tools::needle::validate_call;
    let cal = |args: Value| ToolCall {
        name: "calendar".to_owned(),
        arguments: args,
    };
    let rem = |args: Value| ToolCall {
        name: "reminders".to_owned(),
        arguments: args,
    };
    let q = "rename the piano practice event to piano lesson";
    assert_eq!(
        validate_call(
            &cal(
                json!({ "action": "rename", "title": "piano practice", "new_title": "piano lesson" })
            ),
            q
        ),
        Some(true)
    );
    assert_eq!(
        validate_call(
            &cal(json!({ "action": "rename", "title": "piano practice", "new_title": "violin" })),
            q
        ),
        Some(false),
        "an invented title"
    );
    assert_eq!(
        validate_call(
            &cal(json!({ "action": "rename", "new_title": "piano lesson" })),
            q
        ),
        Some(false),
        "no target"
    );
    assert_eq!(
        validate_call(
            &cal(json!({ "action": "rename", "id": "e1", "new_title": "piano lesson" })),
            q
        ),
        Some(true)
    );
    let q = "push the dentist appointment back 15 minutes";
    assert_eq!(
        validate_call(
            &cal(json!({ "action": "move", "title": "dentist", "shift_minutes": 15 })),
            q
        ),
        Some(true)
    );
    assert_eq!(
        validate_call(
            &cal(json!({ "action": "move", "title": "dentist", "shift_minutes": 0 })),
            q
        ),
        Some(false)
    );
    assert_eq!(
        validate_call(
            &cal(json!({ "action": "move", "title": "dentist", "shift_minutes": 30 })),
            "push the dentist appointment back"
        ),
        Some(false),
        "no amount said"
    );
    assert_eq!(
        validate_call(
            &cal(
                json!({ "action": "move", "title": "dentist", "new_start": "7", "new_end": "10 pm" })
            ),
            q
        ),
        Some(true)
    );
    assert_eq!(
        validate_call(
            &cal(
                json!({ "action": "move", "title": "dentist", "new_start": "7", "new_end": "whenever" })
            ),
            q
        ),
        Some(false)
    );
    assert_eq!(
        validate_call(
            &cal(json!({ "action": "check", "id": "e1" })),
            "is my event on the calendar"
        ),
        Some(false),
        "check is internal"
    );
    let q = "push the call mom reminder back an hour";
    assert_eq!(
        validate_call(
            &rem(json!({ "action": "reschedule", "title": "call mom", "shift_minutes": 60 })),
            q
        ),
        Some(true)
    );
    assert_eq!(
        validate_call(
            &rem(json!({ "action": "rename", "title": "call mom", "new_title": "call dad" })),
            "rename the call mom reminder to call dad"
        ),
        Some(true)
    );
}

#[tokio::test]
async fn add_it_back_restores_a_deleted_event() {
    let (_backend, mut model, calendar) = item_model();
    model.prompt(ADD_PIANO).await.unwrap();
    model.prompt("remove it").await.unwrap();
    assert!(calendar.events.lock().unwrap().is_empty());
    let reply = model.prompt("add it back").await.unwrap();
    assert_eq!(reply, "undone: restored");
    assert_eq!(calendar.events.lock().unwrap()[0].1, "piano practice");

    use fern::model::engine::is_undo_request;
    for q in [
        "add it back",
        "bring it back",
        "restore it",
        "re-add it",
        "put it back on my calendar",
        "undo that delete",
        "never mind, keep it",
    ] {
        assert!(is_undo_request(q), "{q}");
    }
    assert!(!is_undo_request("keep it"));
    assert!(!is_undo_request("add it to my calendar"));
}

#[test]
fn days_keep_times_and_unsaid_days_are_dropped() {
    use fern::tools::productivity::{drop_unsaid_day, has_clock_time, resolve_time_near, upcoming};
    // A model's "tomorrow" the user never said is dropped (only when a time remains).
    assert_eq!(
        drop_unsaid_day(
            "tomorrow at 6:30pm",
            "add piano practice at 6:30 pm to work"
        ),
        "6:30pm"
    );
    assert_eq!(
        drop_unsaid_day("tomorrow at 6pm", "piano tmr at 6 pm"),
        "tomorrow at 6pm"
    );
    assert_eq!(
        drop_unsaid_day("friday at 2pm", "dentist on fri at 2"),
        "friday at 2pm"
    );
    assert_eq!(
        drop_unsaid_day("tomorrow", "move it"),
        "tomorrow",
        "never empties a date"
    );

    assert!(has_clock_time("friday at 7pm"));
    assert!(has_clock_time("6:30"));
    assert!(!has_clock_time("friday"));
    assert!(!has_clock_time("dec 20"));

    // A new day keeps the event's time of day.
    let event = chrono::Local::now()
        .date_naive()
        .and_hms_opt(18, 30, 0)
        .unwrap()
        + chrono::Duration::days(1);
    let moved = resolve_time_near("today", event).unwrap();
    assert_eq!(moved.date(), chrono::Local::now().date_naive());
    assert_eq!(moved.time(), event.time());

    // A time with no day is the next one coming up.
    let past = chrono::Local::now().naive_local() - chrono::Duration::hours(1);
    assert_eq!(upcoming(past, "6:30pm"), past + chrono::Duration::days(1));
    assert_eq!(
        upcoming(past, "today at 6:30pm"),
        past,
        "a said day is kept"
    );

    let now = chrono_now();
    assert_eq!(
        parse_datetime_from("tmr at 6pm", now).unwrap().to_string(),
        "2026-12-14 18:00:00"
    );
}

#[tokio::test]
async fn it_understands_days_times_and_wrapped_moves() {
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    let calendar = Arc::new(ItemCalendar::new());
    model.register_tool_arc(Arc::clone(&calendar) as Arc<dyn Tool>);
    model
        .prompt("add piano practice at 6 pm tomorrow to my work calendar")
        .await
        .unwrap();
    for (said, want) in [
        (
            "add it to today",
            json!({ "action": "move", "id": "e1", "new_start": "today" }),
        ),
        (
            "6:30, move it",
            json!({ "action": "move", "id": "e1", "new_start": "6:30" }),
        ),
        (
            "friday instead",
            json!({ "action": "move", "id": "e1", "new_start": "friday" }),
        ),
        (
            "at 7pm",
            json!({ "action": "move", "id": "e1", "new_start": "7pm" }),
        ),
        (
            "put it on tuesday",
            json!({ "action": "move", "id": "e1", "new_start": "tuesday" }),
        ),
    ] {
        model.prompt(said).await.unwrap();
        let last = calendar.calls.lock().unwrap().last().cloned().unwrap();
        assert_eq!(last["action"], want["action"], "{said}");
        assert_eq!(last["id"], want["id"], "{said}");
        assert_eq!(last["new_start"], want["new_start"], "{said}");
    }
    // Ordinary chat in between doesn't get read as a time.
    let before = calendar.calls.lock().unwrap().len();
    model.prompt("thanks, that's great").await.unwrap();
    assert_eq!(calendar.calls.lock().unwrap().len(), before);

    // "from tomorrow to today": "from tomorrow" isn't part of the title.
    let route = match try_fast_route("move the piano practice from tomorrow to today") {
        Some(FastRoute::ToolCalls(c)) => c[0].arguments.clone(),
        _ => panic!("no route"),
    };
    assert_eq!(route["title"], "piano practice");
    assert_eq!(route["new_start"], "today");
}

#[tokio::test]
async fn schedule_questions_always_look_at_the_calendar() {
    use fern::tools::fast_router::{expand_shorthand, schedule_lookup};
    assert_eq!(
        expand_shorthand("what do i have tn?"),
        "what do i have tonight?"
    );
    // Nouns that name things stay, so titles keep the user's words.
    assert_eq!(expand_shorthand("mtg w/ sam tmr"), "mtg with sam tomorrow");
    // Nothing inside quotes is rewritten.
    assert_eq!(
        expand_shorthand("add 'u and me tn' tmr"),
        "add 'u and me tn' tomorrow"
    );
    assert_eq!(expand_shorthand("turn it up"), "turn it up");
    // Schedule questions still understand them.
    assert!(schedule_lookup("any mtgs tmr").is_some());
    let route = |q: &str| match try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    assert_eq!(
        route("what do i have tn").unwrap().1,
        json!({ "action": "today" })
    );
    assert_eq!(
        route("anything tmr?").unwrap().1,
        json!({ "action": "tomorrow" })
    );
    assert_eq!(
        schedule_lookup("so is there anything on my calendar for friday or am i free")
            .unwrap()
            .arguments,
        json!({ "action": "day", "date": "friday" })
    );
    assert!(schedule_lookup("add dentist to my calendar friday").is_none());
    assert!(schedule_lookup("whats a potato").is_none());

    // A schedule question the routes don't recognize still reads the calendar.
    let backend = Arc::new(MockBackend::new("you have pilates at 9:30."));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_llm_tool_calls(false)
    .with_conversational_replies(true);
    let seen = Arc::new(Mutex::new(Vec::new()));
    model.register_tool(recording_calendar(Arc::clone(&seen)));
    model
        .prompt("hmm so like, what's my schedule looking like tomorrow afternoon")
        .await
        .unwrap();
    let calls = seen.lock().unwrap().clone();
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0]["action"], "tomorrow");
    // And the LLM is told not to state calendar facts without a result.
    let system = &backend.captured_calls()[0][0].content;
    assert!(
        system.contains("never state facts about the user's calendar"),
        "{system}"
    );
}

#[test]
fn clock_times_are_told_apart_from_days_and_words() {
    use fern::tools::productivity::has_clock_time;
    for timed in [
        "6",
        "6:30",
        "at 6pm",
        "1600",
        "7-10 pm",
        "7:30-8",
        "noon",
        "tonight",
        "friday at 2",
    ] {
        assert!(has_clock_time(timed), "{timed:?} has a time");
    }
    for dayonly in [
        "friday",
        "dec 20",
        "dec 20 2025",
        "in 2 days",
        "the 2nd",
        "team",
        "with sam",
        "2024-12-20",
        "next wk",
    ] {
        assert!(!has_clock_time(dayonly), "{dayonly:?} has no time");
    }
}

#[test]
fn typos_in_days_and_scheduling_words_are_fixed() {
    use fern::tools::fast_router::{correct_typo, expand_shorthand};
    for (typo, fixed) in [
        ("wendesday", "wednesday"),
        ("thrusday", "thursday"),
        ("tomorow", "tomorrow"),
        ("tmorrow", "tomorrow"),
        ("tomrrow", "tomorrow"),
        ("calender", "calendar"),
        ("schedual", "schedule"),
        ("apointment", "appointment"),
        ("tonigt", "tonight"),
        ("satruday", "saturday"),
        ("remidner", "reminder"),
        ("Fridya", "friday"),
    ] {
        assert_eq!(correct_typo(typo), Some(fixed), "{typo}");
    }
    // Real words stay, and short words are never touched.
    for word in [
        "match",
        "mourning",
        "scheduler",
        "sundaes",
        "calendars",
        "tours",
        "rewind",
        "remainder",
        "melting",
        "times",
        "money",
        "monkey",
        "evenings",
        "mon",
        "tue",
        "sunny",
        "today",
        "meetings",
    ] {
        assert_eq!(correct_typo(word), None, "{word}");
    }
    assert_eq!(
        expand_shorthand("what do i have on wendesday evning?"),
        "what do i have on wednesday evening?"
    );
    // Not inside quotes.
    assert_eq!(
        expand_shorthand("add 'tomorow land' on fridya"),
        "add 'tomorow land' on friday"
    );
}

#[tokio::test]
async fn the_tool_model_catches_schedule_questions_the_keywords_miss() {
    let model_with = |backend: &Arc<MockBackend>, seen: &Arc<Mutex<Vec<Value>>>| {
        let mut model = Model::with_components(
            Arc::clone(backend) as Arc<dyn LlmBackend>,
            "sys",
            Needle::without_engine(),
        );
        model.register_tool(recording_calendar(Arc::clone(seen)));
        model
    };
    let read = || ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "today" }),
    };

    // An unusual phrasing: the model, offered only the calendar (and
    // `no_tool`, for "not about the schedule"), reads it.
    let backend = Arc::new(MockBackend::new("you've got two things this afternoon."));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut model = model_with(&backend, &seen);
    *backend.tool_calls.lock().unwrap() = vec![read()];
    model.prompt("am i slammed later").await.unwrap();
    assert_eq!(
        seen.lock().unwrap().clone(),
        vec![json!({ "action": "today" })]
    );
    let offers = backend.tool_offers.lock().unwrap().clone();
    assert_eq!(
        offers.last().unwrap(),
        &vec!["calendar".to_owned(), "no_tool".to_owned()]
    );

    // It only ever reads: a write it makes is dropped.
    let backend = Arc::new(MockBackend::new("ok"));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut model = model_with(&backend, &seen);
    *backend.tool_calls.lock().unwrap() = vec![ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "delete", "title": "standup" }),
    }];
    model.prompt("am i slammed later").await.unwrap();
    assert!(seen.lock().unwrap().is_empty());

    // Small talk with no hint of time or plans never asks the model.
    let backend = Arc::new(MockBackend::new("doing well, you?"));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut model = model_with(&backend, &seen);
    model.prompt("how's it going").await.unwrap();
    // Nor do everyday words that schedule questions share ("dinner").
    model.prompt("what should i make for dinner").await.unwrap();
    assert!(backend.tool_offers.lock().unwrap().is_empty());
    assert!(seen.lock().unwrap().is_empty());

    // Off when the LLM may not call tools.
    let backend = Arc::new(MockBackend::new("ok"));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut model = model_with(&backend, &seen).with_llm_tool_calls(false);
    *backend.tool_calls.lock().unwrap() = vec![read()];
    model.prompt("am i slammed later").await.unwrap();
    assert!(seen.lock().unwrap().is_empty());
}

#[test]
fn a_time_without_a_day_resolves_to_the_next_one() {
    use chrono::{Duration, Local, Timelike};
    use fern::tools::productivity::dayless_time;
    let (phrase, when) = dayless_time("add piano practice at 6:30 pm to work").unwrap();
    assert_eq!(phrase, "6:30 pm");
    assert_eq!((when.hour(), when.minute()), (18, 30));
    let now = Local::now().naive_local();
    assert!(when >= now - Duration::minutes(1) && when <= now + Duration::days(1));
    assert_eq!(dayless_time("lunch at 1pm?").unwrap().0, "1pm");
    // A named day, or no clear time, gives nothing.
    assert!(dayless_time("add piano friday at 6:30 pm").is_none());
    assert!(dayless_time("add piano tomorrow at 6pm").is_none());
    assert!(dayless_time("call mom at 6").is_none());
    assert!(dayless_time("in 2 days").is_none());
}

#[tokio::test]
async fn the_tool_picker_is_told_which_day_a_dayless_time_means() {
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    // Described the way the real calendar tool is, so it's offered for "add".
    model.register_tool(FnTool::new(
        "calendar",
        ToolSchema::new(
            "calendar",
            "Add, check, move, or delete calendar events.",
            json!({
                "type": "object",
                "properties": { "action": { "type": "string" } },
                "required": ["action"]
            }),
        ),
        |_| Ok(ToolOutput::Direct("ok".into())),
    ));
    model
        .prompt("add piano practice at 6:30 pm to work")
        .await
        .unwrap();
    let request = backend.tool_requests.lock().unwrap()[0].clone();
    assert!(request.contains("[\"6:30 pm\" = "), "{request}");
    assert!(request.contains("no need to ask which day"), "{request}");
}

#[tokio::test]
async fn small_talk_after_a_question_does_not_consult_the_tool_model() {
    let weather = || {
        FnTool::new(
            "weather",
            ToolSchema::new(
                "weather",
                "Get the weather forecast.",
                json!({ "type": "object", "properties": {} }),
            ),
            |_| Ok(ToolOutput::Direct("sunny".into())),
        )
    };
    // Fern ends small talk with a question that shares a word with a tool.
    let backend = Arc::new(MockBackend::new("nice. want to hear the weather?"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    model.register_tool(weather());
    model.prompt("i just got back from a walk").await.unwrap();
    let before = backend.tool_offers.lock().unwrap().len();
    model.prompt("nah i'm good").await.unwrap();
    assert_eq!(
        backend.tool_offers.lock().unwrap().len(),
        before,
        "no open request, so the answer isn't treated as one"
    );
}

#[tokio::test]
async fn tool_connections_are_warmed_for_what_is_being_typed() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Warmable {
        schema: ToolSchema,
        warmed: Arc<AtomicUsize>,
    }
    impl Tool for Warmable {
        fn id(&self) -> &str {
            self.schema.name()
        }
        fn schema(&self) -> &ToolSchema {
            &self.schema
        }
        fn execute(&self, _: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
            Box::pin(async { Ok(ToolOutput::Direct("ok".into())) })
        }
        fn warm(&self) -> BoxFuture<'_, ()> {
            self.warmed.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {})
        }
    }
    let weather = Arc::new(AtomicUsize::new(0));
    let search = Arc::new(AtomicUsize::new(0));
    let mut needle = Needle::without_engine();
    for (name, description, count) in [
        ("weather", "Get the current weather forecast.", &weather),
        ("web_search", "Search the web for news.", &search),
    ] {
        needle.register_tool(Warmable {
            schema: ToolSchema::new(name, description, json!({ "type": "object" })),
            warmed: Arc::clone(count),
        });
    }
    let warmer = needle.warmer();
    let settle = || tokio::time::sleep(std::time::Duration::from_millis(20));

    warmer.warm_for("what's the weather ");
    settle().await;
    assert_eq!(weather.load(Ordering::SeqCst), 1);
    assert_eq!(
        search.load(Ordering::SeqCst),
        0,
        "only what the text points to"
    );
    // Not again within a minute.
    warmer.warm_for("what's the weather like ");
    settle().await;
    assert_eq!(weather.load(Ordering::SeqCst), 1);
    // Startup warms the rest.
    warmer.warm_all();
    settle().await;
    assert_eq!(search.load(Ordering::SeqCst), 1);
}

#[test]
fn weather_places_and_forecasts_parse() {
    use fern::tools::web::{Place, describe_open_meteo, place_from_wttr, weather_code_text};
    let wttr = json!({ "nearest_area": [{
        "areaName": [{ "value": "Springfield" }],
        "country": [{ "value": "United States of America" }],
        "region": [{ "value": "Ohio" }],
        "latitude": "40.822", "longitude": "-74.160"
    }]});
    let place = place_from_wttr(&wttr, "").unwrap();
    assert_eq!(
        place,
        Place {
            name: "Springfield".into(),
            latitude: 40.822,
            longitude: -74.16,
            fahrenheit: true
        }
    );
    let forecast = json!({ "current": {
        "temperature_2m": 55.6, "apparent_temperature": 51.9, "weather_code": 63
    }});
    assert_eq!(
        describe_open_meteo(&place, &forecast).unwrap(),
        "Springfield: moderate rain, 56°F (feels like 52°F)"
    );
    // Celsius outside the US, and no "feels like" when it's about the same.
    let tokyo = Place {
        name: "Tokyo".into(),
        latitude: 35.69,
        longitude: 139.69,
        fahrenheit: false,
    };
    let mild = json!({ "current": {
        "temperature_2m": 12.2, "apparent_temperature": 11.5, "weather_code": 2
    }});
    assert_eq!(
        describe_open_meteo(&tokyo, &mild).unwrap(),
        "Tokyo: partly cloudy, 12°C"
    );
    assert_eq!(weather_code_text(95), "thunderstorms");
    assert!(place_from_wttr(&json!({}), "").is_none());
    // A named place keeps its name and the coordinates wttr.in used (its
    // nearest station area can be somewhere else entirely).
    let named = json!({
        "request": [{ "query": "Lat 34.23 and Lon 139.29", "type": "LatLon" }],
        "nearest_area": [{
            "areaName": [{ "value": "Shikinejima" }],
            "country": [{ "value": "Japan" }],
            "latitude": "34.327", "longitude": "139.218"
        }]
    });
    let tokyo = place_from_wttr(&named, "tokyo").unwrap();
    assert_eq!(
        (tokyo.name.as_str(), tokyo.latitude, tokyo.longitude),
        ("Tokyo", 34.23, 139.29)
    );
    // Weather follow-ups: a time isn't a place.
    use fern::tools::fast_router::follow_up_route;
    assert!(follow_up_route("how about now", "weather").is_none());
    assert!(follow_up_route("and tomorrow?", "weather").is_none());
    assert_eq!(
        follow_up_route("what about paris", "weather")
            .unwrap()
            .arguments["location"],
        "paris"
    );
}

#[tokio::test]
async fn edits_to_the_item_just_added_are_understood_by_the_model() {
    let change = |args: Value| ToolCall {
        name: "edit".to_owned(),
        arguments: args,
    };
    // The reported session: "at 6" then "pm", then "move it to pm i mean".
    let (backend, mut model, calendar) = item_model();
    model
        .prompt("add piano at 6 to my work calendar tmr")
        .await
        .unwrap();
    *backend.tool_calls.lock().unwrap() = vec![change(json!({ "half": "pm" }))];
    model.prompt("pm").await.unwrap();
    assert_eq!(
        calendar.calls.lock().unwrap().last().unwrap(),
        &json!({ "action": "move", "id": "e1", "new_start": "pm" }),
        "applied by id; the tool's date code does the math"
    );
    // The model is told what "it" is.
    let request = backend
        .tool_requests
        .lock()
        .unwrap()
        .last()
        .cloned()
        .unwrap();
    assert!(request.ends_with("message: pm"), "{request}");
    assert!(
        request.starts_with("[the calendar event: added 'piano'"),
        "{request}"
    );
    assert_eq!(
        backend.tool_offers.lock().unwrap().last().unwrap(),
        &vec!["edit".to_owned(), "no_change".to_owned()]
    );

    // A day and a time as the user said them; a relative shift.
    for (args, want) in [
        (
            json!({ "day": "thursday", "time": "6:30 pm" }),
            json!({ "action": "move", "id": "e1", "new_start": "thursday at 6:30 pm" }),
        ),
        (
            json!({ "shift_minutes": 30 }),
            json!({ "action": "move", "id": "e1", "shift_minutes": 30 }),
        ),
    ] {
        *backend.tool_calls.lock().unwrap() = vec![change(args)];
        model.prompt("whatever they said").await.unwrap();
        assert_eq!(calendar.calls.lock().unwrap().last().unwrap(), &want);
    }
    // Any phrasing: a rename.
    *backend.tool_calls.lock().unwrap() = vec![change(json!({
        "new_title": "piano lesson"
    }))];
    model
        .prompt("its actually a lesson not practice")
        .await
        .unwrap();
    assert_eq!(
        calendar.calls.lock().unwrap().last().unwrap(),
        &json!({ "action": "rename", "id": "e1", "new_title": "piano lesson" })
    );

    // Naming the item in play is the same as "it".
    *backend.tool_calls.lock().unwrap() = vec![change(json!({ "title": "Piano", "half": "pm" }))];
    model.prompt("the piano one is pm").await.unwrap();
    assert_eq!(
        calendar.calls.lock().unwrap().last().unwrap(),
        &json!({ "action": "move", "id": "e1", "new_start": "pm" })
    );

    // An edit to a named item that doesn't exist falls through to normal
    // routing (it was probably a request for something new).
    let before = calendar.calls.lock().unwrap().len();
    *backend.tool_calls.lock().unwrap() = vec![change(
        json!({ "title": "meeting with jo", "time": "10am" }),
    )];
    model
        .prompt("set up a meeting with jo tmrw 10am")
        .await
        .unwrap();
    let calls = calendar.calls.lock().unwrap().clone();
    assert_eq!(
        calls[before],
        json!({ "action": "move", "title": "meeting with jo", "new_start": "10am" })
    );
    assert!(
        model
            .stats()
            .last_turn
            .as_ref()
            .unwrap()
            .tools_invoked
            .is_empty(),
        "the failed edit isn't the answer; normal routing takes the message"
    );
    // Naming another item edits that one, by title, never the item in play.
    calendar
        .events
        .lock()
        .unwrap()
        .push(("e9".into(), "gym".into(), "tomorrow at 7am".into()));
    *backend.tool_calls.lock().unwrap() = vec![change(json!({ "title": "gym", "time": "8" }))];
    model.prompt("actually make the gym one 8").await.unwrap();
    assert_eq!(
        calendar.calls.lock().unwrap().last().unwrap(),
        &json!({ "action": "move", "title": "gym", "new_start": "8" })
    );
    // The model sometimes puts the item it means in new_title.
    *backend.tool_calls.lock().unwrap() =
        vec![change(json!({ "new_title": "gym", "time": "8:00" }))];
    model
        .prompt("the gym should be at 8 instead")
        .await
        .unwrap();
    // The gym is the item in play now, so it's addressed by id.
    assert_eq!(
        calendar.calls.lock().unwrap().last().unwrap(),
        &json!({ "action": "move", "id": "e9", "new_start": "8:00" })
    );
    *backend.tool_calls.lock().unwrap() = vec![change(json!({ "title": "gym", "delete": true }))];
    model.prompt("cancel the gym").await.unwrap();
    assert_eq!(
        calendar.calls.lock().unwrap().last().unwrap(),
        &json!({ "action": "delete", "id": "e9" })
    );
    // Not about the item: nothing changes.
    let before = calendar.calls.lock().unwrap().len();
    *backend.tool_calls.lock().unwrap() = vec![];
    model
        .prompt("cool, how long do lessons usually take")
        .await
        .unwrap();
    // A time the parser can't read is never applied.
    *backend.tool_calls.lock().unwrap() = vec![change(json!({ "day": "sometime soonish" }))];
    model.prompt("later in the day").await.unwrap();
    assert_eq!(calendar.calls.lock().unwrap().len(), before);
}

#[tokio::test]
async fn item_edits_stay_off_without_llm_tool_calls() {
    let (backend, model, calendar) = item_model();
    let mut model = model.with_llm_tool_calls(false);
    model.prompt(ADD_PIANO).await.unwrap();
    *backend.tool_calls.lock().unwrap() = vec![ToolCall {
        name: "edit".to_owned(),
        arguments: json!({ "delete": true }),
    }];
    model.prompt("pm").await.unwrap();
    assert_eq!(calendar.calls.lock().unwrap().len(), 1, "only the add");
}

#[test]
fn bare_hours_and_am_pm_resolve_like_people_mean_them() {
    use chrono::{NaiveDate, Timelike};
    use fern::tools::productivity::{assume_daytime, parse_datetime_input, resolve_time_near};
    let hour = |raw: &str| assume_daytime(parse_datetime_input(raw).unwrap(), raw).hour();
    // 1-7 without am/pm is the evening; 8-11 the morning; explicit wins.
    assert_eq!(hour("tomorrow at 6"), 18);
    assert_eq!(hour("tomorrow at 7:30"), 19);
    assert_eq!(hour("tomorrow at 9"), 9);
    assert_eq!(hour("tomorrow at 6am"), 6);
    assert_eq!(hour("tomorrow at 18:00"), 18);
    assert_eq!(hour("tomorrow at 12"), 12);
    // "pm"/"am" on their own flip an event's time to the other half of the day.
    let six_am = NaiveDate::from_ymd_opt(2026, 12, 15)
        .unwrap()
        .and_hms_opt(6, 0, 0)
        .unwrap();
    assert_eq!(resolve_time_near("pm", six_am).unwrap().hour(), 18);
    assert_eq!(resolve_time_near("p.m.", six_am).unwrap().hour(), 18);
    assert_eq!(resolve_time_near("am", six_am).unwrap(), six_am);
    let six_pm = six_am + chrono::Duration::hours(12);
    assert_eq!(resolve_time_near("am", six_pm).unwrap(), six_am);
}

#[test]
fn parts_of_the_day_are_understood() {
    use chrono::{Duration, Local, Timelike};
    use fern::tools::productivity::parse_datetime_input;
    let tomorrow = Local::now().date_naive() + Duration::days(1);
    let at = |raw: &str| {
        let dt = parse_datetime_input(raw).unwrap_or_else(|e| panic!("{raw}: {e}"));
        (dt.date(), dt.hour(), dt.minute())
    };
    assert_eq!(at("tomorrow at 6 in the morning"), (tomorrow, 6, 0));
    assert_eq!(at("tomorrow at 7 in the evening"), (tomorrow, 19, 0));
    assert_eq!(at("tomorrow morning at 6:30"), (tomorrow, 6, 30));
    assert_eq!(at("tomorrow afternoon at 3"), (tomorrow, 15, 0));
    assert_eq!(at("tomorrow evening"), (tomorrow, 18, 0));
    assert_eq!(at("tomorrow morning"), (tomorrow, 9, 0));
    assert_eq!(at("tomorrow at 11 at night"), (tomorrow, 23, 0));
    assert_eq!(at("tomorrow at 12 at night").1, 0);
    // Unchanged: explicit times, and "tonight".
    assert_eq!(at("tomorrow at 6pm"), (tomorrow, 18, 0));
    assert_eq!(at("tonight").1, 20);
}

#[test]
fn reminders_split_title_and_time_at_the_longest_time() {
    let route = |q: &str| match fern::tools::try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => c[0].arguments.clone(),
        _ => panic!("no route for {q}"),
    };
    let r = route("remind me to call mom at 7 in the evening");
    assert_eq!(
        (r["title"].as_str(), r["due"].as_str()),
        (Some("call mom"), Some("7 in the evening"))
    );
    let r = route("remind me to stretch tomorrow morning");
    assert_eq!(
        (r["title"].as_str(), r["due"].as_str()),
        (Some("stretch"), Some("tomorrow morning"))
    );
    let r = route("remind me to check in with sam at 5pm");
    assert_eq!(
        (r["title"].as_str(), r["due"].as_str()),
        (Some("check in with sam"), Some("5pm"))
    );
}

#[tokio::test]
async fn how_about_now_repeats_the_last_weather_lookup() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    let log = Arc::clone(&seen);
    model.register_tool(FnTool::new(
        "weather",
        ToolSchema::new(
            "weather",
            "Get the current weather.",
            json!({ "type": "object" }),
        ),
        move |args| {
            log.lock().unwrap().push(args.clone());
            Ok(ToolOutput::Context("Tokyo: clear, 55°F".into()))
        },
    ));
    model.prompt("what's the weather in tokyo").await.unwrap();
    model.prompt("how about now?").await.unwrap();
    // The same lookup again (answered from the 10-minute result cache here).
    let last = model.stats().last_turn.clone().unwrap();
    assert_eq!(last.tools_invoked, vec!["weather".to_owned()]);
    assert_eq!(seen.lock().unwrap().len(), 1, "cached, not fetched again");
    assert!(fern::tools::fast_router::asks_for_now("and right now"));
    assert!(!fern::tools::fast_router::asks_for_now("and tomorrow?"));
}

#[test]
fn new_requests_that_mention_a_day_are_not_follow_ups() {
    use fern::tools::fast_router::follow_up_route;
    assert!(follow_up_route("set up a meeting with jo tomorrow 10am", "calendar").is_none());
    assert!(follow_up_route("and add lunch tomorrow at noon", "calendar").is_none());
    assert!(follow_up_route("i'm so tired tomorrow will be long", "calendar").is_none());
    // Still follow-ups.
    assert!(follow_up_route("and tomorrow?", "calendar").is_some());
    assert!(follow_up_route("tomorrow?", "calendar").is_some());
    assert!(follow_up_route("what about friday", "calendar").is_some());
}

#[test]
fn command_typos_and_a_leading_ad_are_fixed() {
    use fern::tools::fast_router::{correct_typo, expand_shorthand};
    assert_eq!(correct_typo("cancle"), Some("cancel"));
    assert_eq!(correct_typo("volumn"), Some("volume"));
    assert_eq!(correct_typo("wether"), Some("weather"));
    assert_eq!(
        expand_shorthand("ad yoga to my calender on wendesday"),
        "add yoga to my calendar on wednesday"
    );
    // Only at the start: "an ad for shoes" keeps its ad.
    assert_eq!(
        expand_shorthand("show me an ad for shoes"),
        "show me an ad for shoes"
    );
}

#[test]
fn reasoning_before_a_tool_call_is_cut_off() {
    use fern::model::backend::{ToolStream, ToolStreamParser};
    let mut parser = ToolStreamParser::default();
    let line = |delta: &str| format!("data: {{\"choices\":[{{\"delta\":{delta}}}]}}");
    assert_eq!(
        parser.feed(&line("{\"role\":\"assistant\",\"content\":null}")),
        ToolStream::More
    );
    assert_eq!(
        parser.feed(&line("{\"reasoning_content\":\"1. Analyze\"}")),
        ToolStream::Reasoning
    );
}

#[test]
fn changes_to_named_items_and_tools_in_context_pass_the_checks() {
    use fern::tools::needle::validate_call;
    let call = |name: &str, args: Value| ToolCall {
        name: name.to_owned(),
        arguments: args,
    };
    // A named event and a change verb: about the calendar.
    assert_eq!(
        validate_call(
            &call("calendar", json!({ "action": "delete", "title": "yoga" })),
            "cancel the yoga"
        ),
        Some(true)
    );
    // Asking about it isn't a change; a made-up title isn't the user's.
    assert_eq!(
        validate_call(
            &call("calendar", json!({ "action": "delete", "title": "yoga" })),
            "what's yoga"
        ),
        Some(false)
    );
    assert_eq!(
        validate_call(
            &call("calendar", json!({ "action": "delete", "title": "gym" })),
            "cancel the yoga"
        ),
        Some(false)
    );
    // "loud" is about the volume.
    assert_eq!(
        validate_call(
            &call("volume", json!({ "action": "down" })),
            "way too loud, turn it down"
        ),
        Some(true)
    );
}

#[tokio::test]
async fn change_requests_offer_the_calendar_even_without_its_words() {
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    model.register_tool(recording_calendar(Arc::new(Mutex::new(Vec::new()))));
    model.prompt("cancel the yoga").await.unwrap();
    let offers = backend.tool_offers.lock().unwrap().clone();
    assert!(
        offers.iter().any(|o| o.contains(&"calendar".to_owned())),
        "{offers:?}"
    );
}

#[test]
fn moving_to_a_part_of_the_day_keeps_the_day() {
    use chrono::Timelike;
    use fern::tools::productivity::resolve_time_near;
    let fri_10am = chrono::NaiveDate::from_ymd_opt(2026, 12, 18)
        .unwrap()
        .and_hms_opt(10, 0, 0)
        .unwrap();
    for (raw, hour) in [
        ("in the morning", 9),
        ("the afternoon", 14),
        ("afternoon", 14),
        ("the evening", 18),
        ("at night", 20),
    ] {
        let when = resolve_time_near(raw, fri_10am).unwrap();
        assert_eq!((when.date(), when.hour()), (fri_10am.date(), hour), "{raw}");
    }
}

#[tokio::test]
async fn which_one_answers_complete_the_waiting_edit() {
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let log = Arc::clone(&seen);
    let backend = Arc::new(MockBackend::new("which gym, tuesday's or thursday's?"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    );
    model.register_tool(FnTool::new(
        "calendar",
        ToolSchema::new("calendar", "Add, move, or delete calendar events.", json!({ "type": "object" })),
        move |args| {
            log.lock().unwrap().push(args.clone());
            if args.get("start").is_none() {
                Err("several calendar events match: gym Tue 7 AM; gym Thu 7 AM. ask the user which one".into())
            } else {
                Ok(ToolOutput::Direct("moved 'gym' on Home, Thu Dec 17, 8:00-9:00 AM".into()))
            }
        },
    ));
    let edit = |args: Value| ToolCall {
        name: "edit".to_owned(),
        arguments: args,
    };
    *backend.tool_calls.lock().unwrap() = vec![edit(json!({ "title": "gym", "time": "8am" }))];
    model.prompt("move the gym to 8am").await.unwrap();
    *backend.tool_calls.lock().unwrap() = vec![edit(json!({ "which_day": "thursday" }))];
    model.prompt("the thursday one").await.unwrap();
    let calls = seen.lock().unwrap().clone();
    assert_eq!(
        calls.last().unwrap(),
        &json!({ "action": "move", "title": "gym", "start": "thursday", "new_start": "8am" }),
        "the answer completes the earlier request: {calls:?}"
    );
    // The model is told what it's answering.
    let request = backend
        .tool_requests
        .lock()
        .unwrap()
        .last()
        .cloned()
        .unwrap();
    assert!(
        request.contains("[the user was asked which item they meant"),
        "{request}"
    );
}

#[test]
fn music_requests_route_to_play_pause_or_play_by_name() {
    let route = |q: &str| match fern::tools::try_fast_route(q) {
        Some(FastRoute::ToolCalls(c)) => Some((c[0].name.clone(), c[0].arguments.clone())),
        _ => None,
    };
    for q in [
        "play music",
        "play some music",
        "put on some music",
        "resume",
        "play something",
    ] {
        assert_eq!(route(q).unwrap().1, json!({ "action": "play" }), "{q}");
    }
    for q in ["pause the music", "stop the music", "pause"] {
        assert_eq!(route(q).unwrap().1, json!({ "action": "pause" }), "{q}");
    }
    assert_eq!(
        route("play taylor swift").unwrap().1,
        json!({ "action": "play", "query": "taylor swift" })
    );
    assert_eq!(
        route("put on my workout playlist").unwrap().1,
        json!({ "action": "play", "query": "my workout playlist" })
    );
    assert_eq!(
        route("play the weeknd on spotify").unwrap().1,
        json!({ "action": "play", "query": "the weeknd", "app": "Spotify" })
    );
    // Names after "play" aren't spell-fixed ("weeknd" isn't "weekend").
    assert_eq!(
        fern::tools::fast_router::expand_shorthand("play the weeknd"),
        "play the weeknd"
    );
    // Not music.
    assert!(route("play a game with me").is_none());
    assert_eq!(route("next song").unwrap().1, json!({ "action": "next" }));
}

#[tokio::test]
async fn the_media_tool_plays_pauses_and_plays_by_name() {
    use fern::{MediaControlTool, SystemBackend, system::MediaAction};
    #[derive(Default)]
    struct Player {
        seen: Mutex<Vec<String>>,
    }
    impl SystemBackend for Player {
        fn name(&self) -> &'static str {
            "test"
        }
        fn media(
            &self,
            action: MediaAction,
            _: Option<String>,
        ) -> BoxFuture<'_, Result<String, String>> {
            self.seen.lock().unwrap().push(format!("{action:?}"));
            Box::pin(async { Ok("ok".to_owned()) })
        }
        fn media_play(
            &self,
            query: String,
            _: Option<String>,
        ) -> BoxFuture<'_, Result<String, String>> {
            self.seen.lock().unwrap().push(format!("play {query}"));
            Box::pin(async { Ok("ok".to_owned()) })
        }
    }
    let player = Arc::new(Player::default());
    let tool = MediaControlTool::new().with_backend(Arc::clone(&player) as Arc<dyn SystemBackend>);
    for args in [
        json!({ "action": "play" }),
        json!({ "action": "pause" }),
        json!({ "action": "play_pause" }),
        json!({ "action": "play", "query": "lofi beats" }),
    ] {
        tool.execute(args).await.unwrap();
    }
    assert_eq!(
        player.seen.lock().unwrap().clone(),
        vec!["Play", "Pause", "PlayPause", "play lofi beats"]
    );
}

#[test]
fn half_instant_compound_requests_go_to_the_model_whole() {
    // Only the reminder half is instant: routing the whole as a reminder
    // would drop the event.
    assert!(
        fern::tools::try_fast_route("add dentist friday at 2 and remind me thursday to confirm")
            .is_none()
    );
    // Both halves instant: both calls.
    match fern::tools::try_fast_route("pause the music and set a timer for 5 minutes") {
        Some(FastRoute::ToolCalls(calls)) => assert_eq!(calls.len(), 2),
        other => panic!("{other:?}"),
    }
}

#[test]
fn creating_a_named_event_passes_the_checks_without_the_word_calendar() {
    use fern::tools::needle::validate_call;
    let create = |title: &str| ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "create", "title": title, "start": "friday at 2" }),
    };
    let q = "add dentist friday at 2 and remind me thursday to confirm";
    assert_eq!(validate_call(&create("dentist"), q), Some(true));
    // A reminder's wording isn't an event to create.
    assert_eq!(
        validate_call(&create("confirm"), "remind me friday at 2 to confirm"),
        Some(false)
    );
}

#[test]
fn a_leading_its_reads_as_it_is() {
    match fern::tools::try_fast_route("its too quiet") {
        Some(FastRoute::ToolCalls(c)) => assert_eq!(c[0].arguments["action"], "up"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn calls_use_saved_memories_for_home_and_people() {
    struct Flat;
    impl fern::tools::semantic::Embed for Flat {
        fn embed(&self, _: &str) -> Vec<f32> {
            vec![1.0]
        }
    }
    let path = std::env::temp_dir().join(format!("fern-refs-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let store = MemoryStore::load(&path).unwrap();
    store.set("home city", "denver").unwrap();
    store.set("paris trip", "march 3").unwrap();
    let mut needle = Needle::without_engine().with_embedder(Arc::new(Flat));
    needle.register_tool(fern::WeatherTool::new());
    needle.set_memory(store);
    let weather = |location: &str| ToolCall {
        name: "weather".to_owned(),
        arguments: json!({ "location": location }),
    };
    assert_eq!(
        needle.with_memory_references(weather("home")).arguments,
        json!({ "location": "denver" })
    );
    // A real place stays itself, even with a memory named after it.
    assert_eq!(
        needle.with_memory_references(weather("paris")).arguments,
        json!({ "location": "paris" })
    );
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn facts_said_in_passing_are_offered_to_memory() {
    use fern::context::facts::Autosave;
    let path = std::env::temp_dir().join(format!("fern-autosave-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(path.with_extension("declined.json"));
    let store = MemoryStore::load(&path).unwrap();
    let backend = Arc::new(MockBackend::new("nice, denver's great."));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_memory_store(store.clone())
    .with_memory_autosave(Autosave::Ask);
    model.register_tool(MemoryTool::new(store.clone()));

    let reply = model.prompt("i live in denver").await.unwrap();
    assert!(
        reply.ends_with("want me to remember that your home city is denver?"),
        "{reply}"
    );
    assert_eq!(store.get("home city"), None);
    let reply = model.prompt("yes").await.unwrap();
    assert_eq!(reply, "got it, your home city is denver");
    assert_eq!(store.get("home city").as_deref(), Some("denver"));
    // Marked with what was said, for /memory review.
    let learned = store.learned();
    assert_eq!(learned.len(), 1);
    assert_eq!(
        learned[0].1.learned_from.as_deref(),
        Some("i live in denver")
    );
    // It can be undone like any other change.
    model.prompt("undo that").await.unwrap();
    assert_eq!(store.get("home city"), None);

    // Turned down: not offered again, even in a later session.
    let reply = model.prompt("my favorite band is boygenius").await.unwrap();
    assert!(reply.contains("want me to remember"), "{reply}");
    assert_eq!(model.prompt("nah").await.unwrap(), "ok, i won't");
    let mut later = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_memory_store(store.clone())
    .with_memory_autosave(Autosave::Ask);
    later.register_tool(MemoryTool::new(store.clone()));
    let reply = later.prompt("my favorite band is boygenius").await.unwrap();
    assert!(!reply.contains("want me to remember"), "{reply}");

    // Anything other than yes or no drops the offer and is handled as usual.
    let reply = later.prompt("my dog's name is biscuit").await.unwrap();
    assert!(
        reply.contains("want me to remember that your dog is biscuit"),
        "{reply}"
    );
    later.prompt("what's the weather like").await.unwrap();
    assert_eq!(store.get("dog"), None);
    assert_eq!(later.prompt("yes").await.unwrap(), "nice, denver's great.");

    // Quiet: saved right away, and a new value replaces the old one.
    let mut quiet = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_memory_store(store.clone())
    .with_memory_autosave(Autosave::Quiet);
    quiet.register_tool(MemoryTool::new(store.clone()));
    store.set("home city", "denver").unwrap();
    // Replacing what's saved is asked about, even when quiet.
    let reply = quiet.prompt("i just moved to austin").await.unwrap();
    assert!(
        reply.ends_with("want me to update your home city to austin?"),
        "{reply}"
    );
    assert_eq!(store.get("home city").as_deref(), Some("denver"));
    let reply = quiet.prompt("yes").await.unwrap();
    assert_eq!(reply, "updated your home city from denver to austin");
    assert_eq!(store.get("home city").as_deref(), Some("austin"));
    // Something new is saved right away.
    let reply = quiet.prompt("my favorite color is green").await.unwrap();
    assert!(
        reply.ends_with("(got it, your favorite color is green)"),
        "{reply}"
    );
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(path.with_extension("declined.json"));
}

#[tokio::test]
async fn repeated_hints_lead_to_one_question_about_home() {
    use fern::context::facts::Autosave;
    let path = std::env::temp_dir().join(format!("fern-hints-{}.json", std::process::id()));
    for f in ["hints.json", "declined.json"] {
        let _ = std::fs::remove_file(path.with_extension(f));
    }
    let _ = std::fs::remove_file(&path);
    let store = MemoryStore::load(&path).unwrap();
    let backend = Arc::new(MockBackend::new("brr, stay warm."));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_memory_store(store.clone())
    .with_memory_autosave(Autosave::Ask);
    model.register_tool(MemoryTool::new(store.clone()));

    // One hint isn't enough to ask.
    let reply = model
        .prompt("ugh it's freezing here in denver")
        .await
        .unwrap();
    assert!(!reply.contains("home?"), "{reply}");
    let reply = model.prompt("so windy here in denver, wow").await.unwrap();
    assert!(
        reply.ends_with("is denver home? i'll use it for things like the weather."),
        "{reply}"
    );
    assert_eq!(
        model.prompt("yep").await.unwrap(),
        "got it, your home city is denver"
    );
    assert_eq!(store.get("home city").as_deref(), Some("denver"));
    // Settled: no more questions about it.
    let reply = model.prompt("snowing here in denver again").await.unwrap();
    assert!(!reply.contains("home?"), "{reply}");
    for f in ["hints.json", "declined.json"] {
        let _ = std::fs::remove_file(path.with_extension(f));
    }
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn this_means_the_page_on_screen() {
    use fern::context::screen::{ScreenItem, ScreenSource};
    struct Tab;
    impl ScreenSource for Tab {
        fn current(&self) -> BoxFuture<'_, Option<ScreenItem>> {
            Box::pin(async {
                Some(ScreenItem {
                    app: "Safari".into(),
                    title: "Lease terms explained".into(),
                    url: Some("https://example.com/lease".into()),
                    ..ScreenItem::default()
                })
            })
        }
    }
    struct Recorder(&'static str, ToolSchema, Arc<Mutex<Vec<Value>>>);
    impl Tool for Recorder {
        fn id(&self) -> &str {
            self.0
        }
        fn schema(&self) -> &ToolSchema {
            &self.1
        }
        fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
            self.2.lock().unwrap().push(args);
            Box::pin(async { Ok(ToolOutput::Direct("ok".into())) })
        }
    }
    let seen = Arc::new(Mutex::new(Vec::new()));
    let reminders_schema = ToolSchema::new(
        "reminders",
        "Reminders.",
        json!({ "type": "object", "properties": { "action": {}, "title": {}, "due": {}, "notes": {} } }),
    );
    let mut needle = Needle::without_engine().with_screen(Arc::new(Tab));
    needle.register_tool(Recorder(
        "read_page",
        fern::tools::ReadPageTool::new().schema().clone(),
        Arc::clone(&seen),
    ));
    needle.register_tool(Recorder("reminders", reminders_schema, Arc::clone(&seen)));
    let call = |name: &str, args: Value| ToolCall {
        name: name.into(),
        arguments: args,
    };
    needle
        .execute_calls(vec![call("read_page", json!({ "url": "this page" }))])
        .await
        .unwrap();
    needle
        .execute_calls(vec![call(
            "reminders",
            json!({ "action": "create", "title": "this", "due": "tomorrow" }),
        )])
        .await
        .unwrap();
    // A real title stays as it is.
    needle
        .execute_calls(vec![call(
            "reminders",
            json!({ "action": "create", "title": "call mom" }),
        )])
        .await
        .unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen[0], json!({ "url": "https://example.com/lease" }));
    assert_eq!(
        seen[1],
        json!({ "action": "create", "title": "Lease terms explained", "due": "tomorrow", "notes": "https://example.com/lease" })
    );
    assert_eq!(seen[2], json!({ "action": "create", "title": "call mom" }));
}

#[tokio::test]
async fn conversations_worth_recalling_are_summarized_when_they_end() {
    use fern::context::facts::Autosave;
    let path = std::env::temp_dir().join(format!("fern-summary-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let store = MemoryStore::load(&path).unwrap();
    let session = |reply: &str, mode: Autosave| {
        Model::with_components(
            Arc::new(MockBackend::new(reply)) as Arc<dyn LlmBackend>,
            "sys",
            Needle::without_engine(),
        )
        .with_memory_store(store.clone())
        .with_memory_autosave(mode)
    };
    let summary = "decided on luigi's for friday dinner with maya";
    let mut model = session(summary, Autosave::Ask);
    // Too short to bother.
    model.prompt("any good pizza places").await.unwrap();
    assert_eq!(model.summarize_session().await.unwrap(), None);
    model.prompt("luigi's or tony's?").await.unwrap();
    model
        .prompt("ok luigi's it is, friday with maya")
        .await
        .unwrap();
    assert_eq!(
        model.summarize_session().await.unwrap().as_deref(),
        Some(summary)
    );
    let learned = store.learned();
    assert_eq!(learned.len(), 1);
    assert!(learned[0].0.starts_with("conversation on "));
    assert_eq!(learned[0].1.value, summary);
    assert!(learned[0].1.expires_at.is_some());

    // Nothing worth keeping, or autosave off: nothing saved.
    for (reply, mode) in [("nothing", Autosave::Ask), (summary, Autosave::Off)] {
        let mut other = session(reply, mode);
        for q in ["hi", "how are you", "tell me a joke"] {
            other.prompt(q).await.unwrap();
        }
        assert_eq!(other.summarize_session().await.unwrap(), None);
    }
    assert_eq!(store.learned().len(), 1);
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn requests_the_tool_model_works_out_are_learned() {
    let path = std::env::temp_dir().join(format!("fern-learned-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_learning(path.clone());
    let seen = Arc::new(Mutex::new(Vec::new()));
    model.register_tool(recording_calendar(Arc::clone(&seen)));
    *backend.tool_calls.lock().unwrap() = vec![ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "create", "title": "piano practice", "start": "tomorrow at 6pm" }),
    }];
    model
        .prompt("pencil in piano practice tomorrow at 6pm on my calendar")
        .await
        .unwrap();
    assert_eq!(seen.lock().unwrap().len(), 1);
    // Small talk next: nothing learned from it, and the example stays.
    model.prompt("thanks").await.unwrap();
    let learned = fern::tools::learned::Learned::load(&path);
    assert_eq!(
        learned.examples,
        vec![fern::tools::learned::LearnedExample {
            tool: "calendar".into(),
            text: "pencil in piano practice tomorrow at 6pm on my calendar".into(),
            action: Some("create".into()),
        }]
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn todays_weekday_means_today_while_the_time_is_ahead() {
    use chrono::NaiveDate;
    use fern::tools::productivity::parse_datetime_from;
    // Tuesday Dec 15 2026, 6:30 am.
    let now = NaiveDate::from_ymd_opt(2026, 12, 15)
        .unwrap()
        .and_hms_opt(6, 30, 0)
        .unwrap();
    let at = |s: &str| {
        parse_datetime_from(s, now)
            .unwrap()
            .format("%m-%d %H:%M")
            .to_string()
    };
    assert_eq!(at("tuesday at 7am"), "12-15 07:00");
    assert_eq!(at("tuesday 6am"), "12-22 06:00");
    assert_eq!(at("tuesday"), "12-22 09:00");
    assert_eq!(at("next tuesday at 7am"), "12-22 07:00");
    assert_eq!(at("this tuesday at 8pm"), "12-15 20:00");
    assert_eq!(at("wednesday at 7am"), "12-16 07:00");
    assert_eq!(at("next wednesday at 7am"), "12-23 07:00");
    assert_eq!(at("tuesday morning"), "12-15 09:00");
}

#[test]
fn facts_asked_to_be_saved_are_read_without_the_ask() {
    use fern::context::facts::{requested_fact, stated_fact};
    let kv = |f: Option<fern::context::facts::Fact>| f.map(|f| (f.key, f.value));
    let pair = |k: &str, v: &str| Some((k.to_owned(), v.to_owned()));
    assert_eq!(
        kv(requested_fact("my name is alex update it")),
        pair("name", "alex")
    );
    assert_eq!(
        kv(requested_fact("my name is alex, please update that")),
        pair("name", "alex")
    );
    assert_eq!(
        kv(requested_fact("update my name to alex")),
        pair("name", "alex")
    );
    assert_eq!(
        kv(requested_fact("change my home city to austin")),
        pair("home city", "austin")
    );
    assert_eq!(
        kv(requested_fact("remember that my dog's name is biscuit")),
        pair("dog", "biscuit")
    );
    // No ask: offered, not saved outright.
    assert_eq!(kv(requested_fact("my name is alex")), None);
    assert_eq!(kv(requested_fact("update my password to hunter2")), None);
    assert_eq!(kv(requested_fact("update it")), None);
    // An offer never includes the ask.
    assert_eq!(
        kv(stated_fact("my name is alex update it")),
        pair("name", "alex")
    );
}

#[test]
fn respellings_of_a_value_just_said_are_corrections() {
    use fern::context::facts::corrected_value;
    assert_eq!(corrected_value("alex", "alxe").as_deref(), Some("alex"));
    assert_eq!(
        corrected_value("no, it's alex", "alxe").as_deref(),
        Some("alex")
    );
    assert_eq!(corrected_value("thanks", "alxe"), None);
    assert_eq!(corrected_value("alxe", "alxe"), None);
    assert_eq!(corrected_value("ok", "denver"), None);
    assert_eq!(corrected_value("what's the weather", "denver"), None);
}

#[test]
fn memory_keys_drop_my() {
    use fern::context::memory::canonical_key;
    assert_eq!(canonical_key("my name"), "name");
    assert_eq!(canonical_key("user's home city"), "home city");
    assert_eq!(canonical_key("name"), "name");
    assert_eq!(canonical_key("my"), "my");
}

#[test]
fn weather_days_are_worked_out_from_the_words() {
    use chrono::NaiveDate;
    use fern::tools::web::forecast_days;
    // Tuesday.
    let today = NaiveDate::from_ymd_opt(2026, 12, 15).unwrap();
    let d = |y, m, day| NaiveDate::from_ymd_opt(y, m, day).unwrap();
    assert_eq!(forecast_days("", today), Ok(None));
    assert_eq!(forecast_days("today", today), Ok(None));
    let (days, at) = forecast_days("tomorrow", today).unwrap().unwrap();
    assert_eq!((days, at), (vec![d(2026, 12, 16)], None));
    let (days, at) = forecast_days("tomorrow at 4pm", today).unwrap().unwrap();
    assert_eq!(days, vec![d(2026, 12, 16)]);
    assert_eq!(
        at.map(|t| t.format("%H:%M").to_string()).as_deref(),
        Some("16:00")
    );
    let (days, _) = forecast_days("this weekend", today).unwrap().unwrap();
    assert_eq!(days, vec![d(2026, 12, 19), d(2026, 12, 20)]);
    assert!(forecast_days("in 30 days", today).is_err());
    assert!(forecast_days("purple", today).is_err());
}

#[test]
fn forecasts_read_as_a_line_per_day() {
    use fern::tools::web::{Place, describe_forecast};
    let place = Place {
        name: "Boston".into(),
        latitude: 42.36,
        longitude: -71.06,
        fahrenheit: true,
    };
    let body = serde_json::json!({
        "daily": {
            "time": ["2026-12-16"],
            "weather_code": [61],
            "temperature_2m_max": [52.4],
            "temperature_2m_min": [40.6],
            "precipitation_probability_max": [70],
            "wind_speed_10m_max": [12.2]
        },
        "hourly": {
            "time": ["2026-12-16T15:00", "2026-12-16T16:00"],
            "temperature_2m": [50.0, 49.0],
            "apparent_temperature": [46.0, 44.0],
            "precipitation_probability": [55, 60],
            "weather_code": [61, 61]
        }
    });
    let at = chrono::NaiveTime::from_hms_opt(16, 30, 0);
    assert_eq!(
        describe_forecast(&place, &body, at).unwrap(),
        "Boston, Wed Dec 16: light rain, high 52°F, low 41°F, 70% chance of rain, wind up to 12 mph\nat 4 PM: light rain, 49°F (feels like 44°F), 60% chance of rain"
    );
}

#[tokio::test]
#[ignore = "network"]
async fn weather_forecasts_live() {
    use fern::tools::Tool;
    let tool = fern::tools::web::WeatherTool::new();
    for args in [
        serde_json::json!({"location": "boston", "day": "tomorrow at 4pm"}),
        serde_json::json!({"location": "boston"}),
        serde_json::json!({"location": "boston", "day": "this weekend"}),
    ] {
        println!(
            "{args} -> {:?}",
            tool.execute(args.clone())
                .await
                .map(|o| o.as_str().to_owned())
        );
    }
}

#[test]
fn follow_ups_merge_new_details_into_the_last_call() {
    let mut needle = Needle::without_engine();
    needle.register_tool(fern::tools::web::WeatherTool::new());
    needle.register_tool(fern::VolumeTool::new());
    let weather = ToolCall {
        name: "weather".into(),
        arguments: json!({ "location": "" }),
    };
    let merged =
        |req: &str, prev: &ToolCall| needle.merge_follow_up(req, prev).map(|c| c.arguments);
    assert_eq!(
        merged("and tomorrow?", &weather),
        Some(json!({ "location": "", "day": "tomorrow" }))
    );
    let tomorrow = ToolCall {
        name: "weather".into(),
        arguments: json!({ "location": "", "day": "tomorrow" }),
    };
    assert_eq!(
        merged("what about in boston", &tomorrow),
        Some(json!({ "location": "boston", "day": "tomorrow" }))
    );
    // Nothing new, or a whole new request: not a follow-up.
    assert_eq!(merged("thanks", &weather), None);
    assert_eq!(
        merged("can you tell me who won the world series in 1998", &weather),
        None
    );
    let volume = ToolCall {
        name: "volume".into(),
        arguments: json!({ "action": "set", "level": 30 }),
    };
    assert_eq!(
        merged("make it 50 instead", &volume),
        Some(json!({ "action": "set", "level": 50 }))
    );
}

#[test]
fn plain_questions_about_a_memory_find_it() {
    use fern::context::facts::asked_memory;
    let keys: Vec<String> = [
        "name",
        "home city",
        "dog",
        "locker number",
        "mom's birthday",
        "wifi_password",
    ]
    .map(String::from)
    .to_vec();
    let asked = |q: &str| asked_memory(q, &keys);
    assert_eq!(
        asked("what's my name?"),
        Some(("name".into(), "name".into()))
    );
    assert_eq!(
        asked("whats my locker"),
        Some(("locker number".into(), "locker number".into()))
    );
    assert_eq!(
        asked("when's my mom's birthday again"),
        Some(("mom's birthday".into(), "mom's birthday".into()))
    );
    assert_eq!(
        asked("what's my dog's name"),
        Some(("dog".into(), "dog".into()))
    );
    assert_eq!(
        asked("what's my wifi password"),
        Some(("wifi_password".into(), "wifi password".into()))
    );
    // Not about a saved memory, or not a plain question about one.
    assert_eq!(asked("what's my schedule today"), None);
    assert_eq!(asked("what's the weather in my home city"), None);
    assert_eq!(asked("my name"), None);
}

#[test]
fn a_move_needs_more_evidence_than_a_first_home_city() {
    use fern::context::facts::{HINT_THRESHOLD, Hints, MOVE_THRESHOLD, STRONG_HINT};
    let mut hints = Hints::default();
    // "here in austin" twice: enough for a first guess, not for a move.
    assert_eq!(
        hints.add_until("home city", "austin", STRONG_HINT, "d1", MOVE_THRESHOLD),
        None
    );
    assert_eq!(
        hints.add_until("home city", "austin", STRONG_HINT, "d1", MOVE_THRESHOLD),
        None
    );
    const { assert!(2 * STRONG_HINT >= HINT_THRESHOLD) };
    assert_eq!(
        hints
            .add_until("home city", "austin", STRONG_HINT, "d2", MOVE_THRESHOLD)
            .as_deref(),
        Some("austin")
    );
}

#[tokio::test]
#[ignore = "network"]
async fn local_news_live() {
    use fern::tools::Tool;
    let tool = fern::tools::reading::NewsTool::new(Vec::new());
    let out = tool.execute(serde_json::json!({"place": "boston"})).await;
    println!(
        "{:?}",
        out.map(|o| o.as_str().chars().take(600).collect::<String>())
    );
    let out = tool.execute(serde_json::json!({"place": "local"})).await;
    println!("{:?}", out.map(|o| o.as_str().to_owned()));
}

#[test]
fn research_claims_are_checked_against_their_sources() {
    use fern::tools::reading::{refine_query, unsupported_claims};
    let sources = "sources:\n[1] A (https://a.example)\n[2] B (https://b.example)\n\npassages:\n[1] Standing desks reduced lower back pain in a 2018 trial of 120 office workers.\n[2] Experts recommend alternating between sitting and standing every 30 minutes.";
    // Backed up: nothing flagged.
    assert!(unsupported_claims("A 2018 trial found standing desks reduced back pain [1]. Alternate sitting and standing every 30 minutes [2].", sources).is_empty());
    // A number that isn't in the cited passage, and a claim from nowhere.
    let flagged = unsupported_claims(
        "Standing desks cut back pain by 54% [1]. They also cure insomnia and boost metabolism dramatically [2]. Hope that helps!",
        sources,
    );
    assert_eq!(flagged.len(), 2, "{flagged:?}");
    assert!(flagged[0].starts_with("Standing desks cut back pain by 54%"));
    assert!(flagged[1].contains("insomnia"));
    // No research passages: nothing to check against.
    assert!(unsupported_claims("It costs $5 [1].", "no web results").is_empty());
    assert_eq!(
        refine_query("what do experts say about standing desks for back pain?"),
        "standing desks back pain"
    );
    assert_eq!(refine_query("is it worth it"), "is it worth it");
}

#[tokio::test]
#[ignore = "network"]
async fn research_live() {
    use fern::tools::Tool;
    let tool = fern::tools::reading::ResearchTool::new(fern::WebSearchTool::new());
    let out = tool
        .execute(serde_json::json!({"question": "are standing desks good for back pain"}))
        .await;
    println!(
        "{:?}",
        out.map(|o| o.as_str().chars().take(900).collect::<String>())
    );
}

#[tokio::test]
async fn this_means_the_selection_or_the_document_on_screen() {
    use fern::context::screen::{ScreenItem, ScreenSource};
    let dir = std::env::temp_dir().join(format!("fern-doc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let doc = dir.join("notes.md");
    std::fs::write(
        &doc,
        "# Trip\n\nPack the blue tent and two sleeping bags.\n\nLeave by 7am on Saturday.",
    )
    .unwrap();
    let other = dir.join("secret.txt");
    std::fs::write(&other, "not for reading").unwrap();
    struct Editor(std::path::PathBuf);
    impl ScreenSource for Editor {
        fn current(&self) -> BoxFuture<'_, Option<ScreenItem>> {
            let path = self.0.clone();
            Box::pin(async move {
                Some(ScreenItem {
                    app: "TextEdit".into(),
                    title: "notes.md".into(),
                    selection: Some("sleeping bags".into()),
                    document: Some(path),
                    ..ScreenItem::default()
                })
            })
        }
    }
    let mut needle = Needle::without_engine().with_screen(Arc::new(Editor(doc.clone())));
    needle.register_tool(fern::tools::ReadPageTool::new());
    needle.register_tool(fern::WebSearchTool::new());
    // "search this": the selected words.
    let search = needle
        .with_screen_references(ToolCall {
            name: "web_search".into(),
            arguments: json!({ "query": "this" }),
        })
        .await;
    assert_eq!(search.arguments["query"], "sleeping bags");
    // "summarize this": the document, read from disk.
    let read = needle
        .execute_calls(vec![ToolCall {
            name: "read_page".into(),
            arguments: json!({ "url": "this" }),
        }])
        .await
        .unwrap();
    assert!(
        read[0].output.as_str().contains("blue tent"),
        "{}",
        read[0].output.as_str()
    );
    // Any other local file is refused.
    let refused = needle
        .execute_calls(vec![ToolCall {
            name: "read_page".into(),
            arguments: json!({ "url": format!("file://{}", other.display()) }),
        }])
        .await
        .unwrap();
    assert!(!refused[0].output.as_str().contains("not for reading"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_misspelled_name_is_retried_as_the_closest_listed_one() {
    use fern::tools::needle::closest_listed_value;
    let call = ToolCall {
        name: "calendar".into(),
        arguments: json!({ "action": "create", "title": "gym", "start": "6pm", "calendar": "wrok" }),
    };
    let error = "tool 'calendar' error: no calendar named 'wrok' (calendars: Home, Work, School)";
    let fixed = closest_listed_value(&call, error).unwrap();
    assert_eq!(fixed.arguments["calendar"], "Work");
    assert_eq!(fixed.arguments["title"], "gym");
    // Nothing close, or no list: no guess.
    let far = ToolCall {
        name: "calendar".into(),
        arguments: json!({ "calendar": "fitness" }),
    };
    assert!(
        closest_listed_value(&far, "no calendar named 'fitness' (calendars: Home, Work)").is_none()
    );
    assert!(closest_listed_value(&call, "no calendar named 'wrok'").is_none());
}

#[tokio::test]
async fn no_i_meant_teaches_the_right_tool() {
    use fern::tools::learned::{Learned, LearnedExample};
    let path = std::env::temp_dir().join(format!("fern-learned-fix-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let backend = Arc::new(MockBackend::new("ok"));
    let mut model = Model::with_components(
        Arc::clone(&backend) as Arc<dyn LlmBackend>,
        "sys",
        Needle::without_engine(),
    )
    .with_learning(path.clone());
    let seen = Arc::new(Mutex::new(Vec::new()));
    model.register_tool(recording_calendar(Arc::clone(&seen)));
    model.register_tool(FnTool::new(
        "weather",
        ToolSchema::new(
            "weather",
            "Get the weather.",
            json!({ "type": "object", "properties": { "location": { "type": "string" } } }),
        ),
        |_| Ok(ToolOutput::Context("sunny".into())),
    ));
    *backend.tool_calls.lock().unwrap() = vec![ToolCall {
        name: "calendar".to_owned(),
        arguments: json!({ "action": "today" }),
    }];
    model.prompt("how's my calendar today").await.unwrap();
    *backend.tool_calls.lock().unwrap() = vec![ToolCall {
        name: "weather".to_owned(),
        arguments: json!({}),
    }];
    model.prompt("no, i meant the weather").await.unwrap();
    let learned = Learned::load(&path);
    let example = |tool: &str, action: Option<&str>| LearnedExample {
        tool: tool.into(),
        text: "how's my calendar today".into(),
        action: action.map(str::to_owned),
    };
    assert!(
        learned.examples.contains(&example("weather", None)),
        "{learned:?}"
    );
    assert!(
        !learned
            .examples
            .contains(&example("calendar", Some("today")))
    );
    assert!(
        learned
            .counters
            .contains(&example("calendar", Some("today")))
    );
    // The correction itself isn't learned as a way of asking.
    assert!(!learned.examples.iter().any(|e| e.text.contains("i meant")));
    let _ = std::fs::remove_file(&path);
}

/// Speaks one reply with the Caramel-2 voice, start to finish (plays audio).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs Caramel-2 installed; plays audio"]
async fn caramel_voice_speaks_a_reply() {
    let dir = fern::voice::caramel::default_dir();
    assert_eq!(fern::voice::caramel::missing(&dir), None);
    let quality = std::env::var("FERN_CARAMEL_QUALITY").unwrap_or_else(|_| "best".to_owned());
    let tts = fern::TtsEngine::new(None).with_caramel(dir, "caramel-2-female", &quality);
    let started = std::time::Instant::now();
    tts.prepare();
    // Loads and warms up in the background; replies before then wait for it.
    // Progress while it loads, for the status bar.
    let mut stages = Vec::new();
    while let Some(fern::voice::VoiceState::Loading(what, _)) = tts.caramel_state() {
        if stages.last() != Some(&what) {
            stages.push(what);
        }
        if started.elapsed().as_secs() >= 60 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    println!(
        "loaded in {:.1}s ({})",
        started.elapsed().as_secs_f32(),
        stages.join(" -> ")
    );
    assert!(stages.contains(&"loading voice") && stages.contains(&"warming up voice"));
    assert_eq!(tts.caramel_problem(), None);
    assert!(tts.caramel_ready());
    let spoken = std::time::Instant::now();
    for sentence in ["timer set for 30 minutes", "volume at 40", "done"] {
        // Separate short replies, as they come.
        tts.enqueue(sentence);
        tts.wait_idle().await;
    }
    println!(
        "spoke three sentences in {:.1}s",
        spoken.elapsed().as_secs_f32()
    );
}
