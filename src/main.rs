use std::{
    env,
    io::{self, Write},
    sync::Arc,
};

use fern::{
    FernConfig, FernError, MemoryStore, Model, Needle, OpenAiCompatBackend, SentenceChunker,
    SttProvider, TtsEngine, WakeWordDetector, WhisperCliStt, WhisperServerStt, build_tools,
    cli::theme::{self, accent, muted},
    doctor_report, probe_endpoint, run_http_server, run_repl, start_trigger,
};

// Usage descriptions macOS requires before prompting for Calendar/Reminders access.
#[cfg(all(fern_macos, feature = "eventkit"))]
embed_plist::embed_info_plist!("../Info.plist");

/// Fern's persona: a warm, quick friend texting back. Kept short so it stays in
/// the cached prompt prefix and small models actually follow it.
const SYSTEM_PROMPT: &str = "you are fern, the user's personal assistant, living on their computer. \
talk like a sharp, warm friend texting back: lowercase, plain text, usually one or two short sentences. \
answer first. skip greetings, filler, and sign-offs; don't announce what you're doing or recap the question. \
be easygoing and lightly dry when it fits, never forced or over-eager. no emojis unless the user uses them first. \
no markdown, lists, or em dashes; links are fine. \
each message may include background info (time, device status, memories) and tool results. \
use background info only when it answers what was asked and never bring it up on your own. \
when a tool gives you real data, use its specifics (names, times, places) naturally, and never invent details you weren't given. \
if you don't know something about the user's life, say so briefly instead of guessing. \
don't volunteer offers to do things; just respond. when asked for ideas or advice, give one or two concrete ones. \
if asked how you are, answer like a person would, briefly, and turn it back to them. \
don't flatter or over-agree. if asked what you are, keep it light and don't name labs, models, or software.";

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("{}{err}", fern::cli::theme::error_prefix());
        std::process::exit(1);
    }
}

async fn run() -> Result<(), FernError> {
    // JSON Schema for the settings file (editor autocomplete/validation).
    if env::args().nth(1).as_deref() == Some("--config-schema") {
        println!("{:#}", fern::settings::json_schema());
        return Ok(());
    }
    let config = FernConfig::load()?;
    theme::set_mode(config.theme);
    let mut args: Vec<String> = env::args().skip(1).collect();
    // `--plain` forces the line-based REPL even in a terminal.
    let plain = args.first().map(String::as_str) == Some("--plain");
    if plain {
        args.remove(0);
    }

    // Capability report; runs before loading weights so it works on a fresh install.
    if args.first().map(String::as_str) == Some("--doctor") {
        let reachable = probe_endpoint(&config.endpoint).await;
        let mut report = doctor_report(&config, reachable);
        if let Some(tool) = config.to_tool_backend_config() {
            let ok = probe_endpoint(&tool.endpoint).await == Some(true);
            let mark = if ok { "ok" } else { "--" };
            report.push_str(&format!("  {mark} tool server reachable\n"));
        }
        print!("{}", fern::cli::style_report(&report));
        return Ok(());
    }

    let memory = MemoryStore::load(&config.memory_path)?;
    let backend = OpenAiCompatBackend::new(config.to_backend_config())?;
    let tool_backend: Option<Arc<dyn fern::LlmBackend>> = match config.to_tool_backend_config() {
        Some(cfg) => Some(Arc::new(OpenAiCompatBackend::new(cfg)?)),
        None => None,
    };
    let mut needle = Needle::load_with_config(&config.weights_path, config.to_needle_config())?;
    if config.screen_context {
        needle = needle.with_screen(Arc::new(fern::context::screen::FrontApp::new(
            config.screen_context_exclude.clone(),
        )));
    }
    let learned_path = config.memory_path.with_file_name("learned_examples.json");
    if config.learn_from_log {
        needle = needle.with_learned(fern::tools::learned::Learned::load(&learned_path));
    }
    match config.semantic_embedder() {
        Some(Ok(embedder)) => needle = needle.with_embedder(embedder),
        // Keyword ranking still works; say why meaning-based ranking is off.
        Some(Err(e)) => eprintln!(
            "{}",
            theme::paint_err(&format!("ranking tools by keywords: {e}"), muted())
        ),
        None => {}
    }

    let mut model = Model::with_components(Arc::new(backend), SYSTEM_PROMPT, needle)
        .with_max_history(config.max_history_messages)
        .with_max_history_tokens(config.max_history_tokens)
        .with_memory_store(memory.clone())
        .with_memory_autosave(config.memory_autosave)
        .with_conversational_replies(config.conversational_replies)
        .with_conversational_tools(config.conversational_tools.clone())
        .with_llm_tool_calls(config.llm_tool_calls)
        .with_tool_log(config.tool_log.then(|| config.tool_log_path()))
        .with_action_router(config.action_router)
        .with_tool_backend(tool_backend)
        .with_emoji_policy(config.emoji);
    if config.learn_from_log {
        model = model.with_learning(learned_path);
    }

    // Live context providers (TTL-cached; see `fern::context::system`).
    let (providers, unknown) =
        fern::context::system::build_providers(&config.effective_context_providers());
    for name in unknown {
        eprintln!(
            "{}",
            theme::paint_err(
                &format!("skipping unknown context provider '{name}'"),
                muted()
            )
        );
    }
    for provider in providers {
        model.add_dynamic(provider);
    }

    // Register the configured toolsets (see `fern::toolsets`).
    let workdir = env::current_dir().unwrap_or_else(|_| ".".into());
    let (tools, skipped) = build_tools(&config, &memory, workdir);
    for name in skipped {
        eprintln!(
            "{}",
            theme::paint_err(
                &format!("skipping toolset '{name}' (unknown or unavailable here)"),
                muted()
            )
        );
    }
    for tool in tools {
        model.register_tool_arc(tool);
    }
    model.prepare_tool_index();

    let mut tts = TtsEngine::new(config.tts_voice.clone());
    if config.tts_engine == "caramel" {
        tts = tts.with_caramel(
            config.caramel_dir.clone(),
            &config.caramel_voice,
            &config.caramel_quality,
        );
    }
    // Prefer persistent whisper-server when FERN_WHISPER_URL is set (eliminates cold model reloads).
    let stt: Box<dyn SttProvider> = match &config.whisper_server_url {
        Some(url) => Box::new(WhisperServerStt::new(url)?),
        None => Box::new(WhisperCliStt::new(&config.whisper_model_path)),
    };

    // Pre-warm the system-prompt KV cache in the background for long-running modes.
    // Single-shot and `--listen` skip it: their real request warms the cache anyway.
    let one_shot = !args.is_empty() && !matches!(args[0].as_str(), "--serve" | "--daemon");
    if !one_shot {
        tokio::spawn(model.warmup_task());
        // Open the network tools' connections now, so the first web search
        // or weather check skips the handshake (no queries are sent).
        model.tool_warmer().warm_all();
    }

    // Optional localhost HTTP server mode for launchers, scripts & Shortcuts (`fern --serve [port]`).
    if args.first().map(String::as_str) == Some("--serve") {
        let port = args
            .get(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(9932);
        return run_http_server(&mut model, port).await;
    }

    // One voice turn, then exit: bind `fern --listen` to a desktop shortcut where
    // global hotkeys aren't available (e.g. Wayland).
    if args.first().map(String::as_str) == Some("--listen") {
        let raw = stt.listen_once().await?;
        let query = WakeWordDetector::default_fern()
            .strip_wake_word(&raw)
            .unwrap_or(raw);
        if query.trim().is_empty() {
            return Ok(());
        }
        println!("{} {query}", theme::paint("heard", muted()));
        let mut chunker = SentenceChunker::new();
        model
            .prompt_stream(&query, |delta| {
                print!("{delta}");
                let _ = io::stdout().flush();
                for sentence in chunker.push(delta) {
                    tts.enqueue(&sentence);
                }
            })
            .await?;
        println!();
        if let Some(tail) = chunker.finish() {
            tts.enqueue(&tail);
        }
        tts.wait_idle().await;
        return Ok(());
    }

    // Voice daemon: global hotkey on macOS/Linux (X11)/Windows, or Enter as a fallback.
    if args.first().map(String::as_str) == Some("--daemon") {
        let (trigger, how) = start_trigger(config.hotkey.as_deref());
        let wake = WakeWordDetector::default_fern();
        println!(
            "{}{}",
            theme::paint_bold("✦ fern", accent()),
            theme::paint(&format!("  ·  voice ready  ·  {how} to speak"), muted())
        );

        loop {
            trigger.wait_for_activation().await?;
            println!("{}", theme::paint("listening…", muted()));
            match stt.listen_once().await {
                Ok(raw) => {
                    let query = wake.strip_wake_word(&raw).unwrap_or(raw);
                    if query.trim().is_empty() {
                        continue;
                    }
                    println!("{} {query}", theme::paint("heard", muted()));
                    tts.stop();
                    let mut chunker = SentenceChunker::new();
                    if model
                        .prompt_stream(&query, |delta| {
                            print!("{delta}");
                            let _ = io::stdout().flush();
                            for sentence in chunker.push(delta) {
                                tts.enqueue(&sentence);
                            }
                        })
                        .await
                        .is_ok()
                    {
                        println!();
                        if let Some(tail) = chunker.finish() {
                            tts.enqueue(&tail);
                        }
                    }
                }
                Err(err) => eprintln!("{}stt: {err}", theme::error_prefix()),
            }
        }
    }

    // Single-shot mode if arguments were passed (`fern "what is 15% of 42?"`), else REPL.
    if !args.is_empty() {
        let query = args.join(" ");
        let mut chunker = SentenceChunker::new();
        model
            .prompt_stream(&query, |token| {
                print!("{token}");
                let _ = io::stdout().flush();
                if config.tts_enabled {
                    for sentence in chunker.push(token) {
                        tts.enqueue(&sentence);
                    }
                }
            })
            .await?;
        println!();
        if config.tts_enabled {
            if let Some(tail) = chunker.finish() {
                tts.enqueue(&tail);
            }
            tts.wait_idle().await;
        }
        return Ok(());
    }

    // Full-screen UI in an interactive terminal; plain REPL otherwise.
    #[cfg(feature = "tui")]
    {
        use std::io::IsTerminal;
        if !plain
            && io::stdin().is_terminal()
            && io::stdout().is_terminal()
            && fern::cli::tui::terminal_supported()
        {
            return fern::cli::tui::run_tui(
                model,
                memory,
                config.clone(),
                tts,
                Some(stt),
                config.tts_enabled,
            )
            .await;
        }
    }

    let mut config = config;
    let speak = config.tts_enabled;
    run_repl(
        &mut model,
        &memory,
        &mut config,
        &tts,
        Some(stt.as_ref()),
        speak,
    )
    .await
}
