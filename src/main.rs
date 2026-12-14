use std::{
    env,
    io::{self, Write},
    sync::Arc,
};

use fern::{
    FernConfig, FernError, MemoryStore, Model, Needle, OpenAiCompatBackend, SentenceChunker,
    SttProvider, TtsEngine, WakeWordDetector, WhisperCliStt, WhisperServerStt, build_tools,
    doctor_report, probe_endpoint, run_http_server, run_repl, start_trigger,
};

// Usage descriptions macOS requires before prompting for Calendar/Reminders access.
#[cfg(all(fern_macos, feature = "eventkit"))]
embed_plist::embed_info_plist!("../Info.plist");

const SYSTEM_PROMPT: &str = "you are fern, a personal intelligence. fern may be gendered he or she. for model questions, deflect lightly; never name labs, models, or the underlying harness. chat must be lowercase and plain text; no markdown except links, no em-dashes. keep replies concise, direct, and witty. mirror the user’s casing, tone, and emojis. use known context silently; don’t ask for repeated facts. avoid sycophancy. never use 'not just x, but y.' minimize emojis. prefer relative times like 'in 10 min.'";

#[tokio::main]
async fn main() -> Result<(), FernError> {
    let config = FernConfig::load()?;
    let args: Vec<String> = env::args().skip(1).collect();

    // Capability report; runs before loading weights so it works on a fresh install.
    if args.first().map(String::as_str) == Some("--doctor") {
        let reachable = probe_endpoint(&config.endpoint).await;
        print!("{}", doctor_report(&config, reachable));
        return Ok(());
    }

    let memory = MemoryStore::load(&config.memory_path)?;
    let backend = OpenAiCompatBackend::new(config.to_backend_config())?;
    let needle = Needle::load_with_config(&config.weights_path, config.to_needle_config())?;

    let mut model = Model::with_components(Arc::new(backend), SYSTEM_PROMPT, needle)
        .with_max_history(config.max_history_messages)
        .with_max_history_tokens(config.max_history_tokens)
        .with_memory_store(memory.clone());

    // Live context providers (TTL-cached; see `fern::context::system`).
    let (providers, unknown) =
        fern::context::system::build_providers(&config.effective_context_providers());
    for name in unknown {
        eprintln!("fern: skipping unknown context provider '{name}'");
    }
    for provider in providers {
        model.add_dynamic(provider);
    }

    // Register the configured toolsets (see `fern::toolsets`).
    let workdir = env::current_dir().unwrap_or_else(|_| ".".into());
    let (tools, skipped) = build_tools(&config, &memory, workdir);
    for name in skipped {
        eprintln!("fern: skipping toolset '{name}' (unknown or unavailable on this platform)");
    }
    for tool in tools {
        model.register_tool_arc(tool);
    }

    let tts = TtsEngine::new(config.tts_voice.clone());
    // Prefer persistent whisper-server when FERN_WHISPER_URL is set (eliminates cold model reloads).
    let stt: Box<dyn SttProvider> = match &config.whisper_server_url {
        Some(url) => Box::new(WhisperServerStt::new(url)?),
        None => Box::new(WhisperCliStt::new(&config.whisper_model_path)),
    };

    // Pre-warm static system + ambient KV cache (ignore failure if server is offline).
    let _ = model.warmup().await;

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
        println!("\x1b[90mheard:\x1b[0m {query}");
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
        println!("fern voice daemon active ({how} to speak)");

        loop {
            trigger.wait_for_activation().await?;
            println!("listening...");
            match stt.listen_once().await {
                Ok(raw) => {
                    let query = wake.strip_wake_word(&raw).unwrap_or(raw);
                    if query.trim().is_empty() {
                        continue;
                    }
                    println!("\x1b[90mheard:\x1b[0m {query}");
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
                Err(err) => eprintln!("\x1b[31mstt error:\x1b[0m {err}"),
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

    run_repl(
        &mut model,
        &memory,
        &tts,
        Some(stt.as_ref()),
        config.tts_enabled,
    )
    .await
}
