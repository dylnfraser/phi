use std::io::{self, BufRead, Write};

use crate::{
    Ambient, DEFAULT_STALE_DAYS, FernError, MemoryTier, Model,
    context::MemoryStore,
    voice::{SentenceChunker, SttProvider, TtsEngine},
};

/// Parsed interactive REPL slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Reset,
    Context,
    Tools,
    Remember { key: String, value: String },
    Forget { key: String },
    MemoryStale,
    MemoryPrune,
    Stats,
    Speak,
    Listen,
    Help,
    Exit,
    Unknown(String),
}

/// Parses a leading-slash REPL command. Returns `None` for normal chat prompts.
pub fn parse_slash_command(input: &str) -> Option<SlashCommand> {
    let trimmed = input.trim();
    if !trimmed.starts_with('/') {
        return None;
    }

    let mut parts = trimmed.splitn(3, char::is_whitespace);
    let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
    let arg1 = parts.next().unwrap_or("").trim();
    let arg2 = parts.next().unwrap_or("").trim();

    Some(match cmd.as_str() {
        "/reset" | "/clear" => SlashCommand::Reset,
        "/context" => SlashCommand::Context,
        "/tools" => SlashCommand::Tools,
        "/remember" if !arg1.is_empty() && !arg2.is_empty() => SlashCommand::Remember {
            key: arg1.to_owned(),
            value: arg2.to_owned(),
        },
        "/forget" if !arg1.is_empty() => SlashCommand::Forget {
            key: arg1.to_owned(),
        },
        "/memory" if arg1.eq_ignore_ascii_case("stale") => SlashCommand::MemoryStale,
        "/memory" if arg1.eq_ignore_ascii_case("prune") => SlashCommand::MemoryPrune,
        "/stats" | "/metrics" => SlashCommand::Stats,
        "/speak" | "/tts" => SlashCommand::Speak,
        "/listen" | "/mic" => SlashCommand::Listen,
        "/help" | "/?" => SlashCommand::Help,
        "/exit" | "/quit" | "/q" => SlashCommand::Exit,
        _ => SlashCommand::Unknown(trimmed.to_owned()),
    })
}

/// Runs the interactive Fern terminal REPL with streaming output, slash commands,
/// persistent memory controls, optional voice input (`/listen`), and macOS TTS playback.
pub async fn run_repl(
    model: &mut Model,
    memory: &MemoryStore,
    tts: &TtsEngine,
    stt: Option<&dyn SttProvider>,
    mut speak_enabled: bool,
) -> Result<(), FernError> {
    println!("\x1b[32mfern\x1b[0m ready — type a prompt or /help (/exit to quit)");

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        print!("\x1b[36m>\x1b[0m ");
        io::stdout().flush()?;

        line.clear();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 {
            println!();
            break;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(cmd) = parse_slash_command(trimmed) {
            match cmd {
                SlashCommand::Reset => {
                    model.clear_history();
                    println!("conversation history cleared");
                }
                SlashCommand::Context => {
                    let ambient = model.ambient_snapshot();
                    if ambient.is_empty() {
                        println!("no ambient context loaded");
                    } else {
                        for (k, v) in ambient {
                            println!("  {k}: {v}");
                        }
                    }
                    println!("  history messages: {}", model.history().len());
                }
                SlashCommand::Tools => {
                    let names = model.tool_names();
                    if names.is_empty() {
                        println!("no tools registered");
                    } else {
                        println!("registered tools: {}", names.join(", "));
                    }
                }
                SlashCommand::Remember { key, value } => {
                    memory.set_with_options(&key, &value, MemoryTier::Core, None)?;
                    model.add_ambient(Ambient::new(&key, &value));
                    println!("remembered (core) {key}: {value}");
                }
                SlashCommand::Forget { key } => {
                    memory.remove(&key)?;
                    model.remove_ambient(&key);
                    println!("forgot {key}");
                }
                SlashCommand::MemoryStale => {
                    let stale = memory.stale_entries(DEFAULT_STALE_DAYS);
                    if stale.is_empty() {
                        println!("no stale memories (older than {DEFAULT_STALE_DAYS}d)");
                    } else {
                        for (k, e) in stale {
                            println!("  {k}: {}", e.value);
                        }
                    }
                }
                SlashCommand::MemoryPrune => {
                    let n = memory.prune_stale(DEFAULT_STALE_DAYS)?;
                    println!("pruned {n} expired/stale memories");
                }
                SlashCommand::Stats => {
                    let s = model.stats();
                    println!(
                        "turns: {} | zero-LLM: {} ({:.1}%) | avg: {}ms",
                        s.total_turns,
                        s.zero_llm_turns,
                        s.zero_llm_pct(),
                        s.avg_turn_ms()
                    );
                    if let Some(last) = &s.last_turn {
                        println!(
                            "last turn: {}ms (tools={}ms, llm={:?}ms, ttft={:?}ms, tools={:?})",
                            last.total_ms,
                            last.tool_ms,
                            last.llm_total_ms,
                            last.llm_ttft_ms,
                            last.tools_invoked
                        );
                    }
                }
                SlashCommand::Speak => {
                    speak_enabled = !speak_enabled;
                    if !speak_enabled {
                        tts.stop();
                    }
                    println!(
                        "speech output: {}",
                        if speak_enabled { "on" } else { "off" }
                    );
                }
                SlashCommand::Listen => {
                    let Some(provider) = stt else {
                        println!("no STT provider configured");
                        continue;
                    };
                    println!("listening...");
                    match provider.listen_once().await {
                        Ok(transcript) if transcript.is_empty() => {
                            println!("(heard nothing)");
                        }
                        Ok(transcript) => {
                            println!("\x1b[90mheard:\x1b[0m {transcript}");
                            let mut chunker = SentenceChunker::new();
                            if speak_enabled {
                                tts.stop();
                            }
                            match model
                                .prompt_stream(&transcript, |delta| {
                                    print!("{delta}");
                                    let _ = io::stdout().flush();
                                    if speak_enabled {
                                        for sentence in chunker.push(delta) {
                                            tts.enqueue(&sentence);
                                        }
                                    }
                                })
                                .await
                            {
                                Ok(_) => {
                                    println!();
                                    if speak_enabled && let Some(tail) = chunker.finish() {
                                        tts.enqueue(&tail);
                                    }
                                }
                                Err(err) => eprintln!("\x1b[31merror:\x1b[0m {err}"),
                            }
                        }
                        Err(err) => eprintln!("\x1b[31mstt error:\x1b[0m {err}"),
                    }
                }
                SlashCommand::Help => {
                    println!("commands:");
                    println!("  /reset                  clear conversation history");
                    println!("  /context                show ambient facts & history size");
                    println!("  /tools                  list registered tools");
                    println!("  /remember <key> <fact>  persist a core ambient fact");
                    println!("  /forget <key>           delete a persisted fact");
                    println!("  /memory stale           list stale non-core memories");
                    println!("  /memory prune           delete expired & stale memories");
                    println!("  /stats                  show latency & zero-LLM telemetry");
                    println!("  /speak                  toggle macOS speech synthesis");
                    println!("  /listen                 record & transcribe a voice prompt");
                    println!("  /exit                   quit fern");
                }
                SlashCommand::Exit => {
                    tts.stop();
                    break;
                }
                SlashCommand::Unknown(raw) => {
                    println!("unknown or incomplete command: {raw} (try /help)");
                }
            }
            continue;
        }

        let mut chunker = SentenceChunker::new();
        if speak_enabled {
            tts.stop();
        }
        match model
            .prompt_stream(trimmed, |delta| {
                print!("{delta}");
                let _ = io::stdout().flush();
                if speak_enabled {
                    for sentence in chunker.push(delta) {
                        tts.enqueue(&sentence);
                    }
                }
            })
            .await
        {
            Ok(_) => {
                println!();
                if speak_enabled && let Some(tail) = chunker.finish() {
                    tts.enqueue(&tail);
                }
            }
            Err(err) => {
                eprintln!("\x1b[31merror:\x1b[0m {err}");
            }
        }
    }

    Ok(())
}
