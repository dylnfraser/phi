use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use tokio::{process::Child, sync::mpsc};

use crate::error::FernError;

/// Local Text-to-Speech synthesizer backed by the OS speech command
/// (`say` on macOS, `espeak-ng`/`spd-say` on Linux, SAPI on Windows).
///
/// Supports both single-shot [`TtsEngine::speak`] and low-latency sentence-pipelined
/// streaming via [`TtsEngine::enqueue`] + [`SentenceChunker`] so Fern starts speaking
/// sentence 1 while sentence 2 is still generating.
pub struct TtsEngine {
    voice: Option<String>,
    rate_wpm: Option<u32>,
    active: Arc<Mutex<Option<Child>>>,
    queue_tx: Mutex<Option<mpsc::UnboundedSender<String>>>,
    /// Sentences queued or playing (for [`TtsEngine::wait_idle`]).
    pending: Arc<AtomicUsize>,
    /// Bumped by [`TtsEngine::stop`] so workers skip sentences queued before it.
    generation: Arc<AtomicU64>,
    /// The Caramel-2 voice, when chosen (`tts_engine = "caramel"`): where it's
    /// installed, which voice, and the helper once started.
    caramel: Option<CaramelSetup>,
    /// Sentences queued or playing with the system voice: while any are, a
    /// reply keeps that voice (so two voices never talk over each other).
    system_pending: Arc<AtomicUsize>,
}

/// Where the Caramel-2 voice is (see [`TtsEngine::caramel_state`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceState {
    /// Still loading: what it's doing ("loading voice") and for how long.
    Loading(&'static str, Duration),
    Ready,
    /// It can't be used, and why: the system voice speaks instead.
    Failed(String),
}

struct CaramelSetup {
    dir: std::path::PathBuf,
    voice: String,
    quality: String,
    running: Mutex<Option<Arc<super::caramel::CaramelVoice>>>,
    /// Why it couldn't start, once it couldn't (it isn't retried).
    failed: Mutex<Option<String>>,
}

impl TtsEngine {
    pub fn new(voice: Option<String>) -> Self {
        Self {
            voice,
            rate_wpm: None,
            active: Arc::new(Mutex::new(None)),
            queue_tx: Mutex::new(None),
            pending: Arc::new(AtomicUsize::new(0)),
            generation: Arc::new(AtomicU64::new(0)),
            caramel: None,
            system_pending: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Speaks with Caramel-2, installed in `dir` (replies wait while it
    /// loads; the system voice if it can't run).
    pub fn with_caramel(mut self, dir: std::path::PathBuf, voice: &str, quality: &str) -> Self {
        self.caramel = Some(CaramelSetup {
            dir,
            voice: voice.to_owned(),
            quality: quality.to_owned(),
            running: Mutex::new(None),
            failed: Mutex::new(None),
        });
        self
    }

    /// Starts loading the Caramel-2 voice, if chosen (when speech is turned
    /// on, so the first reply doesn't wait for it). Needs a Tokio runtime.
    pub fn prepare(&self) {
        let _ = self.caramel_voice();
    }

    /// Whether the Caramel-2 voice is loaded and speaking replies.
    pub fn caramel_ready(&self) -> bool {
        self.caramel.as_ref().is_some_and(|c| {
            c.running
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_ref()
                .is_some_and(|v| v.is_ready())
        })
    }

    /// Where the chosen Caramel-2 voice is: still loading, ready, or not
    /// usable (`None` when it isn't chosen or hasn't been started).
    pub fn caramel_state(&self) -> Option<VoiceState> {
        let setup = self.caramel.as_ref()?;
        if let Some(why) = self.caramel_problem() {
            return Some(VoiceState::Failed(why));
        }
        let voice = setup
            .running
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()?;
        Some(if voice.is_ready() {
            VoiceState::Ready
        } else if let Some((what, elapsed)) = voice.loading() {
            VoiceState::Loading(what, elapsed)
        } else {
            VoiceState::Failed("the Caramel-2 helper stopped while loading".to_owned())
        })
    }

    /// Why the chosen Caramel-2 voice isn't being used, if it isn't.
    pub fn caramel_problem(&self) -> Option<String> {
        self.caramel
            .as_ref()?
            .failed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// The Caramel-2 helper, started on first use.
    fn caramel_voice(&self) -> Option<Arc<super::caramel::CaramelVoice>> {
        let setup = self.caramel.as_ref()?;
        if setup
            .failed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
        {
            return None;
        }
        let mut running = setup.running.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(voice) = running.as_ref() {
            if voice.is_alive() {
                return Some(Arc::clone(voice));
            }
            *setup.failed.lock().unwrap_or_else(|p| p.into_inner()) =
                Some("the Caramel-2 helper stopped".to_owned());
            *running = None;
            return None;
        }
        if tokio::runtime::Handle::try_current().is_err() {
            return None;
        }
        match super::caramel::CaramelVoice::start(&setup.dir, &setup.voice, &setup.quality) {
            Ok(voice) => {
                *running = Some(Arc::clone(&voice));
                Some(voice)
            }
            Err(why) => {
                *setup.failed.lock().unwrap_or_else(|p| p.into_inner()) = Some(why);
                None
            }
        }
    }

    /// Plays `cleaned` with Caramel-2 when it's ready (or about to be) and the system voice
    /// isn't mid-reply; `false` if it should go to the system voice.
    fn enqueue_caramel(&self, cleaned: &str) -> bool {
        let Some(voice) = self.caramel_voice() else {
            return false;
        };
        if !voice.will_speak() || self.system_pending.load(Ordering::SeqCst) > 0 {
            return false;
        }
        // Nothing playing or queued: this sentence starts a reply.
        let starts_reply = self.pending.fetch_add(1, Ordering::SeqCst) == 0;
        let pending = Arc::clone(&self.pending);
        let generation = Arc::clone(&self.generation);
        let my_generation = generation.load(Ordering::SeqCst);
        let text = cleaned.to_owned();
        let system_voice = self.voice.clone();
        let rate = self.rate_wpm;
        voice.say(cleaned, starts_reply, move |played| {
            // Couldn't be spoken (and wasn't stopped): the system voice says it.
            if !played
                && generation.load(Ordering::SeqCst) == my_generation
                && let Ok(handle) = tokio::runtime::Handle::try_current()
            {
                handle.spawn(async move {
                    if let Ok(mut child) = spawn_say(system_voice.as_deref(), rate, &text) {
                        let _ = child.wait().await;
                    }
                    pending.fetch_sub(1, Ordering::SeqCst);
                });
                return;
            }
            pending.fetch_sub(1, Ordering::SeqCst);
        });
        true
    }

    pub fn with_rate(mut self, wpm: u32) -> Self {
        self.rate_wpm = Some(wpm);
        self
    }

    /// Cancels any currently playing speech and speaks `raw_text` asynchronously.
    pub fn speak(&self, raw_text: &str) -> Result<(), FernError> {
        self.stop();

        let cleaned = sanitize_for_speech(raw_text);
        if cleaned.is_empty() {
            return Ok(());
        }
        if self.enqueue_caramel(&cleaned) {
            return Ok(());
        }

        let child = spawn_say(self.voice.as_deref(), self.rate_wpm, &cleaned)?;
        *self.active.lock().unwrap_or_else(|p| p.into_inner()) = Some(child);
        Ok(())
    }

    /// Enqueues a sentence for sequential background playback without interrupting
    /// earlier sentences in the same response (used for sentence-pipelined streaming).
    pub fn enqueue(&self, raw_sentence: &str) {
        let cleaned = sanitize_for_speech(raw_sentence);
        if cleaned.is_empty() {
            return;
        }
        if self.enqueue_caramel(&cleaned) {
            return;
        }

        let mut guard = self.queue_tx.lock().unwrap_or_else(|p| p.into_inner());
        self.pending.fetch_add(1, Ordering::SeqCst);
        self.system_pending.fetch_add(1, Ordering::SeqCst);
        if let Some(tx) = guard.as_ref()
            && tx.send(cleaned.clone()).is_ok()
        {
            return;
        }

        // Start a lightweight sequential worker task for this speech stream.
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let voice = self.voice.clone();
        let rate_wpm = self.rate_wpm;
        let active = Arc::clone(&self.active);
        let pending = Arc::clone(&self.pending);
        let system_pending = Arc::clone(&self.system_pending);
        let generation = Arc::clone(&self.generation);
        let my_generation = generation.load(Ordering::SeqCst);

        tokio::spawn(async move {
            while let Some(sentence) = rx.recv().await {
                if generation.load(Ordering::SeqCst) == my_generation
                    && let Ok(mut child) = spawn_say(voice.as_deref(), rate_wpm, &sentence)
                {
                    let _ = child.wait().await;
                    let _ = active.lock().map(|mut g| {
                        let _ = g.take();
                    });
                }
                pending.fetch_sub(1, Ordering::SeqCst);
                system_pending.fetch_sub(1, Ordering::SeqCst);
            }
        });

        let _ = tx.send(cleaned);
        *guard = Some(tx);
    }

    /// Waits until every queued sentence has finished playing (call before exiting
    /// so short-lived modes like `fern --listen` don't cut speech off).
    pub async fn wait_idle(&self) {
        while self.pending.load(Ordering::SeqCst) > 0 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Stops any in-progress speech and clears pending queued sentences immediately.
    pub fn stop(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        if let Some(voice) = self
            .caramel
            .as_ref()
            .and_then(|c| c.running.lock().unwrap_or_else(|p| p.into_inner()).clone())
        {
            voice.stop();
        }
        *self.queue_tx.lock().unwrap_or_else(|p| p.into_inner()) = None;
        if let Some(mut child) = self.active.lock().unwrap_or_else(|p| p.into_inner()).take() {
            let _ = child.start_kill();
        }
    }
}

fn spawn_say(voice: Option<&str>, rate_wpm: Option<u32>, text: &str) -> Result<Child, FernError> {
    let mut cmd = crate::platform::speech_command(voice, rate_wpm, text).ok_or_else(|| {
        FernError::Io(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "no text-to-speech command available (install espeak-ng or spd-say on Linux)",
        ))
    })?;
    Ok(cmd.spawn()?)
}

/// Incrementally splits streamed LLM token deltas into complete speakable sentences
/// so TTS can start speaking before the full response finishes generating.
#[derive(Default)]
pub struct SentenceChunker {
    buf: String,
}

impl SentenceChunker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a streamed token delta and returns any completed sentences ready to voice.
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        let mut ready = Vec::new();

        loop {
            let split_idx = find_sentence_boundary(&self.buf);
            match split_idx {
                Some(idx) => {
                    let sentence = self.buf[..=idx].trim().to_owned();
                    self.buf.drain(..=idx);
                    if !sentence.is_empty() {
                        ready.push(sentence);
                    }
                }
                None => break,
            }
        }

        ready
    }

    /// Flushes any remaining trailing text at the end of a stream.
    pub fn finish(&mut self) -> Option<String> {
        let rem = self.buf.trim().to_owned();
        self.buf.clear();
        (!rem.is_empty()).then_some(rem)
    }
}

fn find_sentence_boundary(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'\n' => return Some(i),
            b'!' | b'?' => {
                // Emit once followed by whitespace or end-of-chunk with enough content.
                if bytes.get(i + 1).is_some_and(|n| n.is_ascii_whitespace()) {
                    return Some(i);
                }
            }
            b'.' => {
                // Avoid splitting inside numbers (e.g. "3.14") or mid-token abbreviations.
                let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
                let next_is_ws = bytes.get(i + 1).is_some_and(|n| n.is_ascii_whitespace());
                if next_is_ws && !(prev_digit && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Strips fenced code blocks, inline backticks, URLs, and markdown links from
/// text before sending it to a TTS synthesizer.
pub fn sanitize_for_speech(input: &str) -> String {
    // 1. Remove fenced code blocks (```...```).
    let mut without_fences = String::with_capacity(input.len());
    let mut in_fence = false;
    for line in input.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence {
            without_fences.push_str(line);
            without_fences.push(' ');
        }
    }

    // 2. Replace markdown links [label](url) with just `label`.
    let mut no_md_links = String::with_capacity(without_fences.len());
    let mut rest = without_fences.as_str();
    while let Some(open_bracket) = rest.find('[') {
        no_md_links.push_str(&rest[..open_bracket]);
        let after_open = &rest[open_bracket + 1..];
        if let Some(close_bracket) = after_open.find("](") {
            let label = &after_open[..close_bracket];
            let after_mid = &after_open[close_bracket + 2..];
            if let Some(close_paren) = after_mid.find(')') {
                no_md_links.push_str(label);
                rest = &after_mid[close_paren + 1..];
                continue;
            }
        }
        no_md_links.push('[');
        rest = after_open;
    }
    no_md_links.push_str(rest);

    // 3. Remove bare URLs (http://, https://, www.) and inline backticks.
    let words: Vec<&str> = no_md_links
        .split_whitespace()
        .filter(|w| {
            let clean = w.trim_matches(|c: char| matches!(c, '(' | ')' | '<' | '>' | ',' | '.'));
            !(clean.starts_with("http://")
                || clean.starts_with("https://")
                || clean.starts_with("www."))
        })
        .collect();

    words
        .join(" ")
        .replace('`', "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
