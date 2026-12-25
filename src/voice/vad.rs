use std::{fs::File, io::Write, path::Path};

use crate::error::PhiError;

/// Configuration for the RMS energy-based [`VadDetector`].
#[derive(Clone, Debug)]
pub struct VadConfig {
    /// Minimum RMS amplitude (0.0..=1.0) to consider a PCM frame as speech.
    pub energy_threshold: f32,
    /// Consecutive active frames required before triggering [`VadEvent::SpeechStart`].
    pub min_speech_frames: usize,
    /// Consecutive silent frames required after speech to emit [`VadEvent::SpeechEnd`].
    pub silence_frames_to_end: usize,
    /// Maximum buffered samples before forcibly finalizing an utterance (prevents runaway RAM).
    pub max_utterance_samples: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            energy_threshold: 0.02,
            min_speech_frames: 3,
            silence_frames_to_end: 15,
            max_utterance_samples: 16_000 * 30, // 30 seconds @ 16 kHz
        }
    }
}

/// Event emitted by [`VadDetector::push_frame`].
#[derive(Debug, PartialEq, Eq)]
pub enum VadEvent {
    None,
    SpeechStart,
    SpeechEnd(Vec<i16>),
}

/// Zero-dependency RMS energy Voice Activity Detector for 16-bit PCM audio frames.
pub struct VadDetector {
    config: VadConfig,
    in_speech: bool,
    active_run: usize,
    silent_run: usize,
    buffer: Vec<i16>,
}

impl VadDetector {
    pub fn new(config: VadConfig) -> Self {
        Self {
            config,
            in_speech: false,
            active_run: 0,
            silent_run: 0,
            buffer: Vec::new(),
        }
    }

    /// Computes normalized RMS energy (`0.0..=1.0`) for a slice of 16-bit PCM samples.
    pub fn frame_rms(frame: &[i16]) -> f32 {
        if frame.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = frame
            .iter()
            .map(|&s| {
                let norm = f64::from(s) / f64::from(i16::MAX);
                norm * norm
            })
            .sum();
        (sum_sq / frame.len() as f64).sqrt() as f32
    }

    /// Feeds one PCM frame into the VAD state machine.
    pub fn push_frame(&mut self, frame: &[i16]) -> VadEvent {
        let rms = Self::frame_rms(frame);
        let is_active = rms >= self.config.energy_threshold;

        if !self.in_speech {
            if is_active {
                self.active_run += 1;
                self.buffer.extend_from_slice(frame);
                if self.active_run >= self.config.min_speech_frames {
                    self.in_speech = true;
                    self.silent_run = 0;
                    return VadEvent::SpeechStart;
                }
            } else {
                self.active_run = 0;
                self.buffer.clear();
            }
            return VadEvent::None;
        }

        self.buffer.extend_from_slice(frame);
        if is_active {
            self.silent_run = 0;
        } else {
            self.silent_run += 1;
        }

        if self.silent_run >= self.config.silence_frames_to_end
            || self.buffer.len() >= self.config.max_utterance_samples
        {
            return self.finish_utterance();
        }

        VadEvent::None
    }

    /// Resets detector state and returns any buffered speech samples.
    pub fn finish_utterance(&mut self) -> VadEvent {
        self.in_speech = false;
        self.active_run = 0;
        self.silent_run = 0;
        if self.buffer.is_empty() {
            VadEvent::None
        } else {
            VadEvent::SpeechEnd(std::mem::take(&mut self.buffer))
        }
    }
}

/// Writes 16-bit mono PCM samples to a standard RIFF WAV file (e.g. 16 kHz for `whisper.cpp`).
pub fn write_wav_i16(
    path: impl AsRef<Path>,
    samples: &[i16],
    sample_rate: u32,
) -> Result<(), PhiError> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let byte_rate = sample_rate * 2;

    let mut file = File::create(path)?;
    file.write_all(b"RIFF")?;
    file.write_all(&riff_size.to_le_bytes())?;
    file.write_all(b"WAVE")?;
    file.write_all(b"fmt ")?;
    file.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    file.write_all(&1u16.to_le_bytes())?; // PCM format
    file.write_all(&1u16.to_le_bytes())?; // mono
    file.write_all(&sample_rate.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&2u16.to_le_bytes())?; // block align
    file.write_all(&16u16.to_le_bytes())?; // bits per sample
    file.write_all(b"data")?;
    file.write_all(&data_bytes.to_le_bytes())?;

    for &s in samples {
        file.write_all(&s.to_le_bytes())?;
    }
    Ok(())
}

/// Detects configurable wake phrases (e.g. `"Hey Phi"`) in transcripts and strips
/// the wake prefix to extract the actual user command.
#[derive(Clone, Debug)]
pub struct WakeWordDetector {
    phrases: Vec<String>,
}

impl WakeWordDetector {
    /// Creates a wake-word detector with default Phi wake phrases.
    pub fn default_phi() -> Self {
        // Whisper often hears "phi" as "fi" or "fie".
        Self::new([
            "hey phi", "okay phi", "ok phi", "hi phi", "phi", "hey fi", "hey fie",
        ])
    }

    pub fn new<I, S>(phrases: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut normalized: Vec<String> = phrases
            .into_iter()
            .map(|p| p.into().trim().to_ascii_lowercase())
            .filter(|p| !p.is_empty())
            .collect();
        // Match longest phrase first so "hey phi" wins over "phi".
        normalized.sort_by_key(|a| std::cmp::Reverse(a.len()));
        Self {
            phrases: normalized,
        }
    }

    /// If `transcript` starts with a configured wake phrase, returns `Some(remainder)`
    /// with leading punctuation/whitespace stripped. Returns `None` otherwise.
    pub fn strip_wake_word(&self, transcript: &str) -> Option<String> {
        let trimmed = transcript.trim();
        let lower = trimmed.to_ascii_lowercase();

        for phrase in &self.phrases {
            if let Some(after_lower) = lower.strip_prefix(phrase.as_str()) {
                // Ensure word boundary after the wake phrase.
                if let Some(first_ch) = after_lower.chars().next()
                    && first_ch.is_alphanumeric()
                {
                    continue;
                }
                let remainder = trimmed[phrase.len()..]
                    .trim_start_matches(|c: char| {
                        c.is_whitespace() || matches!(c, ',' | ':' | '.' | '!' | '-')
                    })
                    .trim();
                return Some(remainder.to_owned());
            }
        }
        None
    }
}

impl Default for WakeWordDetector {
    fn default() -> Self {
        Self::default_phi()
    }
}
