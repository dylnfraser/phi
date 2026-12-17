pub mod caramel;
pub mod hotkey;
pub mod stt;
pub mod tts;
pub mod vad;

use crate::{BoxFuture, error::FernError};

pub use hotkey::{
    DEFAULT_PORTABLE_HOTKEY, EnterKeyTrigger, GlobalHotkeyTrigger, HotkeyCombo, HotkeyEvent,
    MacOsHotkeyTrigger, ModifierFlags, keycode, start_trigger,
};
pub use stt::{
    WhisperCliStt, WhisperServerStt, build_whisper_multipart_body, clean_whisper_transcript,
};
pub use tts::{SentenceChunker, TtsEngine, VoiceState, sanitize_for_speech};
pub use vad::{VadConfig, VadDetector, VadEvent, WakeWordDetector, write_wav_i16};

/// Pluggable Speech-to-Text interface for local transcription engines
/// (e.g. `WhisperCliStt`, `whisper-rs`, or Apple Speech framework).
pub trait SttProvider: Send + Sync {
    /// Captures and transcribes a single spoken utterance into plain text.
    fn listen_once(&self) -> BoxFuture<'_, Result<String, FernError>>;
}

/// Pluggable activation hook ([`MacOsHotkeyTrigger`], [`GlobalHotkeyTrigger`], [`EnterKeyTrigger`]).
pub trait HotkeyTrigger: Send + Sync {
    /// Waits asynchronously until the configured global shortcut is pressed.
    fn wait_for_activation(&self) -> BoxFuture<'_, Result<(), FernError>>;
}
