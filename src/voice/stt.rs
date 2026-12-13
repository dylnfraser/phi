use std::{
    env, fs,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use reqwest::Client;
use serde::Deserialize;
use tokio::process::Command;

use crate::{BoxFuture, error::FernError, voice::SttProvider};

/// Local Speech-to-Text provider backed by `whisper-cli` (from `whisper.cpp`)
/// and `sox`/`rec` (or `ffmpeg` fallback) for 16 kHz mono microphone capture.
#[derive(Clone, Debug)]
pub struct WhisperCliStt {
    whisper_bin: PathBuf,
    model_path: PathBuf,
    max_record_secs: u32,
}

impl WhisperCliStt {
    /// Creates a new `WhisperCliStt` pointing at `model_path` (e.g. `weights/ggml-base.en.bin`).
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            whisper_bin: PathBuf::from("whisper-cli"),
            model_path: model_path.into(),
            max_record_secs: 8,
        }
    }

    pub fn with_binary(mut self, bin: impl Into<PathBuf>) -> Self {
        self.whisper_bin = bin.into();
        self
    }

    pub fn with_max_record_secs(mut self, secs: u32) -> Self {
        self.max_record_secs = secs.max(1);
        self
    }

    /// Transcribes an existing 16 kHz mono WAV file using `whisper-cli`.
    pub async fn transcribe_wav(&self, wav_path: &Path) -> Result<String, FernError> {
        if !self.model_path.exists() {
            return Err(FernError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "whisper model not found at '{}' (set FERN_WHISPER_MODEL)",
                    self.model_path.display()
                ),
            )));
        }

        let out = Command::new(&self.whisper_bin)
            .args([
                "-m",
                &self.model_path.to_string_lossy(),
                "-f",
                &wav_path.to_string_lossy(),
                "--no-timestamps",
                "-np",
            ])
            .output()
            .await
            .map_err(|e| {
                FernError::Io(std::io::Error::new(
                    e.kind(),
                    format!(
                        "failed to run '{}' (install whisper-cpp via Homebrew): {e}",
                        self.whisper_bin.display()
                    ),
                ))
            })?;

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            return Err(FernError::Io(std::io::Error::other(format!(
                "whisper-cli failed: {stderr}"
            ))));
        }

        let raw = String::from_utf8_lossy(&out.stdout);
        Ok(clean_whisper_transcript(&raw))
    }
}

impl SttProvider for WhisperCliStt {
    fn listen_once(&self) -> BoxFuture<'_, Result<String, FernError>> {
        Box::pin(async move {
            let tmp_wav = temp_wav_path();
            if let Err(err) = record_utterance(&tmp_wav, self.max_record_secs).await {
                let _ = fs::remove_file(&tmp_wav);
                return Err(err);
            }

            let transcript = self.transcribe_wav(&tmp_wav).await;
            let _ = fs::remove_file(&tmp_wav);
            transcript
        })
    }
}

/// Low-latency persistent HTTP Speech-to-Text provider targeting `whisper-server`
/// (from `whisper.cpp`, e.g. `whisper-server -m weights/ggml-base.en.bin --port 8178`).
///
/// Eliminates the 0.5–2s per-utterance model reload overhead of `whisper-cli`.
#[derive(Clone)]
pub struct WhisperServerStt {
    client: Client,
    endpoint: String,
    max_record_secs: u32,
}

#[derive(Deserialize)]
struct WhisperServerResponse {
    text: Option<String>,
}

impl WhisperServerStt {
    /// Connects to a persistent `whisper-server` endpoint (e.g. `http://127.0.0.1:8178/inference`).
    pub fn new(endpoint: impl Into<String>) -> Result<Self, FernError> {
        let endpoint = endpoint.into();
        let mut builder = Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(30));
        if endpoint.starts_with("http://localhost") || endpoint.starts_with("http://127.0.0.1") {
            builder = builder.no_proxy();
        }
        Ok(Self {
            client: builder.build()?,
            endpoint,
            max_record_secs: 8,
        })
    }

    pub fn with_max_record_secs(mut self, secs: u32) -> Self {
        self.max_record_secs = secs.max(1);
        self
    }

    /// Uploads raw WAV bytes to `whisper-server` using a lightweight zero-dep
    /// `multipart/form-data` payload and returns the cleaned transcript.
    pub async fn transcribe_wav_bytes(&self, wav_bytes: &[u8]) -> Result<String, FernError> {
        let boundary = "----fernWhisperBoundary7MA4YWxkTrZu0gW";
        let body = build_whisper_multipart_body(boundary, wav_bytes);

        let resp = self
            .client
            .post(&self.endpoint)
            .header(
                reqwest::header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .send()
            .await?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(FernError::ApiStatus {
                status: status.as_u16(),
                body: text,
            });
        }

        let parsed: WhisperServerResponse = resp.json().await?;
        Ok(clean_whisper_transcript(
            parsed.text.as_deref().unwrap_or(""),
        ))
    }
}

impl SttProvider for WhisperServerStt {
    fn listen_once(&self) -> BoxFuture<'_, Result<String, FernError>> {
        Box::pin(async move {
            let tmp_wav = temp_wav_path();
            if let Err(err) = record_utterance(&tmp_wav, self.max_record_secs).await {
                let _ = fs::remove_file(&tmp_wav);
                return Err(err);
            }

            let bytes = fs::read(&tmp_wav);
            let _ = fs::remove_file(&tmp_wav);
            self.transcribe_wav_bytes(&bytes?).await
        })
    }
}

/// Builds a standards-compliant `multipart/form-data` body for `whisper-server /inference`.
pub fn build_whisper_multipart_body(boundary: &str, wav_bytes: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(wav_bytes.len() + 256);
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n",
    );
    body.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
    body.extend_from_slice(wav_bytes);
    body.extend_from_slice(b"\r\n");
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"response_format\"\r\n\r\n");
    body.extend_from_slice(b"json\r\n");
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

fn temp_wav_path() -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    env::temp_dir().join(format!("fern_stt_{stamp}.wav"))
}

async fn record_utterance(wav_path: &Path, max_record_secs: u32) -> Result<(), FernError> {
    // Prefer `rec` (from sox) which supports built-in silence detection:
    // stops recording automatically after 1.5s of silence.
    let rec_attempt = Command::new("rec")
        .args([
            "-q",
            "-r",
            "16000",
            "-c",
            "1",
            "-b",
            "16",
            &wav_path.to_string_lossy(),
            "silence",
            "1",
            "0.1",
            "2%",
            "1",
            "1.5",
            "2%",
            "trim",
            "0",
            &max_record_secs.to_string(),
        ])
        .output()
        .await;

    if let Ok(out) = rec_attempt
        && out.status.success()
    {
        return Ok(());
    }

    // Fallback to ffmpeg with the platform's default capture device for fixed max_record_secs.
    let (input_format, input_device) = match crate::platform::Os::current() {
        crate::platform::Os::MacOs => ("avfoundation", ":0"),
        crate::platform::Os::Windows => ("dshow", "audio=default"),
        _ => ("pulse", "default"),
    };
    let ff = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            input_format,
            "-i",
            input_device,
            "-t",
            &max_record_secs.to_string(),
            "-ar",
            "16000",
            "-ac",
            "1",
            &wav_path.to_string_lossy(),
        ])
        .output()
        .await
        .map_err(|e| {
            FernError::Io(std::io::Error::new(
                e.kind(),
                format!("audio capture requires `sox` (`rec`) or `ffmpeg`: {e}"),
            ))
        })?;

    if ff.status.success() {
        Ok(())
    } else {
        Err(FernError::Io(std::io::Error::other(
            String::from_utf8_lossy(&ff.stderr).trim().to_owned(),
        )))
    }
}

/// Cleans `whisper-cli` / `whisper-server` transcripts (strips bracketed non-speech
/// tokens like `[BLANK_AUDIO]`, `[MUSIC]`, and collapses whitespace).
pub fn clean_whisper_transcript(raw: &str) -> String {
    raw.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !(line.starts_with('[') && line.ends_with(']')))
        .collect::<Vec<_>>()
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
