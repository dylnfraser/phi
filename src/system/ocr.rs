//! Text recognition for screenshots: Apple Vision (macOS, `vision` feature) or
//! the `tesseract` CLI (any OS).

use std::path::PathBuf;

use crate::{apple, platform::run_cmd};

/// Which OCR engine `screen_ocr` uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OcrBackend {
    /// Apple Vision when compiled in, otherwise Tesseract.
    #[default]
    Auto,
    /// Apple Vision only (macOS with the `vision` feature).
    Vision,
    /// The `tesseract` command-line tool.
    Tesseract,
}

impl OcrBackend {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(Self::Auto),
            "vision" | "apple" | "native" => Some(Self::Vision),
            "tesseract" => Some(Self::Tesseract),
            _ => None,
        }
    }

    /// The engine actually used after resolving `Auto`.
    pub fn resolve(self) -> Self {
        match self {
            Self::Auto if apple::vision::AVAILABLE => Self::Vision,
            Self::Auto => Self::Tesseract,
            other => other,
        }
    }
}

/// Recognizes text in the image at `path`, one line per text line.
pub async fn recognize(path: PathBuf, backend: OcrBackend) -> Result<String, String> {
    match backend.resolve() {
        OcrBackend::Vision => apple::vision::recognize_image(path).await,
        _ => {
            let image = path.to_string_lossy().into_owned();
            run_cmd("tesseract", &[&image, "stdout"])
                .await
                .map_err(|e| {
                    if e.starts_with("failed to run") {
                        "screen OCR needs `tesseract` installed (or Apple Vision on macOS)"
                            .to_owned()
                    } else {
                        e
                    }
                })
        }
    }
}
