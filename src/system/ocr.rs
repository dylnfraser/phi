//! Text recognition for screenshots: Apple Vision (macOS, `vision` feature),
//! the built-in Windows OCR engine (`Windows.Media.Ocr`), or the `tesseract` CLI.

use std::path::PathBuf;

use crate::{apple, platform::run_cmd};

/// Which OCR engine `screen_ocr` uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OcrBackend {
    /// Apple Vision when compiled in, Windows OCR on Windows, otherwise Tesseract.
    #[default]
    Auto,
    /// Apple Vision only (macOS with the `vision` feature).
    Vision,
    /// The built-in `Windows.Media.Ocr` engine (Windows 10+).
    Windows,
    /// The `tesseract` command-line tool.
    Tesseract,
}

impl OcrBackend {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(Self::Auto),
            "vision" | "apple" => Some(Self::Vision),
            "windows" => Some(Self::Windows),
            "tesseract" => Some(Self::Tesseract),
            _ => None,
        }
    }

    /// The engine actually used after resolving `Auto`.
    pub fn resolve(self) -> Self {
        match self {
            Self::Auto if apple::vision::AVAILABLE => Self::Vision,
            Self::Auto if cfg!(target_os = "windows") => Self::Windows,
            Self::Auto => Self::Tesseract,
            other => other,
        }
    }
}

/// Recognizes text in the image at `path`, one line per text line.
pub async fn recognize(path: PathBuf, backend: OcrBackend) -> Result<String, String> {
    match backend.resolve() {
        OcrBackend::Vision => apple::vision::recognize_image(path).await,
        OcrBackend::Windows => windows_ocr(&path).await,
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

#[cfg(target_os = "windows")]
async fn windows_ocr(path: &std::path::Path) -> Result<String, String> {
    crate::system::windows::windows_ocr(path).await
}

#[cfg(not(target_os = "windows"))]
async fn windows_ocr(_: &std::path::Path) -> Result<String, String> {
    Err("Windows OCR is only available on Windows".to_owned())
}
