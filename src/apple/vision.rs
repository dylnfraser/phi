//! On-device OCR through Apple Vision (`objc2-vision`). Runs
//! `VNRecognizeTextRequest` locally; nothing leaves the machine.

/// Whether native Vision OCR support was compiled in.
pub const AVAILABLE: bool = cfg!(all(fern_macos, feature = "vision"));

/// Recognizes text in the image at `path`, one line per observation.
pub async fn recognize_image(path: std::path::PathBuf) -> Result<String, String> {
    tokio::task::spawn_blocking(move || imp::recognize_file(&path))
        .await
        .map_err(|e| format!("vision task failed: {e}"))?
}

#[cfg(all(fern_macos, feature = "vision"))]
mod imp {
    use std::path::Path;

    use objc2::{AllocAnyThread, rc::Retained};
    use objc2_foundation::{NSArray, NSDictionary, NSString, NSURL};
    use objc2_vision::{
        VNImageRequestHandler, VNRecognizeTextRequest, VNRequest, VNRequestTextRecognitionLevel,
    };

    pub fn recognize_file(path: &Path) -> Result<String, String> {
        let path_str = path.to_str().ok_or("non-UTF-8 image path")?;
        let url = NSURL::fileURLWithPath(&NSString::from_str(path_str));
        let options = NSDictionary::new();
        // SAFETY: `url` is a valid file URL and `options` is an empty dictionary.
        let handler = unsafe {
            VNImageRequestHandler::initWithURL_options(
                VNImageRequestHandler::alloc(),
                &url,
                &options,
            )
        };

        let request = VNRecognizeTextRequest::new();
        request.setRecognitionLevel(VNRequestTextRecognitionLevel::Accurate);
        request.setUsesLanguageCorrection(true);

        let as_request: Retained<VNRequest> = request.clone().into_super().into_super();
        let requests = NSArray::from_retained_slice(&[as_request]);
        handler
            .performRequests_error(&requests)
            .map_err(|e| format!("Vision OCR failed: {}", e.localizedDescription()))?;

        let lines: Vec<String> = request
            .results()
            .map(|observations| {
                observations
                    .iter()
                    .filter_map(|obs| obs.topCandidates(1).firstObject())
                    .map(|text| text.string().to_string())
                    .collect()
            })
            .unwrap_or_default();
        Ok(lines.join("\n"))
    }
}

#[cfg(not(all(fern_macos, feature = "vision")))]
mod imp {
    pub fn recognize_file(_: &std::path::Path) -> Result<String, String> {
        Err("Apple Vision OCR is unavailable (requires macOS and the `vision` feature)".to_owned())
    }
}
