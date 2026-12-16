//! What "this" means when it isn't something said in the conversation: the
//! page open in the browser ("summarize this", "remind me about this
//! tomorrow"). Read only when a request refers to it, never in the
//! background, and never from private or incognito windows where the browser
//! says which they are.

use std::time::Duration;

use crate::BoxFuture;

/// What's in front of the user: a browser page, or a document, and any
/// text they've selected.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScreenItem {
    /// The app showing it ("Safari").
    pub app: String,
    pub title: String,
    pub url: Option<String>,
    /// Text selected in the front app ("search this" searches it).
    pub selection: Option<String>,
    /// The file open in the front window of a document app (TextEdit,
    /// Preview, an editor).
    pub document: Option<std::path::PathBuf>,
}

/// Files "this" pointed at, the only local files `read_page` may read.
static SHOWN_FILES: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());

/// Allows `read_page` to read `path`: the user asked about the document on
/// screen.
pub fn allow_file(path: &std::path::Path) {
    let mut shown = SHOWN_FILES.lock().unwrap_or_else(|p| p.into_inner());
    if !shown.iter().any(|p| p == path) {
        shown.push(path.to_owned());
        if shown.len() > 20 {
            shown.remove(0);
        }
    }
}

/// Whether the user pointed "this" at `path`.
pub fn file_allowed(path: &std::path::Path) -> bool {
    SHOWN_FILES
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .any(|p| p == path)
}

/// Something that can say what's on screen.
pub trait ScreenSource: Send + Sync {
    fn current(&self) -> BoxFuture<'_, Option<ScreenItem>>;
}

/// Whether `value` means "what I'm looking at" rather than naming something:
/// "this", "this page", "the article i'm reading".
pub fn is_this_reference(value: &str) -> bool {
    let v = value
        .trim()
        .trim_end_matches(['.', '!', '?'])
        .to_lowercase()
        .replace('’', "'");
    const REFERENCES: &[&str] = &[
        "this",
        "that",
        "this page",
        "that page",
        "this article",
        "that article",
        "this site",
        "this website",
        "this tab",
        "this link",
        "this post",
        "this story",
        "the page",
        "the article",
        "current page",
        "the current page",
        "this one",
        "what i'm looking at",
        "what i'm reading",
        "the page i'm on",
        "the page i'm looking at",
        "the article i'm reading",
        "my screen",
        "this text",
        "this paragraph",
        "this sentence",
        "this word",
        "this document",
        "this doc",
        "this file",
        "the selection",
        "what i selected",
        "what i highlighted",
        "the highlighted text",
        "the selected text",
        "this error",
        "this message",
        "this code",
    ];
    REFERENCES.contains(&v.as_str())
}

/// The front tab of the browser the user is in (or the first one running):
/// Safari and Chromium browsers, on macOS. Incognito windows are skipped.
pub struct BrowserTabs;

/// Browsers, and whether they speak Chrome's AppleScript dialect.
const BROWSERS: &[(&str, bool)] = &[
    ("Safari", false),
    ("Google Chrome", true),
    ("Arc", true),
    ("Brave Browser", true),
    ("Microsoft Edge", true),
    ("Vivaldi", true),
    ("Chromium", true),
];

async fn osascript(script: &str) -> Option<String> {
    let run = tokio::process::Command::new("osascript")
        .args(["-e", script])
        .output();
    let out = tokio::time::timeout(Duration::from_secs(3), run)
        .await
        .ok()?
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        .filter(|s| !s.is_empty())
}

impl BrowserTabs {
    /// The front tab of `app`, if it's running and not in a private window.
    async fn tab(app: &str, chromium: bool) -> Option<ScreenItem> {
        // "is running" doesn't launch the app.
        if osascript(&format!("application \"{app}\" is running"))
            .await
            .as_deref()
            != Some("true")
        {
            return None;
        }
        let script = if chromium {
            format!(
                "tell application \"{app}\"
                    if (count of windows) is 0 then return \"\"
                    try
                        if mode of front window is \"incognito\" then return \"\"
                    end try
                    return (title of active tab of front window) & linefeed & (URL of active tab of front window)
                end tell"
            )
        } else {
            format!(
                "tell application \"{app}\"
                    if (count of windows) is 0 then return \"\"
                    return (name of current tab of front window) & linefeed & (URL of current tab of front window)
                end tell"
            )
        };
        let out = osascript(&script).await?;
        let (title, url) = out.split_once('\n').unwrap_or((out.as_str(), ""));
        let url = url.trim();
        Some(ScreenItem {
            app: app.to_owned(),
            title: title.trim().to_owned(),
            url: (url.starts_with("http://") || url.starts_with("https://"))
                .then(|| url.to_owned()),
            ..ScreenItem::default()
        })
        .filter(|item| !item.title.is_empty() || item.url.is_some())
    }
}

impl ScreenSource for BrowserTabs {
    fn current(&self) -> BoxFuture<'_, Option<ScreenItem>> {
        Box::pin(async {
            if !cfg!(target_os = "macos") {
                return None;
            }
            // The browser in front first, then any that's running.
            let front = osascript(
                "tell application \"System Events\" to return name of first application process whose frontmost is true",
            )
            .await
            .unwrap_or_default();
            let mut order: Vec<&(&str, bool)> =
                BROWSERS.iter().filter(|(b, _)| *b == front).collect();
            order.extend(BROWSERS.iter().filter(|(b, _)| *b != front));
            for (app, chromium) in order {
                if let Some(item) = Self::tab(app, *chromium).await {
                    return Some(item);
                }
            }
            None
        })
    }
}

/// The app in front: its selected text and open document (through
/// Accessibility), or its page when it's a browser, else the first browser
/// running. Apps in `exclude` are never read.
pub struct FrontApp {
    exclude: Vec<String>,
}

impl FrontApp {
    pub fn new(exclude: Vec<String>) -> Self {
        Self { exclude }
    }

    fn excluded(&self, app: &str) -> bool {
        self.exclude
            .iter()
            .any(|e| e.trim().eq_ignore_ascii_case(app.trim()))
    }

    /// The selected text and document of the front window of `app`
    /// (Accessibility; empty when it isn't allowed or there's none).
    async fn focus(app: &str) -> (Option<String>, Option<std::path::PathBuf>) {
        let script = format!(
            "tell application \"System Events\" to tell process \"{}\"
                set sel to \"\"
                set doc to \"\"
                try
                    set sel to value of attribute \"AXSelectedText\" of (value of attribute \"AXFocusedUIElement\")
                end try
                try
                    set doc to value of attribute \"AXDocument\" of front window
                end try
                return sel & (ASCII character 31) & doc
            end tell",
            app.replace('"', "")
        );
        let out = osascript(&script).await.unwrap_or_default();
        let (sel, doc) = out.split_once('\u{1f}').unwrap_or((out.as_str(), ""));
        let selection = Some(sel.trim().to_owned()).filter(|s| !s.is_empty());
        let document = doc
            .trim()
            .strip_prefix("file://")
            .map(percent_decode)
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file());
        (selection, document)
    }
}

/// `%20` and friends in a file address, decoded.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(b) = u8::from_str_radix(&text[i + 1..i + 3], 16)
        {
            out.push(b);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

impl ScreenSource for FrontApp {
    fn current(&self) -> BoxFuture<'_, Option<ScreenItem>> {
        Box::pin(async move {
            if !cfg!(target_os = "macos") {
                return None;
            }
            let front = osascript(
                "tell application \"System Events\" to return name of first application process whose frontmost is true",
            )
            .await
            .unwrap_or_default();
            if self.excluded(&front) {
                return None;
            }
            let (selection, document) = if front.is_empty() {
                (None, None)
            } else {
                Self::focus(&front).await
            };
            let browser = BROWSERS.iter().find(|(b, _)| *b == front);
            let page = match browser {
                Some((app, chromium)) => BrowserTabs::tab(app, *chromium).await,
                // Not in a browser: a document or selection there comes first.
                None if selection.is_some() || document.is_some() => None,
                None => {
                    let mut found = None;
                    for (app, chromium) in BROWSERS.iter().filter(|(b, _)| !self.excluded(b)) {
                        if let Some(item) = BrowserTabs::tab(app, *chromium).await {
                            found = Some(item);
                            break;
                        }
                    }
                    found
                }
            };
            match page {
                Some(mut item) => {
                    if browser.is_some() {
                        item.selection = selection;
                    }
                    Some(item)
                }
                None if selection.is_some() || document.is_some() => Some(ScreenItem {
                    title: document
                        .as_ref()
                        .and_then(|d| d.file_name())
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    app: front,
                    selection,
                    document,
                    url: None,
                }),
                None => None,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tells_references_from_names() {
        for this in [
            "this",
            "This page",
            "the article i'm reading",
            "what I’m looking at",
        ] {
            assert!(is_this_reference(this), "{this}");
        }
        for name in [
            "the lease page",
            "dentist",
            "https://example.com",
            "it",
            "the thing",
        ] {
            assert!(!is_this_reference(name), "{name}");
        }
    }
}
