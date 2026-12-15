//! What "this" means when it isn't something said in the conversation: the
//! page open in the browser ("summarize this", "remind me about this
//! tomorrow"). Read only when a request refers to it, never in the
//! background, and never from private or incognito windows where the browser
//! says which they are.

use std::time::Duration;

use crate::BoxFuture;

/// The page in front of the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenItem {
    /// The app showing it ("Safari").
    pub app: String,
    pub title: String,
    pub url: Option<String>,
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
