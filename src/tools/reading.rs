//! Reading the web: whole pages (`read_page`) and news headlines from feeds
//! (`news`). Both return text from outside, which Fern shows the model as
//! reference material only (see the `external` manifest flag).
//!
//! Pages are fetched only from public http(s) addresses: local and private
//! addresses are refused before connecting and after every redirect, so a
//! page can't steer Fern at services on this machine or its network.

use std::{
    net::{IpAddr, ToSocketAddrs},
    sync::Mutex,
    time::Duration,
};

use reqwest::{Client, Url, redirect};
use serde_json::{Value, json};

use crate::{
    BoxFuture,
    tools::{Tool, ToolOutput, ToolSchema},
};

/// Links from the latest search results or headlines, so "read the second
/// one" can name a page by its place in the list.
static RECENT_LINKS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Remembers `links` (in order) as the latest list the user saw.
pub fn remember_links(links: Vec<String>) {
    *RECENT_LINKS.lock().unwrap_or_else(|p| p.into_inner()) = links;
}

/// The link at a place in the latest list: "2", "#2", "second", "the 2nd one".
pub fn recent_link(reference: &str) -> Option<String> {
    let links = RECENT_LINKS.lock().unwrap_or_else(|p| p.into_inner());
    let n = place_in_list(reference, links.len())?;
    links.get(n.checked_sub(1)?).cloned()
}

/// The place in a list of `len` items `reference` names: "2", "#2", "the
/// second one", "number 3", "the last one". Counted from 1.
pub fn place_in_list(reference: &str, len: usize) -> Option<usize> {
    let r = reference.trim().to_lowercase();
    let r = r
        .trim_start_matches("the ")
        .trim_start_matches("number ")
        .trim_end_matches(" one")
        .trim_end_matches(" item")
        .trim_start_matches('#')
        .trim();
    const ORDINALS: [&str; 10] = [
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth",
    ];
    // "2" or "2nd", never "3pm" or "5k".
    let digits = ["st", "nd", "rd", "th"]
        .iter()
        .find_map(|suffix| r.strip_suffix(suffix))
        .unwrap_or(r);
    digits
        .parse::<usize>()
        .ok()
        .filter(|n| *n >= 1)
        .or_else(|| ORDINALS.iter().position(|o| *o == r).map(|i| i + 1))
        .or_else(|| (r == "last" && len > 0).then_some(len))
}

/// Whether `ip` is on this machine or a private network.
fn is_local_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                // Carrier-grade NAT (100.64.0.0/10), used by some VPNs.
                || (v4.octets()[0] == 100 && (64..128).contains(&v4.octets()[1]))
        }
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                // Unique local (fc00::/7) and link-local (fe80::/10).
                || (v6.segments()[0] & 0xfe00) == 0xfc00
                || (v6.segments()[0] & 0xffc0) == 0xfe80
                || v6.to_ipv4_mapped().is_some_and(|v4| is_local_ip(IpAddr::V4(v4)))
                || embedded_v4(v6).is_some_and(|v4| is_local_ip(IpAddr::V4(v4)))
        }
    }
}

/// The IPv4 address inside an IPv6 one that only wraps it: IPv4-compatible
/// (`::a.b.c.d`), NAT64 (`64:ff9b::/96`, `64:ff9b:1::/48`) or 6to4
/// (`2002::/16`).
fn embedded_v4(v6: std::net::Ipv6Addr) -> Option<std::net::Ipv4Addr> {
    let s = v6.segments();
    let o = v6.octets();
    let last = std::net::Ipv4Addr::new(o[12], o[13], o[14], o[15]);
    let compatible = s[..6].iter().all(|&x| x == 0) && !(s[6] == 0 && s[7] <= 1);
    let nat64 = s[0] == 0x64 && s[1] == 0xff9b && (s[2..6].iter().all(|&x| x == 0) || s[2] == 1);
    if compatible || nat64 {
        Some(last)
    } else if s[0] == 0x2002 {
        Some(std::net::Ipv4Addr::new(o[2], o[3], o[4], o[5]))
    } else {
        None
    }
}

/// Why `url` can't be read, if it can't: not http(s), or on this machine or
/// a private network (by name or by any address the name resolves to).
pub fn refuse_url(url: &Url) -> Option<String> {
    vet_url(url).err()
}

/// The addresses `url` may be fetched from, all public, or why it can't be
/// read. A name that can't be looked up is refused too.
pub fn vet_url(url: &Url) -> Result<Vec<std::net::SocketAddr>, String> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(format!(
            "only web pages can be read, not {}: links",
            url.scheme()
        ));
    }
    let host = url
        .host_str()
        .unwrap_or("")
        .trim_end_matches('.')
        .to_lowercase();
    if host.is_empty()
        || host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host.ends_with(".lan")
        || host.ends_with(".home.arpa")
    {
        return Err(format!("{host} is on this computer or its network"));
    }
    let port = url.port_or_known_default().unwrap_or(443);
    let literal = host.trim_start_matches('[').trim_end_matches(']');
    let addrs: Vec<std::net::SocketAddr> = match literal.parse::<IpAddr>() {
        Ok(ip) => vec![std::net::SocketAddr::new(ip, port)],
        Err(_) => (host.as_str(), port)
            .to_socket_addrs()
            .map(Iterator::collect)
            .unwrap_or_default(),
    };
    if addrs.is_empty() {
        return Err(format!("couldn't look up {host}"));
    }
    if addrs.iter().any(|a| is_local_ip(a.ip())) {
        return Err(format!("{host} is on this computer or its network"));
    }
    Ok(addrs)
}

/// The most a page may be, and how long fetching it may take.
const MAX_PAGE_BYTES: usize = 3_000_000;
/// About how much of a page reaches the model (in characters).
const MAX_PAGE_TEXT: usize = 6_000;

fn reading_client() -> Client {
    reading_client_builder()
        .build()
        .unwrap_or_else(|_| Client::new())
}

fn reading_client_builder() -> reqwest::ClientBuilder {
    Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(12))
        .user_agent("Mozilla/5.0 (compatible; fern-assistant/0.1)")
        // Redirects are followed by `fetch_text`, which checks and pins
        // each hop like the first address.
        .redirect(redirect::Policy::none())
}

/// How many redirects a fetch follows.
const MAX_REDIRECTS: usize = 5;

async fn fetch_text(_shared: &Client, url: &Url) -> Result<(String, String), String> {
    let mut current = url.clone();
    let mut hops = 0;
    let resp = loop {
        let resp = fetch_pinned(&current).await?;
        if !resp.status().is_redirection() {
            break resp;
        }
        hops += 1;
        if hops > MAX_REDIRECTS {
            return Err(format!("couldn't open {url}: too many redirects"));
        }
        let next = resp
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|loc| current.join(loc).ok())
            .ok_or_else(|| format!("{url} redirected nowhere"))?;
        current = next;
    };
    let url = &current;
    if !resp.status().is_success() {
        return Err(format!("{url} returned {}", resp.status()));
    }
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();
    if !content_type.is_empty()
        && !["html", "xml", "text", "rss", "atom", "json"]
            .iter()
            .any(|t| content_type.contains(t))
    {
        return Err(format!("{url} isn't a web page ({content_type})"));
    }
    let final_url = url.to_string();
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("couldn't read {url}: {e}"))?;
    if bytes.len() > MAX_PAGE_BYTES {
        return Err(format!("{url} is too big to read"));
    }
    Ok((String::from_utf8_lossy(&bytes).into_owned(), final_url))
}

/// One GET of `url`, without following redirects. The name is looked up
/// once, off the async threads, and the connection made only to the
/// addresses checked (a name can't answer the check with a public address
/// and the connection with a local one).
async fn fetch_pinned(url: &Url) -> Result<reqwest::Response, String> {
    let checked = url.clone();
    let addrs = tokio::task::spawn_blocking(move || vet_url(&checked))
        .await
        .map_err(|e| e.to_string())??;
    let host = url.host_str().unwrap_or("").to_owned();
    let client = if host.parse::<IpAddr>().is_ok() || host.starts_with('[') {
        reading_client()
    } else {
        reading_client_builder()
            .resolve_to_addrs(&host, &addrs)
            .build()
            .map_err(|e| e.to_string())?
    };
    client
        .get(url.clone())
        .send()
        .await
        .map_err(|e| format!("couldn't open {url}: {e}"))
}

/// Where an HTML redirect page sends the reader (`<meta http-equiv="refresh"
/// content="0; url=...">`), resolved against `base`.
pub fn meta_refresh(html: &str, base: &Url) -> Option<Url> {
    // ASCII-only lowercasing keeps byte positions the same as in `html`.
    let lower = html.to_ascii_lowercase();
    let at = lower
        .find("http-equiv=\"refresh\"")
        .or_else(|| lower.find("http-equiv='refresh'"))?;
    let tag_start = lower[..at].rfind('<')?;
    let tag_end = at + lower[at..].find('>')?;
    let tag = &html[tag_start..tag_end];
    let content_at = tag.to_ascii_lowercase().find("content=")? + "content=".len();
    let content = tag[content_at..].trim_start_matches(['"', '\'']);
    let content = &content[..content.find(['"', '\'']).unwrap_or(content.len())];
    let url_at = content.to_ascii_lowercase().find("url=")? + "url=".len();
    base.join(content[url_at..].trim()).ok()
}

/// Pages with less readable text than this (characters) are reported as
/// empty: summarizing a cookie wall or a "loading..." shell invents content.
const MIN_PAGE_TEXT: usize = 200;

/// A page's readable parts.
#[derive(Debug, Clone, PartialEq)]
pub struct Page {
    pub title: String,
    pub site: Option<String>,
    pub byline: Option<String>,
    pub published: Option<String>,
    /// Paragraphs of the main text.
    pub paragraphs: Vec<String>,
}

/// The main text of `html` (navigation, ads, and footers left out).
pub fn extract_page(html: &str, url: Option<&str>) -> Result<Page, String> {
    let mut readability = dom_smoothie::Readability::new(html, url, None)
        .map_err(|e| format!("couldn't read the page: {e}"))?;
    let article = readability
        .parse()
        .map_err(|e| format!("couldn't find the page's text: {e}"))?;
    let paragraphs: Vec<String> = article
        .text_content
        .split('\n')
        .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|p| p.chars().filter(|c| c.is_alphanumeric()).count() >= 20)
        .collect();
    Ok(Page {
        title: article.title.trim().to_owned(),
        site: article.site_name.filter(|s| !s.trim().is_empty()),
        byline: article.byline.filter(|s| !s.trim().is_empty()),
        published: article.published_time.filter(|s| !s.trim().is_empty()),
        paragraphs,
    })
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(str::to_owned)
        .collect()
}

/// The page as text for the model: its details, then the opening paragraphs
/// and (with a `question`) the paragraphs sharing the most words with it, in
/// page order, up to [`MAX_PAGE_TEXT`] characters.
pub fn page_text(page: &Page, url: &str, question: Option<&str>) -> String {
    let mut out = format!("title: {}\nurl: {url}", page.title);
    for (label, value) in [
        ("site", &page.site),
        ("by", &page.byline),
        ("published", &page.published),
    ] {
        if let Some(v) = value {
            out.push_str(&format!("\n{label}: {}", v.trim()));
        }
    }
    let asked: Vec<String> = question.map(words).unwrap_or_default();
    let mut order: Vec<usize> = (0..page.paragraphs.len()).collect();
    if !asked.is_empty() {
        let score = |i: &usize| {
            let p = words(&page.paragraphs[*i]);
            asked.iter().filter(|w| p.contains(w)).count()
        };
        // The first two paragraphs set the scene; then the best matches.
        let (lead, rest) = order.split_at(order.len().min(2));
        let mut rest = rest.to_vec();
        rest.sort_by_key(|i| std::cmp::Reverse(score(i)));
        order = lead.iter().copied().chain(rest).collect();
    }
    let mut kept = Vec::new();
    let mut used = 0;
    for i in order {
        let len = page.paragraphs[i].len();
        if used + len > MAX_PAGE_TEXT && !kept.is_empty() {
            continue;
        }
        used += len;
        kept.push(i);
    }
    kept.sort_unstable();
    out.push_str("\n\n");
    let text: Vec<&str> = kept.iter().map(|&i| page.paragraphs[i].as_str()).collect();
    out.push_str(&text.join("\n\n"));
    if kept.len() < page.paragraphs.len() {
        out.push_str("\n\n(parts of the page left out)");
    }
    out
}

/// Reads a web page: its title, site, date, and main text.
pub struct ReadPageTool {
    schema: ToolSchema,
    client: Client,
}

impl Default for ReadPageTool {
    fn default() -> Self {
        Self::new()
    }
}

impl ReadPageTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "read_page",
                "Read a web page and return its main text, to summarize it or answer questions about it.",
                json!({
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "The page's address, its number in the latest search results or headlines (\"2\"), or \"this\" for the page open in the browser"
                        },
                        "question": {
                            "type": "string",
                            "description": "What the user wants to know from the page, if anything"
                        }
                    },
                    "required": ["url"]
                }),
            ),
            client: reading_client(),
        }
    }
}

/// A file the user has open on screen, as a page: only one "this" pointed
/// at, only text (plain, Markdown, code, HTML), and no bigger than a page
/// may be.
pub fn read_local_file(path: &std::path::Path) -> Result<Page, String> {
    if !crate::context::screen::file_allowed(path) {
        return Err("only the document open on screen can be read, not other files".to_owned());
    }
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if matches!(
        ext.as_str(),
        "pdf" | "docx" | "pages" | "key" | "numbers" | "png" | "jpg" | "jpeg" | "heic"
    ) {
        return Err(format!(
            "can't read .{ext} files yet (try \"what's on my screen\" to read it from the screen)"
        ));
    }
    let meta =
        std::fs::metadata(path).map_err(|e| format!("couldn't open {}: {e}", path.display()))?;
    if meta.len() as usize > MAX_PAGE_BYTES {
        return Err(format!("{} is too big to read", path.display()));
    }
    let bytes =
        std::fs::read(path).map_err(|e| format!("couldn't read {}: {e}", path.display()))?;
    if bytes.contains(&0) {
        return Err(format!("{} isn't a text file", path.display()));
    }
    let text = String::from_utf8_lossy(&bytes);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if matches!(ext.as_str(), "html" | "htm") {
        let mut page = extract_page(&text, None)?;
        if page.title.is_empty() {
            page.title = name;
        }
        return Ok(page);
    }
    let paragraphs: Vec<String> = text
        .split("\n\n")
        .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|p| !p.is_empty())
        .collect();
    if paragraphs.is_empty() {
        return Err(format!("{name} is empty"));
    }
    Ok(Page {
        title: name,
        site: None,
        byline: None,
        published: None,
        paragraphs,
    })
}

impl Tool for ReadPageTool {
    fn id(&self) -> &str {
        "read_page"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        Box::pin(async move {
            let given = args["url"].as_str().unwrap_or("").trim().to_owned();
            if given.is_empty() {
                return Err("missing 'url'".to_owned());
            }
            let address = recent_link(&given).unwrap_or(given);
            // The document on screen ("summarize this" in TextEdit).
            if let Some(path) = address.strip_prefix("file://") {
                let page = read_local_file(std::path::Path::new(path))?;
                return Ok(ToolOutput::Context(page_text(
                    &page,
                    path,
                    args["question"].as_str(),
                )));
            }
            let address = if address.contains("://") {
                address
            } else {
                format!("https://{address}")
            };
            let url =
                Url::parse(&address).map_err(|_| format!("'{address}' isn't a web address"))?;
            let (mut html, mut final_url) = fetch_text(&self.client, &url).await?;
            // A redirect page ("click here to be redirected"): follow it once.
            if let Ok(base) = Url::parse(&final_url)
                && let Some(next) = meta_refresh(&html, &base)
            {
                (html, final_url) = fetch_text(&self.client, &next).await?;
            }
            let page = extract_page(&html, Some(&final_url))?;
            let text_len: usize = page.paragraphs.iter().map(String::len).sum();
            if text_len < MIN_PAGE_TEXT {
                return Err(format!(
                    "{final_url} has almost no readable text (it may need a browser to load, or be behind a login)"
                ));
            }
            Ok(ToolOutput::Context(page_text(
                &page,
                &final_url,
                args["question"].as_str(),
            )))
        })
    }
}

/// `(title, url)` for each numbered result in a `web_search` reply
/// ("1. Title (https://...) - snippet").
pub fn result_links(search_output: &str) -> Vec<(String, String)> {
    search_output
        .lines()
        .filter_map(|line| {
            let (number, rest) = line.split_once(". ")?;
            number.trim().parse::<usize>().ok()?;
            let open = rest.find(" (http")?;
            let close = open + rest[open..].find(')')?;
            Some((
                rest[..open].trim().to_owned(),
                rest[open + 2..close].to_owned(),
            ))
        })
        .collect()
}

/// Up to `max` links, one per site (the same site twice adds little).
pub fn one_per_site(links: Vec<(String, String)>, max: usize) -> Vec<(String, String)> {
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for (title, url) in links {
        let Ok(parsed) = Url::parse(&url) else {
            continue;
        };
        let site = parsed
            .host_str()
            .unwrap_or("")
            .trim_start_matches("www.")
            .to_owned();
        if site.is_empty() || seen.contains(&site) {
            continue;
        }
        seen.push(site);
        out.push((title, url));
        if out.len() == max {
            break;
        }
    }
    out
}

/// The `n` paragraphs of `page` that best answer `question`, in page
/// order: by meaning when Fern has its embedder (plus a little for shared
/// words), else by shared words (none if nothing matches).
pub fn best_passages(page: &Page, question: &str, n: usize) -> Vec<String> {
    best_passages_with(
        page,
        question,
        n,
        crate::tools::semantic::shared().as_deref(),
    )
}

/// [`best_passages`] with a given embedder (`None`: shared words only).
pub fn best_passages_with(
    page: &Page,
    question: &str,
    n: usize,
    embedder: Option<&dyn crate::tools::semantic::Embed>,
) -> Vec<String> {
    let asked = words(question);
    let overlap = |p: &str| {
        let have = words(p);
        asked.iter().filter(|w| have.contains(w)).count()
    };
    let mut scored: Vec<(usize, f32)> = match embedder {
        Some(e) => {
            let q = e.embed(&crate::tools::semantic::prepare(question));
            page.paragraphs
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let v = e.embed(&crate::tools::semantic::prepare(p));
                    let shared = overlap(p) as f32 / asked.len().max(1) as f32;
                    (i, crate::tools::semantic::similarity(&q, &v) + 0.2 * shared)
                })
                .collect::<Vec<_>>()
        }
        None => page
            .paragraphs
            .iter()
            .enumerate()
            .map(|(i, p)| (i, overlap(p) as f32))
            .filter(|(_, score)| *score > 0.0)
            .collect(),
    };
    // Headings and link text ("AI Support for Back Pain") say little: only
    // real paragraphs, when the page has them.
    let substantial = |i: usize| page.paragraphs[i].split_whitespace().count() >= 12;
    if scored.iter().any(|(i, _)| substantial(*i)) {
        scored.retain(|(i, _)| substantial(*i));
    }
    if embedder.is_some() {
        // Unrelated paragraphs stay out: well below the best, or barely
        // related at all.
        let best = scored.iter().map(|(_, s)| *s).fold(0.0f32, f32::max);
        scored.retain(|(_, s)| *s >= 0.1 && *s >= 0.6 * best);
    }
    scored.sort_by(|(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
    let mut picked: Vec<usize> = scored.into_iter().take(n).map(|(i, _)| i).collect();
    picked.sort_unstable();
    picked
        .into_iter()
        .map(|i| {
            let p = &page.paragraphs[i];
            if p.len() > 700 {
                let cut: String = p.chars().take(700).collect();
                format!("{}…", cut.trim_end())
            } else {
                p.clone()
            }
        })
        .collect()
}

/// Pages read for one question, and how long that may take in all.
const RESEARCH_PAGES: usize = 4;
const RESEARCH_TIME: Duration = Duration::from_secs(15);

/// Looks into a question across a few sources: searches, reads the top
/// pages from different sites at once, and returns the passages that bear on
/// the question, numbered by source.
pub struct ResearchTool {
    schema: ToolSchema,
    search: crate::tools::WebSearchTool,
    client: Client,
}

impl ResearchTool {
    pub fn new(search: crate::tools::WebSearchTool) -> Self {
        Self {
            schema: ToolSchema::new(
                "research",
                "Look into a question that needs several sources (comparisons, recommendations, \"what do experts say\"): reads a few web pages and returns the relevant passages, numbered by source.",
                json!({
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "The question to look into, in the user's words"
                        }
                    },
                    "required": ["question"]
                }),
            ),
            search,
            client: reading_client(),
        }
    }
}

impl ResearchTool {
    /// Reads `sources` at once for passages about `question`, until
    /// `deadline`: `(title, url, passages)` for each that had any, in order.
    async fn read_sources(
        &self,
        sources: &[(String, String)],
        question: &str,
        deadline: tokio::time::Instant,
    ) -> Vec<(String, String, Vec<String>)> {
        let mut reads = tokio::task::JoinSet::new();
        for (i, (title, url)) in sources.iter().cloned().enumerate() {
            let client = self.client.clone();
            let question = question.to_owned();
            reads.spawn(async move {
                let Ok(parsed) = Url::parse(&url) else {
                    return (i, title, url, Vec::new());
                };
                let passages = match fetch_text(&client, &parsed).await {
                    Ok((html, final_url)) => extract_page(&html, Some(&final_url))
                        .map(|page| best_passages(&page, &question, 3))
                        .unwrap_or_default(),
                    Err(_) => Vec::new(),
                };
                (i, title, url, passages)
            });
        }
        let mut read = Vec::new();
        let timeout = tokio::time::sleep_until(deadline);
        tokio::pin!(timeout);
        loop {
            tokio::select! {
                next = reads.join_next() => match next {
                    Some(Ok(done)) => read.push(done),
                    Some(Err(_)) => {}
                    None => break,
                },
                () = &mut timeout => break,
            }
        }
        read.sort_by_key(|(i, ..)| *i);
        read.into_iter()
            .filter(|(.., p)| !p.is_empty())
            .map(|(_, title, url, passages)| (title, url, passages))
            .collect()
    }
}

/// The site a link is on ("example.com").
fn site_of(url: &str) -> String {
    Url::parse(url)
        .ok()
        .and_then(|u| {
            u.host_str()
                .map(|h| h.trim_start_matches("www.").to_owned())
        })
        .unwrap_or_default()
}

/// Sentences of `reply` that state something the research `sources`
/// (the research tool's output) don't back up: a sentence citing sources
/// ("[2]") or giving a number, whose content words mostly aren't in the
/// cited passages, or whose numbers aren't in them at all. At most two.
pub fn unsupported_claims(reply: &str, sources: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "about",
        "after",
        "also",
        "because",
        "been",
        "being",
        "between",
        "could",
        "does",
        "from",
        "have",
        "into",
        "just",
        "like",
        "more",
        "most",
        "much",
        "only",
        "other",
        "over",
        "some",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "very",
        "what",
        "when",
        "which",
        "while",
        "with",
        "would",
        "your",
        "says",
        "said",
        "according",
        "source",
        "sources",
        "generally",
        "usually",
        "however",
    ];
    let content = |text: &str| -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 4 && !STOP.contains(w) && !w.chars().all(|c| c.is_ascii_digit()))
            .map(str::to_owned)
            .collect()
    };
    let numbers = |text: &str| -> Vec<String> {
        text.split(|c: char| !c.is_ascii_digit() && c != '.')
            .map(|n| n.trim_matches('.'))
            .filter(|n| !n.is_empty() && n.chars().any(|c| c.is_ascii_digit()))
            .map(str::to_owned)
            .collect()
    };
    // "[n] passage" lines after "passages:".
    let mut passages: Vec<(usize, String)> = Vec::new();
    if let Some((_, body)) = sources.split_once("\npassages:") {
        for line in body.lines() {
            if let Some((n, text)) = line
                .strip_prefix('[')
                .and_then(|l| l.split_once("] "))
                .and_then(|(n, t)| Some((n.parse::<usize>().ok()?, t)))
            {
                passages.push((n, text.to_lowercase()));
            }
        }
    }
    if passages.is_empty() {
        return Vec::new();
    }
    let mut flagged = Vec::new();
    for sentence in reply.split_inclusive(['.', '!', '?', '\n']) {
        let cited: Vec<usize> = sentence
            .match_indices('[')
            .filter_map(|(i, _)| {
                let rest = &sentence[i + 1..];
                rest.split_once(']')?.0.parse().ok()
            })
            .collect();
        let nums = numbers(&sentence.replace(['[', ']'], " "));
        let nums: Vec<String> = nums
            .into_iter()
            .filter(|n| !cited.iter().any(|c| c.to_string() == *n))
            .collect();
        if cited.is_empty() && nums.is_empty() {
            continue;
        }
        let words = content(sentence);
        if words.len() < 3 {
            continue;
        }
        let pool: Vec<&String> = passages
            .iter()
            .filter(|(n, _)| cited.is_empty() || cited.contains(n))
            .map(|(_, t)| t)
            .collect();
        let pool_words: Vec<String> = pool.iter().flat_map(|t| content(t)).collect();
        let found = words.iter().filter(|w| {
            pool_words.iter().any(|p| {
                p == *w
                    || (w.chars().count() >= 5
                        && p.chars().count() >= 5
                        && p.chars().take(5).eq(w.chars().take(5)))
            })
        });
        let support = found.count() as f32 / words.len() as f32;
        let missing_number = nums
            .iter()
            .any(|n| !pool.iter().any(|t| t.contains(n.as_str())));
        if support < 0.34 || missing_number {
            let plain: String = sentence
                .split('[')
                .map(|part| part.split_once(']').map_or(part, |(_, rest)| rest))
                .collect::<Vec<_>>()
                .join("");
            flagged.push(plain.trim().trim_end_matches(['.', '!']).trim().to_owned());
        }
        if flagged.len() == 2 {
            break;
        }
    }
    flagged
}

/// `question` as a search for its key words: "what do experts say about
/// standing desks for back pain" -> "standing desks back pain".
pub fn refine_query(question: &str) -> String {
    const LEADS: &[&str] = &[
        "what do experts say about ",
        "what do people say about ",
        "what's the best ",
        "what is the best ",
        "which is better ",
        "is it true that ",
        "should i ",
        "can you look into ",
        "look into ",
        "find out ",
    ];
    const STOP: &[&str] = &[
        "a", "an", "the", "of", "for", "to", "in", "on", "and", "or", "is", "are", "was", "were",
        "do", "does", "did", "i", "my", "me", "you", "it", "that", "this", "what", "which", "how",
        "why", "when", "who", "should", "would", "could", "can", "about", "with", "be", "there",
        "any", "really", "actually", "worth",
    ];
    let mut q = question.trim().trim_end_matches('?').to_lowercase();
    for lead in LEADS {
        if let Some(rest) = q.strip_prefix(lead) {
            q = rest.to_owned();
            break;
        }
    }
    let kept: Vec<&str> = q.split_whitespace().filter(|w| !STOP.contains(w)).collect();
    if kept.is_empty() { q } else { kept.join(" ") }
}

impl Tool for ResearchTool {
    fn id(&self) -> &str {
        "research"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        Box::pin(async move {
            let question = args["question"].as_str().unwrap_or("").trim().to_owned();
            if question.is_empty() {
                return Err("missing 'question'".to_owned());
            }
            let started = tokio::time::Instant::now();
            let found = self.search.execute(json!({ "query": question })).await?;
            let sources = one_per_site(result_links(found.as_str()), RESEARCH_PAGES);
            if sources.is_empty() {
                return Err(format!("no web results for '{question}'"));
            }
            let mut with_text = self
                .read_sources(&sources, &question, started + RESEARCH_TIME)
                .await;
            // Too little to go on: search again with just the key words, for
            // other sites.
            let refined = refine_query(&question);
            let time_left = started + RESEARCH_TIME - tokio::time::Instant::now();
            if with_text.len() < 2
                && refined != question.to_lowercase()
                && time_left > Duration::from_secs(4)
                && let Ok(more) = self.search.execute(json!({ "query": refined })).await
            {
                let seen: Vec<String> = sources.iter().map(|(_, u)| site_of(u)).collect();
                let others: Vec<(String, String)> =
                    one_per_site(result_links(more.as_str()), RESEARCH_PAGES)
                        .into_iter()
                        .filter(|(_, u)| !seen.contains(&site_of(u)))
                        .take(RESEARCH_PAGES - with_text.len().min(RESEARCH_PAGES - 1))
                        .collect();
                with_text.extend(
                    self.read_sources(&others, &question, started + RESEARCH_TIME)
                        .await,
                );
            }
            if with_text.is_empty() {
                return Ok(found);
            }
            remember_links(with_text.iter().map(|(_, u, _)| u.clone()).collect());
            let mut out = String::from("sources:");
            for (n, (title, url, _)) in with_text.iter().enumerate() {
                out.push_str(&format!("\n[{}] {title} ({url})", n + 1));
            }
            out.push_str("\n\npassages:");
            for (n, (_, _, passages)) in with_text.iter().enumerate() {
                for p in passages {
                    out.push_str(&format!("\n[{}] {p}", n + 1));
                }
            }
            out.push_str(
                "\n\n(answer only from these passages, citing sources like [1]; if they disagree or don't answer the question, say so)",
            );
            Ok(ToolOutput::Context(out))
        })
    }
}

/// Feeds read when the user hasn't set `news_feeds`: general news from
/// several sources.
pub const DEFAULT_NEWS_FEEDS: &[&str] = &[
    "https://feeds.bbci.co.uk/news/rss.xml",
    "https://feeds.npr.org/1001/rss.xml",
    "https://www.theguardian.com/world/rss",
];

/// One headline.
#[derive(Debug, Clone, PartialEq)]
pub struct Headline {
    pub title: String,
    pub link: String,
    pub source: String,
    pub summary: String,
    /// Seconds since 1970, when the feed says.
    pub published: Option<i64>,
}

/// The headlines in a feed (RSS, Atom, or JSON Feed).
pub fn parse_feed(body: &str, fallback_source: &str) -> Vec<Headline> {
    let Ok(feed) = feed_rs::parser::parse(body.as_bytes()) else {
        return Vec::new();
    };
    let source = feed
        .title
        .map(|t| t.content.trim().to_owned())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| fallback_source.to_owned());
    feed.entries
        .into_iter()
        .filter_map(|e| {
            let title = e.title?.content.trim().to_owned();
            let link = e.links.first()?.href.clone();
            let summary = e
                .summary
                .map(|s| strip_tags(&s.content))
                .unwrap_or_default();
            let published = e.published.or(e.updated).map(|t| t.timestamp().as_second());
            (!title.is_empty()).then(|| Headline {
                title,
                link,
                source: source.clone(),
                summary,
                published,
            })
        })
        .collect()
}

fn strip_tags(html: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Headlines about `topic` (all of them without one), newest first, with the
/// same story from several sources kept once.
pub fn pick_headlines(mut all: Vec<Headline>, topic: Option<&str>, max: usize) -> Vec<Headline> {
    let wanted = topic.map(words).unwrap_or_default();
    if !wanted.is_empty() {
        all.retain(|h| {
            let text = words(&format!("{} {}", h.title, h.summary));
            // "parks" finds "park", "election" finds "elections".
            wanted.iter().any(|w| {
                text.iter().any(|t| {
                    t == w
                        || (t.len().min(w.len()) >= 4
                            && (t.starts_with(w.as_str()) || w.starts_with(t.as_str())))
                })
            })
        });
    }
    all.sort_by_key(|h| std::cmp::Reverse(h.published.unwrap_or(0)));
    let mut kept: Vec<Headline> = Vec::new();
    for h in all {
        let these = words(&h.title);
        let same_story = kept.iter().any(|k| {
            let those = words(&k.title);
            let shared = these.iter().filter(|w| those.contains(w)).count();
            let smaller = these.len().min(those.len()).max(1);
            shared * 10 >= smaller * 6
        });
        if !same_story {
            kept.push(h);
        }
        if kept.len() == max {
            break;
        }
    }
    kept
}

/// The latest headlines from news feeds, optionally about a topic.
pub struct NewsTool {
    schema: ToolSchema,
    client: Client,
    feeds: Vec<String>,
}

/// A news search feed for `place` (Google News, in English).
pub fn local_news_feed(place: &str) -> String {
    let mut url = Url::parse("https://news.google.com/rss/search?hl=en-US&gl=US&ceid=US:en")
        .expect("static url");
    url.query_pairs_mut().append_pair("q", place.trim());
    url.to_string()
}

/// Words for "where I am" that reach the tool unresolved (no home city
/// saved to stand in for them).
fn is_unresolved_place(place: &str) -> bool {
    matches!(
        place.trim().to_lowercase().as_str(),
        "home"
            | "local"
            | "here"
            | "nearby"
            | "near me"
            | "around here"
            | "my area"
            | "my city"
            | "my town"
    )
}

impl NewsTool {
    /// Reads `feeds` (RSS, Atom, or JSON Feed addresses); empty for the defaults.
    pub fn new(feeds: Vec<String>) -> Self {
        let feeds = if feeds.is_empty() {
            DEFAULT_NEWS_FEEDS.iter().map(|f| (*f).to_owned()).collect()
        } else {
            feeds
        };
        Self {
            schema: ToolSchema::new(
                "news",
                "Get the latest news headlines from news feeds, optionally about a topic or from a place (local news).",
                json!({
                    "type": "object",
                    "properties": {
                        "topic": {
                            "type": "string",
                            "description": "What the news should be about, if the user said (\"climate\", \"the election\")"
                        },
                        "place": {
                            "type": "string",
                            "description": "A city or region for local news (\"denver\"); \"home\" for news where the user lives"
                        }
                    }
                }),
            ),
            client: reading_client(),
            feeds,
        }
    }
}

impl Tool for NewsTool {
    fn id(&self) -> &str {
        "news"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        Box::pin(async move {
            let topic = args["topic"]
                .as_str()
                .map(str::trim)
                .filter(|t| !t.is_empty());
            let place = args["place"]
                .as_str()
                .map(str::trim)
                .filter(|p| !p.is_empty());
            // Local news: a news search for the place instead of the
            // general feeds.
            let feeds = match place {
                Some(p) if is_unresolved_place(p) => {
                    return Err(
                        "which city? (save your home city and \"local news\" will use it)"
                            .to_owned(),
                    );
                }
                Some(p) => vec![local_news_feed(p)],
                None => self.feeds.clone(),
            };
            // All feeds at once; one that's slow or down is skipped.
            let mut fetches = tokio::task::JoinSet::new();
            for feed in feeds {
                let client = self.client.clone();
                fetches.spawn(async move {
                    let Ok(url) = Url::parse(&feed) else {
                        return Vec::new();
                    };
                    let host = url.host_str().unwrap_or(&feed).to_owned();
                    match fetch_text(&client, &url).await {
                        Ok((body, _)) => {
                            let mut items = parse_feed(&body, &host);
                            // News searches put the outlet after the title
                            // ("... - WCVB"): that's the source.
                            if host == "news.google.com" {
                                for h in &mut items {
                                    if let Some((title, outlet)) = h.title.rsplit_once(" - ") {
                                        h.source = outlet.trim().to_owned();
                                        h.title = title.trim().to_owned();
                                    }
                                }
                            }
                            items
                        }
                        Err(_) => Vec::new(),
                    }
                });
            }
            let mut all: Vec<Headline> = Vec::new();
            while let Some(done) = fetches.join_next().await {
                all.extend(done.unwrap_or_default());
            }
            if all.is_empty() {
                return Err(match place {
                    Some(p) => format!("couldn't find news for {p}"),
                    None => "couldn't reach any news feeds".to_owned(),
                });
            }
            let picked = pick_headlines(all, topic, 8);
            if picked.is_empty() {
                return Ok(ToolOutput::Context(format!(
                    "no headlines about '{}' right now",
                    topic.unwrap_or("")
                )));
            }
            remember_links(picked.iter().map(|h| h.link.clone()).collect());
            let now = chrono::Utc::now().timestamp();
            let lines: Vec<String> = picked
                .iter()
                .enumerate()
                .map(|(i, h)| {
                    let age = h
                        .published
                        .map(|t| {
                            let mins = (now - t).max(0) / 60;
                            if mins < 60 {
                                format!(", {mins} min ago")
                            } else if mins < 48 * 60 {
                                format!(", {} h ago", mins / 60)
                            } else {
                                format!(", {} days ago", mins / 1440)
                            }
                        })
                        .unwrap_or_default();
                    format!("{}. {} ({}{age})", i + 1, h.title, h.source)
                })
                .collect();
            Ok(ToolOutput::Context(format!(
                "headlines{}{}:\n{}\n(to read one, call read_page with its number)",
                place.map(|p| format!(" from {p}")).unwrap_or_default(),
                topic.map(|t| format!(" about {t}")).unwrap_or_default(),
                lines.join("\n")
            )))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_local_and_private_addresses() {
        for bad in [
            "http://localhost:8080/admin",
            "http://127.0.0.1/",
            "http://192.168.1.1/",
            "http://10.0.0.5/x",
            "http://[::1]/",
            "http://printer.local/",
            "http://169.254.169.254/latest/meta-data",
            "file:///etc/passwd",
            "http://[::127.0.0.1]/",
            "http://[64:ff9b::a9fe:a9fe]/",
            "http://[64:ff9b:1::c0a8:101]/",
            "http://[2002:c0a8:0101::1]/",
        ] {
            assert!(refuse_url(&Url::parse(bad).unwrap()).is_some(), "{bad}");
        }
        assert!(refuse_url(&Url::parse("https://93.184.215.14/").unwrap()).is_none());
        assert!(refuse_url(&Url::parse("https://[64:ff9b::5db8:d70e]/").unwrap()).is_none());
    }

    #[test]
    fn extracts_the_main_text() {
        let html = r#"<html><head><title>Lease terms explained</title></head><body>
            <nav>Home | About | Contact</nav>
            <article><h1>Lease terms explained</h1>
            <p>A lease is a contract between a landlord and a tenant that sets the rent, the length of the stay, and the rules for both sides.</p>
            <p>Most leases require a security deposit, usually one month of rent, which is returned when you move out if there is no damage.</p>
            <p>Breaking a lease early often means paying a fee, though many states require landlords to try to find a new tenant first.</p>
            </article><footer>Copyright 2026</footer></body></html>"#;
        let page = extract_page(html, Some("https://example.com/lease")).unwrap();
        assert!(
            page.paragraphs
                .iter()
                .any(|p| p.contains("security deposit"))
        );
        assert!(!page.paragraphs.iter().any(|p| p.contains("Copyright")));
        let text = page_text(
            &page,
            "https://example.com/lease",
            Some("what about the deposit"),
        );
        assert!(text.starts_with("title: Lease terms explained\nurl: https://example.com/lease"));
        assert!(text.contains("security deposit"));
    }

    #[test]
    fn reads_feeds_and_keeps_each_story_once() {
        let rss = r#"<?xml version="1.0"?><rss version="2.0"><channel><title>Daily News</title>
            <item><title>City council approves new park</title><link>https://n.example/park</link>
              <pubDate>Mon, 14 Dec 2026 10:00:00 GMT</pubDate><description>&lt;p&gt;The plan passed 7-2.&lt;/p&gt;</description></item>
            <item><title>Storm brings snow to the region</title><link>https://n.example/storm</link>
              <pubDate>Mon, 14 Dec 2026 12:00:00 GMT</pubDate></item>
            </channel></rss>"#;
        let mut items = parse_feed(rss, "n.example");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].source, "Daily News");
        assert_eq!(items[0].summary, "The plan passed 7-2.");
        // The same story from another feed.
        items.push(Headline {
            title: "Storm brings heavy snow to region".into(),
            link: "https://other.example/storm".into(),
            source: "Other".into(),
            summary: String::new(),
            published: Some(0),
        });
        let picked = pick_headlines(items.clone(), None, 8);
        assert_eq!(picked.len(), 2);
        assert_eq!(picked[0].title, "Storm brings snow to the region");
        let park = pick_headlines(items, Some("parks"), 8);
        assert_eq!(park.len(), 1);
    }

    #[test]
    fn picks_sources_and_passages_for_research() {
        let results = "instant answer: x\n1. Roomba review (https://www.example.com/roomba) - snippet\n2. Stick vacs (https://vacs.example.org/a) - s\n3. More roomba (https://example.com/other) - s\nno link here";
        let links = result_links(results);
        assert_eq!(links.len(), 3);
        let picked = one_per_site(links, 4);
        assert_eq!(
            picked.iter().map(|(_, u)| u.as_str()).collect::<Vec<_>>(),
            [
                "https://www.example.com/roomba",
                "https://vacs.example.org/a"
            ]
        );
        let page = Page {
            title: "t".into(),
            site: None,
            byline: None,
            published: None,
            paragraphs: vec![
                "Robot vacuums work best on hard floors in small apartments.".into(),
                "Our company was founded in 1999.".into(),
                "Stick vacuums are lighter and better for stairs.".into(),
            ],
        };
        let best = best_passages_with(
            &page,
            "robot vacuum or stick vacuum for a small apartment",
            2,
            None,
        );
        assert_eq!(best.len(), 2);
        assert!(best[0].starts_with("Robot vacuums"));
        assert!(best[1].starts_with("Stick vacuums"));
    }

    #[test]
    fn follows_html_redirect_pages() {
        let base = Url::parse("https://blog.example/2024/post.html").unwrap();
        let html = r#"<html><head><meta http-equiv="refresh" content="0; url=/posts/real-post/"></head><body>Click here</body></html>"#;
        assert_eq!(
            meta_refresh(html, &base).unwrap().as_str(),
            "https://blog.example/posts/real-post/"
        );
        assert!(meta_refresh("<html><body>hi</body></html>", &base).is_none());
    }

    #[test]
    fn redirect_pages_with_any_text_dont_panic() {
        let base = Url::parse("https://example.com/").unwrap();
        let html =
            "<p>İstanbul \u{212A}elvin</p><meta http-equiv=\"refresh\" content=\"0; url=/next\">";
        assert_eq!(
            meta_refresh(html, &base).unwrap().as_str(),
            "https://example.com/next"
        );
    }

    #[test]
    fn names_pages_by_their_place_in_the_last_list() {
        remember_links(vec!["https://a.example".into(), "https://b.example".into()]);
        assert_eq!(recent_link("2").as_deref(), Some("https://b.example"));
        assert_eq!(
            recent_link("the second one").as_deref(),
            Some("https://b.example")
        );
        assert_eq!(recent_link("#1").as_deref(), Some("https://a.example"));
        assert_eq!(recent_link("last").as_deref(), Some("https://b.example"));
        assert_eq!(recent_link("https://c.example"), None);
    }
}
