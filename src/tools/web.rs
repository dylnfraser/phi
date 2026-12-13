use std::time::Duration;

use reqwest::Client;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    BoxFuture,
    tools::{Tool, ToolOutput, ToolSchema},
};

fn build_web_client() -> Client {
    Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(10))
        .user_agent("fern-assistant/0.1")
        .build()
        .unwrap_or_else(|_| Client::new())
}

fn url_encode_segment(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            b' ' => out.push_str("%20"),
            b => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Fetches concise local weather forecasts from `wttr.in` without needing an API key.
pub struct WeatherTool {
    schema: ToolSchema,
    client: Client,
}

impl WeatherTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "weather",
                "Get the current weather for a city or location (leave location empty for local IP-based weather).",
                json!({
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City or region name (e.g. 'Toronto', 'Tokyo')"
                        }
                    }
                }),
            ),
            client: build_web_client(),
        }
    }
}

impl Default for WeatherTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for WeatherTool {
    fn id(&self) -> &str {
        "weather"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let location = args
            .get("location")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();

        Box::pin(async move {
            let encoded = url_encode_segment(&location);
            let url = format!("https://wttr.in/{encoded}?format=3");
            let resp = self
                .client
                .get(&url)
                .send()
                .await
                .map_err(|e| format!("weather request failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("weather service returned {}", resp.status()));
            }
            let text = resp
                .text()
                .await
                .map_err(|e| format!("failed reading weather body: {e}"))?;
            Ok(ToolOutput::Context(text.trim().to_owned()))
        })
    }
}

#[derive(Deserialize)]
struct WikiSummary {
    title: Option<String>,
    extract: Option<String>,
}

/// Fetches concise encyclopedia summaries from the Wikipedia REST API.
pub struct WikipediaTool {
    schema: ToolSchema,
    client: Client,
}

impl WikipediaTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "wikipedia",
                "Look up a concise Wikipedia summary for a topic, person, place, or concept.",
                json!({
                    "type": "object",
                    "properties": {
                        "topic": {
                            "type": "string",
                            "description": "Topic title to look up on Wikipedia"
                        }
                    },
                    "required": ["topic"]
                }),
            ),
            client: build_web_client(),
        }
    }
}

impl Default for WikipediaTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for WikipediaTool {
    fn id(&self) -> &str {
        "wikipedia"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let topic = args
            .get("topic")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();

        Box::pin(async move {
            if topic.is_empty() {
                return Err("missing 'topic'".to_owned());
            }
            let slug = url_encode_segment(&topic.replace(' ', "_"));
            let url = format!("https://en.wikipedia.org/api/rest_v1/page/summary/{slug}");
            let resp = self
                .client
                .get(&url)
                .send()
                .await
                .map_err(|e| format!("wikipedia request failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("wikipedia returned {}", resp.status()));
            }
            let parsed: WikiSummary = resp
                .json()
                .await
                .map_err(|e| format!("failed parsing wikipedia response: {e}"))?;
            let title = parsed.title.unwrap_or(topic);
            let extract = parsed
                .extract
                .unwrap_or_else(|| "no summary found".to_owned());
            Ok(ToolOutput::Context(format!("{title}: {extract}")))
        })
    }
}

#[derive(Deserialize)]
struct DdgResponse {
    #[serde(rename = "AbstractText")]
    abstract_text: Option<String>,
    #[serde(rename = "Answer")]
    answer: Option<String>,
    #[serde(rename = "Heading")]
    heading: Option<String>,
}

/// Lightweight real-time web lookup using the DuckDuckGo Instant Answer API.
pub struct WebSearchTool {
    schema: ToolSchema,
    client: Client,
}

impl WebSearchTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "web_search",
                "Search the web via DuckDuckGo Instant Answers for quick factual queries.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query"
                        }
                    },
                    "required": ["query"]
                }),
            ),
            client: build_web_client(),
        }
    }
}

impl Default for WebSearchTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for WebSearchTool {
    fn id(&self) -> &str {
        "web_search"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();

        Box::pin(async move {
            if query.is_empty() {
                return Err("missing 'query'".to_owned());
            }
            let encoded = url_encode_segment(&query);
            let url = format!("https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1");
            let resp = self
                .client
                .get(&url)
                .send()
                .await
                .map_err(|e| format!("web search failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("duckduckgo returned {}", resp.status()));
            }
            let parsed: DdgResponse = resp
                .json()
                .await
                .map_err(|e| format!("failed parsing search response: {e}"))?;

            let summary = parsed
                .answer
                .filter(|s| !s.is_empty())
                .or_else(|| parsed.abstract_text.filter(|s| !s.is_empty()))
                .unwrap_or_else(|| "no instant answer available".to_owned());

            let out = match parsed.heading.filter(|h| !h.is_empty()) {
                Some(h) => format!("{h}: {summary}"),
                None => summary,
            };
            Ok(ToolOutput::Context(out))
        })
    }
}
