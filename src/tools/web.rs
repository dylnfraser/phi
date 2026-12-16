use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};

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
        // Keep warmed connections around between questions.
        .pool_idle_timeout(Duration::from_secs(300))
        .tcp_keepalive(Duration::from_secs(60))
        .user_agent("fern-assistant/0.1")
        .build()
        .unwrap_or_else(|_| Client::new())
}

/// Opens (and pools) a connection to `url`'s host with a HEAD request,
/// ignoring the response: only the connection matters.
async fn preconnect(client: &Client, url: &str) {
    let _ = client.head(url).send().await;
}

/// How long a DuckDuckGo search waits for the instant answer once the
/// results are in. It's optional (and usually empty), so it shouldn't hold up
/// the reply.
const ANSWER_GRACE: Duration = Duration::from_millis(150);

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
/// Real-time weather. The first check for a place asks wttr.in (which also
/// finds "here" from the IP address) and, in the background, notes that
/// place's coordinates; later checks ask Open-Meteo by coordinates, which is
/// several times faster. Any Open-Meteo failure falls back to wttr.in.
pub struct WeatherTool {
    schema: ToolSchema,
    client: Client,
    /// Coordinates by requested location (lowercased; "" is "here").
    places: Arc<Mutex<HashMap<String, Place>>>,
    /// Whether wttr.in answers in °F, which it decides by where the user is.
    fahrenheit: Arc<Mutex<Option<bool>>>,
}

/// Where a requested location is, and how to report it.
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub name: String,
    pub latitude: f64,
    pub longitude: f64,
    pub fahrenheit: bool,
}

impl WeatherTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "weather",
                "Get the weather now, or the forecast for a day up to two weeks ahead, for a city or location (leave location empty for local IP-based weather). Use it for what to wear or bring, and for plans outside.",
                json!({
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City or region name (e.g. 'Toronto', 'Tokyo'); empty for where the user is"
                        },
                        "day": {
                            "type": "string",
                            "description": "The day to forecast, with a time if one matters ('tomorrow', 'friday', 'tomorrow at 4pm', 'this weekend'); empty for right now"
                        }
                    }
                }),
            ),
            client: build_web_client(),
            places: Arc::default(),
            fahrenheit: Arc::default(),
        }
    }

    /// The forecast from Open-Meteo for a known place.
    async fn open_meteo(&self, place: &Place) -> Result<String, String> {
        // The units wttr.in used, so answers don't switch between them.
        let mut place = place.clone();
        if let Some(fahrenheit) = *self.fahrenheit.lock().unwrap_or_else(|p| p.into_inner()) {
            place.fahrenheit = fahrenheit;
        }
        let place = &place;
        let unit = if place.fahrenheit {
            "fahrenheit"
        } else {
            "celsius"
        };
        let url = format!(
            "https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}\
             &current=temperature_2m,apparent_temperature,weather_code\
             &daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max\
             &forecast_days=1&timezone=auto&temperature_unit={unit}",
            place.latitude, place.longitude
        );
        let body: Value = self
            .client
            .get(&url)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        describe_open_meteo(place, &body).ok_or_else(|| "unexpected forecast".to_owned())
    }

    /// The forecast for `days` (and, with `at`, that hour) from Open-Meteo.
    async fn open_meteo_days(
        &self,
        place: &Place,
        days: &[chrono::NaiveDate],
        at: Option<chrono::NaiveTime>,
    ) -> Result<String, String> {
        let mut place = place.clone();
        if let Some(fahrenheit) = *self.fahrenheit.lock().unwrap_or_else(|p| p.into_inner()) {
            place.fahrenheit = fahrenheit;
        }
        let (first, last) = (days.first().ok_or("no day")?, days.last().ok_or("no day")?);
        let (unit, wind) = if place.fahrenheit {
            ("fahrenheit", "mph")
        } else {
            ("celsius", "kmh")
        };
        let url = format!(
            "https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}\
             &daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max\
             &hourly=temperature_2m,apparent_temperature,precipitation_probability,weather_code\
             &timezone=auto&start_date={first}&end_date={last}\
             &temperature_unit={unit}&wind_speed_unit={wind}",
            place.latitude, place.longitude
        );
        let body: Value = self
            .client
            .get(&url)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        describe_forecast(&place, &body, at).ok_or_else(|| "unexpected forecast".to_owned())
    }

    /// Where `location` is, looked up now if it isn't known yet.
    async fn place_now(&self, location: &str) -> Result<Place, String> {
        let key = location.to_lowercase();
        if let Some(place) = self
            .places
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)
            .cloned()
        {
            return Ok(place);
        }
        let url = format!("https://wttr.in/{}?format=j1", url_encode_segment(location));
        let body: Value = self
            .client
            .get(&url)
            .timeout(Duration::from_secs(8))
            .send()
            .await
            .map_err(|e| format!("weather request failed: {e}"))?
            .json()
            .await
            .map_err(|e| format!("couldn't read the weather service's answer: {e}"))?;
        let place = place_from_wttr(&body, location)
            .ok_or_else(|| format!("couldn't find a place called {location}"))?;
        self.places
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key, place.clone());
        Ok(place)
    }

    /// The one-line report from wttr.in (`Springfield: 🌧 +56°F`).
    async fn wttr(&self, location: &str) -> Result<String, String> {
        let url = format!("https://wttr.in/{}?format=3", url_encode_segment(location));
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
        Ok(text.trim().to_owned())
    }

    /// Notes where `location` is, in the background (wttr.in's JSON has the
    /// coordinates but is slow, so nothing waits for it).
    fn learn_place(&self, location: &str) {
        let client = self.client.clone();
        let places = Arc::clone(&self.places);
        let key = location.to_lowercase();
        let requested = location.to_owned();
        let url = format!("https://wttr.in/{}?format=j1", url_encode_segment(location));
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                let Ok(resp) = client.get(&url).send().await else {
                    return;
                };
                let Ok(body) = resp.json::<Value>().await else {
                    return;
                };
                if let Some(place) = place_from_wttr(&body, &requested) {
                    places
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .insert(key, place);
                }
            });
        }
    }
}

/// The place in a wttr.in `format=j1` response for `requested` ("" for
/// "here"): the coordinates wttr.in itself used, and the name asked for (or,
/// for "here", the nearest area's). °F for the United States unless wttr.in's
/// own answers say otherwise.
pub fn place_from_wttr(body: &Value, requested: &str) -> Option<Place> {
    let area = body.get("nearest_area")?.get(0)?;
    let text = |key: &str| {
        area.get(key)?
            .get(0)?
            .get("value")?
            .as_str()
            .map(str::to_owned)
    };
    let number = |key: &str| area.get(key)?.as_str()?.parse::<f64>().ok();
    // "Lat 34.23 and Lon 139.29": where wttr.in looked.
    let used = body
        .get("request")
        .and_then(|r| r.get(0))
        .and_then(|r| r.get("query"))
        .and_then(Value::as_str)
        .and_then(|q| {
            let mut nums = q.split_whitespace().filter_map(|w| w.parse::<f64>().ok());
            Some((nums.next()?, nums.next()?))
        });
    let (latitude, longitude) = match used {
        Some(coords) => coords,
        None => (number("latitude")?, number("longitude")?),
    };
    let name = if requested.trim().is_empty() {
        text("areaName")?
    } else {
        title_case(requested.trim())
    };
    Some(Place {
        name,
        latitude,
        longitude,
        fahrenheit: text("country").is_some_and(|c| c == "United States of America"),
    })
}

fn title_case(text: &str) -> String {
    text.split(' ')
        .map(|w| {
            let mut chars = w.chars();
            chars
                .next()
                .map_or_else(String::new, |c| c.to_uppercase().chain(chars).collect())
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// `Springfield: moderate rain, 56°F (feels like 52°F)` from an Open-Meteo
/// `current` response.
pub fn describe_open_meteo(place: &Place, body: &Value) -> Option<String> {
    let current = body.get("current")?;
    let temp = current.get("temperature_2m")?.as_f64()?;
    let unit = if place.fahrenheit { "°F" } else { "°C" };
    let mut out = format!("{}: ", place.name);
    if let Some(code) = current.get("weather_code").and_then(Value::as_u64) {
        out.push_str(&format!("{}, ", weather_code_text(code)));
    }
    out.push_str(&format!("{temp:.0}{unit}"));
    if let Some(feels) = current.get("apparent_temperature").and_then(Value::as_f64)
        && (feels - temp).abs() >= 2.0
    {
        out.push_str(&format!(" (feels like {feels:.0}{unit})"));
    }
    let today = |key: &str| body.get("daily")?.get(key)?.get(0)?.as_f64();
    if let (Some(high), Some(low)) = (today("temperature_2m_max"), today("temperature_2m_min")) {
        out.push_str(&format!("; today high {high:.0}{unit}, low {low:.0}{unit}"));
        if let Some(rain) = today("precipitation_probability_max") {
            out.push_str(&format!(", {rain:.0}% chance of rain"));
        }
    }
    Some(out)
}

/// `Springfield, Wed Dec 16: light rain, high 52°F, low 41°F, 70% chance of
/// rain, wind up to 12 mph` for each day of an Open-Meteo `daily` response,
/// and, with `at`, that hour of the first day.
pub fn describe_forecast(
    place: &Place,
    body: &Value,
    at: Option<chrono::NaiveTime>,
) -> Option<String> {
    let daily = body.get("daily")?;
    let unit = if place.fahrenheit { "°F" } else { "°C" };
    let wind_unit = if place.fahrenheit { "mph" } else { "km/h" };
    let column = |key: &str, i: usize| daily.get(key)?.get(i)?.as_f64();
    let times = daily.get("time")?.as_array()?;
    let mut lines = Vec::new();
    for (i, day) in times.iter().enumerate() {
        let date = chrono::NaiveDate::parse_from_str(day.as_str()?, "%Y-%m-%d").ok()?;
        let mut line = format!("{}, {}: ", place.name, date.format("%a %b %-d"));
        if let Some(code) = daily
            .get("weather_code")
            .and_then(|c| c.get(i))
            .and_then(Value::as_u64)
        {
            line.push_str(weather_code_text(code));
        }
        if let (Some(high), Some(low)) = (
            column("temperature_2m_max", i),
            column("temperature_2m_min", i),
        ) {
            line.push_str(&format!(", high {high:.0}{unit}, low {low:.0}{unit}"));
        }
        if let Some(rain) = column("precipitation_probability_max", i) {
            line.push_str(&format!(", {rain:.0}% chance of rain"));
        }
        if let Some(wind) = column("wind_speed_10m_max", i) {
            line.push_str(&format!(", wind up to {wind:.0} {wind_unit}"));
        }
        lines.push(line);
    }
    if let Some(at) = at
        && let Some(first) = times.first().and_then(Value::as_str)
    {
        let hourly = body.get("hourly")?;
        let wanted = format!("{first}T{}", at.format("%H:00"));
        if let Some(h) = hourly
            .get("time")?
            .as_array()?
            .iter()
            .position(|t| t.as_str() == Some(wanted.as_str()))
        {
            let col = |key: &str| hourly.get(key)?.get(h)?.as_f64();
            let mut line = format!("at {}: ", at.format("%-I %p"));
            if let Some(code) = hourly
                .get("weather_code")
                .and_then(|c| c.get(h))
                .and_then(Value::as_u64)
            {
                line.push_str(&format!("{}, ", weather_code_text(code)));
            }
            if let Some(t) = col("temperature_2m") {
                line.push_str(&format!("{t:.0}{unit}"));
            }
            if let Some(feels) = col("apparent_temperature")
                && col("temperature_2m").is_some_and(|t| (feels - t).abs() >= 2.0)
            {
                line.push_str(&format!(" (feels like {feels:.0}{unit})"));
            }
            if let Some(rain) = col("precipitation_probability") {
                line.push_str(&format!(", {rain:.0}% chance of rain"));
            }
            lines.push(line);
        }
    }
    (!lines.is_empty()).then(|| lines.join("\n"))
}

/// Days to forecast, and an hour of the first one.
pub type ForecastDays = (Vec<chrono::NaiveDate>, Option<chrono::NaiveTime>);

/// The days (and hour) `day` asks about: "tomorrow", "friday at 4pm", "this
/// weekend". `None` for right now; an error for a day that can't be
/// forecast.
pub fn forecast_days(day: &str, today: chrono::NaiveDate) -> Result<Option<ForecastDays>, String> {
    use chrono::Datelike;
    let lower = day.trim().to_lowercase();
    if lower.is_empty() || ["now", "right now", "currently", "today"].contains(&lower.as_str()) {
        return Ok(None);
    }
    if lower.contains("weekend") {
        let to_saturday = (5 - today.weekday().num_days_from_monday() as i64).rem_euclid(7);
        let saturday = today + chrono::Duration::days(to_saturday);
        let sunday = saturday + chrono::Duration::days(1);
        // On Sunday, "this weekend" is today.
        return Ok(Some(if today.weekday() == chrono::Weekday::Sun {
            (vec![today], None)
        } else {
            (vec![saturday, sunday], None)
        }));
    }
    // Worked out from `today` (not the clock), at the current time of day.
    let now = today.and_time(chrono::Local::now().time());
    let when = crate::tools::productivity::parse_datetime_from(&lower, now)
        .map_err(|_| format!("couldn't tell which day '{day}' is"))?;
    let at = crate::tools::productivity::has_clock_time(&lower).then(|| when.time());
    let date = when.date();
    if date < today {
        return Err("that day has already passed".to_owned());
    }
    if (date - today).num_days() > 15 {
        return Err("forecasts only go about two weeks ahead".to_owned());
    }
    if date == today && at.is_none() {
        return Ok(None);
    }
    Ok(Some((vec![date], at)))
}

/// WMO weather interpretation codes, as Open-Meteo reports them.
pub fn weather_code_text(code: u64) -> &'static str {
    match code {
        0 => "clear",
        1 => "mostly clear",
        2 => "partly cloudy",
        3 => "overcast",
        45 | 48 => "fog",
        51 => "light drizzle",
        53 => "drizzle",
        55 => "heavy drizzle",
        56 | 57 => "freezing drizzle",
        61 => "light rain",
        63 => "moderate rain",
        65 => "heavy rain",
        66 | 67 => "freezing rain",
        71 => "light snow",
        73 => "snow",
        75 => "heavy snow",
        77 => "snow grains",
        80 => "light showers",
        81 => "showers",
        82 => "heavy showers",
        85 | 86 => "snow showers",
        95 => "thunderstorms",
        96 | 99 => "thunderstorms with hail",
        _ => "unsettled",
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

    fn warm(&self) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            tokio::join!(
                preconnect(&self.client, "https://wttr.in/"),
                preconnect(&self.client, "https://api.open-meteo.com/"),
            );
        })
    }

    /// wttr.in closes idle connections within about two seconds.
    fn stays_warm(&self) -> bool {
        false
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
        let day = args
            .get("day")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();

        Box::pin(async move {
            let today = chrono::Local::now().date_naive();
            if let Some((days, at)) = forecast_days(&day, today)? {
                let place = self.place_now(&location).await?;
                let report = self.open_meteo_days(&place, &days, at).await?;
                return Ok(ToolOutput::Context(report));
            }
            let known = self
                .places
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get(&location.to_lowercase())
                .cloned();
            if let Some(place) = &known
                && let Ok(report) = self.open_meteo(place).await
            {
                return Ok(ToolOutput::Context(report));
            }
            if known.is_none() {
                self.learn_place(&location);
            }
            let report = self.wttr(&location).await?;
            if report.contains("°F") || report.contains("°C") {
                *self.fahrenheit.lock().unwrap_or_else(|p| p.into_inner()) =
                    Some(report.contains("°F"));
            }
            Ok(ToolOutput::Context(report))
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

    fn warm(&self) -> BoxFuture<'_, ()> {
        Box::pin(preconnect(
            &self.client,
            "https://en.wikipedia.org/api/rest_v1/",
        ))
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

/// Where `web_search` gets results from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SearchBackend {
    /// DuckDuckGo's HTML results page plus its Instant Answer API (no key needed).
    #[default]
    DuckDuckGo,
    /// A SearXNG instance's JSON API (`<base>/search?format=json`); JSON output
    /// must be enabled in the instance's `settings.yml`.
    SearXng { base_url: String },
}

impl SearchBackend {
    /// Parses `duckduckgo` or `searxng` (the latter needs `searxng_url`).
    pub fn parse(name: &str, searxng_url: Option<&str>) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | "duckduckgo" | "ddg" => Some(Self::DuckDuckGo),
            "searxng" | "searx" => searxng_url.map(|url| Self::SearXng {
                base_url: url.trim_end_matches('/').to_owned(),
            }),
            _ => None,
        }
    }
}

/// One web search hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Browser-like user agent for DuckDuckGo's HTML endpoint, which serves a bot
/// check to unknown agents.
const BROWSER_UA: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15";

/// Decodes the HTML entities DuckDuckGo uses in titles and snippets.
pub fn decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let tail = &rest[amp..];
        let Some(semi) = tail.find(';').filter(|&i| i <= 10) else {
            out.push('&');
            rest = &tail[1..];
            continue;
        };
        let entity = &tail[1..semi];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            _ => entity
                .strip_prefix("#x")
                .or_else(|| entity.strip_prefix("#X"))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                .or_else(|| entity.strip_prefix('#').and_then(|d| d.parse().ok()))
                .and_then(char::from_u32),
        };
        match decoded {
            Some(c) => {
                out.push(c);
                rest = &tail[semi + 1..];
            }
            None => {
                out.push('&');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn strip_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for c in input.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    decode_html_entities(
        out.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .as_str(),
    )
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(b) = u8::from_str_radix(&input[i + 1..i + 3], 16)
        {
            out.push(b);
            i += 3;
        } else {
            out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Resolves DuckDuckGo redirect links (`//duckduckgo.com/l/?uddg=<url>`) to the target URL.
fn resolve_ddg_link(href: &str) -> String {
    let href = decode_html_entities(href);
    if let Some(start) = href.find("uddg=") {
        let encoded = &href[start + 5..];
        let end = encoded.find('&').unwrap_or(encoded.len());
        return percent_decode(&encoded[..end]);
    }
    if let Some(rest) = href.strip_prefix("//") {
        return format!("https://{rest}");
    }
    href
}

/// Extracts organic results from a DuckDuckGo HTML results page (ads are skipped).
pub fn parse_ddg_html(html: &str, limit: usize) -> Vec<SearchResult> {
    const TITLE: &str = "class=\"result__a\"";
    const SNIPPET: &str = "class=\"result__snippet\"";
    let mut results = Vec::new();
    let starts: Vec<usize> = html.match_indices(TITLE).map(|(i, _)| i).collect();

    for (n, &start) in starts.iter().enumerate() {
        let end = starts.get(n + 1).copied().unwrap_or(html.len());
        let block = &html[start..end];

        let href = block
            .find("href=\"")
            .map(|i| &block[i + 6..])
            .and_then(|rest| rest.find('"').map(|j| &rest[..j]))
            .unwrap_or("");
        if href.is_empty() || href.contains("duckduckgo.com/y.js") || href.contains("ad_provider") {
            continue;
        }
        let title = block
            .find('>')
            .map(|i| &block[i + 1..])
            .and_then(|rest| rest.find("</a>").map(|j| strip_tags(&rest[..j])))
            .unwrap_or_default();
        let snippet = block
            .find(SNIPPET)
            .map(|i| &block[i..])
            .and_then(|rest| rest.find('>').map(|j| &rest[j + 1..]))
            .and_then(|rest| rest.find("</a>").map(|j| strip_tags(&rest[..j])))
            .unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        results.push(SearchResult {
            title,
            url: resolve_ddg_link(href),
            snippet,
        });
        if results.len() >= limit {
            break;
        }
    }
    results
}

#[derive(Deserialize)]
struct SearxResponse {
    #[serde(default)]
    results: Vec<SearxResult>,
}

#[derive(Deserialize)]
struct SearxResult {
    #[serde(default)]
    title: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    content: String,
}

/// Formats results as a numbered list for the LLM.
pub fn format_search_results(
    query: &str,
    answer: Option<&str>,
    results: &[SearchResult],
) -> String {
    let mut out = String::new();
    if let Some(answer) = answer {
        out.push_str(&format!("instant answer: {answer}\n"));
    }
    if results.is_empty() && answer.is_none() {
        return format!("no web results found for '{query}'");
    }
    for (i, r) in results.iter().enumerate() {
        out.push_str(&format!("{}. {} ({})", i + 1, r.title, r.url));
        if !r.snippet.is_empty() {
            out.push_str(&format!(" - {}", r.snippet));
        }
        out.push('\n');
    }
    out.trim_end().to_owned()
}

/// Real-time web search via DuckDuckGo (HTML results + Instant Answers) or SearXNG.
/// Returns `ToolOutput::Context` so the LLM can summarize the results.
pub struct WebSearchTool {
    schema: ToolSchema,
    client: Client,
    backend: SearchBackend,
    max_results: usize,
}

impl WebSearchTool {
    pub fn new() -> Self {
        Self {
            schema: ToolSchema::new(
                "web_search",
                "Search the web for current information, news, or facts.",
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
            backend: SearchBackend::default(),
            max_results: 5,
        }
    }

    /// Selects DuckDuckGo or a SearXNG instance.
    pub fn with_backend(mut self, backend: SearchBackend) -> Self {
        self.backend = backend;
        self
    }

    /// Caps how many results are passed to the LLM (default 5).
    pub fn with_max_results(mut self, max_results: usize) -> Self {
        self.max_results = max_results.max(1);
        self
    }

    async fn instant_answer(&self, query: &str) -> Option<String> {
        let encoded = url_encode_segment(query);
        let url = format!("https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1");
        let parsed: DdgResponse = self.client.get(&url).send().await.ok()?.json().await.ok()?;
        let summary = parsed
            .answer
            .filter(|s| !s.is_empty())
            .or_else(|| parsed.abstract_text.filter(|s| !s.is_empty()))?;
        Some(match parsed.heading.filter(|h| !h.is_empty()) {
            Some(h) => format!("{h}: {summary}"),
            None => summary,
        })
    }

    async fn ddg_results(&self, query: &str) -> Result<Vec<SearchResult>, String> {
        let url = format!(
            "https://html.duckduckgo.com/html/?q={}",
            url_encode_segment(query)
        );
        let resp = self
            .client
            .get(&url)
            .header(reqwest::header::USER_AGENT, BROWSER_UA)
            .send()
            .await
            .map_err(|e| format!("web search failed: {e}"))?;
        // DuckDuckGo answers 202 with a bot check when it rate-limits a client.
        if resp.status() != reqwest::StatusCode::OK {
            return Err(format!("duckduckgo returned {}", resp.status()));
        }
        let html = resp
            .text()
            .await
            .map_err(|e| format!("failed reading search results: {e}"))?;
        Ok(parse_ddg_html(&html, self.max_results))
    }

    async fn searxng_results(&self, base: &str, query: &str) -> Result<Vec<SearchResult>, String> {
        let url = format!("{base}/search?q={}&format=json", url_encode_segment(query));
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("searxng request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "searxng returned {} (is `json` enabled under search.formats?)",
                resp.status()
            ));
        }
        let parsed: SearxResponse = resp
            .json()
            .await
            .map_err(|e| format!("failed parsing searxng response: {e}"))?;
        Ok(parsed
            .results
            .into_iter()
            .take(self.max_results)
            .map(|r| SearchResult {
                title: r.title,
                url: r.url,
                snippet: r.content,
            })
            .collect())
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

    fn warm(&self) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            match &self.backend {
                SearchBackend::SearXng { base_url } => preconnect(&self.client, base_url).await,
                SearchBackend::DuckDuckGo => {
                    tokio::join!(
                        preconnect(&self.client, "https://html.duckduckgo.com/html/"),
                        preconnect(&self.client, "https://api.duckduckgo.com/"),
                    );
                }
            }
        })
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
            let (results, answer) = match &self.backend {
                SearchBackend::SearXng { base_url } => {
                    (self.searxng_results(base_url, &query).await, None)
                }
                SearchBackend::DuckDuckGo => {
                    // Both at once; once the results are in, the instant
                    // answer gets only a short grace period.
                    let results = self.ddg_results(&query);
                    let answer = self.instant_answer(&query);
                    tokio::pin!(results, answer);
                    tokio::select! {
                        r = &mut results => {
                            let a = tokio::time::timeout(ANSWER_GRACE, &mut answer).await;
                            (r, a.ok().flatten())
                        }
                        a = &mut answer => (results.await, a),
                    }
                }
            };
            if let Ok(results) = &results {
                // "read the second one" names a result by its place.
                crate::tools::reading::remember_links(
                    results.iter().map(|r| r.url.clone()).collect(),
                );
            }
            match (results, answer) {
                (Ok(results), answer) => Ok(ToolOutput::Context(format_search_results(
                    &query,
                    answer.as_deref(),
                    &results,
                ))),
                (Err(_), Some(answer)) => Ok(ToolOutput::Context(format_search_results(
                    &query,
                    Some(&answer),
                    &[],
                ))),
                (Err(err), None) => Err(err),
            }
        })
    }
}
