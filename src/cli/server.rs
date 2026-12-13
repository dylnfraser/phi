use serde::Deserialize;
use serde_json::json;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};

use crate::{FernError, Model};

#[derive(Deserialize)]
struct PromptPayload {
    query: String,
}

/// Runs a lightweight localhost HTTP/1.1 JSON server (`127.0.0.1:<port>`) so
/// launchers, scripts, Apple Shortcuts, or Raycast can query Fern with <1ms local IPC overhead.
///
/// Endpoints:
/// - `GET  /health` -> `{"status":"ok"}`
/// - `GET  /stats`  -> session latency & zero-LLM telemetry JSON
/// - `POST /prompt` -> `{"query":"..."}` -> `{"reply":"...","used_llm":false,"total_ms":1}`
pub async fn run_http_server(model: &mut Model, port: u16) -> Result<(), FernError> {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).await?;
    println!("fern local server listening on http://{addr}");

    loop {
        let (stream, _) = listener.accept().await?;
        let _ = handle_connection(stream, model).await;
    }
}

async fn handle_connection(mut stream: TcpStream, model: &mut Model) -> Result<(), FernError> {
    let mut buf = vec![0u8; 32 * 1024];
    let n = stream.read(&mut buf).await?;
    if n == 0 {
        return Ok(());
    }
    let raw = String::from_utf8_lossy(&buf[..n]);
    let (status, body) = dispatch_http_request(&raw, model).await;

    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes()).await?;
    Ok(())
}

/// Parses and dispatches a single HTTP/1.1 request (also directly unit-testable).
pub async fn dispatch_http_request(raw: &str, model: &mut Model) -> (&'static str, String) {
    let first_line = raw.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    match (method, path) {
        ("GET", "/health") => ("200 OK", json!({ "status": "ok" }).to_string()),
        ("GET", "/stats") => {
            let s = model.stats();
            (
                "200 OK",
                json!({
                    "total_turns": s.total_turns,
                    "zero_llm_turns": s.zero_llm_turns,
                    "zero_llm_pct": s.zero_llm_pct(),
                    "avg_turn_ms": s.avg_turn_ms(),
                })
                .to_string(),
            )
        }
        ("POST", "/prompt") => {
            let body = raw
                .split_once("\r\n\r\n")
                .or_else(|| raw.split_once("\n\n"))
                .map(|(_, b)| b.trim())
                .unwrap_or("");
            match serde_json::from_str::<PromptPayload>(body) {
                Ok(payload) => match model.prompt(&payload.query).await {
                    Ok(reply) => {
                        let last = model.stats().last_turn.as_ref();
                        (
                            "200 OK",
                            json!({
                                "reply": reply,
                                "used_llm": last.map(|m| m.used_llm).unwrap_or(false),
                                "total_ms": last.map(|m| m.total_ms).unwrap_or(0),
                            })
                            .to_string(),
                        )
                    }
                    Err(err) => (
                        "500 Internal Server Error",
                        json!({ "error": err.to_string() }).to_string(),
                    ),
                },
                Err(err) => (
                    "400 Bad Request",
                    json!({ "error": format!("invalid json: {err}") }).to_string(),
                ),
            }
        }
        _ => ("404 Not Found", json!({ "error": "not found" }).to_string()),
    }
}
