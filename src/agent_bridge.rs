//! Localhost HTTP bridge that lets agents and browser panes see and drive the game.
//!
//! The server binds only to the loopback interface and requires a per-process
//! token on every request, so web pages from other origins cannot inject input.
//! Requests other than the view page are answered on the UI thread.
use anyhow::{Context, Result};
use std::{
    hash::{BuildHasher, Hasher},
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, Sender},
    time::Duration,
};

pub const DEFAULT_PORT: u16 = 47_810;
/// Written to the data folder so agents can find the running bridge.
pub const DISCOVERY_FILE: &str = "agent-bridge.json";
const VIEW_PAGE: &str = include_str!("agent_bridge.html");
const MAX_BODY: usize = 1 << 20;

pub struct Request {
    pub method: String,
    pub path: String,
    pub query: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub reply: Sender<Response>,
}
impl Request {
    pub fn query(&self, name: &str) -> Option<&str> {
        self.query
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
    pub fn json(&self) -> Result<serde_json::Value> {
        if self.body.is_empty() {
            return Ok(serde_json::Value::Null);
        }
        serde_json::from_slice(&self.body).context("Request body is not JSON")
    }
    pub fn respond(&self, response: Response) {
        let _ = self.reply.send(response);
    }
}

pub struct Response {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}
impl Response {
    pub fn json(value: &serde_json::Value) -> Self {
        Self {
            status: 200,
            content_type: "application/json",
            body: serde_json::to_vec_pretty(value).expect("JSON values serialize"),
        }
    }
    pub fn error(status: u16, message: impl std::fmt::Display) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: serde_json::to_vec(&serde_json::json!({ "error": message.to_string() }))
                .expect("JSON values serialize"),
        }
    }
}

pub struct Bridge {
    pub url: String,
    pub token: String,
    pub requests: Receiver<Request>,
    discovery: PathBuf,
}
impl Bridge {
    pub fn start(ctx: egui::Context, port: u16) -> Result<Self> {
        let listener = (port..port.saturating_add(32))
            .find_map(|port| TcpListener::bind(("127.0.0.1", port)).ok())
            .context("No free loopback port for the agent bridge")?;
        let address = listener.local_addr()?;
        let token = random_token();
        let url = format!("http://127.0.0.1:{}", address.port());
        let (sender, requests) = mpsc::channel();
        let accept_token = token.clone();
        std::thread::Builder::new()
            .name("agent-bridge".into())
            .spawn(move || {
                for stream in listener.incoming().flatten() {
                    let token = accept_token.clone();
                    let sender = sender.clone();
                    let ctx = ctx.clone();
                    let _ = std::thread::Builder::new()
                        .name("agent-bridge-request".into())
                        .spawn(move || {
                            if let Err(error) = serve(stream, &token, &sender, &ctx) {
                                eprintln!("Agent bridge request failed: {error:#}");
                            }
                        });
                }
            })?;
        let discovery = std::path::absolute(DISCOVERY_FILE)?;
        let record = serde_json::json!({
            "schema_version": 1,
            "url": url,
            "token": token,
            "view": format!("{url}/?token={token}"),
            "pid": crate::process_id(),
        });
        crate::fs::write(&discovery, serde_json::to_vec_pretty(&record)?)
            .with_context(|| format!("Write {}", discovery.display()))?;
        Ok(Self {
            url,
            token,
            requests,
            discovery,
        })
    }
    pub fn view_url(&self) -> String {
        format!("{}/?token={}", self.url, self.token)
    }
}
impl Drop for Bridge {
    fn drop(&mut self) {
        // Leave a newer instance's record alone.
        let ours = crate::fs::read(&self.discovery)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .is_some_and(|record| record["token"] == self.token.as_str());
        if ours {
            let _ = crate::fs::remove_file(&self.discovery);
        }
    }
}

fn random_token() -> String {
    let random = || {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u128(
            crate::time::SystemTime::now()
                .duration_since(crate::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        );
        hasher.write_u32(crate::process_id());
        hasher.finish()
    };
    format!("{:016x}{:016x}", random(), random())
}

fn serve(
    stream: TcpStream,
    token: &str,
    sender: &Sender<Request>,
    ctx: &egui::Context,
) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut words = line.split_whitespace();
    let method = words.next().unwrap_or_default().to_string();
    let target = words.next().unwrap_or_default().to_string();
    let mut length = 0usize;
    let mut host = String::new();
    let mut header_token = None;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            let value = value.trim();
            match name.trim().to_ascii_lowercase().as_str() {
                "content-length" => length = value.parse()?,
                "host" => host = value.to_string(),
                "x-bridge-token" => header_token = Some(value.to_string()),
                _ => {}
            }
        }
    }
    let mut stream = stream;
    if length > MAX_BODY {
        return write(&mut stream, &Response::error(413, "Request body too large"));
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body)?;
    let (path, query) = target.split_once('?').unwrap_or((&target, ""));
    let query: Vec<(String, String)> = query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            (key.to_string(), percent_decode(value))
        })
        .collect();
    // Reject DNS rebinding: only loopback host names may address the bridge.
    let host_name = host
        .rsplit_once(':')
        .map_or(host.as_str(), |(name, _)| name);
    if !matches!(host_name, "127.0.0.1" | "localhost") {
        return write(
            &mut stream,
            &Response::error(403, "Bridge accepts loopback hosts only"),
        );
    }
    let supplied = header_token.or_else(|| {
        query
            .iter()
            .find(|(key, _)| key == "token")
            .map(|(_, value)| value.clone())
    });
    if supplied.as_deref() != Some(token) {
        return write(
            &mut stream,
            &Response::error(401, "Missing or wrong bridge token"),
        );
    }
    if method == "GET" && path == "/" {
        return write(
            &mut stream,
            &Response {
                status: 200,
                content_type: "text/html; charset=utf-8",
                body: VIEW_PAGE.replace("__BRIDGE_TOKEN__", token).into_bytes(),
            },
        );
    }
    let (reply, response) = mpsc::channel();
    sender.send(Request {
        method,
        path: path.to_string(),
        query,
        body,
        reply,
    })?;
    ctx.request_repaint();
    let response = response
        .recv_timeout(Duration::from_secs(20))
        .unwrap_or_else(|_| Response::error(504, "The game did not answer"));
    write(&mut stream, &response)
}

fn write(stream: &mut TcpStream, response: &Response) -> Result<()> {
    let reason = match response.status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        413 => "Payload Too Large",
        504 => "Gateway Timeout",
        _ => "Error",
    };
    write!(
        stream,
        "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        response.status,
        response.content_type,
        response.body.len()
    )?;
    stream.write_all(&response.body)?;
    stream.flush()?;
    Ok(())
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let digits = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
                match digits.and_then(|d| u8::from_str_radix(d, 16).ok()) {
                    Some(byte) => {
                        out.push(byte);
                        i += 3;
                        continue;
                    }
                    None => out.push(b'%'),
                }
            }
            b'+' => out.push(b' '),
            byte => out.push(byte),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Absolute path without Windows' verbatim prefix, so it pastes cleanly anywhere.
pub fn display_path(path: &Path) -> String {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let text = absolute.display().to_string();
    text.strip_prefix(r"\\?\")
        .map(str::to_owned)
        .unwrap_or(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_decoding_handles_escapes_plus_and_truncation() {
        assert_eq!(percent_decode("a%20b+c"), "a b c");
        assert_eq!(percent_decode("x%2"), "x%2");
        assert_eq!(percent_decode("%zz"), "%zz");
    }

    #[test]
    fn tokens_are_distinct_hex() {
        let a = random_token();
        assert_eq!(a.len(), 32);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, random_token());
    }
}
