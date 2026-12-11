//! Minimal raw CDP (Chrome DevTools Protocol) client.
//!
//! Shared by every feature that drives a real browser over the DevTools
//! protocol: duck.ai VQD capture today, DOM-based providers later.
//! Deliberately implemented as raw JSON-RPC over websocket (the stack
//! already depends on `tokio-tungstenite`) instead of a typed automation
//! library such as chromiumoxide: Lightpanda implements a subset of CDP,
//! and raw calls let the same code talk to Lightpanda today and a full
//! Chromium tomorrow by only changing the endpoint address.

use anyhow::{anyhow, bail, Context, Result};
use futures::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpStream;
use tokio::sync::broadcast;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{connect_async, MaybeTlsStream, WebSocketStream};

type Writer = futures::stream::SplitSink<WebSocketStream<MaybeTlsStream<TcpStream>>, Message>;
type Pending = Arc<Mutex<HashMap<i64, tokio::sync::oneshot::Sender<Result<Value>>>>>;

/// One browser-level CDP websocket connection. Responses are routed to
/// their callers by id; unsolicited events are fanned out to subscribers
/// (see [`CdpSession::subscribe_events`]).
pub struct CdpSession {
    write: Arc<tokio::sync::Mutex<Writer>>,
    pending: Pending,
    next_id: Arc<AtomicI64>,
    event_tx: broadcast::Sender<Value>,
    reader: tokio::task::JoinHandle<()>,
}

impl CdpSession {
    /// Connect to a CDP endpoint. Accepts a websocket URL directly
    /// (`ws://host:9222/...`), an HTTP debugging endpoint
    /// (`http://host:9222`, discovered via `/json/version`), or a bare
    /// `host:port`.
    pub async fn connect(endpoint: &str) -> Result<Self> {
        let endpoint = endpoint.trim();
        let ws_url = if endpoint.starts_with("ws://") || endpoint.starts_with("wss://") {
            endpoint.to_string()
        } else {
            let http_base = if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
                endpoint.trim_end_matches('/').to_string()
            } else {
                format!("http://{endpoint}")
            };
            let version_url = format!("{http_base}/json/version");
            // Reuse one discovery client instead of rebuilding a TLS
            // client on every CDP connect (per chat / per capture).
            static DISCOVERY: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
            let client = DISCOVERY.get_or_init(reqwest::Client::new);
            let version: Value = client
                .get(&version_url)
                .timeout(Duration::from_secs(10))
                .send()
                .await
                .with_context(|| format!("failed to reach CDP at {version_url}"))?
                .error_for_status()?
                .json()
                .await
                .context("failed to parse CDP /json/version response")?;
            let advertised = version
                .get("webSocketDebuggerUrl")
                .and_then(Value::as_str)
                .context("no webSocketDebuggerUrl in /json/version response")?;
            // CRITICAL for remote Lightpanda/Chromium: the advertised URL
            // is written from the browser host's point of view (typically
            // ws://127.0.0.1:9222/) and is unreachable when the browser is
            // on another machine. Rewrite its authority to the endpoint
            // the user actually configured.
            rewrite_ws_host(advertised, &http_base)
        };

        let (ws, _) = connect_async(&ws_url)
            .await
            .with_context(|| format!("failed to connect to CDP websocket {ws_url}"))?;
        let (write, mut read) = ws.split();

        let pending: Pending = Arc::new(Mutex::new(HashMap::new()));
        let (event_tx, _) = broadcast::channel::<Value>(512);

        let reader_pending = Arc::clone(&pending);
        let reader_event_tx = event_tx.clone();
        let reader = tokio::spawn(async move {
            while let Some(msg) = read.next().await {
                let text = match msg {
                    Ok(Message::Text(text)) => text,
                    Ok(Message::Close(_)) | Err(_) => break,
                    _ => continue,
                };
                let Ok(value) = serde_json::from_str::<Value>(&text) else {
                    continue;
                };
                if let Some(id) = value.get("id").and_then(Value::as_i64) {
                    if let Some(sender) = reader_pending.lock().unwrap().remove(&id) {
                        if let Some(error) = value.get("error") {
                            let _ = sender.send(Err(anyhow!("cdp error: {error}")));
                        } else {
                            let _ = sender
                                .send(Ok(value.get("result").cloned().unwrap_or(Value::Null)));
                        }
                    }
                    continue;
                }
                let _ = reader_event_tx.send(value);
            }
            for (_, sender) in reader_pending.lock().unwrap().drain() {
                let _ = sender.send(Err(anyhow!("cdp connection closed")));
            }
        });

        Ok(Self {
            write: Arc::new(tokio::sync::Mutex::new(write)),
            pending,
            next_id: Arc::new(AtomicI64::new(1)),
            event_tx,
            reader,
        })
    }

    /// Subscribe to unsolicited CDP events (page/network/etc.).
    /// Lagging receivers get `RecvError::Lagged` and should resubscribe
    /// or skip ahead; connection closure ends the stream.
    pub fn subscribe_events(&self) -> broadcast::Receiver<Value> {
        self.event_tx.subscribe()
    }

    pub async fn call(
        &self,
        method: &str,
        params: Value,
        session_id: Option<&str>,
    ) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);

        let mut request = json!({ "id": id, "method": method, "params": params });
        if let Some(session_id) = session_id {
            request["sessionId"] = Value::String(session_id.to_string());
        }
        let text = serde_json::to_string(&request)?;
        {
            let mut write = self.write.lock().await;
            write
                .send(Message::Text(text))
                .await
                .context("failed to send CDP message")?;
        }
        match rx.await {
            Ok(result) => result,
            Err(_) => bail!("cdp connection closed while waiting for {method}"),
        }
    }

    pub async fn call_session(
        &self,
        session_id: &str,
        method: &str,
        params: Value,
    ) -> Result<Value> {
        self.call(method, params, Some(session_id)).await
    }

    /// `Target.createTarget` — returns the new target id.
    pub async fn create_target(&self, url: &str) -> Result<String> {
        let target = self
            .call("Target.createTarget", json!({ "url": url }), None)
            .await?;
        target
            .get("targetId")
            .and_then(Value::as_str)
            .map(str::to_string)
            .context("Target.createTarget: empty targetId")
    }

    /// `Target.attachToTarget` (flatten) — returns the session id.
    pub async fn attach(&self, target_id: &str) -> Result<String> {
        let attached = self
            .call(
                "Target.attachToTarget",
                json!({ "targetId": target_id, "flatten": true }),
                None,
            )
            .await?;
        attached
            .get("sessionId")
            .and_then(Value::as_str)
            .map(str::to_string)
            .context("Target.attachToTarget: empty sessionId")
    }

    pub async fn close_target(&self, target_id: &str) -> Result<Value> {
        self.call("Target.closeTarget", json!({ "targetId": target_id }), None)
            .await
    }

    pub async fn close(self) {
        self.reader.abort();
    }
}

/// Replace the authority (host:port) of a websocket URL with the authority
/// of the configured HTTP endpoint, preserving scheme, path and query.
/// Returns the URL unchanged if either side cannot be parsed.
pub fn rewrite_ws_host(ws_url: &str, endpoint: &str) -> String {
    fn authority(url: &str) -> Option<(&str, &str, &str)> {
        // split "scheme://authority/rest"
        let (scheme, rest) = url.split_once("://")?;
        let (authority, tail) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        Some((scheme, authority, tail))
    }
    let (ws_scheme, _, ws_tail) = match authority(ws_url) {
        Some(parts) => parts,
        None => return ws_url.to_string(),
    };
    let (_, endpoint_authority, _) = match authority(endpoint) {
        Some(parts) => parts,
        None => return ws_url.to_string(),
    };
    if endpoint_authority.is_empty() {
        return ws_url.to_string();
    }
    format!("{ws_scheme}://{endpoint_authority}{ws_tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_ws_host_for_remote_lightpanda() {
        // The exact case verified against a real Lightpanda: it advertises
        // ws://127.0.0.1:9222/ while actually listening on the LAN host.
        assert_eq!(
            rewrite_ws_host("ws://127.0.0.1:9222/", "http://192.168.18.18:9222"),
            "ws://192.168.18.18:9222/"
        );
        assert_eq!(
            rewrite_ws_host(
                "ws://127.0.0.1:9222/devtools/browser/abc",
                "http://192.168.18.18:9222/"
            ),
            "ws://192.168.18.18:9222/devtools/browser/abc"
        );
        assert_eq!(
            rewrite_ws_host("ws://127.0.0.1:9222/", "127.0.0.1:9222"),
            "ws://127.0.0.1:9222/"
        );
        // Unparseable inputs pass through unchanged.
        assert_eq!(rewrite_ws_host("not-a-url", "http://h:9222"), "not-a-url");
    }
}
