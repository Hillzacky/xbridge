//! Sources for the duck.ai `X-Vqd-Hash-1` proof-of-work header.
//!
//! duck.ai's PoW is a JavaScript challenge needing a real DOM and
//! `crypto.subtle.digest`, so it cannot be solved by a pure Rust/Go
//! program. The bridge either reuses a hash captured once from a real
//! browser ([`StaticVqd`]) or captures a fresh one on demand by driving a
//! remote Chromium/Lightpanda over CDP ([`CdpVqd`], via [`crate::cdp`]).

use crate::cdp::CdpSession;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

/// Supplies a ready-to-use `X-Vqd-Hash-1` value for each chat request.
#[async_trait]
pub trait VqdProvider: Send + Sync {
    async fn get(&self) -> Result<String>;
    /// Drop any cached value so the next [`get`](VqdProvider::get) refreshes.
    /// Called by the duck.ai client when upstream rejects the hash (400/418/429).
    fn invalidate(&self);
}

/// Always returns the same pre-captured hash.
///
/// Note: the hash expires server-side; `invalidate()` is a no-op, so once
/// upstream rejects it the operator must capture a new one by hand.
#[derive(Debug, Clone, Default)]
pub struct StaticVqd {
    pub value: String,
}

#[async_trait]
impl VqdProvider for StaticVqd {
    async fn get(&self) -> Result<String> {
        Ok(self.value.clone())
    }

    fn invalidate(&self) {}
}

/// Captures a fresh hash by driving a remote browser over CDP:
/// open duck.ai, let the page solve its PoW, type a chat message, and
/// intercept the `x-vqd-hash-1` request header from Network events.
///
/// The captured value is cached and reused until [`invalidate`](VqdProvider::invalidate)
/// is called (the client does that after a 400/418/429 and retries once).
pub struct CdpVqd {
    base_url: String,
    remote_url: String,
    cached: Arc<Mutex<Option<String>>>,
}

impl CdpVqd {
    pub fn new(base_url: String, remote_url: &str) -> Self {
        let remote_url = remote_url.trim();
        let remote_url = if remote_url.starts_with("http://")
            || remote_url.starts_with("https://")
            || remote_url.starts_with("ws://")
            || remote_url.starts_with("wss://")
        {
            remote_url.to_string()
        } else {
            format!("http://{remote_url}")
        };
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            remote_url,
            cached: Arc::new(Mutex::new(None)),
        }
    }

    async fn capture(&self) -> Result<String> {
        let session = CdpSession::connect(&self.remote_url)
            .await
            .with_context(|| format!("failed to connect to CDP at {}", self.remote_url))?;

        // Forward matching Network events into a plain channel of tokens.
        let mut events = session.subscribe_events();
        let (token_tx, mut token_rx) = mpsc::unbounded_channel::<String>();
        let forwarder = tokio::spawn(async move {
            loop {
                match events.recv().await {
                    Ok(event) => {
                        if let Some(token) = extract_vqd(&event) {
                            if token_tx.send(token).is_err() {
                                break;
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                }
            }
        });

        let result = capture_vqd(&session, &self.base_url, &mut token_rx).await;
        forwarder.abort();
        session.close().await;
        result
    }
}

#[async_trait]
impl VqdProvider for CdpVqd {
    async fn get(&self) -> Result<String> {
        if let Some(token) = self.cached.lock().unwrap().clone() {
            return Ok(token);
        }
        // 45s matches the old Go bridge: enough for a slow browser to load
        // the JS bundle and solve the challenge.
        let token = tokio::time::timeout(Duration::from_secs(45), self.capture())
            .await
            .with_context(|| {
                format!(
                    "timeout waiting for x-vqd-hash-1 from CDP at {}",
                    self.remote_url
                )
            })??;
        *self.cached.lock().unwrap() = Some(token.clone());
        Ok(token)
    }

    fn invalidate(&self) {
        *self.cached.lock().unwrap() = None;
    }
}

async fn capture_vqd(
    cdp: &CdpSession,
    base_url: &str,
    token_rx: &mut mpsc::UnboundedReceiver<String>,
) -> Result<String> {
    let target_id = cdp
        .create_target("about:blank")
        .await
        .context("Target.createTarget failed")?;
    let session_id = cdp
        .attach(&target_id)
        .await
        .context("Target.attachToTarget failed")?;

    cdp.call_session(&session_id, "Page.enable", json!({}))
        .await?;
    cdp.call_session(&session_id, "Runtime.enable", json!({}))
        .await?;
    cdp.call_session(&session_id, "Network.enable", json!({}))
        .await?;
    cdp.call_session(
        &session_id,
        "Page.navigate",
        json!({ "url": format!("{base_url}/") }),
    )
    .await?;

    // Poll in-page until the chat textarea exists, accept the onboarding
    // if shown, type "hi" and submit. Submitting triggers the PoW and the
    // resulting request carries the header captured by the forwarder.
    let js = include_str!("page_scripts/duckai-vqd-capture.js");
    let eval_result = cdp
        .call_session(
            &session_id,
            "Runtime.evaluate",
            json!({ "expression": js, "returnByValue": true, "awaitPromise": true }),
        )
        .await;
    let eval_status = eval_result
        .as_ref()
        .ok()
        .and_then(|r| r.pointer("/result/value"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();

    let token = match token_rx.recv().await {
        Some(token) => token,
        None => {
            bail!(
                "timeout/closed waiting for x-vqd-hash-1 from CDP (dom={eval_status}, eval_err={eval_result:?})"
            )
        }
    };

    // Best-effort cleanup of the tab we opened.
    let _ = cdp.close_target(&target_id).await;
    Ok(token)
}

/// Find an `x-vqd-hash-1` header (value starting with `eyJ`) in a CDP
/// Network event (`requestWillBeSent` carries it under `request.headers`,
/// `requestWillBeSentExtraInfo` under top-level `headers`).
fn extract_vqd(event: &Value) -> Option<String> {
    let method = event.get("method")?.as_str()?;
    if !method.contains("Network.requestWillBeSent") {
        return None;
    }
    let params = event.get("params")?;
    let header_maps = [
        params.get("headers"),
        params.get("request").and_then(|r| r.get("headers")),
    ];
    for map in header_maps.into_iter().flatten() {
        let Some(map) = map.as_object() else { continue };
        for (key, value) in map {
            if key.eq_ignore_ascii_case("x-vqd-hash-1") {
                if let Some(v) = value.as_str() {
                    if v.starts_with("eyJ") && v.len() > 50 {
                        return Some(v.to_string());
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_vqd_from_extra_info_event() {
        let event = json!({
            "method": "Network.requestWillBeSentExtraInfo",
            "params": { "headers": { "x-vqd-hash-1": "eyJhbGciOiJIUzI1NiJ9.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" } }
        });
        let token = extract_vqd(&event).expect("token");
        assert!(token.starts_with("eyJ"));
    }

    #[test]
    fn extract_vqd_ignores_other_events() {
        let event = json!({
            "method": "Page.loadEventFired",
            "params": { "headers": { "x-vqd-hash-1": "eyJhbGciOiJIUzI1NiJ9.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" } }
        });
        assert!(extract_vqd(&event).is_none());
    }

    #[tokio::test]
    async fn static_vqd_returns_value_and_invalidate_is_noop() {
        let provider = StaticVqd {
            value: "eyJabc".to_string(),
        };
        assert_eq!(provider.get().await.unwrap(), "eyJabc");
        provider.invalidate();
        assert_eq!(provider.get().await.unwrap(), "eyJabc");
    }
}
