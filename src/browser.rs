//! Generic browser/DOM provider framework.
//!
//! Providers whose websites have no usable direct HTTP API (the former
//! `providers/*.js` browser-extension scripts) are driven from Rust:
//! this module opens the site in a real browser over CDP ([`crate::cdp`]),
//! installs the site's page-side DOM logic (a `.js` asset under
//! `providers/page_scripts/`, embedded via `include_str!` in each
//! `providers/<site>.rs` wrapper — Rust has no DOM of its own), sends one
//! flattened prompt, then polls the site's own snapshot functions until
//! the reply is complete and streams the text growth as
//! [`ProviderEvent::Message`] deltas.
//!
//! Requests are stateless from the client's point of view: every chat
//! opens a fresh conversation on the site, sends the whole transcript as
//! one prompt, and tears the tab down afterwards. Requests to the same
//! provider are serialized (one tab/generation at a time).

use crate::cdp::CdpSession;
use crate::config::BrowserConfig;
use crate::providers::{ChatRequest, EventStream, Message, ModelInfo, Provider, ProviderEvent};
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, OwnedMutexGuard};
use tracing::warn;

/// Static per-site definition. Implemented by each `providers/<site>.rs`.
#[derive(Debug, Clone)]
pub struct SiteConfig {
    /// Provider id, e.g. `"kimi"`.
    pub id: &'static str,
    pub display_name: &'static str,
    /// Site origin used when no fresh-chat URL is given.
    pub base_url: &'static str,
    /// URL that starts a fresh conversation.
    pub fresh_chat_url: Option<&'static str>,
    /// The single model this provider advertises (the account's currently
    /// selected model in the site UI; there is no model API to query).
    pub model: ModelInfo,
    /// Page-side provider script: defines the site's DOM operations
    /// (selectors, editor handling, reply extraction, generation state)
    /// and finally assigns them to `window.__xb`.
    pub page_js: &'static str,
    /// Optional MAIN-world tap script installed before page scripts run
    /// (e.g. ChatGPT CodeMirror state tap, Qwen fetch-SSE tap).
    pub tap_js: Option<&'static str>,
    /// Treat a non-empty site `modeWarning()` as a hard error (Kimi's
    /// native agent mode breaks the tool-call text protocol).
    pub mode_warning_is_fatal: bool,
}

/// Glue evaluated after a site's `page_js`: installs `__xb.snapshotAll()`,
/// a normalized snapshot over whatever subset of the site's original
/// interface exists. All site calls are defensive (missing functions and
/// throwing functions degrade to empty values instead of failing).
const SNAPSHOT_GLUE: &str = include_str!("providers/page_scripts/snapshot-glue.js");

/// Flatten a full OpenAI-style transcript into the single prompt a web
/// chat composer can send. A lone user message is passed through
/// unchanged (it already carries any injected tool instructions).
pub fn flatten_messages(messages: &[Message]) -> String {
    if messages.len() == 1 && messages[0].role == "user" {
        return messages[0].content.clone();
    }
    let mut out = String::from(
        "Continue the conversation below and respond as ASSISTANT to the last message. \
         The last message may contain a tool result or tool output — use it to continue the task.\n",
    );
    for msg in messages {
        let label = match msg.role.as_str() {
            "system" | "developer" => "SYSTEM INSTRUCTIONS".to_string(),
            "user" => "USER".to_string(),
            "assistant" => "ASSISTANT".to_string(),
            "tool" => "TOOL RESULT".to_string(),
            other => other.to_uppercase(),
        };
        out.push_str(&format!("\n[{label}]\n{}\n", msg.content));
    }
    out
}

/// Text delta to emit when a polled reply changed from `emitted` (what we
/// already sent downstream) to `new_reply`. Append-only growth is the
/// norm; when the page rewrites earlier text we fall back to the longest
/// common prefix so at least the tail is not lost.
pub fn diff_delta(emitted: &str, new_reply: &str) -> String {
    if new_reply.is_empty() {
        return String::new();
    }
    if let Some(suffix) = new_reply.strip_prefix(emitted) {
        return suffix.to_string();
    }
    let mut common = 0usize;
    for (a, b) in emitted.chars().zip(new_reply.chars()) {
        if a != b {
            break;
        }
        common += a.len_utf8();
    }
    new_reply[common..].to_string()
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Snapshot {
    #[serde(default)]
    ready: bool,
    #[serde(default)]
    reply: String,
    #[serde(default)]
    generating: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    too_long: bool,
    #[serde(default)]
    warning: String,
    #[serde(default)]
    timings: Option<Value>,
}

impl Snapshot {
    fn timing_ms(&self, key: &str, default_ms: u64) -> u64 {
        self.timings
            .as_ref()
            .and_then(|t| t.get(key))
            .and_then(Value::as_u64)
            .filter(|v| *v > 0)
            .unwrap_or(default_ms)
    }
}

/// Declares a browser-site provider module from its metadata alone.
///
/// Each `providers/<site>.rs` becomes a one-line invocation:
///
/// ```ignore
/// crate::browser_provider!(
///     "kimi", "Kimi", "https://www.kimi.ai", "https://www.kimi.ai/",
///     "moonshot", "page_scripts/kimi.js", fatal: true
/// );
/// ```
///
/// Optional arms: `tap: Some(include_str!("page_scripts/<site>-tap.js"))`
/// and `fatal: true` (the latter two can be combined).
#[macro_export]
macro_rules! browser_provider {
    (@gen $id:literal, $display:literal, $base:literal, $fresh:literal, $owned:literal, $page:literal, $tap:expr, $fatal:expr) => {
        const PAGE_JS: &str = include_str!($page);
        const TAP_JS: Option<&str> = $tap;

        pub fn provider(
            browser_cfg: $crate::config::BrowserConfig,
        ) -> std::sync::Arc<dyn $crate::providers::Provider> {
            std::sync::Arc::new($crate::browser::BrowserProvider::new(
                $crate::browser::SiteConfig {
                    id: $id,
                    display_name: $display,
                    base_url: $base,
                    fresh_chat_url: Some($fresh),
                    model: $crate::providers::ModelInfo::new($id, $owned),
                    page_js: PAGE_JS,
                    tap_js: TAP_JS,
                    mode_warning_is_fatal: $fatal,
                },
                browser_cfg,
            ))
        }

        #[cfg(test)]
        mod tests {
            use super::*;

            #[test]
            fn page_js_defines_provider() {
                assert!(PAGE_JS.contains("ZSProvider"));
                assert!(PAGE_JS.contains("window.__xb = ZSProvider"));
                assert!(PAGE_JS.contains("typeAndSend"));
            }
        }
    };
    ($id:literal, $display:literal, $base:literal, $fresh:literal, $owned:literal, $page:literal) => {
        $crate::browser_provider!(@gen $id, $display, $base, $fresh, $owned, $page, None, false);
    };
    ($id:literal, $display:literal, $base:literal, $fresh:literal, $owned:literal, $page:literal, tap: $tap:expr) => {
        $crate::browser_provider!(@gen $id, $display, $base, $fresh, $owned, $page, $tap, false);
    };
    ($id:literal, $display:literal, $base:literal, $fresh:literal, $owned:literal, $page:literal, fatal: $fatal:expr) => {
        $crate::browser_provider!(@gen $id, $display, $base, $fresh, $owned, $page, None, $fatal);
    };
    ($id:literal, $display:literal, $base:literal, $fresh:literal, $owned:literal, $page:literal, tap: $tap:expr, fatal: $fatal:expr) => {
        $crate::browser_provider!(@gen $id, $display, $base, $fresh, $owned, $page, $tap, $fatal);
    };
}

pub struct BrowserProvider {
    site: SiteConfig,
    cfg: BrowserConfig,
    lock: Arc<Mutex<()>>,
}

impl BrowserProvider {
    pub fn new(site: SiteConfig, cfg: BrowserConfig) -> Self {
        Self {
            site,
            cfg,
            lock: Arc::new(Mutex::new(())),
        }
    }
}

#[derive(PartialEq)]
enum Phase {
    Setup,
    WaitReady,
    Polling,
    Cleanup,
}

struct BrowserStreamState {
    site: SiteConfig,
    cfg: BrowserConfig,
    prompt: String,
    _guard: OwnedMutexGuard<()>,
    cdp: Option<CdpSession>,
    session_id: String,
    target_id: String,
    phase: Phase,
    emitted: String,
    prev_reply: String,
    stable_since: Option<std::time::Instant>,
    ready_deadline: std::time::Instant,
    reply_deadline: Option<std::time::Instant>,
    pending: VecDeque<Result<ProviderEvent>>,
}

impl BrowserStreamState {
    fn fail(&mut self, error: anyhow::Error) {
        warn!(provider = self.site.id, error = %error, "browser provider failed");
        self.pending.push_back(Err(error));
        self.phase = Phase::Cleanup;
    }

    fn finish(&mut self) {
        self.pending.push_back(Ok(ProviderEvent::Done));
        self.phase = Phase::Cleanup;
    }

    async fn cleanup(&mut self) {
        if let Some(cdp) = self.cdp.take() {
            if !self.target_id.is_empty() {
                let _ = cdp.close_target(&self.target_id).await;
            }
            cdp.close().await;
        }
    }
}

async fn eval_remote(
    cdp: &CdpSession,
    session_id: &str,
    expr: &str,
    await_promise: bool,
) -> Result<Value> {
    let resp = cdp
        .call_session(
            session_id,
            "Runtime.evaluate",
            serde_json::json!({
                "expression": expr,
                "returnByValue": true,
                "awaitPromise": await_promise,
            }),
        )
        .await?;
    if let Some(exc) = resp.get("exceptionDetails") {
        let desc = exc
            .pointer("/exception/description")
            .and_then(Value::as_str)
            .or_else(|| exc.get("text").and_then(Value::as_str))
            .unwrap_or("page JS exception");
        bail!("page JS error: {desc}");
    }
    Ok(resp.get("result").cloned().unwrap_or(Value::Null))
}

async fn eval_snapshot(cdp: &CdpSession, session_id: &str) -> Result<Snapshot> {
    let remote = eval_remote(
        cdp,
        session_id,
        "JSON.stringify(window.__xb && window.__xb.snapshotAll ? window.__xb.snapshotAll() : {ready:false,error:'provider script not installed'})",
        false,
    )
    .await?;
    let text = remote
        .get("value")
        .and_then(Value::as_str)
        .context("snapshotAll did not return a string")?;
    serde_json::from_str(text).context("failed to parse provider snapshot")
}

async fn setup(state: &mut BrowserStreamState) -> Result<()> {
    let cdp = tokio::time::timeout(
        Duration::from_secs(20),
        CdpSession::connect(&state.cfg.cdp_endpoint),
    )
    .await
    .context("timeout connecting to browser CDP")?
    .with_context(|| {
        format!(
            "failed to connect to browser CDP at {}",
            state.cfg.cdp_endpoint
        )
    })?;
    let target_id = cdp.create_target("about:blank").await?;
    let session_id = cdp.attach(&target_id).await?;
    cdp.call_session(&session_id, "Page.enable", serde_json::json!({}))
        .await?;
    cdp.call_session(&session_id, "Runtime.enable", serde_json::json!({}))
        .await?;
    if let Some(tap_js) = state.site.tap_js {
        // MAIN-world taps must be installed before the page's own scripts
        // run (mirrors the extension's document_start registration).
        if let Err(e) = cdp
            .call_session(
                &session_id,
                "Page.addScriptToEvaluateOnNewDocument",
                serde_json::json!({ "source": tap_js }),
            )
            .await
        {
            warn!(provider = state.site.id, error = %e, "failed to install page tap script");
        }
    }
    let url = state.site.fresh_chat_url.unwrap_or(state.site.base_url);
    cdp.call_session(
        &session_id,
        "Page.navigate",
        serde_json::json!({ "url": url }),
    )
    .await?;
    state.cdp = Some(cdp);
    state.session_id = session_id;
    state.target_id = target_id;
    Ok(())
}

async fn ensure_installed(state: &BrowserStreamState) -> Result<()> {
    let cdp = state.cdp.as_ref().context("cdp not connected")?;
    let installed = eval_remote(
        cdp,
        &state.session_id,
        "typeof window.__xb === 'object' && window.__xb !== null && typeof window.__xb.snapshotAll === 'function'",
        false,
    )
    .await?;
    if installed.get("value").and_then(Value::as_bool) != Some(true) {
        eval_remote(cdp, &state.session_id, state.site.page_js, false).await?;
        eval_remote(cdp, &state.session_id, SNAPSHOT_GLUE, false).await?;
        eval_remote(
            cdp,
            &state.session_id,
            "try { if (window.__xb && window.__xb.init) window.__xb.init({diag: function(){}}); } catch (e) {} true",
            false,
        )
        .await?;
    }
    Ok(())
}

enum ReadyStep {
    Sent,
    NotReady,
}

async fn step_wait_ready(state: &mut BrowserStreamState) -> Result<ReadyStep> {
    ensure_installed(state).await?;
    let snapshot = {
        let cdp = state.cdp.as_ref().context("cdp not connected")?;
        eval_snapshot(cdp, &state.session_id).await?
    };
    if let Some(error) = &snapshot.error {
        if !error.is_empty() {
            bail!("{error}");
        }
    }
    if !snapshot.ready {
        if std::time::Instant::now() > state.ready_deadline {
            bail!(
                "{} page not ready (login required, captcha, or UI changed)",
                state.site.display_name
            );
        }
        tokio::time::sleep(Duration::from_millis(state.cfg.poll_interval_ms)).await;
        return Ok(ReadyStep::NotReady);
    }
    if state.site.mode_warning_is_fatal && !snapshot.warning.is_empty() {
        bail!(
            "{} mode warning: {}",
            state.site.display_name,
            snapshot.warning
        );
    }

    // Send the flattened prompt through the site's own send routine.
    let prompt_json = serde_json::to_string(&state.prompt)?;
    let expr = format!("window.__xb.typeAndSend({prompt_json}, [])");
    {
        let cdp = state.cdp.as_ref().context("cdp not connected")?;
        eval_remote(cdp, &state.session_id, &expr, true).await?;
    }
    let timeout_ms = snapshot.timing_ms(
        "RESPONSE_TIMEOUT_MS",
        state.cfg.response_timeout_secs * 1000,
    );
    state.reply_deadline = Some(std::time::Instant::now() + Duration::from_millis(timeout_ms));
    state.prev_reply = snapshot.reply.clone();
    state.emitted.clear();
    state.stable_since = None;
    Ok(ReadyStep::Sent)
}

async fn step_poll(state: &mut BrowserStreamState) -> Result<Option<ProviderEvent>> {
    let snapshot = {
        let cdp = state.cdp.as_ref().context("cdp not connected")?;
        eval_snapshot(cdp, &state.session_id).await?
    };
    if let Some(error) = &snapshot.error {
        if !error.is_empty() {
            bail!("{error}");
        }
    }
    if snapshot.too_long {
        bail!(
            "{} rejected the prompt as too long",
            state.site.display_name
        );
    }

    let now = std::time::Instant::now();
    let reply = snapshot.reply.clone();

    if !reply.is_empty() {
        if reply != state.prev_reply {
            state.prev_reply = reply.clone();
            state.stable_since = None;
        } else if state.stable_since.is_none() {
            state.stable_since = Some(now);
        }

        let delta = diff_delta(&state.emitted, &reply);
        if !delta.is_empty() {
            state.emitted.push_str(&delta);
            return Ok(Some(ProviderEvent::Message(delta)));
        }

        let stable_ms = snapshot.timing_ms("STABLE_MS", 2000);
        let stable_for = state
            .stable_since
            .map(|t| now.duration_since(t))
            .unwrap_or_default();
        if !snapshot.generating && stable_for >= Duration::from_millis(stable_ms) {
            state.finish();
            return Ok(None);
        }
    }

    if let Some(deadline) = state.reply_deadline {
        if now > deadline {
            if !reply.is_empty() && !state.emitted.is_empty() {
                // Accept whatever partial reply we already streamed.
                state.finish();
                return Ok(None);
            }
            bail!("timed out waiting for {} reply", state.site.display_name);
        }
    }

    tokio::time::sleep(Duration::from_millis(state.cfg.poll_interval_ms)).await;
    Ok(None)
}

#[async_trait]
impl Provider for BrowserProvider {
    fn name(&self) -> &str {
        self.site.id
    }

    fn models(&self) -> Vec<ModelInfo> {
        vec![self.site.model.clone()]
    }

    fn supports_model(&self, model: &str) -> bool {
        self.site.model.id == model
    }

    async fn chat(&self, req: ChatRequest) -> Result<EventStream> {
        // One generation at a time per site; the guard lives in the
        // stream state and is released when the stream ends/drops.
        let guard = Arc::clone(&self.lock).lock_owned().await;
        let initial = BrowserStreamState {
            site: self.site.clone(),
            cfg: self.cfg.clone(),
            prompt: flatten_messages(&req.messages),
            _guard: guard,
            cdp: None,
            session_id: String::new(),
            target_id: String::new(),
            phase: Phase::Setup,
            emitted: String::new(),
            prev_reply: String::new(),
            stable_since: None,
            ready_deadline: std::time::Instant::now()
                + Duration::from_secs(self.cfg.ready_timeout_secs),
            reply_deadline: None,
            pending: VecDeque::new(),
        };

        let stream = futures::stream::unfold(initial, |mut state: BrowserStreamState| async move {
            loop {
                if let Some(event) = state.pending.pop_front() {
                    return Some((event, state));
                }
                match state.phase {
                    Phase::Cleanup => {
                        state.cleanup().await;
                        return None;
                    }
                    Phase::Setup => match setup(&mut state).await {
                        Ok(()) => state.phase = Phase::WaitReady,
                        Err(e) => state.fail(e),
                    },
                    Phase::WaitReady => match step_wait_ready(&mut state).await {
                        Ok(ReadyStep::Sent) => state.phase = Phase::Polling,
                        Ok(ReadyStep::NotReady) => {}
                        Err(e) => state.fail(e),
                    },
                    Phase::Polling => match step_poll(&mut state).await {
                        Ok(Some(event)) => return Some((Ok(event), state)),
                        Ok(None) => {}
                        Err(e) => state.fail(e),
                    },
                }
            }
        });

        Ok(Box::pin(stream))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> Message {
        Message::new(role, content)
    }

    #[test]
    fn flatten_single_user_passthrough() {
        let out = flatten_messages(&[msg("user", "hello <tool_call>x</tool_call>")]);
        assert_eq!(out, "hello <tool_call>x</tool_call>");
    }

    #[test]
    fn flatten_transcript_labels_roles() {
        let out = flatten_messages(&[
            msg("system", "Be brief."),
            msg("user", "q1"),
            msg("assistant", "a1"),
            msg("tool", "result-data"),
            msg("user", "q2"),
        ]);
        assert!(out.contains("[SYSTEM INSTRUCTIONS]\nBe brief."));
        assert!(out.contains("[USER]\nq1"));
        assert!(out.contains("[ASSISTANT]\na1"));
        assert!(out.contains("[TOOL RESULT]\nresult-data"));
        assert!(out.contains("[USER]\nq2"));
        assert!(out.starts_with("Continue the conversation"));
    }

    #[test]
    fn diff_delta_append_only_and_rewrite() {
        assert_eq!(diff_delta("", "hello"), "hello");
        assert_eq!(diff_delta("hello", "hello world"), " world");
        assert_eq!(diff_delta("hello", "hello"), "");
        assert_eq!(diff_delta("hello", ""), "");
        // Rewrite in the middle: emit from the common prefix onwards.
        assert_eq!(diff_delta("abcXYZ", "abc123"), "123");
        // Unicode boundaries must not panic.
        assert_eq!(diff_delta("café", "café ☕"), " ☕");
    }

    #[test]
    fn snapshot_timings_override() {
        let snap: Snapshot = serde_json::from_str(
            r#"{"ready":true,"reply":"x","generating":false,"timings":{"STABLE_MS":5000,"RESPONSE_TIMEOUT_MS":120000}}"#,
        )
        .unwrap();
        assert_eq!(snap.timing_ms("STABLE_MS", 2000), 5000);
        assert_eq!(snap.timing_ms("RESPONSE_TIMEOUT_MS", 300000), 120000);
        assert_eq!(snap.timing_ms("MISSING", 42), 42);
    }
}
