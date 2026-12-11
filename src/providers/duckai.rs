//! duck.ai (https://duck.ai/) provider.
//!
//! Port of the Go `internal/duckai` client: posts to
//! `POST /duckchat/v1/chat` with a captured `X-Vqd-Hash-1` header and an
//! RSA-OAEP-256 `durableStream` envelope, then parses the SSE stream into
//! provider-neutral [`ProviderEvent`]s.
//!
//! duck.ai quirks handled here (all learned from the Go implementation):
//! - `role: system/developer` is rejected; folded into the first user msg.
//! - `role: tool` is rejected; converted to a user message with a prefix.
//! - Total input is limited to ~20KB (`429 ERR_INPUT_LIMIT`); we truncate
//!   the merged first message to fit ~18KB, preserving its tail.
//! - On 400/418/429 the cached VQD hash is probably dead: invalidate it
//!   and retry exactly once with a fresh hash + fresh durableStream IDs.

use super::duckai_vqd::VqdProvider;
use super::{
    ChatRequest, EventStream, Message, ModelInfo, NativeToolCall, Provider, ProviderEvent,
};
use crate::config::DuckAiConfig;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use futures::{Stream, StreamExt};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::Arc;
use tracing::{debug, warn};
use uuid::Uuid;

// All operator-tunable values (base URL, FE version, User-Agent, input
// limit, timeout, RSA size, default model) live in `crate::config` as
// `DuckAiConfig` and are passed in at construction — nothing duck.ai
// specific is hardcoded here besides protocol constants below.

/// Rough allowance for everything around `messages` (durableStream etc.)
/// when estimating the marshalled body size for truncation.
const BODY_OVERHEAD_ESTIMATE: usize = 1024;

/// Resolve an OpenAI-style model name to the ID duck.ai expects.
/// Unknown names pass through unchanged. Matching is ASCII
/// case-insensitive without allocating a lowercased copy.
pub fn resolve_model(name: &str) -> String {
    // (accepted name, upstream id) — identity rows canonicalize casing.
    const ALIASES: &[(&str, &str)] = &[
        ("gpt-6-luna", "gpt-6-luna"),
        ("gpt-5.6-luna", "gpt-5.6-luna"),
        ("gpt-5-mini", "gpt-5.4-mini"),
        ("gpt-5.4-mini", "gpt-5.4-mini"),
        ("claude-haiku-5-5", "claude-haiku-5-5"),
        ("claude-haiku-4-5", "claude-haiku-4-5"),
        ("mistral-small", "mistral-small-4"),
        ("mistral-small-4", "mistral-small-2603"),
        ("gpt-oss-120b", "tinfoil/gpt-oss-120b"),
        ("gemma-4-31b", "tinfoil/gemma-4-31b"),
    ];
    for (accepted, upstream) in ALIASES {
        if name.eq_ignore_ascii_case(accepted) {
            return upstream.to_string();
        }
    }
    name.to_string()
}

/// Public model ids (and aliases) this provider accepts, for routing.
const ACCEPTED_MODELS: &[&str] = &[
    "gpt-5.6-luna",
    "gpt-5.4-mini",
    "gpt-5-mini",
    "gpt-6-luna",
    "claude-haiku-4-5",
    "claude-haiku-5-5",
    "mistral-small-4",
    "mistral-small",
    "gpt-oss-120b",
    "gemma-4-31b",
];

/// Models advertised on `GET /v1/models` for this provider (cached).
fn advertised_models() -> Vec<ModelInfo> {
    static CACHE: std::sync::OnceLock<Vec<ModelInfo>> = std::sync::OnceLock::new();
    CACHE
        .get_or_init(|| {
            [
                "gpt-5.6-luna",
                "gpt-5.4-mini",
                "claude-haiku-4-5",
                "mistral-small-4",
                "gpt-oss-120b",
                "gemma-4-31b",
            ]
            .into_iter()
            .map(|id| ModelInfo::new(id, "duckduckgo"))
            .collect()
        })
        .clone()
}

pub struct DuckAiProvider {
    config: DuckAiConfig,
    http: reqwest::Client,
    vqd: Arc<dyn VqdProvider>,
}

impl DuckAiProvider {
    pub fn new(mut config: DuckAiConfig, vqd: Arc<dyn VqdProvider>) -> Self {
        config.base_url = config.base_url.trim_end_matches('/').to_string();
        let http = reqwest::Client::builder()
            .timeout(config.request_timeout)
            .build()
            .expect("failed to build HTTP client");
        Self { config, http, vqd }
    }
}

/// duck.ai built-in tool toggles (`metadata.toolChoice`).
///
/// Currently unused by the server layer: tool calling is done by prompt
/// injection + text parsing (see `crate::toolcall`). Kept here because it
/// documents the upstream shape for a possible future native mode.
#[allow(dead_code)]
fn is_false(value: &bool) -> bool {
    !*value
}

#[allow(dead_code)]
#[derive(Debug, Default, Serialize)]
#[serde(rename_all = "PascalCase")]
pub struct ToolChoice {
    #[serde(skip_serializing_if = "is_false")]
    pub web_search: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub generate_image: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub news_search: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub videos_search: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub local_search: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub weather_forecast: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub related_search_terms: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub asks_clarifying_questions: bool,
}

/// RSA-OAEP-256 envelope sent as `durableStream`. A fresh keypair is
/// generated per chat (per attempt); upstream currently answers with plain
/// JSON SSE, so the private half is dropped after exporting the public JWK.
#[derive(Debug, Serialize)]
struct DurableStream {
    #[serde(rename = "messageId")]
    message_id: String,
    #[serde(rename = "conversationId")]
    conversation_id: String,
    #[serde(rename = "publicKey")]
    public_key: JwkPublicKey,
}

#[derive(Debug, Clone, Serialize)]
struct JwkPublicKey {
    alg: String,
    e: String,
    ext: bool,
    key_ops: Vec<String>,
    kty: String,
    n: String,
    #[serde(rename = "use")]
    use_: String,
}

/// Generate one RSA public key (JWK form) for `rsa_bits` and cache it.
/// Key generation dominates per-request cost in unoptimized builds, and
/// upstream only needs *a* valid public key per chat — message and
/// conversation IDs are still freshly generated per request.
fn cached_public_key(rsa_bits: u32) -> Result<JwkPublicKey> {
    use rsa::rand_core::OsRng;
    use rsa::traits::PublicKeyParts;
    use rsa::RsaPrivateKey;

    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<u32, JwkPublicKey>>,
    > = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Some(cached) = cache.lock().unwrap().get(&rsa_bits) {
        return Ok(cached.clone());
    }

    let bits = usize::try_from(rsa_bits).context("invalid RSA bit size")?;
    let priv_key = RsaPrivateKey::new(&mut OsRng, bits).context("RSA key generation failed")?;
    let pub_key = priv_key.to_public_key();
    let public_key = JwkPublicKey {
        alg: "RSA-OAEP-256".to_string(),
        e: URL_SAFE_NO_PAD.encode(pub_key.e().to_bytes_be()),
        ext: true,
        key_ops: vec!["encrypt".to_string()],
        kty: "RSA".to_string(),
        n: URL_SAFE_NO_PAD.encode(pub_key.n().to_bytes_be()),
        use_: "enc".to_string(),
    };
    cache.lock().unwrap().insert(rsa_bits, public_key.clone());
    Ok(public_key)
}

fn new_durable_stream(rsa_bits: u32) -> Result<DurableStream> {
    Ok(DurableStream {
        message_id: Uuid::new_v4().simple().to_string(),
        conversation_id: Uuid::new_v4().simple().to_string(),
        public_key: cached_public_key(rsa_bits)?,
    })
}

#[derive(Debug, Serialize)]
struct DuckChatRequest {
    model: String,
    messages: Vec<Message>,
    #[serde(rename = "canUseTools")]
    can_use_tools: bool,
    #[serde(rename = "reasoningEffort")]
    reasoning_effort: String,
    metadata: Value,
    #[serde(rename = "durableStream")]
    durable_stream: DurableStream,
}

#[async_trait]
impl Provider for DuckAiProvider {
    fn name(&self) -> &str {
        "duckai"
    }

    fn models(&self) -> Vec<ModelInfo> {
        advertised_models()
    }

    fn supports_model(&self, model: &str) -> bool {
        ACCEPTED_MODELS
            .iter()
            .any(|accepted| model.eq_ignore_ascii_case(accepted))
    }

    async fn chat(&self, req: ChatRequest) -> Result<EventStream> {
        // 0. duck.ai has no system/developer/tool roles (see module docs).
        let mut messages = merge_system_messages(req.messages);
        // 0b. Fit duck.ai's ~20KB input limit (configurable).
        truncate_for_upstream(&mut messages, self.config.max_input_bytes);

        let model = if req.model.trim().is_empty() {
            resolve_model(&self.config.default_model)
        } else {
            resolve_model(&req.model)
        };

        for attempt in 1..=2 {
            let hash = self.vqd.get().await.context("failed to get VQD hash")?;
            if hash.is_empty() {
                bail!("empty VQD hash (PoW required - supply one via --vqd/--vqd-file/DUCKAIVQD or enable CDP auto-capture)");
            }
            debug!(attempt, vqd_len = hash.len(), "requesting duck.ai chat");

            let durable = new_durable_stream(self.config.rsa_bits)?;
            let conversation_id = durable.conversation_id.clone();
            let body = DuckChatRequest {
                // `canUseTools = false`: native built-in tools stay off;
                // the server layer drives tool calling via text injection.
                can_use_tools: false,
                reasoning_effort: "none".to_string(),
                model: model.clone(),
                messages: messages.clone(),
                metadata: json!({}),
                durable_stream: durable,
            };
            let body_bytes = serde_json::to_vec(&body).context("failed to serialize chat body")?;

            let resp = self
                .http
                .post(format!("{}/duckchat/v1/chat", self.config.base_url))
                .header("User-Agent", &self.config.user_agent)
                .header("Accept", "text/event-stream")
                .header("Accept-Language", "en-US,en;q=0.9")
                .header("Content-Type", "application/json")
                .header("Origin", "https://duck.ai")
                .header("Referer", "https://duck.ai/")
                .header("x-fe-version", &self.config.fe_version)
                .header("x-fe-signals", "e30=") // base64("{}")
                .header("X-Vqd-Hash-1", &hash)
                .header("x-ddg-journey-id", &conversation_id)
                .body(body_bytes)
                .send()
                .await
                .context("duck.ai request failed")?;

            let status = resp.status();
            debug!(attempt, status = status.as_u16(), model = %model, "duck.ai responded");

            if status.is_success() {
                return Ok(parse_sse_stream(Box::pin(resp.bytes_stream())));
            }

            let text = resp.text().await.unwrap_or_default();
            warn!(attempt, status = status.as_u16(), body = %truncate_str(&text, 400), "duck.ai non-200");

            if [400, 418, 429].contains(&status.as_u16()) && attempt == 1 {
                // The cached hash was probably rejected/expired; refresh
                // and retry once (a fresh durableStream is generated above).
                self.vqd.invalidate();
                continue;
            }
            bail!(
                "upstream status {}: {}",
                status.as_u16(),
                truncate_str(&text, 400)
            );
        }
        bail!("chat: exhausted retries")
    }
}

/// Fold `system`/`developer` messages into the first user message and
/// convert `tool` messages to user messages with a `[tool_result]` prefix,
/// because duck.ai rejects all three roles.
///
/// Unlike the Go version this conversion also applies when there is no
/// system message present.
pub fn merge_system_messages(messages: Vec<Message>) -> Vec<Message> {
    let mut system = String::new();
    let mut out: Vec<Message> = Vec::with_capacity(messages.len());
    for msg in messages {
        match msg.role.as_str() {
            "system" | "developer" => {
                if !system.is_empty() {
                    system.push_str("\n\n");
                }
                system.push_str(&msg.content);
            }
            "tool" => out.push(Message::new(
                "user",
                format!("[tool_result] {}", msg.content),
            )),
            role => out.push(Message::new(role, msg.content)),
        }
    }
    if system.is_empty() {
        return out;
    }
    if let Some(first_user) = out.iter_mut().find(|m| m.role == "user") {
        first_user.content = format!("{system}\n\n{}", first_user.content);
        out
    } else {
        // Only system/developer (and/or assistant) messages: synthesize one.
        let mut merged = vec![Message::user(system)];
        merged.extend(out);
        merged
    }
}

/// Truncate the merged first message (usually system+user) so the total
/// request fits duck.ai's input limit, preserving the tail of the content
/// where the user's actual prompt lives.
/// Length of `s` after JSON string escaping, without allocating.
/// Mirrors serde_json's escaping rules exactly for this estimate.
fn json_escaped_len(s: &str) -> usize {
    s.chars()
        .map(|c| match c {
            '"' | '\\' | '\n' | '\r' | '\t' => 2,
            c if (c as u32) < 0x20 => 6,
            c => c.len_utf8(),
        })
        .sum()
}

/// Serialized length of the messages array, computed without serializing.
/// `Message` marshals as `{"role":"...","content":"..."}` (24 fixed chars).
fn estimated_messages_json_len(messages: &[Message]) -> usize {
    if messages.is_empty() {
        return 2; // "[]"
    }
    let fixed = 24 * messages.len() + (messages.len() - 1); // + commas
    2 + fixed
        + messages
            .iter()
            .map(|m| json_escaped_len(&m.role) + json_escaped_len(&m.content))
            .sum::<usize>()
}

pub fn truncate_for_upstream(messages: &mut [Message], max_input_bytes: usize) {
    let est_len = estimated_messages_json_len(messages) + BODY_OVERHEAD_ESTIMATE;
    if est_len <= max_input_bytes || messages.is_empty() {
        return;
    }
    let overflow = est_len - max_input_bytes;

    // Prefer truncating the first message; if the overflow clearly comes
    // from elsewhere, truncate the longest message instead.
    let mut target = 0;
    if messages[0].content.len() <= overflow + 200 {
        let mut longest = 0;
        for (i, m) in messages.iter().enumerate() {
            if m.content.len() > messages[longest].content.len() {
                longest = i;
            }
        }
        target = longest;
    }

    let content = &messages[target].content;
    if content.len() <= overflow + 200 {
        messages[target].content = format!(
            "{}...(truncated)",
            truncate_bytes(content, max_input_bytes / 2)
        );
        warn!(
            body = est_len,
            target = max_input_bytes,
            "input hard-truncated to fit duck.ai limit"
        );
        return;
    }

    let keep_end = 2000.min(content.len() / 4);
    let mut new_len = content.len() - overflow - 100;
    if new_len < keep_end {
        new_len = keep_end;
    }
    let head_end = floor_char_boundary(content, new_len - keep_end);
    let tail_start = ceil_char_boundary(content, content.len() - keep_end);
    messages[target].content = format!(
        "{}\n\n[...truncated by xbridge to fit duck.ai input limit...]\n\n{}",
        &content[..head_end],
        &content[tail_start..]
    );
    warn!(
        body = est_len,
        trimmed = overflow + 100,
        "input truncated to fit duck.ai limit"
    );
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn truncate_bytes(s: &str, max: usize) -> &str {
    &s[..floor_char_boundary(s, max)]
}

pub fn truncate_str(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        format!("{}...(truncated)", truncate_bytes(s, max))
    }
}

/// One line of the upstream SSE stream mapped to a provider event.
pub(crate) fn parse_sse_line(line: &str) -> Option<ProviderEvent> {
    let payload = line.trim().strip_prefix("data:")?.trim();
    if payload.is_empty() {
        return None;
    }
    if payload == "[DONE]" {
        return Some(ProviderEvent::Done);
    }
    if payload == "[PING]" {
        return Some(ProviderEvent::Ping);
    }
    if let Some(title) = payload
        .strip_prefix("[CHAT_TITLE:")
        .and_then(|t| t.strip_suffix(']'))
    {
        return Some(ProviderEvent::Title(title.to_string()));
    }

    #[derive(serde::Deserialize)]
    struct SseMsg {
        #[serde(default)]
        role: String,
        #[serde(default)]
        message: String,
        #[serde(default)]
        state: String,
        #[serde(default, rename = "toolName")]
        tool_name: String,
        #[serde(default, rename = "toolCallId")]
        tool_call_id: String,
        #[serde(default, rename = "toolArguments")]
        tool_arguments: String,
        #[serde(default)]
        result: String,
        #[serde(default)]
        source: Option<Source>,
    }
    #[derive(serde::Deserialize)]
    struct Source {
        #[serde(default)]
        url: String,
        #[serde(default)]
        title: String,
        #[serde(default)]
        site: String,
    }

    let msg: SseMsg = serde_json::from_str(payload).ok()?;
    match msg.role.as_str() {
        "tool-invocation" => match msg.state.as_str() {
            "call" => Some(ProviderEvent::ToolCall(NativeToolCall {
                id: msg.tool_call_id,
                name: msg.tool_name,
                arguments: if msg.tool_arguments.is_empty() {
                    "{}".to_string()
                } else {
                    msg.tool_arguments
                },
                result: None,
            })),
            "result" => Some(ProviderEvent::ToolResult {
                id: msg.tool_call_id,
                result: msg.result,
            }),
            _ => None,
        },
        "source" => msg.source.map(|s| ProviderEvent::Source {
            title: s.title,
            url: s.url,
            site: s.site,
        }),
        "assistant" if !msg.message.is_empty() => Some(ProviderEvent::Message(msg.message)),
        _ => None,
    }
}

type BytesStream = std::pin::Pin<Box<dyn Stream<Item = reqwest::Result<bytes::Bytes>> + Send>>;

struct SseState {
    inner: BytesStream,
    buffer: String,
    pending: VecDeque<Result<ProviderEvent>>,
    saw_done: bool,
    eof: bool,
}

fn parse_sse_stream(inner: BytesStream) -> EventStream {
    let initial = SseState {
        inner,
        buffer: String::new(),
        pending: VecDeque::new(),
        saw_done: false,
        eof: false,
    };
    Box::pin(futures::stream::unfold(initial, |mut state| async move {
        loop {
            if let Some(event) = state.pending.pop_front() {
                return Some((event, state));
            }
            if state.eof {
                return None;
            }
            match state.inner.next().await {
                Some(Ok(chunk)) => {
                    state.buffer.push_str(&String::from_utf8_lossy(&chunk));
                    while let Some(idx) = state.buffer.find('\n') {
                        let line: String = state.buffer.drain(..=idx).collect();
                        if let Some(event) = parse_sse_line(&line) {
                            if matches!(event, ProviderEvent::Done) {
                                state.saw_done = true;
                            }
                            state.pending.push_back(Ok(event));
                        }
                    }
                    if state.saw_done {
                        state.eof = true;
                    }
                }
                Some(Err(e)) => {
                    state
                        .pending
                        .push_back(Err(e).context("duck.ai stream error"));
                    state.eof = true;
                }
                None => {
                    if !state.buffer.trim().is_empty() {
                        if let Some(event) = parse_sse_line(&state.buffer.clone()) {
                            if matches!(event, ProviderEvent::Done) {
                                state.saw_done = true;
                            }
                            state.pending.push_back(Ok(event));
                        }
                    }
                    state.buffer.clear();
                    if !state.saw_done {
                        state.pending.push_back(Ok(ProviderEvent::Done));
                    }
                    state.eof = true;
                }
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_model_aliases() {
        assert_eq!(resolve_model("GPT-5.6-Luna"), "gpt-5.6-luna");
        assert_eq!(resolve_model("gpt-5-mini"), "gpt-5.4-mini");
        assert_eq!(resolve_model("mistral-small-4"), "mistral-small-2603");
        assert_eq!(resolve_model("gpt-oss-120B"), "tinfoil/gpt-oss-120b");
        assert_eq!(resolve_model("unknown-model"), "unknown-model");
    }

    #[test]
    fn merge_system_into_first_user() {
        let out = merge_system_messages(vec![
            Message::new("system", "Be brief."),
            Message::new("developer", "Use tools."),
            Message::user("hello"),
            Message::new("assistant", "hi"),
        ]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].content, "Be brief.\n\nUse tools.\n\nhello");
        assert_eq!(out[1].role, "assistant");
    }

    #[test]
    fn merge_tool_role_without_system() {
        // Regression test for the Go bug: tool conversion must happen
        // even when there is no system/developer message.
        let out =
            merge_system_messages(vec![Message::user("q"), Message::new("tool", "the result")]);
        assert_eq!(out[1].role, "user");
        assert_eq!(out[1].content, "[tool_result] the result");
    }

    #[test]
    fn merge_system_only_synthesizes_user() {
        let out = merge_system_messages(vec![Message::new("system", "only instructions")]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].role, "user");
        assert_eq!(out[0].content, "only instructions");
    }

    #[test]
    fn estimated_json_len_matches_serde() {
        let cases: Vec<Vec<Message>> = vec![
            vec![],
            vec![Message::user("plain")],
            vec![
                Message::new("system", "quote \" and \\ backslash"),
                Message::user("line1\nline2\té☕\u{1}"),
            ],
        ];
        for case in cases {
            assert_eq!(
                estimated_messages_json_len(&case),
                serde_json::to_vec(&case).unwrap().len(),
                "case: {case:?}"
            );
        }
    }

    #[test]
    fn truncate_preserves_tail() {
        let mut messages = vec![Message::user(format!(
            "{}USER_QUESTION",
            "x".repeat(30_000)
        ))];
        truncate_for_upstream(&mut messages, crate::config::DEFAULT_MAX_INPUT_BYTES);
        let est = serde_json::to_vec(&messages).unwrap().len() + BODY_OVERHEAD_ESTIMATE;
        assert!(
            est <= crate::config::DEFAULT_MAX_INPUT_BYTES + 200,
            "estimated size {est} still too large"
        );
        assert!(messages[0].content.ends_with("USER_QUESTION"));
        assert!(messages[0].content.contains("[...truncated by xbridge"));
    }

    #[test]
    fn truncate_handles_unicode_boundaries() {
        // Multi-byte chars around the cut points must not panic.
        let mut messages = vec![Message::user("é".repeat(20_000))];
        truncate_for_upstream(&mut messages, crate::config::DEFAULT_MAX_INPUT_BYTES);
        assert!(messages[0].content.contains("[...truncated by xbridge"));
    }

    #[test]
    fn parse_sse_variants() {
        assert!(matches!(
            parse_sse_line("data: {\"role\":\"assistant\",\"message\":\"P\"}"),
            Some(ProviderEvent::Message(ref t)) if t == "P"
        ));
        assert!(matches!(
            parse_sse_line("data: [DONE]"),
            Some(ProviderEvent::Done)
        ));
        assert!(matches!(
            parse_sse_line("data: [PING]"),
            Some(ProviderEvent::Ping)
        ));
        assert!(matches!(
            parse_sse_line("data: [CHAT_TITLE:Hello]"),
            Some(ProviderEvent::Title(ref t)) if t == "Hello"
        ));
        assert!(matches!(
            parse_sse_line("data: {\"role\":\"source\",\"source\":{\"url\":\"https://e.com\",\"title\":\"E\",\"site\":\"e.com\"}}"),
            Some(ProviderEvent::Source { .. })
        ));
        assert!(matches!(
            parse_sse_line("data: {\"role\":\"tool-invocation\",\"state\":\"call\",\"toolName\":\"WebSearch\",\"toolCallId\":\"c1\",\"toolArguments\":\"{}\"}"),
            Some(ProviderEvent::ToolCall(_))
        ));
        assert!(parse_sse_line("event: message").is_none());
        assert!(parse_sse_line("data: not-json").is_none());
    }

    #[test]
    fn durable_stream_has_jwk_shape() {
        let ds = new_durable_stream(2048).unwrap();
        let v = serde_json::to_value(&ds).unwrap();
        assert_eq!(v["publicKey"]["alg"], "RSA-OAEP-256");
        assert_eq!(v["publicKey"]["kty"], "RSA");
        assert!(!v["publicKey"]["n"].as_str().unwrap().is_empty());
        assert!(!v["publicKey"]["e"].as_str().unwrap().is_empty());
        assert_eq!(v["conversationId"].as_str().unwrap().len(), 32);

        // The public key is cached across calls, IDs stay fresh.
        let ds2 = new_durable_stream(2048).unwrap();
        assert_eq!(ds2.public_key.n, ds.public_key.n);
        assert_ne!(ds2.conversation_id, ds.conversation_id);
        assert_ne!(ds2.message_id, ds.message_id);
    }
}
