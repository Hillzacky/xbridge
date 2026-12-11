//! OpenAI-compatible HTTP layer.
//!
//! Endpoints:
//! - `GET  /healthz`             - liveness
//! - `GET  /v1/models`           - aggregated models from all providers
//! - `POST /v1/chat/completions` - OpenAI chat (streaming + non-streaming)
//!
//! This layer is provider-agnostic: it picks a [`Provider`] by model,
//! optionally injects the text tool-calling prompt (see `crate::toolcall`),
//! and translates provider events back into OpenAI wire format.

use crate::config::ServerConfig;
use crate::providers::{
    ChatRequest as ProviderChatRequest, EventStream, Message as ProviderMessage, NativeToolCall,
    Provider, ProviderEvent,
};
use crate::toolcall::{
    build_injection_prompt, hermes_tool_defs, parse_tool_calls_from_text, ToolCallStreamFilter,
    ToolDef,
};
use anyhow::Context;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tracing::warn;

#[derive(Clone)]
pub struct AppState {
    inner: Arc<AppInner>,
}

struct AppInner {
    providers: Vec<Arc<dyn Provider>>,
    started: Instant,
    config: ServerConfig,
}

impl AppState {
    pub fn new(providers: Vec<Arc<dyn Provider>>, config: ServerConfig) -> Self {
        Self {
            inner: Arc::new(AppInner {
                providers,
                started: Instant::now(),
                config,
            }),
        }
    }
}

pub async fn run(
    providers: Vec<Arc<dyn Provider>>,
    addr: SocketAddr,
    config: ServerConfig,
) -> anyhow::Result<()> {
    let state = AppState::new(providers, config);
    let app = Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    tracing::info!(%addr, "xbridge listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("server error")?;
    tracing::info!("xbridge stopped");
    Ok(())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).expect("failed to install SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = term.recv() => {},
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

fn api_error(status: StatusCode, message: impl Into<String>) -> (StatusCode, Json<Value>) {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": "xbridge_error",
                "code": status.as_u16(),
            }
        })),
    )
}

/// Optional API-key check. When `--api-key` is configured, clients must
/// send `Authorization: Bearer <key>` (a bare key is also accepted).
/// /healthz intentionally stays unauthenticated for health probes.
fn authorized(state: &AppState, headers: &HeaderMap) -> bool {
    match &state.inner.config.api_key {
        None => true,
        Some(key) => {
            let expected = format!("Bearer {key}");
            headers
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .map(|v| v == expected || v == key.as_str())
                .unwrap_or(false)
        }
    }
}

async fn healthz(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "uptime": format!("{:?}", state.inner.started.elapsed()),
        "default_model": state.inner.config.default_model,
        "providers": state.inner.providers.iter().map(|p| json!({
            "name": p.name(),
            "models": p.models().iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    }))
}

async fn models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&state, &headers) {
        return api_error(StatusCode::UNAUTHORIZED, "invalid api key").into_response();
    }
    let mut seen = HashSet::new();
    let mut data = Vec::new();
    for provider in &state.inner.providers {
        for model in provider.models() {
            if seen.insert(model.id.clone()) {
                data.push(json!({
                    "id": model.id,
                    "object": "model",
                    "created": model.created,
                    "owned_by": model.owned_by,
                }));
            }
        }
    }
    Json(json!({ "object": "list", "data": data })).into_response()
}

// ---------------------------------------------------------------------------
// OpenAI request shape (permissive on purpose)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct OpenAIRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    messages: Vec<OpenAIMessageIn>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Option<Vec<OpenAIToolIn>>,
    #[serde(default)]
    tool_choice: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct OpenAIMessageIn {
    role: String,
    /// String, content-parts array, or null — flattened by `content_to_string`.
    #[serde(default)]
    content: Value,
    // Other fields (`tool_calls`, `tool_call_id`, `name`, ...) are ignored:
    // they are either preserved as text by providers or not needed here.
}

#[derive(Debug, Deserialize)]
struct OpenAIToolIn {
    #[serde(default, rename = "type")]
    #[allow(dead_code)]
    type_: Option<String>,
    #[serde(default)]
    function: OpenAIFunctionIn,
}

#[derive(Debug, Default, Deserialize)]
struct OpenAIFunctionIn {
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    parameters: Value,
}

/// Flatten OpenAI `content` (string or parts array) to plain text.
/// Parts contribute their `text` (or nested `content`) field.
fn content_to_string(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().map(content_to_string).collect(),
        Value::Object(map) => {
            if let Some(text) = map.get("text").and_then(Value::as_str) {
                text.to_string()
            } else if let Some(content) = map.get("content") {
                content_to_string(content)
            } else {
                String::new()
            }
        }
        _ => String::new(),
    }
}

fn pick_provider(providers: &[Arc<dyn Provider>], model: &str) -> Option<Arc<dyn Provider>> {
    providers
        .iter()
        .find(|p| p.models().iter().any(|m| m.id == model))
        .cloned()
        .or_else(|| providers.first().cloned())
}

fn tool_defs_from_request(req: &OpenAIRequest) -> Vec<ToolDef> {
    match &req.tools {
        Some(tools) if !tools.is_empty() => tools
            .iter()
            .map(|tool| {
                let mut description = tool.function.description.clone();
                if let Some(properties) = tool
                    .function
                    .parameters
                    .get("properties")
                    .and_then(Value::as_object)
                {
                    let keys: Vec<&str> = properties.keys().map(String::as_str).collect();
                    let args = format!("Arguments: {}", keys.join(", "));
                    description = if description.is_empty() {
                        args
                    } else {
                        format!("{description} {args}")
                    };
                }
                ToolDef::new(tool.function.name.clone(), description)
            })
            .collect(),
        // Hermes does not send tools[]; fall back to its fixed tool set.
        _ => hermes_tool_defs(),
    }
}

fn inject_into_messages(messages: &mut Vec<ProviderMessage>, injection: &str) {
    if let Some(first_user) = messages.iter_mut().find(|m| m.role == "user") {
        first_user.content.push_str(injection);
    } else if let Some(first) = messages.first_mut() {
        first.content.push_str(injection);
    } else {
        messages.push(ProviderMessage::user(injection.trim()));
    }
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAIRequest>,
) -> Response {
    match chat_inner(state, headers, req).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

type ApiResult<T> = Result<T, (StatusCode, Json<Value>)>;

/// Rough token estimate (~4 chars/token) for the `usage` object.
/// Providers that report real counts can replace this later.
fn estimate_tokens(chars: usize) -> usize {
    chars.div_ceil(4)
}

async fn chat_inner(
    state: AppState,
    headers: HeaderMap,
    req: OpenAIRequest,
) -> ApiResult<Response> {
    if !authorized(&state, &headers) {
        return Err(api_error(StatusCode::UNAUTHORIZED, "invalid api key"));
    }
    if req.messages.is_empty() {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "messages must be non-empty",
        ));
    }
    if state.inner.providers.is_empty() {
        return Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "no providers configured",
        ));
    }

    let model_name = req
        .model
        .clone()
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| state.inner.config.default_model.clone());
    let provider = pick_provider(&state.inner.providers, &model_name)
        .expect("providers checked non-empty above");

    let mut messages: Vec<ProviderMessage> = req
        .messages
        .iter()
        .map(|m| ProviderMessage::new(m.role.clone(), content_to_string(&m.content)))
        .collect();
    // Usage is estimated from what the client sent, before injection.
    let prompt_chars: usize = messages.iter().map(|m| m.content.chars().count()).sum();

    let tool_choice_none = matches!(&req.tool_choice, Some(Value::String(s)) if s == "none");
    if !state.inner.config.no_tool_injection && !tool_choice_none {
        let defs = tool_defs_from_request(&req);
        if !defs.is_empty() {
            let injection = build_injection_prompt(&defs);
            inject_into_messages(&mut messages, &injection);
        }
    }

    let provider_req = ProviderChatRequest {
        model: model_name.clone(),
        messages,
    };

    if req.stream {
        stream_response(provider, provider_req, model_name).await
    } else {
        collected_response(provider, provider_req, model_name, prompt_chars).await
    }
}

async fn collected_response(
    provider: Arc<dyn Provider>,
    req: ProviderChatRequest,
    model_name: String,
    prompt_chars: usize,
) -> ApiResult<Response> {
    let result = provider
        .chat_collect(req)
        .await
        .map_err(|e| api_error(StatusCode::BAD_GATEWAY, format!("upstream: {e:#}")))?;

    let (cleaned_text, calls) = parse_tool_calls_from_text(&result.text);
    let completion_chars = cleaned_text.chars().count()
        + calls
            .iter()
            .map(|c| c.name.len() + c.arguments.len())
            .sum::<usize>()
        + result
            .tool_calls
            .iter()
            .map(|c| c.name.len() + c.arguments.len())
            .sum::<usize>();

    let mut message = json!({ "role": "assistant", "content": cleaned_text });

    let finish_reason = if !calls.is_empty() {
        message["tool_calls"] = Value::Array(
            calls
                .iter()
                .enumerate()
                .map(|(i, call)| {
                    json!({
                        "id": format!("call_bridge_{i}"),
                        "type": "function",
                        "function": { "name": call.name, "arguments": call.arguments },
                    })
                })
                .collect(),
        );
        "tool_calls"
    } else if !result.tool_calls.is_empty() {
        // Native provider tool calls (not expected from duck.ai with
        // canUseTools=false, but harmless to forward).
        message["tool_calls"] = Value::Array(
            result
                .tool_calls
                .iter()
                .enumerate()
                .map(|(i, call)| {
                    json!({
                        "id": if call.id.is_empty() {
                            format!("call_{}_{i}", call.name)
                        } else {
                            call.id.clone()
                        },
                        "type": "function",
                        "function": { "name": call.name, "arguments": call.arguments },
                    })
                })
                .collect(),
        );
        "tool_calls"
    } else {
        "stop"
    };

    Ok(Json(json!({
        "id": "chatcmpl-xbridge",
        "object": "chat.completion",
        "created": unix_now(),
        "model": model_name,
        "choices": [{ "index": 0, "message": message, "finish_reason": finish_reason }],
        "usage": {
            "prompt_tokens": estimate_tokens(prompt_chars),
            "completion_tokens": estimate_tokens(completion_chars),
            "total_tokens": estimate_tokens(prompt_chars) + estimate_tokens(completion_chars),
        },
    }))
    .into_response())
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct StreamChunk {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<StreamChoice>,
}

#[derive(Debug, Serialize)]
struct StreamChoice {
    index: i32,
    delta: Delta,
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<Value>>,
}

fn make_chunk(
    id: &str,
    model: &str,
    created: i64,
    delta: Delta,
    finish_reason: Option<&str>,
) -> SseEvent {
    let chunk = StreamChunk {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![StreamChoice {
            index: 0,
            delta,
            finish_reason: finish_reason.map(str::to_string),
        }],
    };
    SseEvent::default().data(serde_json::to_string(&chunk).unwrap_or_default())
}

fn text_delta(content: String) -> Delta {
    Delta {
        role: Some("assistant".to_string()),
        content: Some(content),
        tool_calls: None,
    }
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

struct StreamState {
    events: EventStream,
    filter: ToolCallStreamFilter,
    native_calls: Vec<NativeToolCall>,
    pending: VecDeque<SseEvent>,
    finish_built: bool,
    id: String,
    model: String,
    created: i64,
}

impl StreamState {
    fn text_event(&self, content: &str) -> SseEvent {
        make_chunk(
            &self.id,
            &self.model,
            self.created,
            text_delta(content.to_string()),
            None,
        )
    }

    fn flush_finish(&mut self) {
        if self.finish_built {
            return;
        }
        let flushed = self.filter.finish();
        if !flushed.is_empty() {
            self.pending.push_back(self.text_event(&flushed));
        }

        let mut any_calls = false;
        for (i, call) in std::mem::take(&mut self.filter.calls).iter().enumerate() {
            any_calls = true;
            self.pending.push_back(self.tool_call_event(
                i,
                &format!("call_bridge_{i}"),
                &call.name,
                &call.arguments,
            ));
        }
        for (i, call) in std::mem::take(&mut self.native_calls).iter().enumerate() {
            any_calls = true;
            let id = if call.id.is_empty() {
                format!("call_{}_{i}", call.name)
            } else {
                call.id.clone()
            };
            self.pending
                .push_back(self.tool_call_event(i, &id, &call.name, &call.arguments));
        }

        let finish = if any_calls { "tool_calls" } else { "stop" };
        self.pending.push_back(make_chunk(
            &self.id,
            &self.model,
            self.created,
            Delta {
                role: None,
                content: None,
                tool_calls: None,
            },
            Some(finish),
        ));
        self.pending.push_back(SseEvent::default().data("[DONE]"));
        self.finish_built = true;
    }

    fn flush_error(&mut self, error: anyhow::Error) {
        if self.finish_built {
            return;
        }
        warn!(error = %error, "upstream stream error");
        let flushed = self.filter.finish();
        if !flushed.is_empty() {
            self.pending.push_back(self.text_event(&flushed));
        }
        self.pending
            .push_back(self.text_event(&format!("[bridge error] {error:#}")));
        self.pending.push_back(make_chunk(
            &self.id,
            &self.model,
            self.created,
            Delta {
                role: None,
                content: None,
                tool_calls: None,
            },
            Some("stop"),
        ));
        self.pending.push_back(SseEvent::default().data("[DONE]"));
        self.finish_built = true;
    }

    fn tool_call_event(&self, index: usize, id: &str, name: &str, arguments: &str) -> SseEvent {
        make_chunk(
            &self.id,
            &self.model,
            self.created,
            Delta {
                role: Some("assistant".to_string()),
                content: None,
                tool_calls: Some(vec![json!({
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments },
                })]),
            },
            None,
        )
    }
}

async fn stream_response(
    provider: Arc<dyn Provider>,
    req: ProviderChatRequest,
    model_name: String,
) -> ApiResult<Response> {
    // Errors before the first event still become a plain 502; once headers
    // are sent, mid-stream errors are reported as SSE content (Go parity).
    let events = provider
        .chat(req)
        .await
        .map_err(|e| api_error(StatusCode::BAD_GATEWAY, format!("upstream: {e:#}")))?;

    let initial = StreamState {
        events,
        filter: ToolCallStreamFilter::new(),
        native_calls: Vec::new(),
        pending: VecDeque::new(),
        finish_built: false,
        id: format!("chatcmpl-xbridge-{}", unix_now()),
        model: model_name,
        created: unix_now(),
    };

    let stream = futures::stream::unfold(initial, |mut state: StreamState| async move {
        if let Some(event) = state.pending.pop_front() {
            return Some((Ok::<SseEvent, Infallible>(event), state));
        }
        if state.finish_built {
            return None;
        }
        loop {
            match state.events.next().await {
                Some(Ok(ProviderEvent::Message(text))) => {
                    let cleaned = state.filter.feed(&text);
                    if !cleaned.is_empty() {
                        let event = state.text_event(&cleaned);
                        return Some((Ok(event), state));
                    }
                }
                Some(Ok(ProviderEvent::Source { title, url, .. })) => {
                    let event = state.text_event(&format!("\n[{title}]({url})"));
                    return Some((Ok(event), state));
                }
                Some(Ok(ProviderEvent::Ping)) => {
                    return Some((Ok(SseEvent::default().comment("ping")), state));
                }
                Some(Ok(ProviderEvent::ToolCall(call))) => {
                    state.native_calls.push(call);
                }
                // Chat titles are an internal upstream detail; tool
                // results are already reflected in the model's text.
                Some(Ok(ProviderEvent::Title(_))) | Some(Ok(ProviderEvent::ToolResult { .. })) => {}
                Some(Ok(ProviderEvent::Done)) | None => {
                    state.flush_finish();
                    return state.pending.pop_front().map(|event| (Ok(event), state));
                }
                Some(Err(error)) => {
                    state.flush_error(error);
                    return state.pending.pop_front().map(|event| (Ok(event), state));
                }
            }
        }
    });

    Ok(Sse::new(stream).into_response())
}

// Silence unused-import warnings when compiled without test helpers'
// Body reference on some axum versions.
#[allow(dead_code)]
fn _body_marker(_: Body) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::ModelInfo;
    use async_trait::async_trait;
    use std::sync::Mutex as StdMutex;

    #[derive(Clone)]
    struct MockProvider {
        events: Vec<ProviderEvent>,
        seen: Arc<StdMutex<Vec<ProviderMessage>>>,
    }

    #[async_trait]
    impl Provider for MockProvider {
        fn name(&self) -> &str {
            "mock"
        }
        fn models(&self) -> Vec<ModelInfo> {
            vec![ModelInfo::new("mock-1", "test")]
        }
        async fn chat(&self, req: ProviderChatRequest) -> anyhow::Result<EventStream> {
            *self.seen.lock().unwrap() = req.messages;
            let stream = futures::stream::iter(self.events.clone().into_iter().map(Ok));
            Ok(Box::pin(stream))
        }
    }

    fn mock_state_with(
        events: Vec<ProviderEvent>,
        config: ServerConfig,
    ) -> (AppState, Arc<StdMutex<Vec<ProviderMessage>>>) {
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let provider = MockProvider {
            events,
            seen: Arc::clone(&seen),
        };
        let state = AppState::new(vec![Arc::new(provider)], config);
        (state, seen)
    }

    fn mock_state(events: Vec<ProviderEvent>) -> (AppState, Arc<StdMutex<Vec<ProviderMessage>>>) {
        mock_state_with(events, ServerConfig::default())
    }

    fn make_req(stream: bool) -> OpenAIRequest {
        OpenAIRequest {
            model: Some("mock-1".to_string()),
            messages: vec![OpenAIMessageIn {
                role: "user".to_string(),
                content: Value::String("Check disk space".to_string()),
                // (no tool_calls field in this struct)
            }],
            stream,
            tools: None,
            tool_choice: None,
        }
    }

    async fn body_text(response: Response) -> String {
        let bytes = axum::body::to_bytes(response.into_body(), 1_000_000)
            .await
            .unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[test]
    fn content_flattens_parts() {
        let v = json!([{"type":"text","text":"hel"},{"type":"text","text":"lo"}]);
        assert_eq!(content_to_string(&v), "hello");
        assert_eq!(content_to_string(&json!("plain")), "plain");
        assert_eq!(content_to_string(&Value::Null), "");
    }

    #[tokio::test]
    async fn non_streaming_parses_text_tool_call() {
        let (state, _seen) = mock_state(vec![
            ProviderEvent::Message(
                "Let me check. <tool_call>{\"name\":\"terminal\",\"arguments\":{\"command\":\"df -h\"}}</tool_call>"
                    .to_string(),
            ),
            ProviderEvent::Done,
        ]);
        let response =
            chat_completions(State(state), HeaderMap::new(), Json(make_req(false))).await;
        let text = body_text(response).await;
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["choices"][0]["message"]["content"], "Let me check.");
        assert_eq!(value["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            value["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "terminal"
        );
        // Usage is estimated (chars/4), not the old hardcoded zeros.
        assert!(value["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0);
        assert!(value["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0);
        assert_eq!(
            value["usage"]["total_tokens"].as_u64().unwrap(),
            value["usage"]["prompt_tokens"].as_u64().unwrap()
                + value["usage"]["completion_tokens"].as_u64().unwrap()
        );
    }

    #[tokio::test]
    async fn streaming_does_not_leak_tool_tag() {
        let (state, _seen) = mock_state(vec![
            ProviderEvent::Message("Let me check. <tool".to_string()),
            ProviderEvent::Message(
                "_call>{\"name\":\"terminal\",\"arguments\":{\"command\":\"df -h\"}}</tool_call>"
                    .to_string(),
            ),
            ProviderEvent::Done,
        ]);
        let response = chat_completions(State(state), HeaderMap::new(), Json(make_req(true))).await;
        let text = body_text(response).await;
        assert!(text.contains("Let me check."), "body: {text}");
        assert!(text.contains("call_bridge_0"), "body: {text}");
        assert!(text.contains("[DONE]"), "body: {text}");
        assert!(!text.contains("<tool_call>"), "raw tag leaked: {text}");
    }

    #[tokio::test]
    async fn request_tools_are_injected_instead_of_hermes_defaults() {
        let (state, seen) = mock_state(vec![
            ProviderEvent::Message("ok".to_string()),
            ProviderEvent::Done,
        ]);
        let mut req = make_req(false);
        req.tools = Some(vec![OpenAIToolIn {
            type_: Some("function".to_string()),
            function: OpenAIFunctionIn {
                name: "web_search".to_string(),
                description: "Search the web".to_string(),
                parameters: json!({"type":"object","properties":{"query":{"type":"string"}}}),
            },
        }]);
        let _ = chat_completions(State(state), HeaderMap::new(), Json(req)).await;
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(
            seen[0].content.contains("web_search: Search the web"),
            "injection: {}",
            seen[0].content
        );
        assert!(seen[0].content.contains("Arguments: query"));
        assert!(
            !seen[0].content.contains("read_file,"),
            "hermes fallback should not appear"
        );
    }

    #[tokio::test]
    async fn hermes_fallback_when_no_tools() {
        let (state, seen) = mock_state(vec![
            ProviderEvent::Message("ok".to_string()),
            ProviderEvent::Done,
        ]);
        let _ = chat_completions(State(state), HeaderMap::new(), Json(make_req(false))).await;
        let seen = seen.lock().unwrap();
        assert!(seen[0]
            .content
            .contains("terminal, execute_code, read_file"));
    }

    #[tokio::test]
    async fn healthz_and_models() {
        let (state, _seen) = mock_state(vec![]);
        let health = healthz(State(state.clone())).await;
        assert_eq!(health["status"], "ok");
        assert_eq!(health["providers"][0]["name"], "mock");
        assert_eq!(health["providers"][0]["models"][0], "mock-1");
        let response = models(State(state), HeaderMap::new()).await;
        let value: Value = serde_json::from_str(&body_text(response).await).unwrap();
        assert_eq!(value["data"][0]["id"], "mock-1");
    }

    #[tokio::test]
    async fn api_key_required_when_configured() {
        let config = ServerConfig {
            api_key: Some("s3cret".to_string()),
            ..ServerConfig::default()
        };
        let (state, _seen) = mock_state_with(
            vec![
                ProviderEvent::Message("ok".to_string()),
                ProviderEvent::Done,
            ],
            config,
        );

        // No key -> 401 with OpenAI-style error body.
        let response = chat_completions(
            State(state.clone()),
            HeaderMap::new(),
            Json(make_req(false)),
        )
        .await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        // Wrong key -> 401.
        let mut wrong = HeaderMap::new();
        wrong.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer wrong".parse().unwrap(),
        );
        let response = chat_completions(State(state.clone()), wrong, Json(make_req(false))).await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        // Correct Bearer key -> 200.
        let mut good = HeaderMap::new();
        good.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer s3cret".parse().unwrap(),
        );
        let response = chat_completions(State(state), good, Json(make_req(false))).await;
        assert_eq!(response.status(), StatusCode::OK);
    }
}
