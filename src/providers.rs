//! Provider abstraction.
//!
//! Each upstream (duck.ai today, Kimi/Gemini/etc. later) lives in its own
//! module inside this folder and implements [`Provider`]:
//!
//! ```text
//! src/
//! ├── providers.rs        <- this file: shared types + Provider trait
//! ├── cdp.rs              <- shared raw CDP client (Chromium / Lightpanda)
//! ├── browser.rs          <- (future) generic DOM-browser provider framework
//! └── providers/
//!     ├── duckai.rs       <- duck.ai client (direct HTTP)
//!     ├── duckai_vqd.rs   <- duck.ai X-Vqd-Hash-1 sourcing (static / CDP)
//!     └── kimi.rs         <- (future) Kimi client, same trait
//! ```
//!
//! `server.rs` only talks to this trait, so adding a provider means writing
//! one new module and registering it in `main.rs`. The OpenAI translation,
//! tool-call text injection/parsing and SSE shaping stay provider-agnostic,
//! so clients always see the same OpenAI-compatible output format.

pub mod arena;
pub mod chatgpt;
pub mod claude;
pub mod deepseek;
pub mod duckai;
pub mod duckai_vqd;
pub mod gemini;
pub mod glm;
pub mod grok;
pub mod kimi;
pub mod meta;
pub mod mistral;
pub mod ptero;
pub mod qwen;
pub mod qwen_coder;

use anyhow::Result;
use async_trait::async_trait;
use futures::{Stream, StreamExt};
use serde::Serialize;
use std::pin::Pin;

/// Stream of provider events yielded by [`Provider::chat`].
pub type EventStream = Pin<Box<dyn Stream<Item = Result<ProviderEvent>> + Send>>;

/// A single chat message in provider-neutral shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }
}

/// Provider-neutral chat request.
#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
}

/// One piece of upstream streaming output.
#[derive(Debug, Clone)]
pub enum ProviderEvent {
    /// Assistant content delta.
    Message(String),
    /// Citation source from a search-style built-in tool.
    Source {
        title: String,
        url: String,
        #[allow(dead_code)]
        site: String,
    },
    /// duck.ai auto-generated chat title (internal upstream detail).
    #[allow(dead_code)]
    Title(String),
    /// A native tool invocation by the upstream model.
    ToolCall(NativeToolCall),
    /// Result of a previously announced native tool call.
    ToolResult { id: String, result: String },
    /// Keep-alive.
    Ping,
    /// Stream finished.
    Done,
}

/// Tool call reported by a provider's native tool support, if any.
#[derive(Debug, Clone, Serialize)]
pub struct NativeToolCall {
    pub id: String,
    pub name: String,
    /// JSON arguments, as a string (OpenAI wire format).
    pub arguments: String,
    pub result: Option<String>,
}

/// Model advertised by a provider on `GET /v1/models`.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub id: String,
    pub owned_by: String,
    pub created: i64,
}

impl ModelInfo {
    pub fn new(id: impl Into<String>, owned_by: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            owned_by: owned_by.into(),
            // Fixed timestamp kept for parity with the Go bridge.
            created: 1686935002,
        }
    }
}

/// Aggregated (non-streaming) result of one chat.
#[derive(Debug, Default)]
pub struct ChatResult {
    pub text: String,
    pub tool_calls: Vec<NativeToolCall>,
}

/// A chat upstream that can be exposed through the OpenAI-compatible API.
#[async_trait]
pub trait Provider: Send + Sync {
    /// Provider name, e.g. `"duckai"`.
    fn name(&self) -> &str;

    /// Models this provider advertises.
    fn models(&self) -> Vec<ModelInfo>;

    /// Whether this provider serves `model`. Default derives from
    /// [`models`](Provider::models); providers override it to answer
    /// without allocating the model list on every request (routing calls
    /// this once per chat request per candidate provider).
    fn supports_model(&self, model: &str) -> bool {
        self.models().iter().any(|m| m.id == model)
    }

    /// Run a chat and stream its events. Errors that happen before the
    /// first event (connect, auth, upstream HTTP status) are returned as
    /// `Err` here; errors mid-stream surface as stream items.
    async fn chat(&self, req: ChatRequest) -> Result<EventStream>;

    /// Convenience: run [`Provider::chat`] and aggregate all events.
    async fn chat_collect(&self, req: ChatRequest) -> Result<ChatResult> {
        let mut stream = self.chat(req).await?;
        let mut result = ChatResult::default();
        while let Some(event) = stream.next().await {
            match event? {
                ProviderEvent::Message(text) => result.text.push_str(&text),
                ProviderEvent::Source { title, url, .. } => {
                    result.text.push_str(&format!("\n[{title}]({url})"));
                }
                ProviderEvent::ToolCall(call) => result.tool_calls.push(call),
                ProviderEvent::ToolResult { id, result: text } => {
                    if let Some(call) = result.tool_calls.iter_mut().find(|c| c.id == id) {
                        call.result = Some(text);
                    }
                }
                ProviderEvent::Title(_) | ProviderEvent::Ping | ProviderEvent::Done => {}
            }
        }
        Ok(result)
    }
}
