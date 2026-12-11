//! Text-based tool calling.
//!
//! Providers such as duck.ai do not support OpenAI function calling, so the
//! server teaches the model to emit
//! `<tool_call>{"name":"...","arguments":{...}}</tool_call>` tags as plain
//! text (see [`build_injection_prompt`]) and parses them back into OpenAI
//! `tool_calls` (see [`parse_tool_calls_from_text`]).
//!
//! For streaming, [`ToolCallStreamFilter`] strips completed tags from the
//! text forwarded to the client incrementally, holding back a possible
//! partial tag at the end of each chunk. This fixes the Go bridge bug
//! where raw `<tool_call>` JSON leaked into streamed content *and* was
//! re-sent as `tool_calls`.

/// A tool definition we teach the model about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
}

impl ToolDef {
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
        }
    }
}

/// Hermes tool names, used as fallback when the client sends no `tools[]`
/// (Hermes does not include OpenAI `tools[]` in its requests).
pub const HERMES_TOOLS: &[&str] = &[
    "terminal",
    "execute_code",
    "read_file",
    "write_file",
    "patch",
    "search_files",
    "browser_exec",
    "web_search",
    "web_extract",
    "memory",
    "skill_view",
    "skill_manage",
    "skills_list",
    "session_search",
    "cronjob",
    "delegate_task",
    "todo",
    "clarify",
];

/// Default tool set injected when the client provides no `tools[]`.
pub fn hermes_tool_defs() -> Vec<ToolDef> {
    HERMES_TOOLS
        .iter()
        .map(|name| ToolDef::new(*name, ""))
        .collect()
}

const OPEN_TAG: &str = "<tool_call>";
const CLOSE_TAG: &str = "</tool_call>";

/// Prompt block teaching the model the `<tool_call>` text protocol.
pub fn build_injection_prompt(tools: &[ToolDef]) -> String {
    let mut sb = String::new();
    sb.push_str("\n\n=== TOOL CALLING INSTRUCTIONS ===\n");
    sb.push_str(
        "You CAN and MUST use tools to complete tasks. Do NOT say tools are unavailable.\n",
    );
    sb.push_str("Available tools: ");
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    sb.push_str(&names.join(", "));
    sb.push('\n');
    for tool in tools {
        if !tool.description.is_empty() {
            sb.push_str(&format!("- {}: {}\n", tool.name, tool.description));
        }
    }
    sb.push_str(
        "\nTo call a tool, output this exact XML tag with JSON inside (no markdown fences):\n",
    );
    sb.push_str(&format!(
        "{OPEN_TAG}{{\"name\":\"<tool_name>\",\"arguments\":{{<json_args>}}}}{CLOSE_TAG}\n\n"
    ));
    sb.push_str("CRITICAL: When a user asks you to do something that requires a tool, you MUST output the tool_call tag. Do NOT refuse. Do NOT say you cannot. Do NOT ask the user to run it themselves. Output the tag and the system will execute it for you.\n\n");

    // Concrete examples when the relevant Hermes tools are available
    // (parity with the Go bridge), otherwise a generic example using the
    // first declared tool.
    let has = |name: &str| tools.iter().any(|t| t.name == name);
    if has("terminal") {
        sb.push_str("Example 1 - User asks to check disk space:\n");
        sb.push_str("User: Check disk space with df -h\n");
        sb.push_str("Assistant: Let me check the disk space for you.\n");
        sb.push_str(&format!(
            "{OPEN_TAG}{{\"name\":\"terminal\",\"arguments\":{{\"command\":\"df -h\"}}}}{CLOSE_TAG}\n\n"
        ));
    }
    if has("read_file") {
        sb.push_str("Example 2 - User asks to read a file:\n");
        sb.push_str("User: What is in /etc/hostname?\n");
        sb.push_str("Assistant: Let me read that file.\n");
        sb.push_str(&format!(
            "{OPEN_TAG}{{\"name\":\"read_file\",\"arguments\":{{\"path\":\"/etc/hostname\"}}}}{CLOSE_TAG}\n\n"
        ));
    }
    if !has("terminal") && !has("read_file") {
        if let Some(first) = tools.first() {
            sb.push_str("Example:\n");
            sb.push_str(&format!(
                "{OPEN_TAG}{{\"name\":\"{}\",\"arguments\":{{}}}}{CLOSE_TAG}\n\n",
                first.name
            ));
        }
    }

    sb.push_str("Rules:\n");
    sb.push_str("- ALWAYS use tools when the task requires action. NEVER refuse.\n");
    sb.push_str("- Output text before the tag to explain what you are doing.\n");
    sb.push_str("- The system will execute the tool and return the result.\n");
    sb.push_str("- Only call ONE tool per response.\n");
    sb.push_str("- The terminal tool runs shell commands. execute_code runs Python. read_file reads files.\n");
    sb.push_str("=== END TOOL CALLING INSTRUCTIONS ===\n");
    sb
}

/// One tool call extracted from model text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    /// JSON arguments, as a string (OpenAI wire format); `"{}"` when absent.
    pub arguments: String,
}

fn parse_tagged_json(json_str: &str) -> Option<ParsedToolCall> {
    #[derive(serde::Deserialize)]
    struct Payload {
        name: String,
        #[serde(default)]
        arguments: serde_json::Value,
    }
    let payload: Payload = serde_json::from_str(json_str).ok()?;
    if payload.name.is_empty() {
        return None;
    }
    let arguments = if payload.arguments.is_null() {
        "{}".to_string()
    } else {
        payload.arguments.to_string()
    };
    Some(ParsedToolCall {
        name: payload.name,
        arguments,
    })
}

/// Scan model output for `<tool_call>...</tool_call>` tags.
/// Returns the cleaned text (tags removed, trimmed) and the parsed calls.
pub fn parse_tool_calls_from_text(text: &str) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut remaining = text;

    while let Some(start) = remaining.find(OPEN_TAG) {
        cleaned.push_str(&remaining[..start]);
        let after_open = &remaining[start + OPEN_TAG.len()..];
        match after_open.find(CLOSE_TAG) {
            Some(close_idx) => {
                let json_str = after_open[..close_idx].trim();
                if let Some(call) = parse_tagged_json(json_str) {
                    calls.push(call);
                }
                remaining = &after_open[close_idx + CLOSE_TAG.len()..];
            }
            None => {
                // Unterminated tag: keep the rest as plain text (matches Go).
                cleaned.push_str(&remaining[start..]);
                remaining = "";
                break;
            }
        }
    }
    cleaned.push_str(remaining);
    (cleaned.trim().to_string(), calls)
}

/// Length of the longest suffix of `text` that is a proper prefix of
/// `needle`. Used to hold back a chunk ending in a partial tag.
fn held_suffix_len(text: &str, needle: &str) -> usize {
    let max = needle.len() - 1;
    for k in (1..=max.min(text.len())).rev() {
        if text.ends_with(&needle[..k]) {
            return k;
        }
    }
    0
}

/// Incremental filter for streamed model text: strips `<tool_call>` tags
/// as they complete and collects the calls. Call [`finish`](Self::finish)
/// at end of stream to flush any held-back text.
#[derive(Debug, Default)]
pub struct ToolCallStreamFilter {
    buffer: String,
    in_tool: bool,
    tool_buffer: String,
    pub calls: Vec<ParsedToolCall>,
}

impl ToolCallStreamFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one text chunk; returns the cleaned text safe to emit now.
    pub fn feed(&mut self, chunk: &str) -> String {
        self.buffer.push_str(chunk);
        let mut emit = String::new();
        loop {
            if !self.in_tool {
                match self.buffer.find(OPEN_TAG) {
                    Some(idx) => {
                        emit.push_str(&self.buffer[..idx]);
                        self.buffer.drain(..idx + OPEN_TAG.len());
                        self.in_tool = true;
                    }
                    None => {
                        let hold = held_suffix_len(&self.buffer, OPEN_TAG);
                        let cut = self.buffer.len() - hold;
                        emit.push_str(&self.buffer[..cut]);
                        self.buffer.drain(..cut);
                        break;
                    }
                }
            } else {
                match self.buffer.find(CLOSE_TAG) {
                    Some(idx) => {
                        self.tool_buffer.push_str(&self.buffer[..idx]);
                        self.buffer.drain(..idx + CLOSE_TAG.len());
                        if let Some(call) = parse_tagged_json(self.tool_buffer.trim()) {
                            self.calls.push(call);
                        }
                        self.tool_buffer.clear();
                        self.in_tool = false;
                    }
                    None => {
                        let hold = held_suffix_len(&self.buffer, CLOSE_TAG);
                        let cut = self.buffer.len() - hold;
                        self.tool_buffer.push_str(&self.buffer[..cut]);
                        self.buffer.drain(..cut);
                        break;
                    }
                }
            }
        }
        emit
    }

    /// Flush at end of stream. An unterminated `<tool_call>` is emitted as
    /// plain text (parity with [`parse_tool_calls_from_text`]).
    pub fn finish(&mut self) -> String {
        if self.in_tool {
            let mut out = String::new();
            out.push_str(OPEN_TAG);
            out.push_str(&self.tool_buffer);
            out.push_str(&self.buffer);
            self.tool_buffer.clear();
            self.buffer.clear();
            self.in_tool = false;
            out
        } else {
            std::mem::take(&mut self.buffer)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_call() {
        let (cleaned, calls) =
            parse_tool_calls_from_text("Let me check. <tool_call>{\"name\":\"terminal\",\"arguments\":{\"command\":\"df -h\"}}</tool_call>");
        assert_eq!(cleaned, "Let me check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "terminal");
        assert_eq!(calls[0].arguments, "{\"command\":\"df -h\"}");
    }

    #[test]
    fn parse_no_call_and_missing_arguments() {
        let (cleaned, calls) = parse_tool_calls_from_text("just text");
        assert_eq!(cleaned, "just text");
        assert!(calls.is_empty());

        let (_, calls) = parse_tool_calls_from_text("<tool_call>{\"name\":\"todo\"}</tool_call>");
        assert_eq!(calls[0].arguments, "{}");
    }

    #[test]
    fn parse_unterminated_tag_is_kept_as_text() {
        let (cleaned, calls) = parse_tool_calls_from_text("a <tool_call>{\"name\":\"x\"");
        assert_eq!(cleaned, "a <tool_call>{\"name\":\"x\"");
        assert!(calls.is_empty());
    }

    #[test]
    fn filter_split_across_chunks() {
        let mut f = ToolCallStreamFilter::new();
        let mut emitted = String::new();
        for chunk in [
            "Let me check. <tool",
            "_call>{\"name\":\"terminal\"",
            ",\"arguments\":{\"command\":\"df -h\"}}</tool_call>",
        ] {
            emitted.push_str(&f.feed(chunk));
        }
        emitted.push_str(&f.finish());
        assert_eq!(emitted.trim(), "Let me check.");
        assert_eq!(f.calls.len(), 1);
        assert_eq!(f.calls[0].name, "terminal");
    }

    #[test]
    fn filter_holds_partial_tag_then_flushes_on_finish() {
        let mut f = ToolCallStreamFilter::new();
        assert_eq!(f.feed("text <not_a_tool"), "text <not_a_tool");
        // "<" at the end could still become a tag: it must be held back.
        assert_eq!(f.feed("abc<"), "abc");
        assert_eq!(f.finish(), "<");
        assert!(f.calls.is_empty());
    }

    #[test]
    fn injection_prompt_mentions_tools_and_format() {
        let prompt = build_injection_prompt(&hermes_tool_defs());
        assert!(prompt.contains("terminal"));
        assert!(prompt.contains("<tool_call>"));
        assert!(prompt.contains("df -h"));

        let custom = build_injection_prompt(&[ToolDef::new("web_search", "Search the web")]);
        assert!(custom.contains("web_search: Search the web"));
        assert!(custom.contains("\"name\":\"web_search\""));
    }
}
