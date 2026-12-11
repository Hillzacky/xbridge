//! ChatGPT (https://chatgpt.com) browser provider (Rust wrapper).
//!
//! The site's page-side DOM logic lives in `page_scripts/chatgpt.js`
//! next to this file (GPL-3.0-or-later, header preserved in the asset)
//! and is embedded at compile time via `include_str!`, then injected
//! into the browser over CDP by `crate::browser`. All orchestration
//! (navigation, polling, streaming, errors) is Rust.

use crate::browser::{BrowserProvider, SiteConfig};
use crate::config::BrowserConfig;
use crate::providers::{ModelInfo, Provider};
use std::sync::Arc;

const PAGE_JS: &str = include_str!("page_scripts/chatgpt.js");
const TAP_JS: &str = include_str!("page_scripts/chatgpt-tap.js");
pub fn provider(browser_cfg: BrowserConfig) -> Arc<dyn Provider> {
    Arc::new(BrowserProvider::new(
        SiteConfig {
            id: "chatgpt",
            display_name: "ChatGPT",
            base_url: "https://chatgpt.com",
            fresh_chat_url: Some("https://chatgpt.com/"),
            model: ModelInfo::new("chatgpt", "openai"),
            page_js: PAGE_JS,
            tap_js: Some(TAP_JS),
            mode_warning_is_fatal: false,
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
