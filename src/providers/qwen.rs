//! Qwen (https://chat.qwen.ai) browser provider — declared via `crate::browser_provider`.

crate::browser_provider!(
    "qwen", "Qwen", "https://chat.qwen.ai", "https://chat.qwen.ai/", "alibaba",
    "page_scripts/qwen.js",
    tap: Some(include_str!("page_scripts/qwen-tap.js"))
);
