//! ChatGPT (https://chatgpt.com) browser provider — declared via `crate::browser_provider`.

crate::browser_provider!(
    "chatgpt", "ChatGPT", "https://chatgpt.com", "https://chatgpt.com/", "openai",
    "page_scripts/chatgpt.js",
    tap: Some(include_str!("page_scripts/chatgpt-tap.js"))
);
