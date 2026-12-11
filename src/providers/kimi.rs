//! Kimi (https://www.kimi.ai) browser provider — declared via `crate::browser_provider`.

crate::browser_provider!(
    "kimi", "Kimi", "https://www.kimi.ai", "https://www.kimi.ai/", "moonshot",
    "page_scripts/kimi.js",
    fatal: true
);
