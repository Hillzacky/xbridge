//! Claude (https://claude.ai) browser provider — declared via `crate::browser_provider`.

crate::browser_provider!(
    "claude",
    "Claude",
    "https://claude.ai",
    "https://claude.ai/",
    "anthropic",
    "page_scripts/claude.js"
);
