//! Mistral (https://chat.mistral.ai) browser provider — declared via `crate::browser_provider`.
//! NOTE: the page script's selectors are best-effort guesses inherited
//! from the source script — verify them against the live site.

crate::browser_provider!(
    "mistral",
    "Mistral",
    "https://chat.mistral.ai",
    "https://chat.mistral.ai/",
    "mistral",
    "page_scripts/mistral.js"
);
