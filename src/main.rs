//! xbridge — OpenAI-compatible bridge for free AI chat providers.
//!
//! Providers live in `src/providers/` (currently `duckai.rs`); registering a
//! new one (e.g. `kimi.rs`) is one line in the `providers` vec below.

mod browser;
mod cdp;
mod config;
mod providers;
mod server;
mod toolcall;

use clap::Parser;
use config::Config;
use providers::duckai::DuckAiProvider;
use providers::duckai_vqd::{CdpVqd, StaticVqd, VqdProvider};
use providers::Provider;
use std::sync::Arc;
use tracing::info;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cfg = Config::parse();
    cfg.validate()?;

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(&cfg.log_level)),
        )
        .init();

    // All dynamic configuration is resolved in config.rs and passed down
    // as typed sub-configs; no provider/server module hardcodes its own.
    let duckai_cfg = cfg.duckai_config();

    // VQD sourcing: static value (flag/file/env DUCKAIVQD) wins; otherwise
    // capture fresh hashes from a remote browser over CDP.
    let vqd_provider: Arc<dyn VqdProvider> = match cfg.static_vqd()? {
        Some(value) => {
            info!("using static X-Vqd-Hash-1");
            Arc::new(StaticVqd { value })
        }
        None if !cfg.cdp.trim().is_empty() => {
            info!(cdp = %cfg.cdp, "CDP auto-VQD enabled");
            Arc::new(CdpVqd::new(duckai_cfg.base_url.clone(), &cfg.cdp))
        }
        None => {
            info!(
                "no static VQD and CDP disabled; chat requests will fail until a hash is supplied"
            );
            Arc::new(StaticVqd::default())
        }
    };

    // Register providers here. duck.ai talks direct HTTP; the browser
    // providers are thin site adapters over `crate::browser` driven
    // through the same CDP endpoint configured above (--cdp).
    let browser_cfg = cfg.browser_config();
    let providers: Vec<Arc<dyn Provider>> = vec![
        Arc::new(DuckAiProvider::new(duckai_cfg, vqd_provider)),
        providers::arena::provider(browser_cfg.clone()),
        providers::chatgpt::provider(browser_cfg.clone()),
        providers::claude::provider(browser_cfg.clone()),
        providers::deepseek::provider(browser_cfg.clone()),
        providers::gemini::provider(browser_cfg.clone()),
        providers::glm::provider(browser_cfg.clone()),
        providers::grok::provider(browser_cfg.clone()),
        providers::kimi::provider(browser_cfg.clone()),
        providers::meta::provider(browser_cfg.clone()),
        providers::mistral::provider(browser_cfg.clone()),
        providers::ptero::provider(browser_cfg.clone()),
        providers::qwen::provider(browser_cfg.clone()),
        providers::qwen_coder::provider(browser_cfg),
    ];

    let addr = cfg.socket_addr()?;
    server::run(providers, addr, cfg.server_config()).await
}
