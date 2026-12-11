use anyhow::{bail, Context, Result};
use clap::Parser;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

/// Default listen address.
pub const DEFAULT_LISTEN: &str = "0.0.0.0:8788";
/// Default duck.ai base URL.
pub const DEFAULT_DUCKAI_BASE_URL: &str = "https://duck.ai";
/// Default `x-fe-version` sent to duck.ai. This rots when upstream ships a
/// new frontend build; override with `--fe-version` / `DUCKAI_FE_VERSION`.
pub const DEFAULT_FE_VERSION: &str =
    "serp_20260825_094908_ET-b43980abc826d50478fe6ad7605a6087b9b31757";
/// Default User-Agent sent to duck.ai.
pub const DEFAULT_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36";
/// Default maximum request size (bytes) accepted by duck.ai before
/// `429 ERR_INPUT_LIMIT` (~20KB upstream; 18KB leaves a safety margin).
pub const DEFAULT_MAX_INPUT_BYTES: usize = 18 * 1024;
/// Default upstream HTTP timeout (seconds).
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 120;
/// Default RSA key size for the `durableStream` envelope.
pub const DEFAULT_RSA_BITS: u32 = 2048;
/// Model used when a request does not specify one.
pub const DEFAULT_MODEL: &str = "gpt-5.6-luna";
/// Default interval (ms) between browser-DOM polls for browser providers.
pub const DEFAULT_BROWSER_POLL_INTERVAL_MS: u64 = 400;
/// Default max wait (seconds) for a browser provider reply.
pub const DEFAULT_BROWSER_RESPONSE_TIMEOUT_SECS: u64 = 300;
/// Default max wait (seconds) for a provider web app to become ready.
pub const DEFAULT_BROWSER_READY_TIMEOUT_SECS: u64 = 60;

/// xbridge command line / environment configuration.
///
/// Precedence for the static VQD hash mirrors the old Go bridge:
/// `--vqd` flag > `--vqd-file` > `DUCKAIVQD` env > CDP auto-capture.
///
/// Everything an operator may want to tune at runtime lives here and is
/// passed down as typed sub-configs ([`DuckAiConfig`], [`ServerConfig`]),
/// instead of being hardcoded in provider/server modules.
#[derive(Debug, Parser, Clone)]
#[command(
    name = "xbridge",
    about = "OpenAI-compatible bridge for free AI chat providers (duck.ai, future: Kimi, ...)",
    version
)]
pub struct Config {
    /// HTTP listen address, e.g. `0.0.0.0:8788` or `:8788`
    #[arg(long = "listen", default_value = DEFAULT_LISTEN, env = "XBRIDGE_LISTEN")]
    pub listen: String,

    /// Optional API key clients must send as `Authorization: Bearer <key>`
    /// (not required for /healthz). Unset = no authentication.
    #[arg(long = "api-key", env = "XBRIDGE_API_KEY")]
    pub api_key: Option<String>,

    /// Optional duck.ai base URL override (mainly for tests/mocks)
    #[arg(long = "base-url", env = "DUCKAIBASE")]
    pub base_url: Option<String>,

    /// duck.ai frontend version header (`x-fe-version`)
    #[arg(long = "fe-version", env = "DUCKAI_FE_VERSION")]
    pub fe_version: Option<String>,

    /// User-Agent header sent to duck.ai
    #[arg(long = "user-agent", env = "DUCKAI_USER_AGENT")]
    pub user_agent: Option<String>,

    /// Model used when a request does not specify one
    #[arg(long = "default-model", default_value = DEFAULT_MODEL, env = "XBRIDGE_DEFAULT_MODEL")]
    pub default_model: String,

    /// Maximum upstream request size in bytes (duck.ai rejects ~20KB+)
    #[arg(long = "max-input-bytes", default_value_t = DEFAULT_MAX_INPUT_BYTES, env = "DUCKAI_MAX_INPUT_BYTES")]
    pub max_input_bytes: usize,

    /// Upstream HTTP timeout in seconds (covers the whole streaming response)
    #[arg(long = "request-timeout-secs", default_value_t = DEFAULT_REQUEST_TIMEOUT_SECS, env = "XBRIDGE_REQUEST_TIMEOUT_SECS")]
    pub request_timeout_secs: u64,

    /// RSA key size (bits) for the duck.ai durableStream envelope
    #[arg(long = "rsa-bits", default_value_t = DEFAULT_RSA_BITS, env = "DUCKAI_RSA_BITS")]
    pub rsa_bits: u32,

    /// Optional static X-Vqd-Hash-1 value
    #[arg(long = "vqd")]
    pub vqd: Option<String>,

    /// Optional path to a file containing X-Vqd-Hash-1
    #[arg(long = "vqd-file")]
    pub vqd_file: Option<PathBuf>,

    /// Remote browser / Lightpanda CDP address used for auto VQD capture
    /// (only used when no static VQD is configured), e.g. `192.168.18.18:9222`
    #[arg(long = "cdp", default_value = "127.0.0.1:9222", env = "XBRIDGE_CDP")]
    pub cdp: String,

    /// Log level: debug|info|warn|error (env RUST_LOG takes precedence if set)
    #[arg(long = "log-level", default_value = "info", env = "DUCKAI_LOG_LEVEL")]
    pub log_level: String,

    /// Disable the text tool-calling prompt injection entirely
    #[arg(long = "no-tool-injection", action = clap::ArgAction::SetTrue)]
    pub no_tool_injection: bool,

    /// Poll interval (ms) for browser/DOM providers
    #[arg(long = "browser-poll-interval-ms", default_value_t = DEFAULT_BROWSER_POLL_INTERVAL_MS, env = "XBRIDGE_BROWSER_POLL_INTERVAL_MS")]
    pub browser_poll_interval_ms: u64,

    /// Max time (seconds) to wait for a browser/DOM provider reply
    #[arg(long = "browser-response-timeout-secs", default_value_t = DEFAULT_BROWSER_RESPONSE_TIMEOUT_SECS, env = "XBRIDGE_BROWSER_RESPONSE_TIMEOUT_SECS")]
    pub browser_response_timeout_secs: u64,

    /// Max time (seconds) to wait for a provider web app to become ready
    #[arg(long = "browser-ready-timeout-secs", default_value_t = DEFAULT_BROWSER_READY_TIMEOUT_SECS, env = "XBRIDGE_BROWSER_READY_TIMEOUT_SECS")]
    pub browser_ready_timeout_secs: u64,
}

/// duck.ai-specific runtime configuration, derived from [`Config`].
#[derive(Debug, Clone)]
pub struct DuckAiConfig {
    pub base_url: String,
    pub fe_version: String,
    pub user_agent: String,
    pub max_input_bytes: usize,
    pub request_timeout: Duration,
    pub default_model: String,
    pub rsa_bits: u32,
}

impl Default for DuckAiConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_DUCKAI_BASE_URL.to_string(),
            fe_version: DEFAULT_FE_VERSION.to_string(),
            user_agent: DEFAULT_USER_AGENT.to_string(),
            max_input_bytes: DEFAULT_MAX_INPUT_BYTES,
            request_timeout: Duration::from_secs(DEFAULT_REQUEST_TIMEOUT_SECS),
            default_model: DEFAULT_MODEL.to_string(),
            rsa_bits: DEFAULT_RSA_BITS,
        }
    }
}

/// Browser/DOM-provider runtime configuration, derived from [`Config`].
/// `cdp_endpoint` is the same flag used for duck.ai VQD capture and can
/// point at a local/remote Chromium or a Lightpanda instance.
#[derive(Debug, Clone)]
pub struct BrowserConfig {
    pub cdp_endpoint: String,
    pub poll_interval_ms: u64,
    pub response_timeout_secs: u64,
    pub ready_timeout_secs: u64,
}

impl Default for BrowserConfig {
    fn default() -> Self {
        Self {
            cdp_endpoint: "127.0.0.1:9222".to_string(),
            poll_interval_ms: DEFAULT_BROWSER_POLL_INTERVAL_MS,
            response_timeout_secs: DEFAULT_BROWSER_RESPONSE_TIMEOUT_SECS,
            ready_timeout_secs: DEFAULT_BROWSER_READY_TIMEOUT_SECS,
        }
    }
}

/// OpenAI-server-layer runtime configuration, derived from [`Config`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub no_tool_injection: bool,
    pub api_key: Option<String>,
    pub default_model: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            no_tool_injection: false,
            api_key: None,
            default_model: DEFAULT_MODEL.to_string(),
        }
    }
}

impl Config {
    pub fn socket_addr(&self) -> Result<SocketAddr> {
        parse_listen(&self.listen)
    }

    pub fn validate(&self) -> Result<()> {
        self.socket_addr()?;
        if self.rsa_bits < 2048 {
            bail!("--rsa-bits must be at least 2048 (got {})", self.rsa_bits);
        }
        if self.request_timeout_secs == 0 {
            bail!("--request-timeout-secs must be greater than 0");
        }
        if self.max_input_bytes < 1024 {
            bail!(
                "--max-input-bytes must be at least 1024 (got {})",
                self.max_input_bytes
            );
        }
        if self.default_model.trim().is_empty() {
            bail!("--default-model must not be empty");
        }
        if self.browser_poll_interval_ms == 0 {
            bail!("--browser-poll-interval-ms must be greater than 0");
        }
        if self.browser_response_timeout_secs == 0 || self.browser_ready_timeout_secs == 0 {
            bail!("--browser-response-timeout-secs and --browser-ready-timeout-secs must be greater than 0");
        }
        match self.log_level.to_ascii_lowercase().as_str() {
            "debug" | "info" | "warn" | "warning" | "error" | "trace" | "off" => {}
            other => bail!("invalid --log-level '{other}' (expected debug|info|warn|error)"),
        }
        Ok(())
    }

    pub fn duckai_config(&self) -> DuckAiConfig {
        DuckAiConfig {
            base_url: self
                .base_url
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_DUCKAI_BASE_URL.to_string()),
            fe_version: self
                .fe_version
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_FE_VERSION.to_string()),
            user_agent: self
                .user_agent
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_USER_AGENT.to_string()),
            max_input_bytes: self.max_input_bytes,
            request_timeout: Duration::from_secs(self.request_timeout_secs),
            default_model: self.default_model.clone(),
            rsa_bits: self.rsa_bits,
        }
    }

    pub fn browser_config(&self) -> BrowserConfig {
        BrowserConfig {
            cdp_endpoint: self.cdp.clone(),
            poll_interval_ms: self.browser_poll_interval_ms,
            response_timeout_secs: self.browser_response_timeout_secs,
            ready_timeout_secs: self.browser_ready_timeout_secs,
        }
    }

    pub fn server_config(&self) -> ServerConfig {
        ServerConfig {
            no_tool_injection: self.no_tool_injection,
            api_key: self.api_key.clone().filter(|s| !s.trim().is_empty()),
            default_model: self.default_model.clone(),
        }
    }

    /// Resolve the static VQD hash, if any: flag > file > DUCKAIVQD env.
    pub fn static_vqd(&self) -> Result<Option<String>> {
        if let Some(v) = &self.vqd {
            let v = v.trim();
            if !v.is_empty() {
                return Ok(Some(v.to_string()));
            }
        }
        if let Some(path) = &self.vqd_file {
            let data = std::fs::read_to_string(path)
                .with_context(|| format!("failed to read vqd-file: {}", path.display()))?;
            let v = data.trim().to_string();
            if !v.is_empty() {
                return Ok(Some(v));
            }
        }
        if let Ok(v) = std::env::var("DUCKAIVQD") {
            let v = v.trim().to_string();
            if !v.is_empty() {
                return Ok(Some(v));
            }
        }
        Ok(None)
    }
}

pub fn parse_listen(s: &str) -> Result<SocketAddr> {
    // Go-style ":8788" means all interfaces.
    let normalized = match s.strip_prefix(':') {
        Some(port) => format!("0.0.0.0:{port}"),
        None => s.to_string(),
    };
    normalized
        .parse::<SocketAddr>()
        .with_context(|| format!("invalid listen address: {s}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_listen_variants() {
        assert_eq!(parse_listen(":8788").unwrap().port(), 8788);
        assert_eq!(parse_listen("127.0.0.1:18765").unwrap().port(), 18765);
        assert_eq!(
            parse_listen("0.0.0.0:9000").unwrap().to_string(),
            "0.0.0.0:9000"
        );
        assert!(parse_listen("not-an-addr").is_err());
    }

    #[test]
    fn defaults_are_sane_and_dynamic_overrides_apply() {
        let cfg = Config::try_parse_from(["xbridge"]).unwrap();
        cfg.validate().unwrap();
        let duck = cfg.duckai_config();
        assert_eq!(duck.base_url, DEFAULT_DUCKAI_BASE_URL);
        assert_eq!(duck.fe_version, DEFAULT_FE_VERSION);
        assert_eq!(duck.max_input_bytes, DEFAULT_MAX_INPUT_BYTES);
        assert_eq!(duck.request_timeout, Duration::from_secs(120));
        assert_eq!(duck.rsa_bits, 2048);
        assert_eq!(cfg.server_config().default_model, DEFAULT_MODEL);

        let cfg = Config::try_parse_from([
            "xbridge",
            "--fe-version",
            "serp_custom",
            "--max-input-bytes",
            "9000",
            "--rsa-bits",
            "3072",
            "--api-key",
            "secret",
            "--default-model",
            "gpt-5.4-mini",
        ])
        .unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.duckai_config().fe_version, "serp_custom");
        assert_eq!(cfg.duckai_config().max_input_bytes, 9000);
        assert_eq!(cfg.duckai_config().rsa_bits, 3072);
        assert_eq!(cfg.server_config().api_key.as_deref(), Some("secret"));
        assert_eq!(cfg.server_config().default_model, "gpt-5.4-mini");
    }

    #[test]
    fn validate_rejects_bad_values() {
        let mut cfg = Config::try_parse_from(["xbridge"]).unwrap();
        cfg.rsa_bits = 512;
        assert!(cfg.validate().is_err());
        cfg.rsa_bits = 2048;
        cfg.log_level = "loud".to_string();
        assert!(cfg.validate().is_err());
        cfg.log_level = "info".to_string();
        cfg.max_input_bytes = 10;
        assert!(cfg.validate().is_err());
    }
}
