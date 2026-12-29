//! Shared HTTP client construction.
//!
//! Every outbound request goes through these helpers so timeouts, the user
//! agent and `--offline` are enforced consistently. Proxies are honoured via
//! the standard `HTTPS_PROXY` / `HTTP_PROXY` / `NO_PROXY` variables and TLS
//! uses the operating system trust store, so corporate CAs work.

use std::time::Duration;

use anyhow::{bail, Result};

const USER_AGENT: &str = concat!("calibrate/", env!("CARGO_PKG_VERSION"));

/// Fail fast when the user asked for no network access.
pub fn ensure_online(what: &str) -> Result<()> {
    if crate::config::get().offline {
        bail!("{what} requires network access, but --offline is set");
    }
    Ok(())
}

/// Client with the given timeout, or else the configured one.
pub fn client(timeout: Option<Duration>) -> Result<reqwest::Client> {
    let timeout = timeout.unwrap_or(crate::config::get().http_timeout);
    Ok(reqwest::Client::builder()
        .timeout(timeout)
        .connect_timeout(timeout.min(Duration::from_secs(5)))
        .user_agent(USER_AGENT)
        .build()?)
}

/// Client for a load test: a new connection for every request, as separate users
/// would have, and no proxy on the way to a server on this machine. Connections are
/// never reused because some servers (llama.cpp) close them after a reply without
/// saying so, which would look like a failed request.
pub fn load_client(timeout: Duration, local: bool) -> Result<reqwest::Client> {
    let builder = reqwest::Client::builder()
        .timeout(timeout)
        .connect_timeout(timeout.min(Duration::from_secs(10)))
        .user_agent(USER_AGENT)
        .pool_max_idle_per_host(0)
        .http1_only();
    let builder = if local { builder.no_proxy() } else { builder };
    Ok(builder.build()?)
}
