// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

//! Fail-closed Strict Pure-PQ mTLS 1.3 HTTP listener (`:36900`) for Hanzo Engine.
//!
//! Security & transport invariants:
//! - Strict TLS 1.3 ONLY (`ProtocolVersion::TLSv1_3`; TLS 1.2 and below rejected).
//! - Key exchange restricted exclusively to `aws_lc_rs::kx_group::MLKEM1024`
//!   (`NamedGroup::MLKEM1024`; classical `X25519`/`P-256` and hybrid `X25519MLKEM768` rejected).
//! - Server and mTLS client authentication restricted exclusively to FIPS 204
//!   `ML-DSA-65` / `ML-DSA-87` certificates and keys (classical RSA/ECDSA/Ed25519 rejected).
//! - In-memory TLS 1.3 session resumption bounded to 64 sessions (`ServerSessionMemoryCache::new(64)`
//!   on the server; `Resumption::in_memory_sessions(64)` on the client).
//! - Loopback binds (`127.0.0.1`, `::1`, `localhost`) remain plain HTTP by default for local
//!   single-box benchmarks and `hanzo-gate` dev runs unless `--pq-tls`, `--tls-{cert,key,ca}`,
//!   or `HANZO_ENGINE_PQ_TLS=true` is explicitly specified.
//! - Non-loopback binds automatically enable Pure-PQ mTLS 1.3 whenever the canonical bundle
//!   `/etc/hanzo/pq-zap-tls/{tls.crt,tls.key,ca.crt}` (or env/CLI override) is mounted.

use axum::serve::Listener;
use axum::Router;
use rustls::client::Resumption;
use rustls::crypto::CryptoProvider;
use rustls::server::{ServerSessionMemoryCache, WebPkiClientVerifier};
use rustls::{
    ClientConfig, NamedGroup, ProtocolVersion, RootCertStore, ServerConfig, ServerConnection,
    SignatureScheme,
};
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, Semaphore};
use tokio::task::JoinHandle;
use tokio_rustls::server::TlsStream;
use tracing::warn;

pub use crate::zap_server::{build_pure_pq_crypto_provider, mlkem1024_provider, PurePqTlsConfig};
pub use tokio_rustls::{TlsAcceptor, TlsConnector};

/// Canonical directory containing Pure-PQ mTLS 1.3 certificates (`tls.crt`, `tls.key`, `ca.crt`).
pub const CANONICAL_PQ_TLS_DIR: &str = "/etc/hanzo/pq-zap-tls";

/// Bounded in-memory TLS 1.3 session resumption capacity.
pub const SESSION_CACHE_CAPACITY: usize = 64;

/// Maximum time allowed for a peer to complete the Pure-PQ TLS 1.3 handshake.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum concurrent in-flight TLS handshakes before backpressure drops new TCP sockets.
const MAX_IN_FLIGHT_HANDSHAKES: usize = 256;

/// Bounded queue of completed Pure-PQ TLS streams waiting for `axum::serve`.
const READY_QUEUE_CAPACITY: usize = 256;

/// CLI / config overrides for the engine HTTP Pure-PQ mTLS 1.3 listener.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PqTlsCliOptions {
    /// Explicitly require Pure-PQ mTLS 1.3 (`--pq-tls`).
    pub pq_tls: bool,
    /// Explicit server certificate PEM path (`--tls-cert`).
    pub tls_cert: Option<PathBuf>,
    /// Explicit server private key PEM path (`--tls-key`).
    pub tls_key: Option<PathBuf>,
    /// Explicit client CA bundle PEM path (`--tls-ca`).
    pub tls_ca: Option<PathBuf>,
}

impl PqTlsCliOptions {
    /// Returns `true` when any explicit `--tls-{cert,key,ca}` override was provided.
    pub fn has_explicit_paths(&self) -> bool {
        self.tls_cert.is_some() || self.tls_key.is_some() || self.tls_ca.is_some()
    }
}

/// Resolved Pure-PQ mTLS 1.3 configuration for the engine HTTP listener.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnginePqTlsConfig {
    pub tls: PurePqTlsConfig,
    /// `true` when explicitly forced via `--pq-tls`, `--tls-{cert,key,ca}`, or
    /// `HANZO_ENGINE_PQ_TLS=true`.
    pub explicit: bool,
}

/// Returns `true` when `host` is a loopback bind address (`127.0.0.1`, `::1`, `localhost`,
/// or any loopback IP) so single-box benchmarks / `hanzo-gate` dev runs stay plain HTTP
/// unless Pure-PQ TLS is explicitly enabled.
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().trim_start_matches('[').trim_end_matches(']');
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

fn env_non_empty(env: &HashMap<String, String>, key: &str) -> Option<String> {
    env.get(key)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn parse_env_bool(env: &HashMap<String, String>, key: &str) -> Result<Option<bool>, String> {
    let Some(raw) = env_non_empty(env, key) else {
        return Ok(None);
    };
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(Some(true)),
        "0" | "false" | "no" | "off" | "none" => Ok(Some(false)),
        _ => Err(format!(
            "engine-pq-tls: invalid boolean value for {key}: {raw:?}"
        )),
    }
}

fn default_search_dirs(env: &HashMap<String, String>, home: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = env_non_empty(env, "HANZO_PQ_TLS_DIR") {
        dirs.push(PathBuf::from(d));
    }
    if let Some(d) = env_non_empty(env, "ZAP_TLS_DIR") {
        dirs.push(PathBuf::from(d));
    }
    dirs.push(PathBuf::from(CANONICAL_PQ_TLS_DIR));
    if let Some(h) = home {
        dirs.push(h.join("local-prod").join("pq-zap-tls"));
    }
    dirs.push(PathBuf::from("/etc/hanzo/pq-tls"));
    dirs
}

fn find_first_existing(dirs: &[PathBuf], names: &[&str]) -> Option<PathBuf> {
    dirs.iter()
        .find_map(|dir| names.iter().map(|n| dir.join(n)).find(|p| p.is_file()))
}

enum BundleDiscovery {
    Complete(PurePqTlsConfig),
    Partial(String),
    Absent,
}

fn discover_pq_tls_bundle(
    cli: &PqTlsCliOptions,
    env: &HashMap<String, String>,
    search_dirs: &[PathBuf],
) -> BundleDiscovery {
    let first_env = |keys: &[&str]| -> Option<PathBuf> {
        keys.iter()
            .find_map(|k| env_non_empty(env, k))
            .map(PathBuf::from)
    };

    let cert_path = cli
        .tls_cert
        .clone()
        .or_else(|| {
            first_env(&[
                "HANZO_ENGINE_TLS_CERT",
                "HANZO_ZAP_TLS_CERT",
                "ZAP_TLS_CERT",
                "HANZO_PQ_TLS_CERT",
            ])
        })
        .or_else(|| find_first_existing(search_dirs, &["tls.crt", "server.crt", "cert.pem"]));

    let key_path = cli
        .tls_key
        .clone()
        .or_else(|| {
            first_env(&[
                "HANZO_ENGINE_TLS_KEY",
                "HANZO_ZAP_TLS_KEY",
                "ZAP_TLS_KEY",
                "HANZO_PQ_TLS_KEY",
            ])
        })
        .or_else(|| find_first_existing(search_dirs, &["tls.key", "server.key", "key.pem"]));

    let ca_path = cli
        .tls_ca
        .clone()
        .or_else(|| {
            first_env(&[
                "HANZO_ENGINE_TLS_CA",
                "HANZO_ZAP_TLS_CA",
                "ZAP_TLS_CA",
                "HANZO_PQ_TLS_CA",
            ])
        })
        .or_else(|| find_first_existing(search_dirs, &["ca.crt", "ca.pem"]));

    let cert_ok = cert_path.as_ref().is_some_and(|p| p.is_file());
    let key_ok = key_path.as_ref().is_some_and(|p| p.is_file());
    let ca_ok = ca_path.as_ref().is_some_and(|p| p.is_file());

    if cert_ok && key_ok && ca_ok {
        return BundleDiscovery::Complete(PurePqTlsConfig {
            require_client_cert: true,
            cert_path,
            key_path,
            ca_path,
            ..Default::default()
        });
    }

    // If a server cert or key is mounted on disk without the full mTLS triple,
    // fail closed rather than silently downgrading a broken production mount to HTTP.
    if cert_ok || key_ok {
        let mut missing = Vec::new();
        if !cert_ok {
            missing.push("tls.crt");
        }
        if !key_ok {
            missing.push("tls.key");
        }
        if !ca_ok {
            missing.push("ca.crt");
        }
        return BundleDiscovery::Partial(format!(
            "engine-pq-tls: incomplete Pure-PQ mTLS bundle (missing {}); refusing plaintext fallback",
            missing.join(", ")
        ));
    }

    BundleDiscovery::Absent
}

impl EnginePqTlsConfig {
    /// Resolves Pure-PQ mTLS 1.3 configuration from bind host, CLI flags, process environment,
    /// and canonical `/etc/hanzo/pq-zap-tls` certificate discovery.
    pub fn from_cli_and_env(host: &str, cli: &PqTlsCliOptions) -> Result<Option<Self>, String> {
        let env: HashMap<String, String> = std::env::vars().collect();
        let home = dirs::home_dir();
        Self::resolve(host, cli, &env, home.as_deref())
    }

    /// Deterministic resolver using an explicit environment map and home directory.
    pub fn resolve(
        host: &str,
        cli: &PqTlsCliOptions,
        env: &HashMap<String, String>,
        home: Option<&Path>,
    ) -> Result<Option<Self>, String> {
        let dirs = default_search_dirs(env, home);
        Self::resolve_with_dirs(host, cli, env, &dirs)
    }

    /// Deterministic resolver with explicit certificate search directories (for isolated testing).
    ///
    /// Rules:
    /// - `--pq-tls`, `--tls-{cert,key,ca}`, or `HANZO_ENGINE_PQ_TLS=true` forces Pure-PQ mTLS 1.3
    ///   (including on loopback) and fails closed if certs are missing.
    /// - `HANZO_ENGINE_PQ_TLS=false` disables auto-discovery when no CLI flag overrides it.
    /// - Loopback hosts (`127.0.0.1`, `::1`, `localhost`) stay plain HTTP when not explicitly enabled.
    /// - Non-loopback hosts auto-enable Pure-PQ mTLS 1.3 when a complete bundle exists in the
    ///   search directories or env overrides, and fail closed on partial server mounts.
    pub fn resolve_with_dirs(
        host: &str,
        cli: &PqTlsCliOptions,
        env: &HashMap<String, String>,
        search_dirs: &[PathBuf],
    ) -> Result<Option<Self>, String> {
        let env_flag = parse_env_bool(env, "HANZO_ENGINE_PQ_TLS")?;
        let explicit_on = cli.pq_tls || cli.has_explicit_paths() || env_flag == Some(true);
        let explicit_off = !cli.pq_tls && !cli.has_explicit_paths() && env_flag == Some(false);

        if explicit_off {
            return Ok(None);
        }

        if !explicit_on && is_loopback_host(host) {
            return Ok(None);
        }

        match discover_pq_tls_bundle(cli, env, search_dirs) {
            BundleDiscovery::Complete(tls) => Ok(Some(Self {
                tls,
                explicit: explicit_on,
            })),
            BundleDiscovery::Partial(reason) => Err(reason),
            BundleDiscovery::Absent if explicit_on => Err(format!(
                "engine-pq-tls: Pure-PQ mTLS 1.3 certificates are required \
                 (pass --tls-cert/--tls-key/--tls-ca, set HANZO_ZAP_TLS_{{CERT,KEY,CA}} or \
                 HANZO_PQ_TLS_DIR, or mount {CANONICAL_PQ_TLS_DIR}/{{tls.crt,tls.key,ca.crt}}); \
                 plaintext fallback is forbidden"
            )),
            BundleDiscovery::Absent => Ok(None),
        }
    }
}

/// Validates that `provider` enforces Pure-PQ TLS 1.3 (`ML-KEM-1024` key exchange exclusively,
/// FIPS 204 `ML-DSA-65`/`ML-DSA-87` signature verification exclusively, and TLS 1.3 cipher suites
/// exclusively).
pub fn validate_pure_pq_provider(provider: &CryptoProvider) -> Result<(), String> {
    if provider.kx_groups.len() != 1 || provider.kx_groups[0].name() != NamedGroup::MLKEM1024 {
        return Err(
            "engine-pq-tls: provider must offer ML-KEM-1024 exclusively (classical/hybrid curves forbidden)"
                .into(),
        );
    }
    let sig_mapping = provider.signature_verification_algorithms.mapping;
    if sig_mapping.is_empty()
        || !sig_mapping
            .iter()
            .all(|(s, _)| matches!(*s, SignatureScheme::ML_DSA_65 | SignatureScheme::ML_DSA_87))
    {
        return Err(
            "engine-pq-tls: provider must restrict signature verification strictly to ML-DSA-65/87"
                .into(),
        );
    }
    if provider.cipher_suites.is_empty()
        || !provider.cipher_suites.iter().all(|cs| cs.tls13().is_some())
    {
        return Err("engine-pq-tls: provider must offer TLS 1.3 cipher suites exclusively".into());
    }
    Ok(())
}

fn load_pem_bytes(
    inline: &Option<String>,
    path: &Option<PathBuf>,
    label: &str,
) -> Result<Vec<u8>, String> {
    if let Some(pem) = inline {
        if !pem.trim().is_empty() {
            return Ok(pem.as_bytes().to_vec());
        }
    }
    let Some(p) = path else {
        return Err(format!("engine-pq-tls: missing {label}"));
    };
    std::fs::read(p).map_err(|e| format!("engine-pq-tls: read {label} {}: {e}", p.display()))
}

fn parse_certs_from_pem(
    pem_bytes: &[u8],
    label: &str,
) -> Result<Vec<CertificateDer<'static>>, String> {
    let mut out = Vec::new();
    for item in CertificateDer::pem_slice_iter(pem_bytes) {
        let cert = item.map_err(|e| format!("engine-pq-tls: parse {label} cert: {e}"))?;
        out.push(cert);
    }
    if out.is_empty() {
        return Err(format!("engine-pq-tls: no certificates found in {label}"));
    }
    Ok(out)
}

fn parse_key_from_pem(pem_bytes: &[u8], label: &str) -> Result<PrivateKeyDer<'static>, String> {
    PrivateKeyDer::from_pem_slice(pem_bytes)
        .map_err(|e| format!("engine-pq-tls: parse {label} private key: {e}"))
}

fn verify_local_key_is_mldsa(
    provider: &CryptoProvider,
    key: &PrivateKeyDer<'_>,
) -> Result<(), String> {
    let signing = provider
        .key_provider
        .load_private_key(key.clone_key())
        .map_err(|e| format!("engine-pq-tls: load private key: {e}"))?;
    let pq_schemes = [SignatureScheme::ML_DSA_65, SignatureScheme::ML_DSA_87];
    if signing.choose_scheme(&pq_schemes).is_none() {
        return Err(
            "engine-pq-tls: requires a FIPS 204 ML-DSA-65/87 private key (classical keys are forbidden)"
                .into(),
        );
    }
    Ok(())
}

/// Builds a fail-closed Pure-PQ mTLS 1.3 `ServerConfig` for the engine HTTP listener:
/// - `ML-KEM-1024` key exchange ONLY
/// - FIPS 204 `ML-DSA-65`/`ML-DSA-87` server key & mandatory mTLS client certs ONLY
/// - TLS 1.3 ONLY with 64-entry in-memory session storage (`ServerSessionMemoryCache::new(64)`)
/// - `http/1.1` ALPN matching `axum::serve`
pub fn build_http_server_config(cfg: &PurePqTlsConfig) -> Result<ServerConfig, String> {
    let provider = build_pure_pq_crypto_provider();
    validate_pure_pq_provider(&provider)?;

    if !cfg.require_client_cert {
        return Err(
            "engine-pq-tls: Pure-PQ mTLS requires client certificate verification (fail-closed)"
                .into(),
        );
    }

    let cert_bytes = load_pem_bytes(&cfg.cert_pem, &cfg.cert_path, "server certificate")?;
    let key_bytes = load_pem_bytes(&cfg.key_pem, &cfg.key_path, "server private key")?;
    let ca_bytes = load_pem_bytes(&cfg.ca_pem, &cfg.ca_path, "client CA bundle")?;

    let certs = parse_certs_from_pem(&cert_bytes, "server")?;
    let key = parse_key_from_pem(&key_bytes, "server")?;
    verify_local_key_is_mldsa(&provider, &key)?;

    let ca_certs = parse_certs_from_pem(&ca_bytes, "CA")?;
    let mut roots = RootCertStore::empty();
    for c in ca_certs {
        roots
            .add(c)
            .map_err(|e| format!("engine-pq-tls: add CA cert: {e}"))?;
    }

    let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider.clone())
        .build()
        .map_err(|e| format!("engine-pq-tls: build client verifier: {e}"))?;

    let mut server_cfg = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("engine-pq-tls: TLS 1.3 config failed: {e}"))?
        .with_client_cert_verifier(verifier)
        .with_single_cert(certs, key)
        .map_err(|e| format!("engine-pq-tls: server cert/key rejected: {e}"))?;

    server_cfg.session_storage = ServerSessionMemoryCache::new(SESSION_CACHE_CAPACITY);
    server_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];

    Ok(server_cfg)
}

/// Builds a fail-closed Pure-PQ mTLS 1.3 `TlsAcceptor` for the engine HTTP listener.
pub fn build_http_acceptor(cfg: &PurePqTlsConfig) -> Result<TlsAcceptor, String> {
    let server_cfg = build_http_server_config(cfg)?;
    Ok(TlsAcceptor::from(Arc::new(server_cfg)))
}

/// Builds a fail-closed Pure-PQ mTLS 1.3 `ClientConfig` (`ML-KEM-1024` + `ML-DSA-65/87`,
/// `Resumption::in_memory_sessions(64)`, `http/1.1` ALPN).
pub fn build_http_client_config(cfg: &PurePqTlsConfig) -> Result<ClientConfig, String> {
    let provider = build_pure_pq_crypto_provider();
    validate_pure_pq_provider(&provider)?;

    let ca_bytes = load_pem_bytes(&cfg.ca_pem, &cfg.ca_path, "CA bundle")?;
    let ca_certs = parse_certs_from_pem(&ca_bytes, "CA")?;
    let mut roots = RootCertStore::empty();
    for c in ca_certs {
        roots
            .add(c)
            .map_err(|e| format!("engine-pq-tls client: add CA cert: {e}"))?;
    }

    let builder = ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("engine-pq-tls client: TLS 1.3 config failed: {e}"))?
        .with_root_certificates(roots);

    let mut client_cfg = if cfg.cert_pem.is_some() || cfg.cert_path.is_some() {
        let cert_bytes = load_pem_bytes(&cfg.cert_pem, &cfg.cert_path, "client certificate")?;
        let key_bytes = load_pem_bytes(&cfg.key_pem, &cfg.key_path, "client private key")?;
        let certs = parse_certs_from_pem(&cert_bytes, "client")?;
        let key = parse_key_from_pem(&key_bytes, "client")?;
        verify_local_key_is_mldsa(&provider, &key)?;
        builder
            .with_client_auth_cert(certs, key)
            .map_err(|e| format!("engine-pq-tls client: client cert/key rejected: {e}"))?
    } else {
        builder.with_no_client_auth()
    };

    client_cfg.resumption = Resumption::in_memory_sessions(SESSION_CACHE_CAPACITY);
    client_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];

    Ok(client_cfg)
}

/// Builds a fail-closed Pure-PQ mTLS 1.3 `TlsConnector` for HTTPS clients.
pub fn build_http_client_connector(cfg: &PurePqTlsConfig) -> Result<TlsConnector, String> {
    let client_cfg = build_http_client_config(cfg)?;
    Ok(TlsConnector::from(Arc::new(client_cfg)))
}

/// Post-handshake defense-in-depth verification for accepted Pure-PQ mTLS 1.3 HTTP connections.
pub fn verify_accepted_http_pure_pq_tls(conn: &ServerConnection) -> Result<(), String> {
    if conn.protocol_version() != Some(ProtocolVersion::TLSv1_3) {
        return Err("engine-pq-tls: peer did not negotiate TLS 1.3".into());
    }
    let kx = conn
        .negotiated_key_exchange_group()
        .map(|g| g.name())
        .ok_or_else(|| "engine-pq-tls: missing negotiated key exchange group".to_string())?;
    if kx != NamedGroup::MLKEM1024 {
        return Err(format!(
            "engine-pq-tls: forbidden key exchange group {kx:?} (only ML-KEM-1024 permitted)"
        ));
    }
    if let Some(alpn) = conn.alpn_protocol() {
        if alpn != b"http/1.1" {
            return Err(format!(
                "engine-pq-tls: unsupported ALPN {:?} (expected http/1.1)",
                String::from_utf8_lossy(alpn)
            ));
        }
    }
    if conn.peer_certificates().is_none_or(|c| c.is_empty()) {
        return Err("engine-pq-tls: missing verified mTLS client certificate".into());
    }
    Ok(())
}

fn is_transient_accept_error(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::ConnectionRefused
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
    )
}

/// `axum::serve::Listener` wrapping a `TcpListener` with concurrent, bounded, fail-closed
/// Pure-PQ mTLS 1.3 handshakes (`ML-KEM-1024` + `ML-DSA-65/87`).
pub struct PurePqTlsListener {
    local_addr: SocketAddr,
    ready_rx: mpsc::Receiver<(TlsStream<TcpStream>, SocketAddr)>,
    accept_task: JoinHandle<()>,
}

impl fmt::Debug for PurePqTlsListener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PurePqTlsListener")
            .field("local_addr", &self.local_addr)
            .finish_non_exhaustive()
    }
}

impl PurePqTlsListener {
    /// Spawns a bounded concurrent TLS handshake loop over `listener` and returns an
    /// `axum::serve::Listener`. Dropping the listener aborts the accept task and releases
    /// the underlying TCP socket cleanly.
    pub fn new(listener: TcpListener, acceptor: TlsAcceptor) -> io::Result<Self> {
        let local_addr = listener.local_addr()?;
        let (ready_tx, ready_rx) = mpsc::channel(READY_QUEUE_CAPACITY);
        let handshake_permits = Arc::new(Semaphore::new(MAX_IN_FLIGHT_HANDSHAKES));

        let accept_task = tokio::spawn(async move {
            loop {
                let (tcp, peer) = match listener.accept().await {
                    Ok(pair) => pair,
                    Err(e) => {
                        if !is_transient_accept_error(&e) {
                            warn!("engine-pq-tls: accept error: {e}");
                            tokio::time::sleep(Duration::from_millis(100)).await;
                        }
                        continue;
                    }
                };
                let _ = tcp.set_nodelay(true);
                let Ok(permit) = handshake_permits.clone().try_acquire_owned() else {
                    warn!("engine-pq-tls: handshake queue saturated; dropping {peer}");
                    drop(tcp);
                    continue;
                };
                let acceptor = acceptor.clone();
                let tx = ready_tx.clone();
                tokio::spawn(async move {
                    let _permit = permit;
                    let tls =
                        match tokio::time::timeout(HANDSHAKE_TIMEOUT, acceptor.accept(tcp)).await {
                            Ok(Ok(stream)) => stream,
                            Ok(Err(e)) => {
                                warn!("engine-pq-tls: handshake rejected from {peer}: {e}");
                                return;
                            }
                            Err(_) => {
                                warn!("engine-pq-tls: handshake timed out from {peer}");
                                return;
                            }
                        };
                    if let Err(e) = verify_accepted_http_pure_pq_tls(tls.get_ref().1) {
                        warn!("engine-pq-tls: post-handshake violation from {peer}: {e}");
                        return;
                    }
                    let _ = tx.send((tls, peer)).await;
                });
            }
        });

        Ok(Self {
            local_addr,
            ready_rx,
            accept_task,
        })
    }
}

impl Drop for PurePqTlsListener {
    fn drop(&mut self) {
        self.accept_task.abort();
    }
}

impl Listener for PurePqTlsListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.ready_rx.recv().await {
            Some(pair) => pair,
            None => std::future::pending().await,
        }
    }

    #[inline]
    fn local_addr(&self) -> io::Result<Self::Addr> {
        Ok(self.local_addr)
    }
}

/// Serves an Axum `Router` over `listener`, enforcing Pure-PQ mTLS 1.3 when `acceptor` is
/// `Some` and serving plain HTTP when `acceptor` is `None`.
pub async fn serve_with_optional_pq_tls<F>(
    listener: TcpListener,
    app: Router,
    acceptor: Option<TlsAcceptor>,
    shutdown: F,
) -> io::Result<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    match acceptor {
        Some(acceptor) => {
            let tls_listener = PurePqTlsListener::new(listener, acceptor)?;
            axum::serve(tls_listener, app)
                .with_graceful_shutdown(shutdown)
                .await
        }
        None => {
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown)
                .await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;
    use axum::Json;
    use base64::engine::general_purpose::STANDARD as B64;
    use base64::Engine as _;
    use ml_dsa::{MlDsa65, Seed, SigningKey};
    use rustls_pki_types::ServerName;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::oneshot;

    // ── Ephemeral Pure-PQ ML-DSA-65 X.509 PKI Generator (Pure Rust) ───────────

    fn der_len(len: usize) -> Vec<u8> {
        if len < 0x80 {
            vec![len as u8]
        } else if len <= 0xFF {
            vec![0x81, len as u8]
        } else if len <= 0xFFFF {
            vec![0x82, (len >> 8) as u8, (len & 0xFF) as u8]
        } else {
            vec![
                0x83,
                ((len >> 16) & 0xFF) as u8,
                ((len >> 8) & 0xFF) as u8,
                (len & 0xFF) as u8,
            ]
        }
    }

    fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + 4 + content.len());
        out.push(tag);
        out.extend_from_slice(&der_len(content.len()));
        out.extend_from_slice(content);
        out
    }

    fn der_seq(parts: &[Vec<u8>]) -> Vec<u8> {
        let mut inner = Vec::new();
        for p in parts {
            inner.extend_from_slice(p);
        }
        der_tlv(0x30, &inner)
    }

    fn der_set(parts: &[Vec<u8>]) -> Vec<u8> {
        let mut inner = Vec::new();
        for p in parts {
            inner.extend_from_slice(p);
        }
        der_tlv(0x31, &inner)
    }

    fn der_int(v: u64) -> Vec<u8> {
        let bytes = v.to_be_bytes();
        let mut start = 0;
        while start < 7 && bytes[start] == 0 {
            start += 1;
        }
        let mut slice = bytes[start..].to_vec();
        if slice[0] & 0x80 != 0 {
            slice.insert(0, 0);
        }
        der_tlv(0x02, &slice)
    }

    fn der_bit_string(bytes: &[u8]) -> Vec<u8> {
        let mut content = Vec::with_capacity(1 + bytes.len());
        content.push(0);
        content.extend_from_slice(bytes);
        der_tlv(0x03, &content)
    }

    /// OID 2.16.840.1.101.3.4.3.18 (`id-ml-dsa-65`).
    fn der_mldsa65_alg_id() -> Vec<u8> {
        let oid = der_tlv(
            0x06,
            &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x12],
        );
        der_seq(&[oid])
    }

    fn der_cn_name(cn: &str) -> Vec<u8> {
        let oid_cn = der_tlv(0x06, &[0x55, 0x04, 0x03]);
        let val = der_tlv(0x0C, cn.as_bytes());
        der_seq(&[der_set(&[der_seq(&[oid_cn, val])])])
    }

    fn der_validity() -> Vec<u8> {
        let nb = der_tlv(0x17, b"250101000000Z");
        let na = der_tlv(0x17, b"350101000000Z");
        der_seq(&[nb, na])
    }

    fn der_ext(oid_bytes: &[u8], critical: bool, ext_val: &[u8]) -> Vec<u8> {
        let mut parts = vec![der_tlv(0x06, oid_bytes)];
        if critical {
            parts.push(der_tlv(0x01, &[0xFF]));
        }
        parts.push(der_tlv(0x04, ext_val));
        der_seq(&parts)
    }

    fn pem_encode(label: &str, der: &[u8]) -> String {
        let b64 = B64.encode(der);
        let mut out = format!("-----BEGIN {label}-----\n");
        for chunk in b64.as_bytes().chunks(64) {
            out.push_str(std::str::from_utf8(chunk).unwrap());
            out.push('\n');
        }
        out.push_str(&format!("-----END {label}-----\n"));
        out
    }

    fn mldsa65_pkcs8_pem(seed: &[u8; 32]) -> String {
        let seed_choice = der_tlv(0x80, seed);
        let pkcs8 = der_seq(&[
            der_int(0),
            der_mldsa65_alg_id(),
            der_tlv(0x04, &seed_choice),
        ]);
        pem_encode("PRIVATE KEY", &pkcs8)
    }

    fn mldsa65_x509_pem(
        serial: u64,
        issuer_cn: &str,
        subject_cn: &str,
        subject_pub_raw: &[u8],
        signer_seed: &[u8; 32],
        is_ca: bool,
        san_dns: &[&str],
    ) -> String {
        let spki = der_seq(&[der_mldsa65_alg_id(), der_bit_string(subject_pub_raw)]);

        let mut exts = Vec::new();
        if is_ca {
            let bc = der_seq(&[der_tlv(0x01, &[0xFF])]);
            exts.push(der_ext(&[0x55, 0x1D, 0x13], true, &bc));
            let ku = der_tlv(0x03, &[0x01, 0x06]);
            exts.push(der_ext(&[0x55, 0x1D, 0x0F], true, &ku));
        } else {
            let bc = der_seq(&[]);
            exts.push(der_ext(&[0x55, 0x1D, 0x13], true, &bc));
            let ku = der_tlv(0x03, &[0x07, 0x80]);
            exts.push(der_ext(&[0x55, 0x1D, 0x0F], true, &ku));
            let eku = der_seq(&[
                der_tlv(0x06, &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01]),
                der_tlv(0x06, &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x02]),
            ]);
            exts.push(der_ext(&[0x55, 0x1D, 0x25], false, &eku));
            if !san_dns.is_empty() {
                let mut names = Vec::new();
                for dns in san_dns {
                    names.push(der_tlv(0x82, dns.as_bytes()));
                }
                names.push(der_tlv(0x87, &[127, 0, 0, 1]));
                let san = der_seq(&names);
                exts.push(der_ext(&[0x55, 0x1D, 0x11], false, &san));
            }
        }

        let tbs = der_seq(&[
            der_tlv(0xA0, &der_int(2)),
            der_int(serial),
            der_mldsa65_alg_id(),
            der_cn_name(issuer_cn),
            der_validity(),
            der_cn_name(subject_cn),
            spki,
            der_tlv(0xA3, &der_seq(&exts)),
        ]);

        let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from(*signer_seed));
        let sig = sk.expanded_key().sign_deterministic(&tbs, &[]).unwrap();
        let cert_der = der_seq(&[
            tbs,
            der_mldsa65_alg_id(),
            der_bit_string(sig.encode().as_slice()),
        ]);
        pem_encode("CERTIFICATE", &cert_der)
    }

    struct EphemeralPki {
        ca_cert_pem: String,
        server_cert_pem: String,
        server_key_pem: String,
        client_cert_pem: String,
        client_key_pem: String,
    }

    fn generate_ephemeral_pki(tag: &str) -> EphemeralPki {
        let ca_seed: [u8; 32] =
            Sha256::digest(format!("test-engine-http-pq-ca-{tag}").as_bytes()).into();
        let srv_seed: [u8; 32] =
            Sha256::digest(format!("test-engine-http-pq-srv-{tag}").as_bytes()).into();
        let cli_seed: [u8; 32] =
            Sha256::digest(format!("test-engine-http-pq-cli-{tag}").as_bytes()).into();
        let ca_cn = format!("hanzo-engine-http-ca-{tag}");

        let ca_pub = SigningKey::<MlDsa65>::from_seed(&Seed::from(ca_seed))
            .expanded_key()
            .verifying_key()
            .encode()
            .as_slice()
            .to_vec();
        let srv_pub = SigningKey::<MlDsa65>::from_seed(&Seed::from(srv_seed))
            .expanded_key()
            .verifying_key()
            .encode()
            .as_slice()
            .to_vec();
        let cli_pub = SigningKey::<MlDsa65>::from_seed(&Seed::from(cli_seed))
            .expanded_key()
            .verifying_key()
            .encode()
            .as_slice()
            .to_vec();

        EphemeralPki {
            ca_cert_pem: mldsa65_x509_pem(1, &ca_cn, &ca_cn, &ca_pub, &ca_seed, true, &[]),
            server_cert_pem: mldsa65_x509_pem(
                2,
                &ca_cn,
                "localhost",
                &srv_pub,
                &ca_seed,
                false,
                &["localhost", "engine.zt", "dgx.zt", "evo.zt"],
            ),
            server_key_pem: mldsa65_pkcs8_pem(&srv_seed),
            client_cert_pem: mldsa65_x509_pem(
                3,
                &ca_cn,
                "cloud-client",
                &cli_pub,
                &ca_seed,
                false,
                &["cloud-client", "localhost"],
            ),
            client_key_pem: mldsa65_pkcs8_pem(&cli_seed),
        }
    }

    fn load_ca_store(ca_pem: &str) -> RootCertStore {
        let mut roots = RootCertStore::empty();
        for item in CertificateDer::pem_slice_iter(ca_pem.as_bytes()) {
            roots.add(item.unwrap()).unwrap();
        }
        roots
    }

    fn load_cert_key(
        cert_pem: &str,
        key_pem: &str,
    ) -> (Vec<CertificateDer<'static>>, PrivateKeyDer<'static>) {
        let certs: Vec<_> = CertificateDer::pem_slice_iter(cert_pem.as_bytes())
            .map(|r| r.unwrap())
            .collect();
        let key = PrivateKeyDer::from_pem_slice(key_pem.as_bytes()).unwrap();
        (certs, key)
    }

    #[test]
    fn pure_pq_provider_enforces_mlkem1024_mldsa_and_tls13_only() {
        let provider = build_pure_pq_crypto_provider();
        validate_pure_pq_provider(&provider).expect("canonical pure-PQ provider must validate");
        assert_eq!(provider.kx_groups.len(), 1);
        assert_eq!(provider.kx_groups[0].name(), NamedGroup::MLKEM1024);
        assert!(!provider
            .signature_verification_algorithms
            .mapping
            .is_empty());
        assert!(provider
            .signature_verification_algorithms
            .mapping
            .iter()
            .all(|(s, _)| matches!(*s, SignatureScheme::ML_DSA_65 | SignatureScheme::ML_DSA_87)));
        assert!(provider.cipher_suites.iter().all(|cs| cs.tls13().is_some()));

        // Default aws-lc-rs provider (classical curves + classical signatures) MUST fail validation.
        assert!(validate_pure_pq_provider(&rustls::crypto::aws_lc_rs::default_provider()).is_err());

        // Classical or hybrid kx_groups MUST fail validation even with ML-DSA sigs.
        for bad_kx in [
            vec![rustls::crypto::aws_lc_rs::kx_group::X25519],
            vec![rustls::crypto::aws_lc_rs::kx_group::SECP256R1],
            vec![rustls::crypto::aws_lc_rs::kx_group::X25519MLKEM768],
            vec![
                rustls::crypto::aws_lc_rs::kx_group::MLKEM1024,
                rustls::crypto::aws_lc_rs::kx_group::X25519,
            ],
        ] {
            let bad = CryptoProvider {
                kx_groups: bad_kx,
                ..(*provider).clone()
            };
            assert!(
                validate_pure_pq_provider(&bad).is_err(),
                "non-exclusive ML-KEM-1024 kx_groups MUST be rejected"
            );
        }
    }

    #[test]
    fn loopback_detection_covers_ipv4_ipv6_and_localhost() {
        for host in [
            "127.0.0.1",
            "127.0.0.42",
            "::1",
            "[::1]",
            "localhost",
            "LOCALHOST",
        ] {
            assert!(is_loopback_host(host), "{host} must be loopback");
        }
        for host in [
            "0.0.0.0",
            "::",
            "100.64.0.1",
            "192.168.1.5",
            "dgx.zt",
            "evo.zt",
        ] {
            assert!(!is_loopback_host(host), "{host} must be non-loopback");
        }
    }

    #[test]
    fn canonical_path_resolution_loopback_preservation_and_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let canonical = tmp.path().join("pq-zap-tls");
        std::fs::create_dir_all(&canonical).unwrap();
        let dirs = vec![canonical.clone()];
        let empty_env = HashMap::new();
        let default_cli = PqTlsCliOptions::default();

        // 1. No certs mounted + no explicit flag -> plain HTTP on both loopback and non-loopback.
        assert_eq!(
            EnginePqTlsConfig::resolve_with_dirs("0.0.0.0", &default_cli, &empty_env, &dirs)
                .unwrap(),
            None
        );
        assert_eq!(
            EnginePqTlsConfig::resolve_with_dirs("127.0.0.1", &default_cli, &empty_env, &dirs)
                .unwrap(),
            None
        );

        // 2. Explicit --pq-tls or HANZO_ENGINE_PQ_TLS=true without certs -> MUST fail closed.
        let forced_cli = PqTlsCliOptions {
            pq_tls: true,
            ..Default::default()
        };
        assert!(
            EnginePqTlsConfig::resolve_with_dirs("0.0.0.0", &forced_cli, &empty_env, &dirs)
                .is_err()
        );
        assert!(
            EnginePqTlsConfig::resolve_with_dirs("127.0.0.1", &forced_cli, &empty_env, &dirs)
                .is_err()
        );
        let mut env_forced = HashMap::new();
        env_forced.insert("HANZO_ENGINE_PQ_TLS".into(), "true".into());
        assert!(
            EnginePqTlsConfig::resolve_with_dirs("0.0.0.0", &default_cli, &env_forced, &dirs)
                .is_err()
        );

        // Invalid boolean env value MUST fail closed.
        let mut env_invalid = HashMap::new();
        env_invalid.insert("HANZO_ENGINE_PQ_TLS".into(), "maybe".into());
        assert!(
            EnginePqTlsConfig::resolve_with_dirs("0.0.0.0", &default_cli, &env_invalid, &dirs)
                .is_err()
        );

        // 3. Partial server bundle (cert + key without ca.crt) on non-loopback -> MUST fail closed.
        std::fs::write(canonical.join("tls.crt"), "cert").unwrap();
        std::fs::write(canonical.join("tls.key"), "key").unwrap();
        assert!(
            EnginePqTlsConfig::resolve_with_dirs("0.0.0.0", &default_cli, &empty_env, &dirs)
                .is_err(),
            "partial server bundle without ca.crt MUST fail closed"
        );

        // 4. Complete canonical bundle -> auto-enabled on non-loopback, preserved plain HTTP on loopback!
        std::fs::write(canonical.join("ca.crt"), "ca").unwrap();
        let non_loopback =
            EnginePqTlsConfig::resolve_with_dirs("0.0.0.0", &default_cli, &empty_env, &dirs)
                .unwrap()
                .expect("non-loopback with mounted bundle must auto-enable PQ-TLS");
        assert!(!non_loopback.explicit);
        assert!(non_loopback.tls.require_client_cert);
        assert_eq!(non_loopback.tls.cert_path, Some(canonical.join("tls.crt")));
        assert_eq!(non_loopback.tls.key_path, Some(canonical.join("tls.key")));
        assert_eq!(non_loopback.tls.ca_path, Some(canonical.join("ca.crt")));

        for loop_host in ["127.0.0.1", "::1", "localhost"] {
            assert_eq!(
                EnginePqTlsConfig::resolve_with_dirs(loop_host, &default_cli, &empty_env, &dirs)
                    .unwrap(),
                None,
                "loopback host {loop_host} must stay plain HTTP by default"
            );
        }

        // Loopback WITH explicit --pq-tls or HANZO_ENGINE_PQ_TLS=true enables PQ-TLS.
        let loop_forced =
            EnginePqTlsConfig::resolve_with_dirs("127.0.0.1", &forced_cli, &empty_env, &dirs)
                .unwrap()
                .expect("loopback with --pq-tls must enable PQ-TLS");
        assert!(loop_forced.explicit);
        let loop_env =
            EnginePqTlsConfig::resolve_with_dirs("127.0.0.1", &default_cli, &env_forced, &dirs)
                .unwrap()
                .expect("loopback with HANZO_ENGINE_PQ_TLS=true must enable PQ-TLS");
        assert!(loop_env.explicit);

        // Explicit HANZO_ENGINE_PQ_TLS=false disables auto-discovery unless CLI --pq-tls overrides it.
        let mut env_off = HashMap::new();
        env_off.insert("HANZO_ENGINE_PQ_TLS".into(), "false".into());
        assert_eq!(
            EnginePqTlsConfig::resolve_with_dirs("0.0.0.0", &default_cli, &env_off, &dirs).unwrap(),
            None
        );
        assert!(
            EnginePqTlsConfig::resolve_with_dirs("0.0.0.0", &forced_cli, &env_off, &dirs)
                .unwrap()
                .is_some()
        );

        // 5. Env overrides (`HANZO_ZAP_TLS_*`) beat canonical dir; CLI `--tls-*` beats env!
        let alt_env_dir = tmp.path().join("env-override");
        let alt_cli_dir = tmp.path().join("cli-override");
        std::fs::create_dir_all(&alt_env_dir).unwrap();
        std::fs::create_dir_all(&alt_cli_dir).unwrap();
        for d in [&alt_env_dir, &alt_cli_dir] {
            std::fs::write(d.join("c.pem"), "c").unwrap();
            std::fs::write(d.join("k.pem"), "k").unwrap();
            std::fs::write(d.join("ca.pem"), "ca").unwrap();
        }
        let mut env_paths = HashMap::new();
        env_paths.insert(
            "HANZO_ZAP_TLS_CERT".into(),
            alt_env_dir.join("c.pem").to_string_lossy().into_owned(),
        );
        env_paths.insert(
            "HANZO_ZAP_TLS_KEY".into(),
            alt_env_dir.join("k.pem").to_string_lossy().into_owned(),
        );
        env_paths.insert(
            "HANZO_ZAP_TLS_CA".into(),
            alt_env_dir.join("ca.pem").to_string_lossy().into_owned(),
        );
        let from_env =
            EnginePqTlsConfig::resolve_with_dirs("0.0.0.0", &default_cli, &env_paths, &dirs)
                .unwrap()
                .unwrap();
        assert_eq!(from_env.tls.cert_path, Some(alt_env_dir.join("c.pem")));
        assert_eq!(from_env.tls.key_path, Some(alt_env_dir.join("k.pem")));
        assert_eq!(from_env.tls.ca_path, Some(alt_env_dir.join("ca.pem")));

        let cli_paths = PqTlsCliOptions {
            pq_tls: false,
            tls_cert: Some(alt_cli_dir.join("c.pem")),
            tls_key: Some(alt_cli_dir.join("k.pem")),
            tls_ca: Some(alt_cli_dir.join("ca.pem")),
        };
        let from_cli =
            EnginePqTlsConfig::resolve_with_dirs("127.0.0.1", &cli_paths, &env_paths, &dirs)
                .unwrap()
                .unwrap();
        assert!(from_cli.explicit);
        assert_eq!(from_cli.tls.cert_path, Some(alt_cli_dir.join("c.pem")));
        assert_eq!(from_cli.tls.key_path, Some(alt_cli_dir.join("k.pem")));
        assert_eq!(from_cli.tls.ca_path, Some(alt_cli_dir.join("ca.pem")));
    }

    #[test]
    fn rejects_classical_p256_key_and_non_mtls_server_config() {
        let pki = generate_ephemeral_pki("fail-closed");

        // 1. Valid Pure-PQ config succeeds with http/1.1 ALPN and session cache enabled.
        let valid_cfg = PurePqTlsConfig {
            require_client_cert: true,
            cert_pem: Some(pki.server_cert_pem.clone()),
            key_pem: Some(pki.server_key_pem.clone()),
            ca_pem: Some(pki.ca_cert_pem.clone()),
            ..Default::default()
        };
        let server_cfg = build_http_server_config(&valid_cfg).expect("valid ML-DSA-65 config");
        assert_eq!(server_cfg.alpn_protocols, vec![b"http/1.1".to_vec()]);
        assert!(server_cfg.session_storage.can_cache());

        // 2. Disabling mTLS client cert verification MUST fail closed.
        let no_mtls = PurePqTlsConfig {
            require_client_cert: false,
            ..valid_cfg.clone()
        };
        assert!(
            build_http_server_config(&no_mtls).is_err(),
            "require_client_cert=false MUST be rejected"
        );

        // 3. Classical NIST P-256 private key MUST fail closed at server config build time.
        let p256_pkcs8 = ring_crypto::signature::EcdsaKeyPair::generate_pkcs8(
            &ring_crypto::signature::ECDSA_P256_SHA256_ASN1_SIGNING,
            &ring_crypto::rand::SystemRandom::new(),
        )
        .unwrap();
        let p256_cfg = PurePqTlsConfig {
            key_pem: Some(pem_encode("PRIVATE KEY", p256_pkcs8.as_ref())),
            ..valid_cfg
        };
        let err = build_http_server_config(&p256_cfg)
            .err()
            .expect("classical P-256 key MUST be rejected");
        assert!(
            err.contains("ML-DSA") || err.contains("forbidden"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn axum_pure_pq_mtls_roundtrip_and_rejects_classical_and_unauthenticated_clients() {
        let pki = generate_ephemeral_pki("axum-http");
        let untrusted = generate_ephemeral_pki("axum-untrusted");

        let app = Router::new().route(
            "/v1/models",
            get(|| async { Json(json!({ "object": "list", "data": [{ "id": "zen7" }] })) }),
        );

        let srv_tls = PurePqTlsConfig {
            require_client_cert: true,
            cert_pem: Some(pki.server_cert_pem.clone()),
            key_pem: Some(pki.server_key_pem.clone()),
            ca_pem: Some(pki.ca_cert_pem.clone()),
            ..Default::default()
        };
        let acceptor = build_http_acceptor(&srv_tls).expect("build Pure-PQ HTTP acceptor");
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

        let server_task = tokio::spawn(async move {
            serve_with_optional_pq_tls(listener, app, Some(acceptor), async move {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
        });

        // 1. Valid Pure-PQ mTLS 1.3 client (ML-KEM-1024 + ML-DSA-65 + Resumption::in_memory_sessions(64)).
        let cli_tls = PurePqTlsConfig {
            require_client_cert: true,
            cert_pem: Some(pki.client_cert_pem.clone()),
            key_pem: Some(pki.client_key_pem.clone()),
            ca_pem: Some(pki.ca_cert_pem.clone()),
            ..Default::default()
        };
        let connector = build_http_client_connector(&cli_tls).unwrap();
        let tcp = TcpStream::connect(addr).await.unwrap();
        let mut tls_stream = connector
            .connect(ServerName::try_from("localhost").unwrap(), tcp)
            .await
            .expect("Pure-PQ ML-KEM-1024 + ML-DSA-65 mTLS 1.3 handshake must succeed");

        let (_, conn) = tls_stream.get_ref();
        assert_eq!(conn.protocol_version(), Some(ProtocolVersion::TLSv1_3));
        assert_eq!(
            conn.negotiated_key_exchange_group().unwrap().name(),
            NamedGroup::MLKEM1024
        );
        assert_eq!(conn.alpn_protocol(), Some(b"http/1.1".as_slice()));

        tls_stream
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        tls_stream.flush().await.unwrap();

        let mut resp_bytes = Vec::new();
        let _ = tls_stream.read_to_end(&mut resp_bytes).await;
        let resp_text = String::from_utf8_lossy(&resp_bytes);
        assert!(
            resp_text.starts_with("HTTP/1.1 200 OK"),
            "expected HTTP 200 over Pure-PQ mTLS, got: {resp_text}"
        );
        assert!(
            resp_text.contains("\"zen7\""),
            "expected model payload in response, got: {resp_text}"
        );

        // 2. Negative: classical P-256, X25519, and hybrid X25519MLKEM768 MUST be rejected.
        let (cli_certs, cli_key) = load_cert_key(&pki.client_cert_pem, &pki.client_key_pem);
        for (label, kx_group) in [
            ("SECP256R1", rustls::crypto::aws_lc_rs::kx_group::SECP256R1),
            ("X25519", rustls::crypto::aws_lc_rs::kx_group::X25519),
            (
                "X25519MLKEM768",
                rustls::crypto::aws_lc_rs::kx_group::X25519MLKEM768,
            ),
        ] {
            let provider = Arc::new(CryptoProvider {
                kx_groups: vec![kx_group],
                ..rustls::crypto::aws_lc_rs::default_provider()
            });
            let ccfg = ClientConfig::builder_with_provider(provider)
                .with_protocol_versions(&[&rustls::version::TLS13])
                .unwrap()
                .with_root_certificates(load_ca_store(&pki.ca_cert_pem))
                .with_client_auth_cert(cli_certs.clone(), cli_key.clone_key())
                .unwrap();
            let bad_conn = TlsConnector::from(Arc::new(ccfg));
            let tcp = TcpStream::connect(addr).await.unwrap();
            assert!(
                bad_conn
                    .connect(ServerName::try_from("localhost").unwrap(), tcp)
                    .await
                    .is_err(),
                "server MUST reject non-ML-KEM-1024 client offering {label}"
            );
        }

        // 3. Negative: unauthenticated client (no client cert) MUST fail.
        let no_auth_tls = PurePqTlsConfig {
            require_client_cert: false,
            ca_pem: Some(pki.ca_cert_pem.clone()),
            ..Default::default()
        };
        let no_auth_conn = build_http_client_connector(&no_auth_tls).unwrap();
        let tcp = TcpStream::connect(addr).await.unwrap();
        let unauth_ok = async {
            let mut s = no_auth_conn
                .connect(ServerName::try_from("localhost").unwrap(), tcp)
                .await
                .ok()?;
            s.write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .await
                .ok()?;
            s.flush().await.ok()?;
            let mut buf = Vec::new();
            s.read_to_end(&mut buf).await.ok()?;
            (!buf.is_empty()).then_some(buf)
        }
        .await;
        assert!(
            unauth_ok.is_none(),
            "unauthenticated client without mTLS cert MUST be rejected"
        );

        // 4. Negative: untrusted CA client cert MUST fail.
        let wrong_ca_tls = PurePqTlsConfig {
            require_client_cert: true,
            cert_pem: Some(untrusted.client_cert_pem),
            key_pem: Some(untrusted.client_key_pem),
            ca_pem: Some(pki.ca_cert_pem),
            ..Default::default()
        };
        let wrong_ca_conn = build_http_client_connector(&wrong_ca_tls).unwrap();
        let tcp = TcpStream::connect(addr).await.unwrap();
        let untrusted_ok = async {
            let mut s = wrong_ca_conn
                .connect(ServerName::try_from("localhost").unwrap(), tcp)
                .await
                .ok()?;
            s.write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .await
                .ok()?;
            s.flush().await.ok()?;
            let mut buf = Vec::new();
            s.read_to_end(&mut buf).await.ok()?;
            (!buf.is_empty()).then_some(buf)
        }
        .await;
        assert!(
            untrusted_ok.is_none(),
            "client cert signed by untrusted CA MUST be rejected"
        );

        let _ = shutdown_tx.send(());
        server_task.await.unwrap();
    }
}
