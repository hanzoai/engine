# LLM.md — `hanzo-router`

Pure-Rust inference router for Hanzo Engine replicas (`--features proxy`).

## Responsibilities

- Prefix-affinity and least-loaded replica scheduling across `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, and `/v1/models`.
- Admin endpoints: `GET /v1/replicas` (health + inflight), `POST /v1/replicas` (register), `GET /health` (liveness).
- `/v1/` endpoints only (never `/api/`).
- Request normalization: normalizes non-leading system messages and discrete effort tiers, injects org-scoped `cache_salt`, and emits 15s SSE keep-alive pings.
- Transport: Pure-PQ mTLS 1.3 ZAP (`zap://<host>.zt`, default `:9999`) or local loopback/UDS.

## Standards

Follow the root `LLM.md` and HIP-1528 canonical standards (plain CS naming, Factory-only `git@git.zt`, `hanzo-mcp` coordination). Never record private hostnames, LAN IPs, or session PIDs in this OSS repo.
