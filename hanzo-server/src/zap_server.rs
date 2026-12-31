// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

//! 100% Pure Native Zero-Copy Binary Post-Quantum ZAP (`0x82`/`0x83`/`0x84`)
//! and Native Binary WebSocket Streaming (`/v1/ws`).
//!
//! Canonical implementation lives in [`hanzo_server_core::zap_server`]; legacy
//! plaintext ZAP-HTTP has been removed fail-closed.

#[allow(unused_imports)]
pub use hanzo_server_core::zap_server::*;
