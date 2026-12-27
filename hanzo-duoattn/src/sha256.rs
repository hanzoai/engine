//! SHA-256 digest helpers backed by the workspace `sha2` crate.

use sha2::{Digest, Sha256 as CrateSha256};

/// Streaming SHA-256 hasher wrapping `sha2::Sha256`.
#[derive(Clone, Default)]
pub struct Sha256 {
    inner: CrateSha256,
}

impl Sha256 {
    /// Creates a new SHA-256 hasher.
    pub fn new() -> Self {
        Self { inner: CrateSha256::new() }
    }
    /// Feeds raw bytes into the digest.
    pub fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }
    /// Feeds a length-prefixed byte slice into the digest.
    pub fn update_len_prefixed(&mut self, bytes: &[u8]) {
        self.update_u64(bytes.len() as u64);
        self.update(bytes);
    }
    /// Feeds a little-endian `u32` into the digest.
    pub fn update_u32(&mut self, value: u32) {
        self.update(&value.to_le_bytes());
    }
    /// Feeds a little-endian `u64` into the digest.
    pub fn update_u64(&mut self, value: u64) {
        self.update(&value.to_le_bytes());
    }
    /// Feeds a little-endian `f32` into the digest.
    pub fn update_f32(&mut self, value: f32) {
        self.update(&value.to_bits().to_le_bytes());
    }
    /// Feeds a little-endian `f64` into the digest.
    pub fn update_f64(&mut self, value: f64) {
        self.update(&value.to_bits().to_le_bytes());
    }
    /// Finalizes and returns the 32-byte digest.
    pub fn finalize(self) -> [u8; 32] {
        self.inner.finalize().into()
    }
    /// Finalizes and returns the lowercase hex digest.
    pub fn finalize_hex(self) -> String {
        to_hex(&self.finalize())
    }
}

/// Computes the lowercase hex SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

/// Encodes `bytes` as lowercase hexadecimal.
pub fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nist_sha256_vectors() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    }
}
