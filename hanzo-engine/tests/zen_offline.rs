//! Resolving a `zen:` model switches the whole process to local-only hub access, even when it fails.

use hanzo_engine::{is_hf_hub_offline, zen, HF_HUB_OFFLINE_ENV};

#[test]
fn resolving_a_zen_model_makes_hub_access_local_only() {
    if std::env::var_os(HF_HUB_OFFLINE_ENV).is_none() {
        assert!(!is_hf_hub_offline());
    }
    let err = zen::resolve_local("zen-no-such-pin", true).unwrap_err();
    assert!(is_hf_hub_offline(), "{err}");
}
