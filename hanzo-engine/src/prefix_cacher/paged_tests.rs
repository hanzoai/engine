use std::sync::Arc;

use hanzo_ml::{Device, Result, Tensor};

use super::{PrefixCacheManagerV2, RecurrentPrefixScope, Tokens};
use crate::kv_cache::RecurrentStateSnapshot;

fn test_recurrent_snapshot(offset: usize) -> Result<RecurrentStateSnapshot> {
    Ok(RecurrentStateSnapshot {
        conv_state: Tensor::full(offset as f32, (1, 2, 3), &Device::Cpu)?,
        recurrent_state: Tensor::full(offset as f32, (1, 1, 2, 2), &Device::Cpu)?,
        seqlen_offset: offset,
    })
}

#[test]
fn paged_recurrent_prefix_reuses_exact_1248_boundary_after_demand_capture() -> Result<()> {
    use crate::paged_attention::block_hash::{compute_block_hashes, salt_keys};

    const BLOCK_SIZE: usize = 32;
    const SHARED_LEN: usize = 1248;
    const PROMPT_LEN: usize = 1310;

    let mut mgr = PrefixCacheManagerV2::new(8, false, true);
    let scope = RecurrentPrefixScope {
        model_fingerprint: 0x2e06_0001,
        quantization: Some("gguf:Q4_K_M|kv:F8E4M3".into()),
        adapter: None,
        cache_salt: Some("tenant-alpha".into()),
    };
    let extra = salt_keys(scope.cache_salt.as_deref());

    let req1: Vec<u32> = (0..PROMPT_LEN as u32).collect();
    let mut req2 = req1.clone();
    for tok in &mut req2[SHARED_LEN..] {
        *tok += 100_000;
    }
    let mut req3 = req1.clone();
    for tok in &mut req3[SHARED_LEN..] {
        *tok += 200_000;
    }

    let hashes1 = compute_block_hashes(&req1, BLOCK_SIZE, &[], &extra);
    let hashes2 = compute_block_hashes(&req2, BLOCK_SIZE, &[], &extra);
    let hashes3 = compute_block_hashes(&req3, BLOCK_SIZE, &[], &extra);
    assert_eq!(hashes1.len(), 40);
    assert_eq!(hashes1[..39], hashes2[..39]);
    assert_ne!(hashes1[39], hashes2[39]);

    mgr.add_paged_recurrent_prefix(
        scope.clone(),
        hashes1[..40].to_vec(),
        vec![test_recurrent_snapshot(1280)?],
    );

    assert!(mgr
        .get_longest_paged_recurrent_prefix(&scope, &hashes2[..39])
        .is_none());

    mgr.add_paged_recurrent_prefix(
        scope.clone(),
        hashes2[..39].to_vec(),
        vec![test_recurrent_snapshot(1248)?],
    );
    mgr.add_paged_recurrent_prefix(
        scope.clone(),
        hashes2[..40].to_vec(),
        vec![test_recurrent_snapshot(1280)?],
    );

    let (matched_blocks, restored) = mgr
        .get_longest_paged_recurrent_prefix(&scope, &hashes3[..39])
        .expect("expected recurrent snapshot reuse at len=1248");
    assert_eq!(matched_blocks, 39);
    assert_eq!(restored[0].seqlen_offset, SHARED_LEN);
    Ok(())
}

#[test]
fn paged_recurrent_prefix_strictly_isolates_tenant_model_adapter_quant_and_tokens() -> Result<()> {
    use crate::paged_attention::block_hash::{compute_block_hashes, salt_keys};

    const BLOCK_SIZE: usize = 32;
    let mut mgr = PrefixCacheManagerV2::new(8, false, true);

    let base_scope = RecurrentPrefixScope {
        model_fingerprint: 0x1111_2222,
        quantization: Some("gguf:Q4_K_M|kv:F8E4M3".into()),
        adapter: Some("lora-a".into()),
        cache_salt: Some("tenant-a".into()),
    };
    let toks: Vec<u32> = (0..128u32).collect();
    let hashes = compute_block_hashes(
        &toks,
        BLOCK_SIZE,
        &[],
        &salt_keys(base_scope.cache_salt.as_deref()),
    );
    mgr.add_paged_recurrent_prefix(
        base_scope.clone(),
        hashes.clone(),
        vec![test_recurrent_snapshot(128)?],
    );

    let (matched, snaps) = mgr
        .get_longest_paged_recurrent_prefix(&base_scope, &hashes)
        .expect("matching scope+tokens must hit");
    assert_eq!(matched, 4);
    assert_eq!(snaps[0].seqlen_offset, 128);

    let other_tenant = RecurrentPrefixScope {
        cache_salt: Some("tenant-b".into()),
        ..base_scope.clone()
    };
    assert!(mgr
        .get_longest_paged_recurrent_prefix(&other_tenant, &hashes)
        .is_none());
    let unsalted = RecurrentPrefixScope {
        cache_salt: None,
        ..base_scope.clone()
    };
    assert!(mgr
        .get_longest_paged_recurrent_prefix(&unsalted, &hashes)
        .is_none());

    let other_model = RecurrentPrefixScope {
        model_fingerprint: 0x9999_8888,
        ..base_scope.clone()
    };
    assert!(mgr
        .get_longest_paged_recurrent_prefix(&other_model, &hashes)
        .is_none());

    let other_adapter = RecurrentPrefixScope {
        adapter: Some("lora-b".into()),
        ..base_scope.clone()
    };
    assert!(mgr
        .get_longest_paged_recurrent_prefix(&other_adapter, &hashes)
        .is_none());
    let no_adapter = RecurrentPrefixScope {
        adapter: None,
        ..base_scope.clone()
    };
    assert!(mgr
        .get_longest_paged_recurrent_prefix(&no_adapter, &hashes)
        .is_none());

    let other_quant = RecurrentPrefixScope {
        quantization: Some("gguf:Q8_0|kv:BF16".into()),
        ..base_scope.clone()
    };
    assert!(mgr
        .get_longest_paged_recurrent_prefix(&other_quant, &hashes)
        .is_none());

    let mut altered_toks = toks.clone();
    altered_toks[0] ^= 1;
    let altered_hashes = compute_block_hashes(
        &altered_toks,
        BLOCK_SIZE,
        &[],
        &salt_keys(base_scope.cache_salt.as_deref()),
    );
    assert!(mgr
        .get_longest_paged_recurrent_prefix(&base_scope, &altered_hashes)
        .is_none());

    mgr.evict_all_caches()?;
    assert!(mgr
        .get_longest_paged_recurrent_prefix(&base_scope, &hashes)
        .is_none());
    Ok(())
}

#[test]
fn switch_linear_adapter_salt_isolates_prefix_and_paged_caches() {
    use crate::memory::combine_cache_salt;
    use crate::models::zen7_adapters::normalize_adapter_sku;
    use crate::paged_attention::block_hash::{compute_block_hashes, salt_keys};

    let prompt: Vec<u32> = (1..=64).collect();
    let make_salt = |user_salt: Option<&str>, adapter: Option<&str>| -> Option<String> {
        let base = user_salt.map(str::to_string);
        match adapter {
            Some(sku) => {
                let norm = normalize_adapter_sku(sku);
                combine_cache_salt(base, Some(format!("switch_adapter:{norm}")))
            }
            None => base,
        }
    };

    let base_salt = make_salt(None, None);
    let coder_salt = make_salt(None, Some("zen7-coder"));
    let coder_org_salt = make_salt(None, Some("zenlm/ZEN7-CODER"));
    let cyber_salt = make_salt(None, Some("zen7-cyber"));

    assert_eq!(coder_salt, coder_org_salt);
    assert_ne!(base_salt, coder_salt);
    assert_ne!(base_salt, cyber_salt);
    assert_ne!(coder_salt, cyber_salt);

    let tok_base = Tokens::new(base_salt.as_deref(), &prompt);
    let tok_coder = Tokens::new(coder_salt.as_deref(), &prompt);
    let tok_coder_org = Tokens::new(coder_org_salt.as_deref(), &prompt);
    let tok_cyber = Tokens::new(cyber_salt.as_deref(), &prompt);

    assert_eq!(tok_base.shared_prefix_len(&tok_coder), 0);
    assert_eq!(tok_base.shared_prefix_len(&tok_cyber), 0);
    assert_eq!(tok_coder.shared_prefix_len(&tok_cyber), 0);
    assert_eq!(tok_coder.shared_prefix_len(&tok_coder_org), prompt.len());

    let h_base = compute_block_hashes(&prompt, 16, &[], &salt_keys(base_salt.as_deref()));
    let h_coder = compute_block_hashes(&prompt, 16, &[], &salt_keys(coder_salt.as_deref()));
    let h_cyber = compute_block_hashes(&prompt, 16, &[], &salt_keys(cyber_salt.as_deref()));
    assert_ne!(h_base, h_coder);
    assert_ne!(h_base, h_cyber);
    assert_ne!(h_coder, h_cyber);
}

#[test]
fn multi_turn_prefix_reuse_exceeds_95_percent_for_looped_and_non_looped() {
    let base_prefix: Vec<u32> = (1..=4000).collect();

    let mut prev_tokens = Tokens::new(None, &base_prefix);
    let mut total_prompt_tokens = 0usize;
    let mut total_reused_tokens = 0usize;
    for turn in 1..=20u32 {
        let mut next_toks = prev_tokens.toks.clone();
        next_toks.extend((0..100).map(|i| 10_000 + turn * 100 + i));
        let cur = Tokens::new(None, &next_toks);
        let reused = prev_tokens.shared_prefix_len(&cur);
        total_prompt_tokens += cur.toks.len();
        total_reused_tokens += reused;
        prev_tokens = cur;
    }
    let non_looped_hit = total_reused_tokens as f64 / total_prompt_tokens as f64;
    assert!(
        non_looped_hit > 0.95,
        "non-looped multi-turn prefix reuse {non_looped_hit:.4} must exceed 0.95"
    );

    let mut prev_loop = Tokens::new(Some("passes=3"), &base_prefix);
    let mut loop_total = 0usize;
    let mut loop_reused = 0usize;
    for turn in 1..=20u32 {
        let mut next_toks = prev_loop.toks.clone();
        next_toks.extend((0..100).map(|i| 20_000 + turn * 100 + i));
        let cur = Tokens::new(Some("passes=3"), &next_toks);
        let cross_pass = Tokens::new(Some("passes=9"), &next_toks);
        assert_eq!(prev_loop.shared_prefix_len(&cross_pass), 0);
        let reused = prev_loop.shared_prefix_len(&cur);
        loop_total += cur.toks.len();
        loop_reused += reused;
        prev_loop = cur;
    }
    let looped_hit = loop_reused as f64 / loop_total as f64;
    assert!(
        looped_hit > 0.95,
        "looped multi-turn prefix reuse {looped_hit:.4} must exceed 0.95"
    );
}

#[test]
fn paged_recurrent_prefix_shares_host_tiered_arc_zero_copy_across_10_users() -> Result<()> {
    use crate::paged_attention::block_hash::compute_block_hashes;

    let mut mgr =
        PrefixCacheManagerV2::new(8, false, true).with_host_tiered_recurrent_prefixes(true);
    let scope = RecurrentPrefixScope {
        model_fingerprint: 0x7777,
        quantization: Some("nvfp4|kv:F8E4M3".into()),
        adapter: None,
        cache_salt: Some("shared-repo".into()),
    };
    let toks: Vec<u32> = (1..=128).collect();
    let hashes = compute_block_hashes(&toks, 16, &[], &[]);
    let snap = vec![RecurrentStateSnapshot {
        conv_state: Tensor::full(1.0f32, (1, 16, 4), &Device::Cpu)?,
        recurrent_state: Tensor::full(2.0f32, (1, 4, 8, 8), &Device::Cpu)?,
        seqlen_offset: 128,
    }];
    mgr.add_paged_recurrent_prefix(scope.clone(), hashes.clone(), snap);
    assert_eq!(mgr.paged_recurrent_gpu_bytes(), 0);
    assert!(mgr.paged_recurrent_host_bytes() > 0);

    let mut refs = Vec::with_capacity(10);
    for _ in 0..10 {
        let (matched, shared) = mgr
            .get_longest_paged_recurrent_prefix_shared(&scope, &hashes)
            .expect("prefix hit");
        assert_eq!(matched, hashes.len());
        refs.push(shared);
    }
    let first_ptr = Arc::as_ptr(&refs[0]);
    for r in &refs[1..] {
        assert_eq!(Arc::as_ptr(r), first_ptr);
    }
    assert_eq!(Arc::strong_count(&refs[0]), 11);
    Ok(())
}

#[test]
fn paged_recurrent_snapshots_stay_inside_the_byte_budget() -> Result<()> {
    use super::PAGED_RECURRENT_BUDGET_BYTES;
    use crate::paged_attention::block_hash::compute_block_hashes;
    use hanzo_ml::DType;

    let mut mgr = PrefixCacheManagerV2::new(16, false, true);
    let scope = RecurrentPrefixScope {
        model_fingerprint: 0x7777,
        quantization: None,
        adapter: None,
        cache_salt: None,
    };
    // One 64 MiB state shared by every entry: each entry is charged for it.
    let snapshot = RecurrentStateSnapshot {
        conv_state: Tensor::zeros((1, 1, 1), DType::F32, &Device::Cpu)?,
        recurrent_state: Tensor::zeros((1, 16, 1024, 1024), DType::F32, &Device::Cpu)?,
        seqlen_offset: 16,
    };
    let entry = snapshot.bytes();
    for first in 0..40u32 {
        let tokens: Vec<u32> = (first..first + 16).collect();
        let hashes = compute_block_hashes(&tokens, 16, &[], &[]);
        mgr.add_paged_recurrent_prefix(scope.clone(), hashes, vec![snapshot.clone()]);
    }
    let held = mgr.paged_recurrent_gpu_bytes() + mgr.paged_recurrent_host_bytes();
    assert!(held <= PAGED_RECURRENT_BUDGET_BYTES);
    assert!(held + entry > PAGED_RECURRENT_BUDGET_BYTES);
    Ok(())
}
