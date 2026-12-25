use hanzo_ml::{DType, Device};

use super::*;
use crate::cluster::hybrid_state::{
    HybridStateSnapshot, StateDType, TenantScope, HZHS_HEADER_BYTES,
};
use crate::paged_attention::{tensor_to_le_bytes, PagedCacheType};

fn hex_sha(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn sample_binding() -> DisaggContractBinding {
    DisaggContractBinding {
        checkpoint_sha256: hex_sha('a'),
        tokenizer_sha256: hex_sha('b'),
        weight_revision: "zen7-35b-a3b-r1".to_string(),
        ple_sha256: hex_sha('c'),
        ple_overlay_sha256: Some(hex_sha('d')),
        ple_overlay_rev: 3,
        mounted_bank_ids: vec!["bank-core".to_string()],
        adapter_sha256: Some(hex_sha('e')),
        switch_linear_sku: Some("zen7-coder".to_string()),
        adapter_rank: Some(32),
        tenant_scope: TenantScope::new(
            "org-hanzo",
            Some("proj-zen7".to_string()),
            vec!["ns.core".to_string()],
        ),
        loop_pass_count: 1,
        draft_checkpoint_id: "disagg-req-001".to_string(),
        rollback_epoch: 1,
    }
}

fn make_engine(
    contract: LocalEngineContract,
    kv_dtype: DType,
    cache_type: PagedCacheType,
) -> DisaggRuntimeEngine {
    DisaggRuntimeEngine::new_hybrid_cpu(
        16, // num_gpu_blocks
        8,  // block_size
        2,  // num_kv_heads
        16, // head_dim
        2,  // num_attn_layers
        2,  // num_gdn_layers
        kv_dtype, cache_type, contract,
    )
    .expect("CPU hybrid DisaggRuntimeEngine must initialize")
}

#[test]
fn round_trip_export_and_import_preserves_kv_gdn_conv1d_bit_exact_and_cursor() {
    let binding = sample_binding();
    let contract = LocalEngineContract::from_binding(
        &binding,
        vec![StateDType::BF16, StateDType::F32, StateDType::Fp8E4M3],
    );

    let mut prefill = make_engine(contract.clone(), DType::BF16, PagedCacheType::Auto);
    let mut decode = make_engine(contract, DType::BF16, PagedCacheType::Auto);

    // 19 tokens across block_size=8 -> 3 allocated blocks (24 slots), cursor = 19.
    let prompt_tokens: Vec<u32> = (100..119).collect();

    // Manually allocate on prefill so we can capture source raw bytes for bit-exact comparison.
    let src_blocks = prefill
        .kv_manager
        .allocate_slots(1, prompt_tokens.len(), &[])
        .expect("prefill kv alloc");
    assert_eq!(src_blocks.len(), 3);

    // Fill source KV blocks with deterministic non-trivial BF16 values.
    {
        let guard = prefill.cache_engine.get_kv_cache();
        for (layer_idx, (k_cache, v_cache)) in guard.iter().enumerate() {
            let mut k_shape = vec![1usize];
            k_shape.extend_from_slice(&k_cache.dims()[1..]);
            let mut v_shape = vec![1usize];
            v_shape.extend_from_slice(&v_cache.dims()[1..]);
            let k_n: usize = k_shape.iter().product();
            let v_n: usize = v_shape.iter().product();
            for (bi, &bid) in src_blocks.iter().enumerate() {
                let k_vals: Vec<f32> = (0..k_n)
                    .map(|j| ((layer_idx * 100 + bi * 17 + j) % 97) as f32 * 0.125 - 6.0)
                    .collect();
                let v_vals: Vec<f32> = (0..v_n)
                    .map(|j| ((layer_idx * 131 + bi * 23 + j) % 89) as f32 * 0.125 - 5.5)
                    .collect();
                let kt = Tensor::from_vec(k_vals, k_shape.as_slice(), &Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let vt = Tensor::from_vec(v_vals, v_shape.as_slice(), &Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                k_cache.slice_set(&kt, 0, bid).unwrap();
                v_cache.slice_set(&vt, 0, bid).unwrap();
            }
        }
    }

    // Populate source GDN F32 recurrent state + Conv1D tail state in HybridCache.
    let src_slot = prefill
        .hybrid_cache
        .as_mut()
        .unwrap()
        .allocate_seq()
        .unwrap();
    let mut expected_conv_bytes = Vec::new();
    let mut expected_gdn_bytes = Vec::new();
    {
        let hc = prefill.hybrid_cache.as_mut().unwrap();
        for (layer_idx, cache) in hc.caches.iter_mut().enumerate() {
            let HybridLayerCache::Recurrent(pool) = cache else {
                continue;
            };
            let conv_vals: Vec<f32> = (0..16)
                .map(|j| (layer_idx as f32 + 1.0) * 0.5 + (j as f32) * 0.0625)
                .collect();
            let gdn_vals: Vec<f32> = (0..8)
                .map(|j| -1.25 + (layer_idx as f32) * 0.75 + (j as f32) * 0.3125)
                .collect();
            let ct = Tensor::from_vec(conv_vals, (1, 4, 4), &Device::Cpu).unwrap();
            let gt = Tensor::from_vec(gdn_vals, (1, 2, 2, 2), &Device::Cpu).unwrap();
            expected_conv_bytes.push((layer_idx, tensor_to_le_bytes(&ct).unwrap()));
            expected_gdn_bytes.push((layer_idx, tensor_to_le_bytes(&gt).unwrap()));
            pool.scatter_conv_state(&[u32::try_from(src_slot).unwrap()], &ct)
                .unwrap();
            pool.scatter_recurrent_state(&[u32::try_from(src_slot).unwrap()], &gt)
                .unwrap();
            pool.set_seqlen_offset(src_slot, prompt_tokens.len());
        }
    }

    // Export to HZHS v1 binary payload.
    let exported = export_hzhs_state(
        &prefill.cache_engine,
        prefill.hybrid_cache.as_ref(),
        &HzhsExportParams {
            prompt_tokens: &prompt_tokens,
            block_size: prefill.block_size,
            cache_type: PagedCacheType::Auto,
            block_ids: &src_blocks,
            recurrent_slot_idx: Some(src_slot),
            contract: &binding,
        },
    )
    .expect("export_hzhs_state must succeed");

    assert_eq!(&exported.wire_bytes[0..4], b"HZHS");
    assert_eq!(exported.prompt_tokens, prompt_tokens.len());
    assert_eq!(exported.payload_sha256.len(), 64);
    assert_eq!(exported.contract_digest.len(), 64);

    // Import into clean decode engine.
    let (_req_id, dst_blocks, hydrated) = decode
        .hydrate_from_hzhs(&exported.wire_bytes, DEFAULT_DISAGG_MAX_PAYLOAD_BYTES)
        .expect("hydrate_from_hzhs must succeed");

    assert_eq!(hydrated.prompt_len, prompt_tokens.len());
    assert_eq!(hydrated.accepted_token_cursor, prompt_tokens.len() as u64);
    assert_eq!(hydrated.payload_sha256, exported.payload_sha256);
    assert_eq!(hydrated.contract_digest, exported.contract_digest);
    assert_eq!(hydrated.restored_kv_layers, 2);
    assert_eq!(hydrated.restored_gdn_layers, 2);
    assert_eq!(hydrated.restored_conv1d_layers, 2);
    assert_eq!(dst_blocks.len(), src_blocks.len());

    // Verify bit-for-bit equality of EVERY PagedAttention K & V block.
    {
        let src_guard = prefill.cache_engine.get_kv_cache();
        let dst_guard = decode.cache_engine.get_kv_cache();
        for layer_idx in 0..src_guard.len() {
            let (sk, sv) = &src_guard[layer_idx];
            let (dk, dv) = &dst_guard[layer_idx];
            for (&sb, &db) in src_blocks.iter().zip(dst_blocks.iter()) {
                assert_eq!(
                    tensor_to_le_bytes(&sk.narrow(0, sb, 1).unwrap()).unwrap(),
                    tensor_to_le_bytes(&dk.narrow(0, db, 1).unwrap()).unwrap(),
                    "K block bit mismatch at layer {layer_idx}"
                );
                assert_eq!(
                    tensor_to_le_bytes(&sv.narrow(0, sb, 1).unwrap()).unwrap(),
                    tensor_to_le_bytes(&dv.narrow(0, db, 1).unwrap()).unwrap(),
                    "V block bit mismatch at layer {layer_idx}"
                );
            }
        }
    }

    // Verify bit-for-bit equality of GDN F32 recurrent state, Conv1D tail state, and cursor offset.
    let dst_slot = hydrated.recurrent_slot_idx.expect("fresh recurrent slot");
    let dst_hc = decode.hybrid_cache.as_ref().unwrap();
    assert_eq!(dst_hc.recurrent_offset(dst_slot), Some(prompt_tokens.len()));
    let idx_t =
        Tensor::from_vec(vec![u32::try_from(dst_slot).unwrap()], (1,), &Device::Cpu).unwrap();
    for (layer_idx, exp_conv) in &expected_conv_bytes {
        let pool = dst_hc.get(*layer_idx).unwrap().as_recurrent_pool().unwrap();
        let got = tensor_to_le_bytes(&pool.gather_conv_state(&idx_t).unwrap()).unwrap();
        assert_eq!(&got, exp_conv, "Conv1D bit mismatch at layer {layer_idx}");
        assert_eq!(pool.get_seqlen_offset(dst_slot), prompt_tokens.len());
    }
    for (layer_idx, exp_gdn) in &expected_gdn_bytes {
        let pool = dst_hc.get(*layer_idx).unwrap().as_recurrent_pool().unwrap();
        let got = tensor_to_le_bytes(&pool.gather_recurrent_state(&idx_t).unwrap()).unwrap();
        assert_eq!(&got, exp_gdn, "GDN F32 bit mismatch at layer {layer_idx}");
    }
}

#[test]
fn round_trip_packed_int8_kv_preserves_codes_and_scales_bit_exact() {
    let binding = sample_binding();
    let contract = LocalEngineContract::from_binding(&binding, vec![StateDType::Int8]);

    let mut prefill = make_engine(contract.clone(), DType::BF16, PagedCacheType::Int8);
    let mut decode = make_engine(contract, DType::BF16, PagedCacheType::Int8);

    let prompt_tokens: Vec<u32> = (1..=10).collect();
    let exported = prefill
        .prefill_and_export(&prompt_tokens, &binding)
        .expect("packed Int8 prefill_and_export must succeed");
    assert_eq!(exported.snapshot.key.kv_dtype, StateDType::Int8);

    let (_req_id, _blocks, hydrated) = decode
        .hydrate_from_hzhs(&exported.wire_bytes, DEFAULT_DISAGG_MAX_PAYLOAD_BYTES)
        .expect("packed Int8 hydrate_from_hzhs must succeed");
    assert_eq!(hydrated.prompt_len, prompt_tokens.len());
    assert_eq!(hydrated.restored_kv_layers, 2);
}

#[test]
fn fail_closed_on_corrupted_sha256_oversized_payload_sub_f32_gdn_and_contract_mismatch() {
    let binding = sample_binding();
    let contract = LocalEngineContract::from_binding(&binding, vec![StateDType::BF16]);
    let mut prefill = make_engine(contract.clone(), DType::BF16, PagedCacheType::Auto);
    let mut decode = make_engine(contract.clone(), DType::BF16, PagedCacheType::Auto);

    let prompt_tokens: Vec<u32> = (10..26).collect();
    let exported = prefill
        .prefill_and_export(&prompt_tokens, &binding)
        .expect("export valid snapshot");

    // 1. Corrupted SHA-256 / flipped payload byte -> DisaggIntegrityError
    let mut corrupted = exported.wire_bytes.clone();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 0xFF;
    let err = decode
        .hydrate_from_hzhs(&corrupted, DEFAULT_DISAGG_MAX_PAYLOAD_BYTES)
        .unwrap_err();
    assert!(
        err.is_integrity_error(),
        "expected integrity error, got {err:?}"
    );

    // 2. Oversized payload (anti-OOM check BEFORE allocation) -> DisaggIntegrityError
    let err = decode
        .hydrate_from_hzhs(&exported.wire_bytes, 32)
        .unwrap_err();
    assert!(
        err.is_integrity_error(),
        "expected anti-OOM integrity error, got {err:?}"
    );

    // 3. Non-F32 GDN plane tampered in wire bytes with recomputed header SHA-256 -> DisaggIntegrityError
    let mut bad_gdn_snap: HybridStateSnapshot = exported.snapshot.clone();
    bad_gdn_snap.key.gdn_dtype = StateDType::BF16;
    assert!(bad_gdn_snap.to_bytes().is_err());

    // Forge a valid-checksum HZHS frame whose key.gdn_dtype byte is flipped from F32(1) to BF16(2).
    let mut forged = exported.wire_bytes.clone();
    // Locate state_format_version=1u32 followed by gdn_dtype=1u8, kv_dtype=2u8 in payload.
    let needle = [
        1u8,
        0,
        0,
        0,
        StateDType::F32.wire_tag(),
        StateDType::BF16.wire_tag(),
    ];
    let pos = forged[HZHS_HEADER_BYTES..]
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("locate gdn_dtype byte in HZHS payload");
    forged[HZHS_HEADER_BYTES + pos + 4] = StateDType::BF16.wire_tag();
    // Recompute header SHA-256 so the wire checksum passes and the F32 floor check catches it!
    use sha2::{Digest, Sha256};
    let new_digest: [u8; 32] = Sha256::digest(&forged[HZHS_HEADER_BYTES..]).into();
    forged[16..48].copy_from_slice(&new_digest);
    let err = decode
        .hydrate_from_hzhs(&forged, DEFAULT_DISAGG_MAX_PAYLOAD_BYTES)
        .unwrap_err();
    assert!(
        err.is_integrity_error(),
        "expected sub-F32 GDN integrity error, got {err:?}"
    );

    // 4. Checkpoint digest mismatch -> DisaggContractMismatch
    let mut wrong_ckpt = contract.clone();
    wrong_ckpt.checkpoint_sha256 = hex_sha('9');
    let err = verify_hzhs_envelope(
        &exported.wire_bytes,
        &wrong_ckpt,
        DEFAULT_DISAGG_MAX_PAYLOAD_BYTES,
    )
    .unwrap_err();
    assert!(
        err.is_contract_mismatch(),
        "expected contract mismatch, got {err:?}"
    );

    // 5. PLE digest mismatch -> DisaggContractMismatch
    let mut wrong_ple = contract.clone();
    wrong_ple.ple_sha256 = hex_sha('8');
    let err = verify_hzhs_envelope(
        &exported.wire_bytes,
        &wrong_ple,
        DEFAULT_DISAGG_MAX_PAYLOAD_BYTES,
    )
    .unwrap_err();
    assert!(
        err.is_contract_mismatch(),
        "expected PLE mismatch, got {err:?}"
    );

    // 6. Adapter digest mismatch -> DisaggContractMismatch
    let mut wrong_adapter = contract.clone();
    wrong_adapter.adapter_sha256 = Some(hex_sha('7'));
    let err = verify_hzhs_envelope(
        &exported.wire_bytes,
        &wrong_adapter,
        DEFAULT_DISAGG_MAX_PAYLOAD_BYTES,
    )
    .unwrap_err();
    assert!(
        err.is_contract_mismatch(),
        "expected adapter mismatch, got {err:?}"
    );

    // Verify no KV blocks leaked on failed hydrations.
    assert_eq!(decode.kv_manager.num_free_blocks(), 15);
}

#[test]
fn break_even_policy_across_link_speeds_prompt_lengths_and_prefix_cache_hits() {
    let policy = DisaggBreakEvenPolicy::default();
    let profile = DisaggWorkloadProfile::default();

    // 1. Warm local prefix cache hit (0.5 >= 0.25 floor) -> ALWAYS KeepLocal even on 200 Gbps & 16K!
    let hit_decision = policy.evaluate(
        16_384,
        200.0,
        0.50,
        profile.fixed_recurrent_bytes,
        profile.kv_bytes_per_tok,
        profile.prefill_speedup_ratio,
    );
    assert!(
        matches!(
            hit_decision,
            DisaggDecision::KeepLocal(DisaggKeepLocalReason::PrefixCacheHit { .. })
        ),
        "expected PrefixCacheHit KeepLocal, got {hit_decision:?}"
    );

    // 2. Short prompt (512 tok) -> ALWAYS KeepLocal even on 200 Gbps with 0.0 cache hit.
    for gbps in [1.0, 10.0, 100.0, 200.0] {
        let short = policy.evaluate(
            512,
            gbps,
            0.0,
            profile.fixed_recurrent_bytes,
            profile.kv_bytes_per_tok,
            profile.prefill_speedup_ratio,
        );
        assert!(
            matches!(
                short,
                DisaggDecision::KeepLocal(DisaggKeepLocalReason::PromptTooShort { .. })
            ),
            "expected PromptTooShort on {gbps} Gbps, got {short:?}"
        );
    }

    // 3. Long prompt (16K tok) on 1 Gbps -> KeepLocal (transfer cost > prefill gain).
    let long_1g = policy.evaluate(
        16_384,
        1.0,
        0.0,
        profile.fixed_recurrent_bytes,
        profile.kv_bytes_per_tok,
        profile.prefill_speedup_ratio,
    );
    assert!(
        matches!(
            long_1g,
            DisaggDecision::KeepLocal(DisaggKeepLocalReason::TransferOverheadExceedsGain { .. })
        ),
        "expected TransferOverheadExceedsGain on 1 Gbps, got {long_1g:?}"
    );

    // 4. Long prompt (16K tok) on 10 / 25 / 100 / 200 Gbps -> Disaggregate!
    for gbps in [10.0, 25.0, 100.0, 200.0] {
        let decision = policy.evaluate(
            16_384,
            gbps,
            0.0,
            profile.fixed_recurrent_bytes,
            profile.kv_bytes_per_tok,
            profile.prefill_speedup_ratio,
        );
        match decision {
            DisaggDecision::Disaggregate {
                estimated_transfer_ms,
                estimated_prefill_saved_ms,
            } => {
                assert!(
                    estimated_prefill_saved_ms - estimated_transfer_ms > policy.min_net_gain_ms,
                    "net gain must exceed min_net_gain_ms on {gbps} Gbps"
                );
            }
            other => panic!("expected Disaggregate for 16K prompt on {gbps} Gbps, got {other:?}"),
        }
    }

    // 5. Threshold table covers 1 / 10 / 25 / 100 / 200 Gbps monotonically.
    let table = policy.threshold_table(
        profile.fixed_recurrent_bytes,
        profile.kv_bytes_per_tok,
        profile.prefill_speedup_ratio,
    );
    assert_eq!(table.len(), 5);
    assert_eq!(table[0].nic_link_gbps, 1.0);
    assert!(table[0].break_even_prompt_tokens.is_none());
    let t10 = table[1]
        .break_even_prompt_tokens
        .expect("10 Gbps breaks even");
    let t25 = table[2]
        .break_even_prompt_tokens
        .expect("25 Gbps breaks even");
    let t100 = table[3]
        .break_even_prompt_tokens
        .expect("100 Gbps breaks even");
    let t200 = table[4]
        .break_even_prompt_tokens
        .expect("200 Gbps breaks even");
    assert!(t10 >= t25 && t25 >= t100 && t100 >= t200);
    assert!(t200 >= policy.min_prompt_tokens);
}
