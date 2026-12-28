use super::{
    format_zen7_chat_prompt, load_teacher_cache_for_start_layer, validate_step_kl_guard,
    validate_teacher_cache_kl_config, CachedExampleMeta, LoadedTeacherExample,
};
use crate::zen7_train::Example;

const CANONICAL_TOOLS_HEADER: &str = "\
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>";

const CANONICAL_TOOLS_FOOTER: &str = "\
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>";

fn build_tools_block(tool_lines: &[&str]) -> String {
    let mut s = String::from(CANONICAL_TOOLS_HEADER);
    s.push('\n');
    for line in tool_lines {
        s.push_str(line);
        s.push('\n');
    }
    s.push_str(CANONICAL_TOOLS_FOOTER);
    s
}

#[test]
fn format_zen7_chat_prompt_keeps_tools_intact_and_splits_persona_after_tool_call() {
    let tools = build_tools_block(&[
        r#"{"type":"function","function":{"name":"read_file","description":"Read a file from disk.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}"#,
    ]);
    let persona = "You are Zen 7, an AI assistant created by Hanzo AI.";
    let combined_sys = format!("{tools}\n\n{persona}");

    let rendered = format_zen7_chat_prompt(Some(&combined_sys), "Inspect Cargo.toml.");
    let expected = format!(
        "<|im_start|>system\nReasoning effort is set to off.\n\n{tools}<|im_end|>\n\
         <|im_start|>system\n{persona}<|im_end|>\n\
         <|im_start|>user\nInspect Cargo.toml.<|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    );

    assert_eq!(rendered, expected);
    assert_eq!(rendered.matches("<|im_start|>system\n").count(), 2);
}

#[test]
fn format_zen7_chat_prompt_plain_system_and_empty_have_zero_regression() {
    let persona = "You are Zen 7, created by Hanzo AI.";
    let rendered = format_zen7_chat_prompt(Some(persona), "Who are you?");
    let expected = format!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
         <|im_start|>system\n{persona}<|im_end|>\n\
         <|im_start|>user\nWho are you?<|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    );
    assert_eq!(rendered, expected);

    let expected_no_sys = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
         <|im_start|>user\nHello<|im_end|>\n\
         <|im_start|>assistant\n<think></think>";
    assert_eq!(format_zen7_chat_prompt(None, "Hello"), expected_no_sys);
    assert_eq!(
        format_zen7_chat_prompt(Some("   \n\t  "), "Hello"),
        expected_no_sys
    );
}

#[test]
fn format_zen7_chat_prompt_nested_you_are_in_multiple_tools_never_splits_tools() {
    let tools = build_tools_block(&[
        "{\"type\":\"function\",\"function\":{\"name\":\"search_docs\",\"description\":\"Query docs.\n\nYou are expected to pass a concise query.\",\"parameters\":{\"type\":\"object\"}}}",
        "{\"type\":\"function\",\"function\":{\"name\":\"run_sql\",\"description\":\"Execute read-only SQL.\n\nYou are Zen's database helper; You are forbidden from running DDL.\",\"parameters\":{\"type\":\"object\"}}}",
        "{\"type\":\"function\",\"function\":{\"name\":\"get_status\",\"description\":\"Fetch cluster health.\n\nYou are given JSON output.\",\"parameters\":{\"type\":\"object\"}}}",
    ]);
    let persona = "You are Zen 7, a helpful MCP agent.\n\nYou are concise and accurate.";
    let combined_sys = format!("{tools}\n\n{persona}");

    let rendered = format_zen7_chat_prompt(Some(&combined_sys), "Check cluster status.");
    let expected = format!(
        "<|im_start|>system\nReasoning effort is set to off.\n\n{tools}<|im_end|>\n\
         <|im_start|>system\n{persona}<|im_end|>\n\
         <|im_start|>user\nCheck cluster status.<|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    );

    assert_eq!(rendered, expected);
    let first_end = rendered
        .find("<|im_end|>\n")
        .expect("first system block must end");
    let first_block = &rendered[..first_end];
    assert!(first_block.contains("# Tools"));
    assert!(first_block.contains("You are provided with function signatures"));
    assert!(first_block.contains("search_docs"));
    assert!(first_block.contains("run_sql"));
    assert!(first_block.contains("get_status"));
    assert!(first_block.ends_with("</tool_call>"));
    assert!(!first_block.contains("a helpful MCP agent"));
}

#[test]
fn format_zen7_chat_prompt_tools_only_and_no_closing_tag_stay_in_first_system_block() {
    let tools = build_tools_block(&[
        r#"{"type":"function","function":{"name":"ping","description":"Ping host."}}"#,
    ]);

    let rendered_tools_only = format_zen7_chat_prompt(Some(&tools), "Ping now.");
    let expected_tools_only = format!(
        "<|im_start|>system\nReasoning effort is set to off.\n\n{tools}<|im_end|>\n\
         <|im_start|>user\nPing now.<|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    );
    assert_eq!(rendered_tools_only, expected_tools_only);
    assert_eq!(
        rendered_tools_only.matches("<|im_start|>system\n").count(),
        1
    );

    let truncated_tools =
        "# Tools\n\nYou are provided with function signatures.\n\nYou are not given a closing tag.";
    let rendered_fallback = format_zen7_chat_prompt(Some(truncated_tools), "Hi");
    let expected_fallback = format!(
        "<|im_start|>system\nReasoning effort is set to off.\n\n{truncated_tools}<|im_end|>\n\
         <|im_start|>user\nHi<|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    );
    assert_eq!(rendered_fallback, expected_fallback);
    assert_eq!(rendered_fallback.matches("<|im_start|>system\n").count(), 1);
}

fn dummy_teacher_example(id: &str, use_kl: bool, kl_lock: bool) -> LoadedTeacherExample {
    LoadedTeacherExample {
        meta: CachedExampleMeta {
            index: 0,
            id: id.to_string(),
            category: "test".to_string(),
            prompt: "hello".to_string(),
            completion: "world".to_string(),
            ids: vec![1, 2, 3, 4],
            prompt_len: 2,
            learned_len: 2,
            top_k: 2,
            topk_ids_key: "ids_0".to_string(),
            topk_log_probs_key: "lps_0".to_string(),
            hidden_key: None,
            use_kl,
            kl_lock,
        },
        example: Example {
            ids: vec![1, 2, 3, 4],
            learn: vec![false, false, true, true],
        },
        target_positions: vec![1, 2],
        target_ids: vec![3, 4],
        topk_ids: vec![3, 4, 4, 3],
        topk_log_probs: vec![-0.1, -2.0, -0.2, -1.8],
        top_k: 2,
        hidden_state: None,
        hidden_mmap: None,
        hidden_key: None,
    }
}

#[test]
fn invariant4_step_kl_guard_aborts_on_zero_or_non_finite_kl_when_kl_beta_positive() {
    // Step 1 (step=0) with kl_beta > 0 and kl_loss == 0.0 MUST abort fail-closed.
    let err = validate_step_kl_guard(0, 2.0, 0.0, 1).unwrap_err();
    assert!(err.to_string().contains("kl_loss == 0.0 on step 1"), "{err}");

    // Non-finite kl_loss (NaN / +Inf / -Inf) MUST abort on any step.
    assert!(validate_step_kl_guard(0, 2.0, f64::NAN, 1).is_err());
    assert!(validate_step_kl_guard(3, 2.0, f64::INFINITY, 1).is_err());
    assert!(validate_step_kl_guard(3, 2.0, f64::NEG_INFINITY, 1).is_err());

    // Subsequent step with KL-enabled examples and kl_loss == 0.0 MUST abort.
    assert!(validate_step_kl_guard(5, 1.0, 0.0, 2).is_err());

    // Valid positive finite kl_loss passes.
    validate_step_kl_guard(0, 2.0, 0.42, 1).unwrap();
    validate_step_kl_guard(5, 2.0, 0.15, 2).unwrap();

    // When kl_beta == 0.0 (KL explicitly disabled), kl_loss == 0.0 is allowed.
    validate_step_kl_guard(0, 0.0, 0.0, 0).unwrap();
}

#[test]
fn invariant4_teacher_cache_kl_config_rejects_silently_disabled_kl_and_kl_lock_contradiction() {
    // kl_beta > 0 with ZERO use_kl=true examples -> FAIL CLOSED
    let no_kl = vec![dummy_teacher_example("ex0", false, false)];
    let err = validate_teacher_cache_kl_config(&no_kl, 2.0).unwrap_err();
    assert!(err.to_string().contains("0/1 teacher cache examples"), "{err}");

    // kl_lock=true with use_kl=false -> FAIL CLOSED
    let bad_lock = vec![
        dummy_teacher_example("ex0", true, false),
        dummy_teacher_example("ex1", false, true),
    ];
    let err2 = validate_teacher_cache_kl_config(&bad_lock, 2.0).unwrap_err();
    assert!(err2.to_string().contains("kl_lock=true with use_kl=false"), "{err2}");

    // Valid config passes
    let ok = vec![
        dummy_teacher_example("ex0", true, true),
        dummy_teacher_example("ex1", false, false),
    ];
    validate_teacher_cache_kl_config(&ok, 2.0).unwrap();
    validate_teacher_cache_kl_config(&no_kl, 0.0).unwrap();
}

#[test]
fn invariant4_load_teacher_cache_rejects_prompt_count_and_hidden_layer_mismatch() {
    let dir = std::env::temp_dir().join(format!(
        "hanzo_zen7_qat_inv4_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Prompt count mismatch (num_examples=5 vs 1 actual entry) -> FAIL CLOSED
    let bad_count = serde_json::json!({
        "schema_version": "zen7-qat-teacher-cache/v1",
        "organization": "Hanzo AI, Inc.",
        "url": "https://hanzo.ai",
        "top_k": 2,
        "num_examples": 5,
        "total_learned_tokens": 2,
        "cached_hidden_layer": 15,
        "hidden_start_layer": 16,
        "examples": [{
            "index": 0,
            "id": "ex0",
            "category": "test",
            "prompt": "hi",
            "completion": "ok",
            "ids": [1, 2, 3, 4],
            "prompt_len": 2,
            "learned_len": 2,
            "top_k": 2,
            "topk_ids_key": "ids_0",
            "topk_log_probs_key": "lps_0",
            "use_kl": true,
            "kl_lock": false
        }]
    });
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&bad_count).unwrap(),
    )
    .unwrap();
    let err = load_teacher_cache_for_start_layer(&dir, None).unwrap_err();
    assert!(err.to_string().contains("prompt count mismatch"), "{err}");

    // 2. Hidden layer mismatch (cache has hidden_start_layer=16, caller asks for 24) -> FAIL CLOSED
    let mut bad_layer = bad_count.clone();
    bad_layer["num_examples"] = serde_json::json!(1);
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&bad_layer).unwrap(),
    )
    .unwrap();
    // Write a minimal valid empty safetensors file so safetensors::load succeeds before hidden check.
    let empty_hdr = b"{}";
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(empty_hdr.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(empty_hdr);
    std::fs::write(dir.join("teacher_logits.safetensors"), &st_bytes).unwrap();

    let err_layer = load_teacher_cache_for_start_layer(&dir, Some(24)).unwrap_err();
    assert!(
        err_layer.to_string().contains("--from-hidden-layer 24"),
        "{err_layer}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
