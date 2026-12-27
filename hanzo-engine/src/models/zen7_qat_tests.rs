use super::format_zen7_chat_prompt;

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
