//! Mistral Nemo tool call parser.
//!
//! Format: `[TOOL_CALLS][{"name":"...", "arguments":{...}}]`

use llguidance::api::TopLevelGrammar;

use super::ToolFormatParser;
use crate::Tool;

pub struct MistralNemoParser;

impl ToolFormatParser for MistralNemoParser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.contains("[TOOL_CALLS]")
    }

    fn format(&self) -> super::ToolCallFormat {
        super::ToolCallFormat::MistralNemo
    }

    fn tool_call_grammar(&self, tools: &[Tool], _text: &str) -> TopLevelGrammar {
        crate::tools::grammar::build_json_format_grammar(
            r#"start: @json_body"#.to_string(),
            tools,
            "arguments",
            true,
        )
    }

    fn parse(&self, message: &str, _tools: &[Tool]) -> hanzo_ml::Result<Option<String>> {
        if let Some(rest) = message.strip_prefix("[TOOL_CALLS]") {
            let trimmed = rest.trim();
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                return Ok(Some(trimmed.to_string()));
            }
        }
        Ok(None)
    }
}
