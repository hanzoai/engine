//! Hunyuan v1 tool call parser.
//!
//! Hunyuan emits parallel tool calls as a JSON array inside `<tool_calls>...</tool_calls>`.
//! Closing tags are located by deserializing one JSON array via `serde_json::Deserializer`
//! so a literal `</tool_calls>` inside a string argument cannot terminate the block early.

use hanzo_ml::Result;
use llguidance::api::TopLevelGrammar;

use super::ToolFormatParser;
use crate::{tools::CalledFunctionParameters, Tool};

const PREFIX: &str = "<tool_calls";
pub(crate) const START: &str = "<tool_calls>";
pub(super) const END: &str = "</tool_calls>";

/// Parses one JSON value from `rest` and requires it be immediately followed, modulo
/// whitespace, by `</tool_calls>` — so a closing tag inside a string argument cannot end
/// the call early the way a plain `str::find` would. Returns the raw JSON body text and
/// the byte offset in `rest` immediately after the closing tag.
pub(crate) fn locate_call(rest: &str) -> Option<(&str, usize)> {
    let mut stream =
        serde_json::Deserializer::from_str(rest).into_iter::<Vec<CalledFunctionParameters>>();
    let calls = stream.next()?.ok()?;
    if calls.is_empty() {
        return None;
    }
    let consumed = stream.byte_offset();
    let after = &rest[consumed..];
    let trimmed_after = after.trim_start();
    if !trimmed_after.starts_with(END) {
        return None;
    }
    let end_of_tag = consumed + (after.len() - trimmed_after.len()) + END.len();
    Some((rest[..consumed].trim(), end_of_tag))
}

fn strip_hunyuan_segments(message: &str) -> String {
    let mut rest = message;
    let mut out = String::new();
    while let Some(start_pos) = rest.find(START) {
        out.push_str(&rest[..start_pos]);
        let after_start = &rest[start_pos + START.len()..];
        match locate_call(after_start) {
            Some((_, end_of_tag)) => rest = &after_start[end_of_tag..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

pub struct HunyuanParser;

impl ToolFormatParser for HunyuanParser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.contains(PREFIX)
    }

    fn format(&self) -> super::ToolCallFormat {
        super::ToolCallFormat::Hunyuan
    }

    fn outside(&self, message: &str) -> String {
        strip_hunyuan_segments(message)
    }

    fn tool_call_grammar(&self, tools: &[Tool], text: &str) -> TopLevelGrammar {
        let start = if text.ends_with(START) {
            r#"start: @json_body "</tool_calls>""#
        } else {
            r#"start: ">" @json_body "</tool_calls>""#
        };
        crate::tools::grammar::build_json_format_grammar(
            start.to_string(),
            tools,
            "arguments",
            true,
        )
    }

    fn parse(&self, message: &str, _tools: &[Tool]) -> Result<Option<String>> {
        let Some(start) = message.find(START) else {
            return Ok(None);
        };
        let rest = &message[start + START.len()..];
        let Some((body, _)) = locate_call(rest) else {
            return Ok(None);
        };
        Ok(Some(body.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_parallel_tool_calls_and_preserves_surrounding_text() {
        let parser = HunyuanParser;
        let message = r#"before<tool_calls>[{"name":"search","arguments":{"q":"rust"}},{"name":"calc","arguments":{"x":1}}]</tool_calls>after"#;
        let parsed = parser.parse(message, &[]).unwrap().unwrap();
        let calls: serde_json::Value = serde_json::from_str(&parsed).unwrap();
        assert_eq!(calls.as_array().unwrap().len(), 2);
        assert_eq!(calls[0]["name"], "search");
        assert_eq!(calls[1]["name"], "calc");
        assert_eq!(parser.outside(message), "beforeafter");
    }

    #[test]
    fn keeps_closing_tag_found_inside_a_string_argument() {
        let parser = HunyuanParser;
        let message = r#"before<tool_calls>[{"name":"echo","arguments":{"value":"</tool_calls> and <tool_calls> kept"}}]</tool_calls>after"#;
        let parsed = parser.parse(message, &[]).unwrap().unwrap();
        let calls: serde_json::Value = serde_json::from_str(&parsed).unwrap();
        assert_eq!(
            calls[0]["arguments"]["value"],
            "</tool_calls> and <tool_calls> kept"
        );
        assert_eq!(parser.outside(message), "beforeafter");
    }

    #[test]
    fn leaves_incomplete_call_unparsed() {
        let parser = HunyuanParser;
        let message = r#"<tool_calls>[{"name":"search","arguments":{}}]"#;
        assert!(parser.parse(message, &[]).unwrap().is_none());
    }
}
