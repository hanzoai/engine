//! Qwen / Zen tool call parser.
//!
//! Supports both Qwen/Zen formats:
//! - JSON: `<tool_call>{"name":"...", "arguments":{...}}</tool_call>` (Qwen 2.5, Qwen 3, Zen Eco)
//! - XML:  `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`
//!         (Zen 6, Qwen 3.5, Qwen 3.8, Qwen3-Coder, Bonsai 2)

use llguidance::api::TopLevelGrammar;
use regex::Regex;
use serde_json::{Map, Value};
use std::sync::OnceLock;

use super::ToolFormatParser;
use crate::Tool;

static QWEN_REGEX: OnceLock<Regex> = OnceLock::new();
static QWEN_XML_FN_REGEX: OnceLock<Regex> = OnceLock::new();
static QWEN_XML_PARAM_REGEX: OnceLock<Regex> = OnceLock::new();

pub struct QwenParser;

#[derive(serde::Serialize)]
struct ParsedToolCall {
    name: String,
    arguments: Value,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    __xml_params: bool,
}

impl ToolFormatParser for QwenParser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.contains("<tool_call>")
    }

    fn format(&self) -> super::ToolCallFormat {
        super::ToolCallFormat::Qwen
    }

    fn tool_call_grammar(&self, tools: &[Tool], _text: &str) -> TopLevelGrammar {
        // `</tool_call>` is matched as a special token via bare angle-bracket
        // syntax. Allow either JSON `@json_body` (Qwen 2.5 / Qwen 3 / Zen Eco)
        // or XML `<function=NAME><parameter=KEY>...</parameter></function>`
        // (Zen 6 / Qwen 3.5 / Qwen 3.8 / Qwen3-Coder).
        let tool_alts = crate::tools::grammar::lark_tool_name_alternatives(tools);
        let lark = if tool_alts.is_empty() {
            r#"start: @json_body </tool_call>"#.to_string()
        } else {
            format!(
                r#"start: "\n"? @json_body "\n"? </tool_call> | "\n"? "<function=" TOOL_NAME ">" "\n"? xml_param* "</function>" "\n"? </tool_call>
TOOL_NAME: {tool_alts}
xml_param: "<parameter=" PARAM_NAME ">" "\n"? PARAM_VAL "</parameter>" "\n"?
PARAM_NAME: /[a-zA-Z_][a-zA-Z0-9_.-]*/
PARAM_VAL: /([^<]|<[^\/]|<\/[^p]|<\/p[^a]|<\/pa[^r]|<\/par[^a]|<\/para[^m]|<\/param[^e]|<\/parame[^t]|<\/paramet[^e]|<\/paramete[^r]|<\/parameter[^>])*/
"#
            )
        };
        crate::tools::grammar::build_json_format_grammar(lark, tools, "arguments", false)
    }

    fn parse(&self, message: &str) -> hanzo_ml::Result<Option<String>> {
        if !message.contains("<tool_call>") {
            return Ok(None);
        }
        // Wait while any `<tool_call>` block is still open during streaming.
        let opens = message.matches("<tool_call>").count();
        let closes = message.matches("</tool_call>").count();
        if opens > closes || closes == 0 {
            return Ok(None);
        }

        let re = QWEN_REGEX
            .get_or_init(|| Regex::new(r"(?s)<tool_call>(?P<inner>.*?)</tool_call>").unwrap());
        let fn_re = QWEN_XML_FN_REGEX.get_or_init(|| {
            Regex::new(r"(?s)<function=(?P<name>[^>\r\n]+)>(?P<body>.*?)</function>").unwrap()
        });
        let param_re = QWEN_XML_PARAM_REGEX.get_or_init(|| {
            Regex::new(r"(?s)<parameter=(?P<key>[^>\r\n]+)>(?P<val>.*?)</parameter>").unwrap()
        });

        let mut parsed_calls: Vec<Value> = Vec::new();
        let mut raw_single_json: Option<String> = None;

        for caps in re.captures_iter(message) {
            let inner = caps.name("inner").unwrap().as_str().trim();
            if inner.contains("<function=") && inner.contains("</function>") {
                for fn_caps in fn_re.captures_iter(inner) {
                    let name = fn_caps.name("name").unwrap().as_str().trim().to_string();
                    let body = fn_caps.name("body").unwrap().as_str();
                    let mut args = Map::new();
                    for p_caps in param_re.captures_iter(body) {
                        let key = p_caps.name("key").unwrap().as_str().trim().to_string();
                        let raw_val = p_caps.name("val").unwrap().as_str();
                        let val = raw_val
                            .strip_prefix("\r\n")
                            .or_else(|| raw_val.strip_prefix('\n'))
                            .unwrap_or(raw_val);
                        let val = val
                            .strip_suffix("\r\n")
                            .or_else(|| val.strip_suffix('\n'))
                            .unwrap_or(val);
                        args.insert(key, Value::String(val.to_string()));
                    }
                    parsed_calls.push(
                        serde_json::to_value(ParsedToolCall {
                            name,
                            arguments: Value::Object(args),
                            __xml_params: true,
                        })
                        .map_err(hanzo_ml::Error::msg)?,
                    );
                }
            } else if let Ok(val) = serde_json::from_str::<Value>(inner) {
                match val {
                    Value::Array(items) => parsed_calls.extend(items),
                    obj @ Value::Object(_) => {
                        if opens == 1 {
                            raw_single_json = Some(inner.to_string());
                        }
                        parsed_calls.push(obj);
                    }
                    _ => {}
                }
            } else if opens == 1 {
                // Preserve legacy fallback so `fix_broken_json` can repair malformed quotes.
                return Ok(Some(inner.to_string()));
            }
        }

        if parsed_calls.is_empty() {
            return Ok(None);
        }
        if parsed_calls.len() == 1 {
            if let Some(raw) = raw_single_json {
                return Ok(Some(raw));
            }
        }
        Ok(Some(
            serde_json::to_string(&parsed_calls).map_err(hanzo_ml::Error::msg)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen38_zen6_xml_tool_call() {
        let parser = QwenParser;
        let msg = "Let me check.\n\n<tool_call>\n<function=exec_command>\n<parameter=cmd>\nuname -m\n</parameter>\n<parameter=yield_time_ms>\n1000\n</parameter>\n</function>\n</tool_call>";
        let out = parser.parse(msg).unwrap().expect("should parse");
        let v: Value = serde_json::from_str(&out).unwrap();
        let arr = v.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["name"], "exec_command");
        assert_eq!(arr[0]["arguments"]["cmd"], "uname -m");
        assert_eq!(arr[0]["arguments"]["yield_time_ms"], "1000");
        assert_eq!(arr[0]["__xml_params"], true);
    }

    #[test]
    fn waits_for_closing_tool_call_tag_during_streaming() {
        let parser = QwenParser;
        let partial = "<tool_call>\n<function=exec_command>\n<parameter=cmd>\nuname -m";
        assert!(parser.parse(partial).unwrap().is_none());
    }
}
