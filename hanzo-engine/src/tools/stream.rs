//! Incremental streaming state machine for answer-channel tool calls.
//!
//! Operates strictly on text outside reasoning blocks so thinking text (including
//! literal `<tool_call>` examples inside `<think>...</think>`) never interferes
//! with tool extraction or stalls streaming. Supports multi-tool parallel turns
//! with deterministic streaming vs. non-streaming parity, monotonic call indices,
//! distinct unique call IDs, and `parallel_tool_calls: false` early stop.

use hanzo_ml::Result;

use super::{parsers, ToolCallResponse, ToolCallingMatcher, ToolChoice};

/// Known tool-call opening delimiters across supported model families,
/// ordered so longer/more-specific prefixes match first.
const OPENERS: &[&str] = &[
    "<|tool_call>",
    "<tool_calls>",
    "<tool_call>",
    "<|python_tag|>",
    "[TOOL_CALLS]",
    "<｜tool▁call▁begin｜>",
];

/// Closed-tag tool-call formats that may appear one or more times in one turn.
const CLOSED_TAG_PAIRS: &[(&str, &str)] = &[
    ("<|tool_call>", "<tool_call|>"),
    ("<tool_call>", "</tool_call>"),
    ("<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>"),
];

/// Output produced by one incremental step of [`ToolCallStreamState`].
#[derive(Debug, Default)]
pub struct ToolStreamStep {
    /// Plain answer text safe to emit immediately as `delta.content`.
    pub content: Option<String>,
    /// Newly completed tool calls with monotonic `index` values and distinct IDs.
    pub tool_calls: Vec<ToolCallResponse>,
    /// True when `parallel_tool_calls == false` and the first call has been emitted,
    /// signaling that decoding may stop immediately with `StopReason::ToolCalls`.
    pub stop_after_single_call: bool,
}

/// Per-sequence incremental parser for answer-channel tool calls.
#[derive(Debug, Default)]
pub struct ToolCallStreamState {
    buffer: String,
    next_call_index: usize,
    emitted_any_calls: bool,
    seen_any_tool_block: bool,
    emitted_any_content: bool,
}

impl ToolCallStreamState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether at least one tool call has been emitted on this sequence.
    pub fn has_emitted_calls(&self) -> bool {
        self.emitted_any_calls
    }

    /// Unconsumed answer buffer (used for mid-stream tool grammar activation).
    pub fn unconsumed_buffer(&self) -> &str {
        &self.buffer
    }

    /// Feed newly decoded answer-channel text (strictly outside reasoning blocks).
    pub fn push(
        &mut self,
        answer_delta: &str,
        matcher: &ToolCallingMatcher,
        is_final: bool,
    ) -> Result<ToolStreamStep> {
        if matches!(matcher.tool_choice(), ToolChoice::None) {
            return Ok(ToolStreamStep {
                content: (!answer_delta.is_empty()).then(|| answer_delta.to_string()),
                tool_calls: Vec::new(),
                stop_after_single_call: false,
            });
        }

        if !answer_delta.is_empty() {
            self.buffer.push_str(answer_delta);
        }

        let mut emitted_content = String::new();
        let mut emitted_calls = Vec::new();
        let mut stop_after_single_call = false;

        // Phase 1: Drain every completed closed-tag tool call block in order.
        while let Some((block_start, block_end)) = find_next_closed_block(&self.buffer) {
            let prefix = &self.buffer[..block_start];
            let block = &self.buffer[block_start..block_end];

            let parsed_calls = matcher.get_call(block).map_err(hanzo_ml::Error::msg)?;
            self.seen_any_tool_block = true;

            if !parsed_calls.is_empty() {
                if !prefix.trim().is_empty() {
                    let trimmed = if !self.emitted_any_content && !self.emitted_any_calls {
                        prefix.trim_end()
                    } else {
                        prefix.trim()
                    };
                    emitted_content.push_str(trimmed);
                    self.emitted_any_content = true;
                }

                for mut tc in parsed_calls {
                    if !matcher.parallel_tool_calls() && self.next_call_index >= 1 {
                        break;
                    }
                    tc.index = self.next_call_index;
                    self.next_call_index += 1;
                    self.emitted_any_calls = true;
                    emitted_calls.push(tc);
                }

                self.buffer.drain(..block_end);

                if !matcher.parallel_tool_calls() && self.emitted_any_calls {
                    stop_after_single_call = true;
                    break;
                }
            } else {
                // Closed tool-call tag whose payload was rejected (e.g. hallucinated tool name
                // or malformed body). Consume the block so it never stalls the stream or leaks
                // raw tool XML into assistant content; preserve any non-whitespace prose before it.
                if !prefix.trim().is_empty() {
                    emitted_content.push_str(prefix);
                    self.emitted_any_content = true;
                }
                self.buffer.drain(..block_end);
            }
        }

        if stop_after_single_call {
            return Ok(ToolStreamStep {
                content: (!emitted_content.is_empty()).then_some(emitted_content),
                tool_calls: emitted_calls,
                stop_after_single_call: true,
            });
        }

        // Phase 2: Finalization or safe incremental prose flush.
        if is_final {
            if !self.buffer.is_empty() {
                let remaining = std::mem::take(&mut self.buffer);
                let parsed_calls = matcher.get_call(&remaining).map_err(hanzo_ml::Error::msg)?;

                if !parsed_calls.is_empty() {
                    let outside = parsers::outside_calls(&remaining, matcher.tools())?;
                    if !outside.trim().is_empty() {
                        emitted_content.push_str(outside.trim());
                        self.emitted_any_content = true;
                    }
                    for mut tc in parsed_calls {
                        if !matcher.parallel_tool_calls() && self.next_call_index >= 1 {
                            break;
                        }
                        tc.index = self.next_call_index;
                        self.next_call_index += 1;
                        self.emitted_any_calls = true;
                        emitted_calls.push(tc);
                    }
                } else if !self.seen_any_tool_block || !remaining.trim().is_empty() {
                    emitted_content.push_str(&remaining);
                    self.emitted_any_content = true;
                }
            }
        } else if !self.buffer.is_empty() {
            // While between calls (after seeing at least one tool block), hold pure whitespace
            // so newlines separating `<tool_call>...</tool_call>\n<tool_call>...</tool_call>`
            // never surface as spurious `delta.content` chunks.
            if self.seen_any_tool_block && self.buffer.trim().is_empty() {
                // Keep buffered until next call, real text, or EOS.
            } else {
                let hold_from = find_hold_offset(&self.buffer, matcher, self.emitted_any_calls)?;
                if hold_from > 0 {
                    let safe = self.buffer[..hold_from].to_string();
                    self.buffer.drain(..hold_from);
                    if !self.seen_any_tool_block || !safe.trim().is_empty() {
                        emitted_content.push_str(&safe);
                        self.emitted_any_content = true;
                    }
                }
            }
        }

        Ok(ToolStreamStep {
            content: (!emitted_content.is_empty()).then_some(emitted_content),
            tool_calls: emitted_calls,
            stop_after_single_call,
        })
    }
}

/// Finds the earliest complete closed-tag tool call block `(start, end)` in `buf`.
pub(crate) fn find_next_closed_block(buf: &str) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;

    for &(open, close) in CLOSED_TAG_PAIRS {
        if let Some(start) = buf.find(open) {
            // Ensure `<tool_call>` does not match inside `<|tool_call>` (Gemma 4).
            if open == "<tool_call>" && start >= 1 && buf[..start].ends_with("|") {
                continue;
            }
            let body_start = start + open.len();
            if let Some(rel_end) = buf[body_start..].find(close) {
                let end = body_start + rel_end + close.len();
                if best.is_none_or(|(b_start, _)| start < b_start) {
                    best = Some((start, end));
                }
            }
        }
    }

    // Hunyuan `<tool_calls>[...]</tool_calls>` uses JSON-aware closing tag search so a
    // literal `</tool_calls>` inside a JSON string argument cannot close the block early.
    if let Some(start) = buf.find(parsers::hunyuan::START) {
        let rest = &buf[start + parsers::hunyuan::START.len()..];
        if let Some((_, rel_end)) = parsers::hunyuan::locate_call(rest) {
            let end = start + parsers::hunyuan::START.len() + rel_end;
            if best.is_none_or(|(b_start, _)| start < b_start) {
                best = Some((start, end));
            }
        }
    }

    best
}

/// Returns the tail of `answer` after the last completed closed tool-call block.
/// Used for mid-stream tool grammar activation in non-streaming mode so an
/// already-closed block never re-triggers grammar activation.
pub(crate) fn unclosed_tool_call_tail(answer: &str) -> &str {
    let mut rest = answer;
    while let Some((_, end)) = find_next_closed_block(rest) {
        rest = &rest[end..];
    }
    rest
}

/// Returns the byte offset in `buf` before which all text is guaranteed plain prose
/// (cannot start or be part of a tool call).
fn find_hold_offset(
    buf: &str,
    matcher: &ToolCallingMatcher,
    already_emitted_calls: bool,
) -> Result<usize> {
    let mut hold = buf.len();

    // 1. Earliest complete opener anywhere in `buf`.
    for &opener in OPENERS {
        if let Some(pos) = buf.find(opener) {
            hold = hold.min(pos);
        }
    }

    // 2. Longest trailing suffix that is a strict prefix of any known opener.
    let partial_len = trailing_partial_opener_len(buf);
    if partial_len > 0 {
        hold = hold.min(buf.len() - partial_len);
    }

    // 3. Bare JSON tool-call fallback (for non-XML models that emit raw JSON without tags).
    if !matcher.is_xml() && !already_emitted_calls && hold == buf.len() {
        let trimmed = buf.trim_start();
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            let (could_be, is_done) = matcher.prefix_could_be_tool(trimmed)?;
            if could_be || is_done {
                let ws_len = buf.len() - trimmed.len();
                hold = hold.min(ws_len);
            }
        }
    }

    Ok(hold)
}

fn trailing_partial_opener_len(buf: &str) -> usize {
    let bytes = buf.as_bytes();
    let mut max_len = 0usize;
    for &opener in OPENERS {
        let ob = opener.as_bytes();
        let limit = (ob.len().saturating_sub(1)).min(bytes.len());
        for len in (1..=limit).rev() {
            if &bytes[bytes.len() - len..] == &ob[..len] {
                if buf.is_char_boundary(bytes.len() - len) {
                    max_len = max_len.max(len);
                    break;
                }
            }
        }
    }
    max_len
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{parse_text_tools, ToolCallingMatcher, ToolChoice};
    use hanzo_llm_mcp::{Function, Tool, ToolType};
    use serde_json::json;
    use std::collections::HashSet;
    use std::sync::Arc;

    fn weather_tool() -> Tool {
        let params = serde_json::from_value(json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
            },
            "required": ["city"]
        }))
        .unwrap();
        Tool {
            tp: ToolType::Function,
            function: Function {
                name: "get_weather".into(),
                description: Some("Get weather".into()),
                parameters: Some(params),
                strict: None,
            },
        }
    }

    fn time_tool() -> Tool {
        let params = serde_json::from_value(json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }))
        .unwrap();
        Tool {
            tp: ToolType::Function,
            function: Function {
                name: "get_time".into(),
                description: Some("Get time".into()),
                parameters: Some(params),
                strict: None,
            },
        }
    }

    /// Replays `text` through `ToolCallStreamState` in chunks of `chunk_size` chars.
    fn replay_stream(
        text: &str,
        matcher: &ToolCallingMatcher,
        chunk_size: usize,
    ) -> (Option<String>, Vec<ToolCallResponse>, bool) {
        let mut state = ToolCallStreamState::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        let mut stopped_early = false;

        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + chunk_size).min(chars.len());
            let piece: String = chars[i..end].iter().collect();
            let step = state.push(&piece, matcher, false).unwrap();
            if let Some(c) = step.content {
                content.push_str(&c);
            }
            calls.extend(step.tool_calls);
            if step.stop_after_single_call {
                stopped_early = true;
                break;
            }
            i = end;
        }
        if !stopped_early {
            let final_step = state.push("", matcher, true).unwrap();
            if let Some(c) = final_step.content {
                content.push_str(&c);
            }
            calls.extend(final_step.tool_calls);
        }
        let content_opt = (!content.is_empty()).then_some(content);
        (content_opt, calls, stopped_early)
    }

    #[test]
    fn zen7_parallel_xml_tool_calls_stream_and_non_stream_parity() {
        let tools = [weather_tool()];
        let matcher = Arc::new(
            ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
                .unwrap()
                .with_xml_calls(true)
                .with_parallel_tool_calls(true),
        );

        let raw_answer = concat!(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n",
            "<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nDublin\n</parameter>\n",
            "<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>"
        );

        let (ns_content, ns_calls) = parse_text_tools(raw_answer, Some(matcher.clone())).unwrap();
        assert_eq!(ns_content, None);
        assert_eq!(ns_calls.len(), 2);
        assert_eq!(ns_calls[0].index, 0);
        assert_eq!(ns_calls[1].index, 1);
        assert_ne!(ns_calls[0].id, ns_calls[1].id);
        assert_eq!(ns_calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&ns_calls[0].function.arguments).unwrap(),
            json!({"city": "Tokyo", "unit": "celsius"})
        );
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&ns_calls[1].function.arguments).unwrap(),
            json!({"city": "Dublin", "unit": "celsius"})
        );

        // Verify parity across chunk granularities (1 char, 3 chars, 17 chars, whole)
        for chunk_size in [1, 3, 17, raw_answer.len()] {
            let (s_content, s_calls, stopped_early) =
                replay_stream(raw_answer, &matcher, chunk_size);
            assert!(
                !stopped_early,
                "parallel mode must never stop after call #1"
            );
            assert_eq!(s_content, ns_content, "chunk_size={chunk_size}");
            assert_eq!(s_calls.len(), 2, "chunk_size={chunk_size}");
            assert_eq!(s_calls[0].index, 0);
            assert_eq!(s_calls[1].index, 1);
            let ids: HashSet<&str> = s_calls.iter().map(|c| c.id.as_str()).collect();
            assert_eq!(ids.len(), 2, "parallel tool calls must have distinct IDs");
            assert_eq!(
                s_calls[0].function.arguments,
                ns_calls[0].function.arguments
            );
            assert_eq!(
                s_calls[1].function.arguments,
                ns_calls[1].function.arguments
            );
        }
    }

    #[test]
    fn parallel_tool_calls_false_stops_cleanly_after_first_call() {
        let tools = [weather_tool(), time_tool()];
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
            .unwrap()
            .with_xml_calls(true)
            .with_parallel_tool_calls(false);

        let raw = concat!(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=get_time>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"
        );

        let (content, calls, stopped_early) = replay_stream(raw, &matcher, 5);
        assert!(stopped_early);
        assert_eq!(content, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].function.name, "get_weather");
    }

    #[test]
    fn prose_before_parallel_calls_streams_cleanly_without_intercall_whitespace() {
        let tools = [weather_tool(), time_tool()];
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
            .unwrap()
            .with_xml_calls(true)
            .with_parallel_tool_calls(true);

        let raw = concat!(
            "Checking both cities now.\n",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n\n",
            "<tool_call>\n<function=get_time>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>\n"
        );

        let (content, calls, _) = replay_stream(raw, &matcher, 4);
        assert_eq!(
            content.as_deref().map(str::trim),
            Some("Checking both cities now.")
        );
        assert!(
            !content.as_deref().unwrap().contains("\n\n"),
            "inter-call blank lines must never leak into content"
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[1].function.name, "get_time");
    }

    #[test]
    fn plain_text_with_angle_brackets_never_stalls_or_corrupts() {
        let tools = [weather_tool()];
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
            .unwrap()
            .with_xml_calls(true);
        let text = "If x < 10 and <tool_not_a_call> then 2 < 3.";
        let (content, calls, _) = replay_stream(text, &matcher, 2);
        assert_eq!(content.as_deref(), Some(text));
        assert!(calls.is_empty());
    }

    #[test]
    fn mixed_valid_and_malformed_or_hallucinated_blocks_preserve_valid_calls() {
        let tools = [weather_tool()];
        let matcher = Arc::new(
            ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
                .unwrap()
                .with_xml_calls(true)
                .with_parallel_tool_calls(true),
        );

        let raw = concat!(
            "<tool_call>\n<function=nonexistent>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>{malformed json</tool_call>\n",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nDublin\n</parameter>\n</function>\n</tool_call>"
        );

        let (ns_content, ns_calls) = parse_text_tools(raw, Some(matcher.clone())).unwrap();
        assert_eq!(ns_content, None);
        assert_eq!(ns_calls.len(), 2);
        assert_eq!(ns_calls[0].index, 0);
        assert_eq!(ns_calls[1].index, 1);
        assert!(ns_calls[0].function.arguments.contains("Tokyo"));
        assert!(ns_calls[1].function.arguments.contains("Dublin"));

        let (s_content, s_calls, _) = replay_stream(raw, &matcher, 7);
        assert_eq!(s_content, None);
        assert_eq!(s_calls.len(), 2);
        assert_eq!(s_calls[0].index, 0);
        assert_eq!(s_calls[1].index, 1);
        assert_eq!(
            s_calls[0].function.arguments,
            ns_calls[0].function.arguments
        );
        assert_eq!(
            s_calls[1].function.arguments,
            ns_calls[1].function.arguments
        );
    }
}
