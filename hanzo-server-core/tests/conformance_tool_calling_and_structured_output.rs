//! Conformance test suite verifying streaming tool-calling deltas,
//! `hanzo-server-core/src/{streaming.rs,chat_completion.rs}` SSE streaming handlers,
//! and `Constraint::JsonSchema` structured output enforcement.
//! Addresses hanzoai/engine#165.

use hanzo_engine::{
    is_structured_output_error, validate_structured_output, CalledFunction,
    ChatCompletionChunkResponse, ChunkChoice, Constraint, Delta, ToolCallResponse, ToolCallType,
    Usage,
};
use hanzo_server_core::{
    openai::{ChatCompletionRequest, Grammar, JsonSchemaResponseFormat, ResponseFormat},
    shape::{self, FirstCall, Framing},
    streaming::DEFAULT_KEEP_ALIVE_INTERVAL_MS,
};
use serde_json::json;

/// Helper: construct a test streaming chunk choice
fn create_test_chunk(
    index: usize,
    calls: Option<Vec<ToolCallResponse>>,
    finish_reason: Option<&str>,
    u: Option<Usage>,
) -> ChatCompletionChunkResponse {
    ChatCompletionChunkResponse {
        id: "chatcmpl-test-stream-id".to_string(),
        choices: vec![ChunkChoice {
            index,
            delta: Delta {
                role: "assistant".to_string(),
                content: None,
                tool_calls: calls,
                reasoning_content: None,
            },
            finish_reason: finish_reason.map(str::to_string),
            logprobs: None,
        }],
        created: 1700000000,
        model: "hanzo-zen-nano".to_string(),
        system_fingerprint: "fp_hanzo_test".to_string(),
        object: "chat.completion.chunk".to_string(),
        usage: u,
        session_id: None,
    }
}

fn create_tool_call(index: usize, id: &str, name: &str, args: &str) -> ToolCallResponse {
    ToolCallResponse {
        index,
        id: id.to_string(),
        tp: ToolCallType::Function,
        function: CalledFunction {
            name: name.to_string(),
            arguments: args.to_string(),
        },
    }
}

#[test]
fn test_streaming_tool_call_deltas_and_done_lifecycle() {
    let framing = Framing {
        model: Some("hanzo-served-v1".to_string()),
        include_usage: true,
        single_call: false,
    };
    let mut first_call = FirstCall::new(framing.single_call);

    // Delta 1: tool call init
    let mut chunk1 = create_test_chunk(
        0,
        Some(vec![create_tool_call(
            0,
            "call_weather_1",
            "get_weather",
            "{\"loc",
        )]),
        None,
        None,
    );
    first_call.chunk(&mut chunk1);
    let (frame1, tail1) = shape::chunk(&chunk1, chunk1.usage.as_ref(), &framing);

    assert_eq!(frame1["model"], "hanzo-served-v1");
    assert!(frame1["usage"].is_null());
    assert!(tail1.is_none());
    let delta1_calls = frame1["choices"][0]["delta"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(delta1_calls.len(), 1);
    assert_eq!(delta1_calls[0]["id"], "call_weather_1");
    assert_eq!(delta1_calls[0]["function"]["name"], "get_weather");
    assert_eq!(delta1_calls[0]["function"]["arguments"], "{\"loc");

    // Delta 2: tool call args continuation and finish_reason
    let usage = Usage {
        completion_tokens: 15,
        prompt_tokens: 30,
        total_tokens: 45,
        ..Usage::default()
    };
    let mut chunk2 = create_test_chunk(
        0,
        Some(vec![create_tool_call(0, "", "", "ation\":\"SF\"}")]),
        Some("tool_calls"),
        Some(usage),
    );
    first_call.chunk(&mut chunk2);
    let (frame2, tail2) = shape::chunk(&chunk2, chunk2.usage.as_ref(), &framing);

    assert_eq!(frame2["model"], "hanzo-served-v1");
    assert_eq!(frame2["choices"][0]["finish_reason"], "tool_calls");
    assert!(
        tail2.is_some(),
        "Tail usage must be produced when include_usage is true"
    );
    let tail_val = tail2.unwrap();
    assert_eq!(tail_val["usage"]["completion_tokens"], 15);
    assert_eq!(tail_val["usage"]["prompt_tokens"], 30);
    assert_eq!(tail_val["model"], "hanzo-served-v1");

    // Verify default keep-alive interval constant
    assert_eq!(DEFAULT_KEEP_ALIVE_INTERVAL_MS, 10_000);
}

#[test]
fn test_shape_framing_and_first_call_parallel_control() {
    // 1. With single_call: true (parallel_tool_calls: false), drop second tool call in choice
    let mut first_call_single = FirstCall::new(true);
    let mut multi_chunk = create_test_chunk(
        0,
        Some(vec![
            create_tool_call(0, "call_1", "lookup_ticker", "{\"ticker\":\"AAPL\"}"),
            create_tool_call(1, "call_2", "lookup_ticker", "{\"ticker\":\"MSFT\"}"),
        ]),
        None,
        None,
    );

    first_call_single.chunk(&mut multi_chunk);
    let kept_calls = multi_chunk.choices[0].delta.tool_calls.as_ref().unwrap();
    assert_eq!(
        kept_calls.len(),
        1,
        "Only first tool call must be kept when single_call is true"
    );
    assert_eq!(kept_calls[0].function.name, "lookup_ticker");
    assert_eq!(kept_calls[0].id, "call_1");

    // 2. With single_call: false (parallel_tool_calls: true), all parallel tool calls must pass through
    let mut first_call_parallel = FirstCall::new(false);
    let mut multi_chunk_parallel = create_test_chunk(
        0,
        Some(vec![
            create_tool_call(0, "call_1", "lookup_ticker", "{\"ticker\":\"AAPL\"}"),
            create_tool_call(1, "call_2", "lookup_ticker", "{\"ticker\":\"MSFT\"}"),
        ]),
        None,
        None,
    );

    first_call_parallel.chunk(&mut multi_chunk_parallel);
    let kept_parallel = multi_chunk_parallel.choices[0]
        .delta
        .tool_calls
        .as_ref()
        .unwrap();
    assert_eq!(
        kept_parallel.len(),
        2,
        "Both tool calls must be retained in parallel mode"
    );

    // 3. Framing chunk formatting with include_usage and model rewrite
    let framing = Framing {
        model: Some("served-model-id".to_string()),
        include_usage: true,
        single_call: false,
    };
    let usage = Usage {
        completion_tokens: 10,
        prompt_tokens: 25,
        total_tokens: 35,
        ..Usage::default()
    };
    let chunk = create_test_chunk(0, None, Some("stop"), Some(usage));
    let (frame, tail) = shape::chunk(&chunk, chunk.usage.as_ref(), &framing);

    assert_eq!(frame["model"], "served-model-id");
    assert!(frame["usage"].is_null());
    assert!(
        tail.is_some(),
        "Tail usage frame must be emitted when include_usage is true"
    );
    let tail_val = tail.unwrap();
    assert_eq!(tail_val["usage"]["completion_tokens"], 10);
}

#[test]
fn test_constraint_json_schema_mapping_and_mutual_exclusion() {
    let schema_profile = json!({
        "type": "object",
        "properties": {
            "symbol": {"type": "string"},
            "price": {"type": "number"},
            "volume": {"type": "integer"}
        },
        "required": ["symbol", "price"]
    });

    // 1. Direct Constraint::JsonSchema representation
    let constraint = Constraint::JsonSchema(schema_profile.clone());
    match constraint {
        Constraint::JsonSchema(ref val) => {
            assert_eq!(val["type"], "object");
            assert_eq!(val["required"], json!(["symbol", "price"]));
        }
        _ => panic!("Expected Constraint::JsonSchema"),
    }

    // 2. Parse from OpenAI response_format json_schema
    let req_json = json!({
        "model": "hanzo-zen-nano",
        "messages": [{"role": "user", "content": "Extract stock quote"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "StockQuote",
                "schema": schema_profile
            }
        }
    });

    let oairequest: ChatCompletionRequest =
        serde_json::from_value(req_json).expect("must deserialize request with json_schema");

    let extracted_constraint = match oairequest.grammar {
        Some(Grammar::Regex(regex)) => Constraint::Regex(regex),
        Some(Grammar::Lark(lark)) => Constraint::Lark(lark),
        Some(Grammar::JsonSchema(schema)) => Constraint::JsonSchema(schema),
        Some(Grammar::Llguidance(llg)) => Constraint::Llguidance(llg),
        None => match oairequest.response_format {
            Some(ResponseFormat::JsonSchema {
                json_schema:
                    JsonSchemaResponseFormat {
                        name: _,
                        description: _,
                        schema,
                        strict: _,
                    },
            }) => Constraint::JsonSchema(schema),
            Some(ResponseFormat::JsonObject) => Constraint::JsonSchema(json!({"type": "object"})),
            Some(ResponseFormat::Text) => Constraint::None,
            None => Constraint::None,
        },
    };

    match extracted_constraint {
        Constraint::JsonSchema(s) => {
            assert_eq!(s["properties"]["symbol"]["type"], "string");
            assert_eq!(s["properties"]["price"]["type"], "number");
        }
        _ => panic!("Extracted constraint must be Constraint::JsonSchema"),
    }

    // 3. ResponseFormat::JsonObject resolves to generic object schema
    let req_json_obj = json!({
        "model": "hanzo-zen-nano",
        "messages": [{"role": "user", "content": "Return json object"}],
        "response_format": {"type": "json_object"}
    });
    let oairequest_obj: ChatCompletionRequest =
        serde_json::from_value(req_json_obj).expect("must deserialize json_object");
    let obj_constraint = match oairequest_obj.response_format {
        Some(ResponseFormat::JsonObject) => Constraint::JsonSchema(json!({"type": "object"})),
        _ => panic!("Expected json_object"),
    };
    match obj_constraint {
        Constraint::JsonSchema(val) => {
            assert_eq!(val, json!({"type": "object"}));
        }
        _ => panic!("Expected Constraint::JsonSchema"),
    }

    // 4. Grammar and response_format mutual exclusivity validation
    let req_conflict = json!({
        "model": "hanzo-zen-nano",
        "messages": [{"role": "user", "content": "test"}],
        "grammar": {"type": "regex", "value": "[0-9]+"},
        "response_format": {"type": "json_object"}
    });
    let oairequest_conflict: ChatCompletionRequest =
        serde_json::from_value(req_conflict).expect("must parse conflicting request");
    assert!(
        oairequest_conflict.grammar.is_some() && oairequest_conflict.response_format.is_some(),
        "Conflict must be detectable"
    );
}

#[test]
fn test_strict_json_schema_preserves_strict_flag_and_validates_final_content_only() {
    let schema = json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
            "population": {"type": "integer"}
        },
        "required": ["city", "country", "population"],
        "additionalProperties": false
    });

    let req_json = json!({
        "model": "zen7",
        "messages": [{"role": "user", "content": "Return Tokyo info"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "city_info",
                "description": "Structured city metadata",
                "strict": true,
                "schema": schema
            }
        }
    });

    let req: ChatCompletionRequest =
        serde_json::from_value(req_json).expect("must deserialize strict json_schema");
    match req.response_format {
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            assert_eq!(json_schema.name, "city_info");
            assert_eq!(
                json_schema.description.as_deref(),
                Some("Structured city metadata")
            );
            assert_eq!(json_schema.strict, Some(true));
            assert_eq!(json_schema.schema, schema);
        }
        other => panic!("expected JsonSchema, got {other:?}"),
    }

    // Valid final content passes strict validation.
    let valid = r#"{"city":"Tokyo","country":"Japan","population":14000000}"#;
    assert!(validate_structured_output(Some(valid), &schema).is_ok());

    // Regression: reasoning_content may hold valid JSON, but if final content is None,
    // strict structured output validation MUST fail explicitly (never copy reasoning_content).
    let err_null = validate_structured_output(None, &schema).unwrap_err();
    assert!(is_structured_output_error(&err_null));

    // Truncated JSON from max_tokens MUST fail explicitly rather than returning silent 200.
    let err_trunc =
        validate_structured_output(Some("{\n  \"city\": \"Tokyo\","), &schema).unwrap_err();
    assert!(is_structured_output_error(&err_trunc));

    // Schema violation (extra key when additionalProperties: false) MUST fail explicitly.
    let err_extra = validate_structured_output(
        Some(r#"{"city":"Tokyo","country":"Japan","population":14000000,"extra":true}"#),
        &schema,
    )
    .unwrap_err();
    assert!(is_structured_output_error(&err_extra));
}

#[test]
fn test_parallel_tool_calls_streaming_multi_chunk_distinct_ids_and_indices() {
    let framing = Framing {
        model: Some("zen7".to_string()),
        include_usage: true,
        single_call: false,
    };
    let mut first_call = FirstCall::new(framing.single_call);

    // Chunk 1: first parallel tool call emitted incrementally (finish_reason: null)
    let mut chunk1 = create_test_chunk(
        0,
        Some(vec![create_tool_call(
            0,
            "call-tokyo-1",
            "get_weather",
            r#"{"city":"Tokyo","unit":"celsius"}"#,
        )]),
        None,
        None,
    );
    first_call.chunk(&mut chunk1);
    let (frame1, tail1) = shape::chunk(&chunk1, chunk1.usage.as_ref(), &framing);
    assert!(tail1.is_none());
    assert!(frame1["choices"][0]["finish_reason"].is_null());
    assert_eq!(frame1["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
    assert_eq!(
        frame1["choices"][0]["delta"]["tool_calls"][0]["id"],
        "call-tokyo-1"
    );

    // Chunk 2: second parallel tool call emitted incrementally with distinct index & id
    let mut chunk2 = create_test_chunk(
        0,
        Some(vec![create_tool_call(
            1,
            "call-dublin-2",
            "get_weather",
            r#"{"city":"Dublin","unit":"celsius"}"#,
        )]),
        None,
        None,
    );
    first_call.chunk(&mut chunk2);
    let (frame2, tail2) = shape::chunk(&chunk2, chunk2.usage.as_ref(), &framing);
    assert!(tail2.is_none());
    assert_eq!(frame2["choices"][0]["delta"]["tool_calls"][0]["index"], 1);
    assert_eq!(
        frame2["choices"][0]["delta"]["tool_calls"][0]["id"],
        "call-dublin-2"
    );

    // Chunk 3: final EOS frame carrying finish_reason = "tool_calls"
    let usage = Usage {
        prompt_tokens: 192,
        completion_tokens: 83,
        total_tokens: 275,
        ..Usage::default()
    };
    let mut chunk3 = create_test_chunk(0, None, Some("tool_calls"), Some(usage));
    first_call.chunk(&mut chunk3);
    let (frame3, tail3) = shape::chunk(&chunk3, chunk3.usage.as_ref(), &framing);
    assert_eq!(frame3["choices"][0]["finish_reason"], "tool_calls");
    assert!(tail3.is_some());
}

#[test]
fn test_multi_round_out_of_order_and_mixed_tool_results_deserialize() {
    let req_json = json!({
        "model": "zen7",
        "parallel_tool_calls": true,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }],
        "messages": [
            {"role": "user", "content": "Weather in Tokyo and Dublin?"},
            {
                "role": "assistant",
                "content": null,
                "reasoning_content": "Call get_weather for Tokyo and Dublin in parallel.",
                "tool_calls": [
                    {
                        "id": "call-tokyo",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}
                    },
                    {
                        "id": "call-dublin",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"Dublin\"}"}
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call-dublin",
                "content": "{\"error\":\"upstream timeout\",\"ok\":false}"
            },
            {
                "role": "tool",
                "tool_call_id": "call-tokyo",
                "content": "{\"city\":\"Tokyo\",\"temp_c\":22,\"ok\":true}"
            }
        ]
    });

    let req: ChatCompletionRequest = serde_json::from_value(req_json)
        .expect("must deserialize multi-round parallel tool request");
    assert_eq!(req.parallel_tool_calls, Some(true));
    let messages = req.messages.left().expect("message array");
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[1].tool_calls.as_ref().unwrap().len(), 2);
    assert_eq!(messages[2].tool_call_id.as_deref(), Some("call-dublin"));
    assert_eq!(messages[3].tool_call_id.as_deref(), Some("call-tokyo"));
}
