//! Strict structured-output validation (`response_format: json_schema` / `json_object`).
//!
//! Validates final assistant `content` (never `reasoning_content`) against the
//! requested JSON Schema so incomplete, truncated, empty, or schema-violating
//! completions surface an explicit error instead of a silent HTTP 200 with
//! `content: null` or malformed JSON.

use regex::Regex;
use serde_json::Value;

/// Prefix carried by structured-output validation errors returned through `Response::ModelError`.
pub const STRUCTURED_OUTPUT_ERROR_PREFIX: &str = "structured output failed validation:";

/// Returns `true` when a `Response::ModelError` message originated from structured-output validation.
pub fn is_structured_output_error(message: &str) -> bool {
    message.starts_with(STRUCTURED_OUTPUT_ERROR_PREFIX)
}

/// Validates final assistant `content` against `schema`.
///
/// Never inspects or falls back to `reasoning_content`: callers must pass only
/// the final answer channel (`content`).
pub fn validate_structured_output(content: Option<&str>, schema: &Value) -> Result<(), String> {
    let raw = match content.map(str::trim) {
        Some(s) if !s.is_empty() => s,
        _ => {
            return Err(format!(
                "{STRUCTURED_OUTPUT_ERROR_PREFIX} final content is empty (no structured JSON emitted)"
            ));
        }
    };

    let parsed: Value = serde_json::from_str(raw).map_err(|err| {
        format!("{STRUCTURED_OUTPUT_ERROR_PREFIX} output is not valid JSON: {err}")
    })?;

    validate_value(&parsed, schema, schema, "$", 0)
        .map_err(|reason| format!("{STRUCTURED_OUTPUT_ERROR_PREFIX} {reason}"))
}

const MAX_VALIDATION_DEPTH: usize = 64;

fn validate_value(
    instance: &Value,
    schema: &Value,
    root: &Value,
    path: &str,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_VALIDATION_DEPTH {
        return Err(format!("{path}: schema validation exceeded max depth"));
    }

    match schema {
        Value::Bool(true) => return Ok(()),
        Value::Bool(false) => {
            return Err(format!("{path}: value disallowed by false schema"));
        }
        Value::Object(_) => {}
        _ => return Ok(()),
    }

    let obj = schema.as_object().expect("checked object");

    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        if let Some(target) = resolve_json_pointer(root, ref_str) {
            validate_value(instance, target, root, path, depth + 1)?;
        }
    }

    if let Some(const_val) = obj.get("const") {
        if instance != const_val {
            return Err(format!(
                "{path}: expected constant {const_val}, got {instance}"
            ));
        }
    }

    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array) {
        if !enum_vals.iter().any(|v| v == instance) {
            return Err(format!("{path}: value {instance} is not in enum"));
        }
    }

    if let Some(type_spec) = obj.get("type") {
        if !matches_type_spec(instance, type_spec) {
            return Err(format!(
                "{path}: expected type {type_spec}, got {}",
                json_type_name(instance)
            ));
        }
    }

    if let Some(all_of) = obj.get("allOf").and_then(Value::as_array) {
        for sub in all_of {
            validate_value(instance, sub, root, path, depth + 1)?;
        }
    }

    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        if !any_of
            .iter()
            .any(|sub| validate_value(instance, sub, root, path, depth + 1).is_ok())
        {
            return Err(format!("{path}: value did not match anyOf schema"));
        }
    }

    if let Some(one_of) = obj.get("oneOf").and_then(Value::as_array) {
        let matched = one_of
            .iter()
            .filter(|sub| validate_value(instance, sub, root, path, depth + 1).is_ok())
            .count();
        if matched != 1 {
            return Err(format!(
                "{path}: value matched {matched} schemas in oneOf (expected exactly 1)"
            ));
        }
    }

    if let Some(not_schema) = obj.get("not") {
        if validate_value(instance, not_schema, root, path, depth + 1).is_ok() {
            return Err(format!("{path}: value matched disallowed `not` schema"));
        }
    }

    match instance {
        Value::Object(map) => validate_object(map, obj, root, path, depth)?,
        Value::Array(items) => validate_array(items, obj, root, path, depth)?,
        Value::String(s) => validate_string(s, obj, path)?,
        Value::Number(n) => validate_number(n, obj, path)?,
        Value::Bool(_) | Value::Null => {}
    }

    Ok(())
}

fn validate_object(
    map: &serde_json::Map<String, Value>,
    schema: &serde_json::Map<String, Value>,
    root: &Value,
    path: &str,
    depth: usize,
) -> Result<(), String> {
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for req in required {
            if let Some(key) = req.as_str() {
                if !map.contains_key(key) {
                    return Err(format!("{path}: missing required property `{key}`"));
                }
            }
        }
    }

    if let Some(min_props) = schema.get("minProperties").and_then(Value::as_u64) {
        if (map.len() as u64) < min_props {
            return Err(format!(
                "{path}: object has {} properties, expected at least {min_props}",
                map.len()
            ));
        }
    }

    if let Some(max_props) = schema.get("maxProperties").and_then(Value::as_u64) {
        if (map.len() as u64) > max_props {
            return Err(format!(
                "{path}: object has {} properties, expected at most {max_props}",
                map.len()
            ));
        }
    }

    let properties = schema.get("properties").and_then(Value::as_object);
    let additional = schema.get("additionalProperties");

    for (key, value) in map {
        let child_path = format!("{path}.{key}");
        if let Some(prop_schema) = properties.and_then(|p| p.get(key)) {
            validate_value(value, prop_schema, root, &child_path, depth + 1)?;
        } else if let Some(add_schema) = additional {
            match add_schema {
                Value::Bool(true) => {}
                Value::Bool(false) => {
                    return Err(format!(
                        "{path}: additional property `{key}` is not allowed"
                    ));
                }
                other => {
                    validate_value(value, other, root, &child_path, depth + 1)?;
                }
            }
        }
    }

    Ok(())
}

fn validate_array(
    items: &[Value],
    schema: &serde_json::Map<String, Value>,
    root: &Value,
    path: &str,
    depth: usize,
) -> Result<(), String> {
    if let Some(min_items) = schema.get("minItems").and_then(Value::as_u64) {
        if (items.len() as u64) < min_items {
            return Err(format!(
                "{path}: array length {} is less than minItems {min_items}",
                items.len()
            ));
        }
    }

    if let Some(max_items) = schema.get("maxItems").and_then(Value::as_u64) {
        if (items.len() as u64) > max_items {
            return Err(format!(
                "{path}: array length {} exceeds maxItems {max_items}",
                items.len()
            ));
        }
    }

    if schema
        .get("uniqueItems")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        for i in 0..items.len() {
            for j in (i + 1)..items.len() {
                if items[i] == items[j] {
                    return Err(format!(
                        "{path}: duplicate array item at indices {i} and {j}"
                    ));
                }
            }
        }
    }

    if let Some(prefix_items) = schema.get("prefixItems").and_then(Value::as_array) {
        for (i, sub) in prefix_items.iter().enumerate() {
            if let Some(item) = items.get(i) {
                validate_value(item, sub, root, &format!("{path}[{i}]"), depth + 1)?;
            }
        }
    }

    if let Some(item_schema) = schema.get("items") {
        match item_schema {
            Value::Array(tuple_schemas) => {
                for (i, sub) in tuple_schemas.iter().enumerate() {
                    if let Some(item) = items.get(i) {
                        validate_value(item, sub, root, &format!("{path}[{i}]"), depth + 1)?;
                    }
                }
            }
            single => {
                let start = schema
                    .get("prefixItems")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                for (i, item) in items.iter().enumerate().skip(start) {
                    validate_value(item, single, root, &format!("{path}[{i}]"), depth + 1)?;
                }
            }
        }
    }

    Ok(())
}

fn validate_string(
    s: &str,
    schema: &serde_json::Map<String, Value>,
    path: &str,
) -> Result<(), String> {
    let char_len = s.chars().count() as u64;
    if let Some(min_len) = schema.get("minLength").and_then(Value::as_u64) {
        if char_len < min_len {
            return Err(format!(
                "{path}: string length {char_len} is less than minLength {min_len}"
            ));
        }
    }
    if let Some(max_len) = schema.get("maxLength").and_then(Value::as_u64) {
        if char_len > max_len {
            return Err(format!(
                "{path}: string length {char_len} exceeds maxLength {max_len}"
            ));
        }
    }
    if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
        if let Ok(re) = Regex::new(pattern) {
            if !re.is_match(s) {
                return Err(format!("{path}: string does not match pattern `{pattern}`"));
            }
        }
    }
    Ok(())
}

fn validate_number(
    n: &serde_json::Number,
    schema: &serde_json::Map<String, Value>,
    path: &str,
) -> Result<(), String> {
    let Some(val) = n.as_f64() else {
        return Ok(());
    };
    if let Some(min) = schema.get("minimum").and_then(Value::as_f64) {
        if val < min {
            return Err(format!("{path}: {val} is less than minimum {min}"));
        }
    }
    if let Some(max) = schema.get("maximum").and_then(Value::as_f64) {
        if val > max {
            return Err(format!("{path}: {val} exceeds maximum {max}"));
        }
    }
    if let Some(ex_min) = schema.get("exclusiveMinimum").and_then(Value::as_f64) {
        if val <= ex_min {
            return Err(format!("{path}: {val} must be > exclusiveMinimum {ex_min}"));
        }
    }
    if let Some(ex_max) = schema.get("exclusiveMaximum").and_then(Value::as_f64) {
        if val >= ex_max {
            return Err(format!("{path}: {val} must be < exclusiveMaximum {ex_max}"));
        }
    }
    if let Some(mult) = schema.get("multipleOf").and_then(Value::as_f64) {
        if mult > 0.0 {
            let rem = (val / mult - (val / mult).round()).abs();
            if rem > 1e-9 {
                return Err(format!("{path}: {val} is not a multipleOf {mult}"));
            }
        }
    }
    Ok(())
}

fn matches_type_spec(instance: &Value, spec: &Value) -> bool {
    match spec {
        Value::String(s) => matches_single_type(instance, s),
        Value::Array(arr) => arr
            .iter()
            .filter_map(Value::as_str)
            .any(|t| matches_single_type(instance, t)),
        _ => true,
    }
}

fn matches_single_type(instance: &Value, expected: &str) -> bool {
    match expected {
        "null" => instance.is_null(),
        "boolean" => instance.is_boolean(),
        "string" => instance.is_string(),
        "array" => instance.is_array(),
        "object" => instance.is_object(),
        "number" => instance.is_number(),
        "integer" => match instance {
            Value::Number(n) => {
                n.is_i64()
                    || n.is_u64()
                    || n.as_f64()
                        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
            _ => false,
        },
        _ => true,
    }
}

fn json_type_name(instance: &Value) -> &'static str {
    match instance {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn resolve_json_pointer<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let pointer = reference.strip_prefix('#')?;
    if pointer.is_empty() {
        return Some(root);
    }
    root.pointer(pointer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn city_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "city": {"type": "string", "minLength": 1},
                "country": {"type": "string"},
                "population": {"type": "integer", "minimum": 0}
            },
            "required": ["city", "country", "population"],
            "additionalProperties": false
        })
    }

    #[test]
    fn valid_strict_json_schema_passes() {
        let content = r#"{"city":"Tokyo","country":"Japan","population":14000000}"#;
        assert!(validate_structured_output(Some(content), &city_schema()).is_ok());
    }

    #[test]
    fn empty_or_null_content_fails_explicitly() {
        let err_none = validate_structured_output(None, &city_schema()).unwrap_err();
        assert!(is_structured_output_error(&err_none));
        assert!(err_none.contains("empty"));

        let err_ws = validate_structured_output(Some("   \n "), &city_schema()).unwrap_err();
        assert!(is_structured_output_error(&err_ws));
    }

    #[test]
    fn truncated_or_malformed_json_fails_explicitly() {
        let truncated = "{\n  \"city\": \"Tokyo\",";
        let err = validate_structured_output(Some(truncated), &city_schema()).unwrap_err();
        assert!(is_structured_output_error(&err));
        assert!(err.contains("not valid JSON"));
    }

    #[test]
    fn schema_violations_fail_explicitly() {
        // Missing required key
        let missing = r#"{"city":"Tokyo","country":"Japan"}"#;
        let err = validate_structured_output(Some(missing), &city_schema()).unwrap_err();
        assert!(err.contains("population"));

        // Additional property disallowed
        let extra = r#"{"city":"Tokyo","country":"Japan","population":14000000,"extra":1}"#;
        let err = validate_structured_output(Some(extra), &city_schema()).unwrap_err();
        assert!(err.contains("additional property"));

        // Wrong type (float for integer)
        let wrong_type = r#"{"city":"Tokyo","country":"Japan","population":14.5}"#;
        let err = validate_structured_output(Some(wrong_type), &city_schema()).unwrap_err();
        assert!(err.contains("integer"));
    }

    #[test]
    fn json_object_schema_rejects_non_object_values() {
        let obj_schema = json!({"type": "object"});
        assert!(validate_structured_output(Some(r#"{"ok":true}"#), &obj_schema).is_ok());
        assert!(validate_structured_output(Some("[1, 2, 3]"), &obj_schema).is_err());
        assert!(validate_structured_output(Some("\"hello\""), &obj_schema).is_err());
    }

    #[test]
    fn resolves_refs_and_combinators() {
        let schema = json!({
            "$defs": {
                "tag": {"type": "string", "pattern": "^[a-z]+$"}
            },
            "type": "object",
            "properties": {
                "tags": {"type": "array", "items": {"$ref": "#/$defs/tag"}, "minItems": 1},
                "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}
            },
            "required": ["tags", "note"],
            "additionalProperties": false
        });
        assert!(validate_structured_output(
            Some(r#"{"tags":["fast","safe"],"note":null}"#),
            &schema
        )
        .is_ok());
        assert!(
            validate_structured_output(Some(r#"{"tags":["BAD"],"note":null}"#), &schema).is_err()
        );
    }
}
