//! `POST /v1/decisions`: any loaded chat model as a typed, calibrated decision engine.
//!
//! The wire is Kai's (`kai serve`): a body is `{model, state, questions}` and each question is
//! `choice` (`options` as a list or a label -> description map), `boolean` / `bool` / `noul`
//! (`criteria` describing its `true` and `false` sides) or `score` (`levels`). So a client that
//! talks to Kai (`hanzo-kai`'s `POST {url}/decisions`) talks to the engine unchanged, and a
//! local `zen6-nano` answers beside, or instead of, the Kai encoder.
//!
//! Nothing is generated. Each question becomes one prompt whose options are lettered `A`, `B`,
//! …; the model takes ONE greedy step with `top_logprobs`, the probability mass on each letter is
//! read off that step and renormalised over the options (a softmax restricted to the allowed
//! answers). The answer is the argmax, its confidence the margin over the runner-up.

use std::time::Instant;

use axum::{
    extract::{Json, State},
    http::StatusCode,
    response::IntoResponse,
};
use hanzo_engine::Response;
use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    chat_completion::parse_request,
    handler_core::{create_response_channel, send_request_with_model},
    openai::ChatCompletionRequest,
    types::{ExtractedState, SharedState},
};

/// Letters an option can be named by; past this a choice is refused rather than truncated.
const LABELS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// How many alternatives the one step reports. Enough that every letter of a 26-way choice can
/// appear, so a low-ranked option still gets its own mass instead of a floor.
const TOP_LOGPROBS: usize = 20;

#[derive(Debug, Deserialize)]
pub struct DecisionBody {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub state: Value,
    pub questions: IndexMap<String, Value>,
}

/// One question, read into the options it is answered by.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Asked {
    kind: &'static str,
    instructions: String,
    /// (answer label as returned, description shown to the model)
    options: Vec<(String, String)>,
}

fn text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Read a Kai-shaped question. Unknown types are refused, never guessed.
pub(crate) fn read_question(id: &str, q: &Value) -> Result<Asked, String> {
    let kind = q.get("type").and_then(Value::as_str).unwrap_or("choice");
    let instructions = q.get("instructions").map(text).unwrap_or_default();
    let instructions = if instructions.trim().is_empty() {
        id.replace(['_', '-'], " ")
    } else {
        instructions
    };
    let listed = |v: Option<&Value>| -> Vec<(String, String)> {
        match v {
            Some(Value::Array(a)) => a.iter().map(|o| (text(o), text(o))).collect(),
            Some(Value::Object(m)) => m
                .iter()
                .map(|(k, d)| {
                    let d = text(d);
                    let shown = if d.is_empty() { k.clone() } else { format!("{k}: {d}") };
                    (k.clone(), shown)
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    let (kind, options) = match kind {
        "choice" => ("choice", listed(q.get("options"))),
        "score" => {
            let mut o = listed(q.get("levels").or_else(|| q.get("options")));
            if o.is_empty() {
                o = (1..=5).map(|i| (i.to_string(), i.to_string())).collect();
            }
            ("score", o)
        }
        "boolean" | "bool" | "noul" => {
            let crit = q.get("criteria");
            let side = |want: &str| {
                crit.and_then(Value::as_object)
                    .and_then(|m| m.iter().find(|(k, _)| k.eq_ignore_ascii_case(want)))
                    .map(|(_, v)| text(v))
                    .unwrap_or_default()
            };
            let shown = |name: &str, d: String| {
                if d.is_empty() { name.to_string() } else { format!("{name}: {d}") }
            };
            (
                "boolean",
                vec![
                    ("true".into(), shown("yes", side("true"))),
                    ("false".into(), shown("no", side("false"))),
                ],
            )
        }
        other => return Err(format!("questions.{id}: no question type {other:?}; the types are choice, boolean, score")),
    };
    if options.len() < 2 {
        return Err(format!("questions.{id}: a {kind} needs at least 2 options"));
    }
    if options.len() > LABELS.len() {
        return Err(format!("questions.{id}: at most {} options", LABELS.len()));
    }
    Ok(Asked { kind, instructions, options })
}

pub(crate) fn prompt(state: &str, asked: &Asked) -> String {
    let mut p = String::new();
    if !state.trim().is_empty() {
        p.push_str("State:\n");
        p.push_str(state.trim());
        p.push_str("\n\n");
    }
    p.push_str("Question: ");
    p.push_str(asked.instructions.trim());
    p.push_str("\n\nOptions:\n");
    for (i, (_, shown)) in asked.options.iter().enumerate() {
        p.push_str(&format!("{}. {}\n", LABELS[i] as char, shown));
    }
    p.push_str("\nReply with the letter of the single best option and nothing else.");
    p
}

/// Probability per option from one step's `top_logprobs` (`[(decoded token, logprob)]`).
/// A token counts for a letter when, trimmed of whitespace and punctuation, it IS that letter
/// (`A`, ` A`, `A.`); its mass is summed, then renormalised over the options. With no letter in
/// the top-k at all the answer is uniform, which the caller sees as zero confidence.
pub(crate) fn distribution(top: &[(String, f32)], n: usize) -> Vec<f64> {
    let mut mass = vec![0.0f64; n];
    for (tok, lp) in top {
        let t = tok.trim().trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if t.len() != 1 {
            continue;
        }
        let c = t.as_bytes()[0].to_ascii_uppercase();
        if let Some(i) = LABELS[..n].iter().position(|&l| l == c) {
            mass[i] += (*lp as f64).exp();
        }
    }
    let total: f64 = mass.iter().sum();
    if total <= 0.0 {
        return vec![1.0 / n as f64; n];
    }
    mass.iter().map(|m| m / total).collect()
}

fn answer(asked: &Asked, probs: &[f64]) -> Value {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
    let best = order[0];
    let margin = probs[best] - order.get(1).map(|&i| probs[i]).unwrap_or(0.0);
    let probabilities: serde_json::Map<String, Value> = asked
        .options
        .iter()
        .zip(probs)
        .map(|((label, _), p)| (label.clone(), json!(p)))
        .collect();
    let label = &asked.options[best].0;
    match asked.kind {
        "boolean" => json!({
            "type": "boolean",
            "value": label == "true",
            "confidence": margin,
            "probabilities": probabilities,
            "answer_confidence": probs[best],
        }),
        "score" => json!({
            "type": "score",
            "score": label.parse::<f64>().map(Value::from).unwrap_or_else(|_| json!(label)),
            "confidence": margin,
            "probabilities": probabilities,
            "answer_confidence": probs[best],
        }),
        _ => json!({
            "type": "choice",
            "choice": label,
            "confidence": margin,
            "probabilities": probabilities,
            "answer_confidence": probs[best],
        }),
    }
}

fn err(status: StatusCode, message: impl Into<String>) -> axum::response::Response {
    let message = message.into();
    (status, Json(json!({"error": {"code": status.as_u16(), "message": message}}))).into_response()
}

/// One greedy step of `model` over `content`; the step's `top_logprobs` and the token usage.
async fn one_step(
    state: &SharedState,
    model: &str,
    content: String,
) -> Result<(Vec<(String, f32)>, u64), String> {
    let req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": true,
        "top_logprobs": TOP_LOGPROBS,
        "enable_thinking": false,
        "stream": false,
    }))
    .map_err(|e| format!("building the scoring request: {e}"))?;
    let (tx, mut rx) = create_response_channel(None);
    let model_id = (model != "default").then(|| model.to_string());
    let (request, _) = parse_request(req, state.clone(), tx, None, None, None)
        .await
        .map_err(|e| e.to_string())?;
    send_request_with_model(state, request, model_id.as_deref())
        .await
        .map_err(|e| e.to_string())?;
    loop {
        match rx.recv().await {
            Some(Response::Done(resp)) => {
                let v = serde_json::to_value(&resp).map_err(|e| e.to_string())?;
                let usage = v["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
                let top = v["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                    .iter()
                    .filter_map(|t| {
                        let tok = t["bytes"].as_str().or_else(|| t["token"].as_str())?.to_string();
                        Some((tok, t["logprob"].as_f64()? as f32))
                    })
                    .collect();
                return Ok((top, usage));
            }
            Some(Response::ModelError(m, _)) => return Err(m),
            Some(Response::InternalError(e)) | Some(Response::ValidationError(e)) => {
                return Err(e.to_string())
            }
            Some(_) => continue,
            None => return Err("model pipeline closed before answering".into()),
        }
    }
}

/// `POST /v1/decisions`.
pub async fn decisions(
    State(state): ExtractedState,
    Json(body): Json<DecisionBody>,
) -> axum::response::Response {
    let started = Instant::now();
    if body.questions.is_empty() {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "questions: at least one question");
    }
    let mut asked = Vec::with_capacity(body.questions.len());
    for (id, q) in &body.questions {
        match read_question(id, q) {
            Ok(a) => asked.push((id.clone(), a)),
            Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
        }
    }
    let model = body
        .model
        .filter(|m| !m.trim().is_empty() && m != "kai")
        .or_else(|| {
            state
                .list_models_with_status()
                .ok()?
                .into_iter()
                .map(|(id, _)| id)
                .find(|id| id != "default")
        })
        .unwrap_or_else(|| "default".to_string());
    let state_text = text(&body.state);

    let mut answers = serde_json::Map::new();
    let mut input_tokens = 0u64;
    for (id, a) in &asked {
        match one_step(&state, &model, prompt(&state_text, a)).await {
            Ok((top, used)) => {
                input_tokens += used;
                answers.insert(id.clone(), answer(a, &distribution(&top, a.options.len())));
            }
            Err(e) => return err(StatusCode::BAD_GATEWAY, format!("questions.{id}: {e}")),
        }
    }
    let id = format!("dec_{:032x}", uuid::Uuid::new_v4().as_u128());
    Json(json!({
        "id": id,
        "model": model,
        "provider": "Hanzo Engine",
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        "routing": {"backend": "llm", "checkpoint": model, "reason": "next-token softmax over the allowed options"},
        "latency_ms": started.elapsed().as_secs_f64() * 1000.0,
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_kai_questions() {
        let c = read_question("tier", &json!({"type":"choice","options":["small","large"]})).unwrap();
        assert_eq!(c.options.len(), 2);
        let b = read_question("risky", &json!({"type":"boolean","criteria":{"TRUE":"deletes data"}})).unwrap();
        assert_eq!(b.options[0].0, "true");
        assert!(b.options[0].1.contains("deletes data"));
        let s = read_question("q", &json!({"type":"score"})).unwrap();
        assert_eq!(s.options.len(), 5);
        assert!(read_question("x", &json!({"type":"essay"})).is_err());
        assert!(read_question("x", &json!({"type":"choice","options":["one"]})).is_err());
    }

    #[test]
    fn softmax_is_restricted_to_the_options() {
        let top = vec![(" B".into(), -0.1f32), ("A".into(), -2.5), ("The".into(), -0.05), ("C.".into(), -9.0)];
        let p = distribution(&top, 2);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(p[1] > p[0]);
        assert_eq!(distribution(&[("hello".into(), -0.1)], 3), vec![1.0 / 3.0; 3]);
    }

    #[test]
    fn answer_shapes() {
        let b = read_question("r", &json!({"type":"boolean"})).unwrap();
        let v = answer(&b, &[0.8, 0.2]);
        assert_eq!(v["value"], json!(true));
        assert!((v["confidence"].as_f64().unwrap() - 0.6).abs() < 1e-9);
    }
}
