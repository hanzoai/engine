use crate::prompt;
use crate::row::{ms, unix, Opts, Sink};
use base64::Engine as _;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::time::Instant;

struct Reply {
    total_ms: f64,
    first_ms: f64,
    last_ms: f64,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    text: String,
}

struct Server {
    client: reqwest::blocking::Client,
    url: String,
    model: String,
    key: String,
}

impl Server {
    fn chat(&self, messages: Value, max_tokens: usize) -> anyhow::Result<Reply> {
        self.send(messages, max_tokens, None)
    }
    fn send(
        &self,
        messages: Value,
        max_tokens: usize,
        regex: Option<&str>,
    ) -> anyhow::Result<Reply> {
        let mut body = json!({
            "model": self.model, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.0, "stream": true, "stream_options": {"include_usage": true},
            "enable_thinking": false,
        });
        if let Some(r) = regex {
            body["grammar"] = json!({"type": "regex", "value": r});
        }
        let t = Instant::now();
        let res = self
            .client
            .post(format!("{}/v1/chat/completions", self.url))
            .bearer_auth(&self.key)
            .json(&body)
            .send()?;
        let status = res.status();
        anyhow::ensure!(status.is_success(), "{status}: {}", res.text()?);
        let mut r = Reply {
            total_ms: 0.0,
            first_ms: f64::NAN,
            last_ms: 0.0,
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            text: String::new(),
        };
        for line in BufReader::new(res).lines() {
            let line = line?;
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            if data.trim() == "[DONE]" {
                break;
            }
            let v: Value = serde_json::from_str(data.trim())?;
            let delta = &v["choices"][0]["delta"];
            let piece = delta["content"]
                .as_str()
                .or_else(|| delta["reasoning_content"].as_str())
                .unwrap_or("");
            if !piece.is_empty() {
                if r.first_ms.is_nan() {
                    r.first_ms = ms(t);
                }
                r.last_ms = ms(t);
                r.text.push_str(piece);
            }
            if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
                r.prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(0);
                r.completion_tokens = u["completion_tokens"].as_u64().unwrap_or(0);
                r.cached_tokens = u["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or(0);
            }
        }
        r.total_ms = ms(t);
        Ok(r)
    }
}

fn messages(system: &str, user: &str) -> Value {
    json!([{"role": "system", "content": system}, {"role": "user", "content": user}])
}

pub fn run(o: &Opts) -> anyhow::Result<()> {
    let s = Server {
        client: reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(600))
            .build()?,
        url: o.get("url")?.to_string(),
        model: o.get("model")?.to_string(),
        key: std::env::var("STEP_KEY").unwrap_or_default(),
    };
    let pid: i32 = o.get("pid")?.parse()?;
    let reps = o.num("reps", 20);
    let sink = Sink {
        base: json!({"runtime": "hanzo-engine", "model": s.model, "tag": o.or("tag", ""), "sha256": o.get("sha")?, "build": o.get("build")?, "contention": o.or("contention", "none")}),
        out: o.get("out")?.into(),
    };
    s.chat(messages(&prompt::screen(1, 10), &prompt::question(0)), 1)?;
    let base = (std::process::id() as usize) * 1000;
    for (size, elements) in [("short", o.num("short", 70)), ("long", o.num("long", 170))] {
        if o.has("first") {
            let mut v = Vec::new();
            let (mut tokens, mut cached) = (0, 0);
            for i in 0..=reps {
                let r = s.chat(
                    messages(
                        &prompt::screen(base + i + elements * 31, elements),
                        &prompt::question(i),
                    ),
                    1,
                )?;
                (tokens, cached) = (r.prompt_tokens, r.cached_tokens);
                if i > 0 {
                    v.push(r.total_ms);
                }
            }
            sink.emit(
                &format!("ttft_first_{size}"),
                "ms",
                &v,
                json!({"prompt_tokens": tokens, "cached_tokens": cached}),
                pid,
            );
        }
        if o.has("prepared") {
            let screen = prompt::screen(base + 7 + elements, elements);
            s.chat(messages(&screen, "Wait."), 1)?;
            let mut v = Vec::new();
            let (mut tokens, mut cached) = (0, 0);
            for i in 0..=reps {
                let r = s.chat(messages(&screen, &prompt::question(i)), 1)?;
                (tokens, cached) = (r.prompt_tokens, r.cached_tokens);
                if i > 0 {
                    v.push(r.total_ms);
                }
            }
            sink.emit(
                &format!("ttft_prepared_{size}"),
                "ms",
                &v,
                json!({"prompt_tokens": tokens, "cached_tokens": cached}),
                pid,
            );
        }
    }
    if o.has("decode") {
        let (mut v, mut counts) = (Vec::new(), Vec::new());
        for i in 0..=reps {
            let r = s.chat(
                messages(
                    &prompt::screen(base + 500 + i, o.num("short", 70)),
                    prompt::LONG,
                ),
                256,
            )?;
            if i > 0 && r.completion_tokens > 1 {
                v.push((r.completion_tokens - 1) as f64 / ((r.last_ms - r.first_ms) / 1e3));
                counts.push(r.completion_tokens);
            }
        }
        sink.emit(
            "decode_256",
            "tok/s",
            &v,
            json!({"completion_tokens": counts}),
            pid,
        );
    }
    if o.has("energy") {
        let one = |i: usize| -> anyhow::Result<bool> {
            let w = &crate::cases::WINDOWS[(i / 8) % 5];
            let (goal, answer) = w.goals[i % 8];
            let r = s.send(
                messages(&crate::cases::screen(w), &crate::cases::question(goal)),
                1,
                Some("[1-8]"),
            )?;
            Ok(r.text.trim() == answer.to_string())
        };
        for w in &crate::cases::WINDOWS {
            s.chat(messages(&crate::cases::screen(w), "Wait."), 1)?;
        }
        let mut correct = 0;
        for i in 0..40 {
            correct += usize::from(one(i)?);
        }
        let seconds = o.num("seconds", 60) as u64;
        let (start, from) = (Instant::now(), unix());
        let mut v = Vec::new();
        while start.elapsed().as_secs() < seconds {
            let t = Instant::now();
            one(v.len())?;
            v.push(ms(t));
        }
        let to = unix();
        std::thread::sleep(std::time::Duration::from_secs(3));
        let idle_from = unix();
        std::thread::sleep(std::time::Duration::from_secs(o.num("idle", 60) as u64));
        let idle_to = unix();
        sink.emit("energy", "ms", &v, json!({"busy_from": from, "busy_to": to, "idle_from": idle_from, "idle_to": idle_to, "decisions": v.len(), "correct_of_40": correct}), pid);
    }
    if o.has("image") {
        let png = base64::engine::general_purpose::STANDARD.encode(std::fs::read(o.get("image")?)?);
        let mut v = Vec::new();
        let mut text = String::new();
        let mut tokens = 0;
        for i in 0..=reps {
            let m = json!([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png}")}},
                {"type": "text", "text": format!("{} ({i})", prompt::LOOK)}]}]);
            let r = s.chat(m, 48)?;
            (text, tokens) = (r.text, r.prompt_tokens);
            if i > 0 {
                v.push(r.total_ms);
            }
        }
        sink.emit(
            "screenshot",
            "ms",
            &v,
            json!({"prompt_tokens": tokens, "answer": text}),
            pid,
        );
    }
    Ok(())
}
