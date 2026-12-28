//! Gemma 4 over a cases file of `{system, user, targets, answer}` rows, one JSON line a case:
//! the candidates' logits, the greedy continuation and the time of the choice.
//! `gemma <model dir> <cache dir> <cases.json> <neural|cpu> <tokens>`

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    use std::path::Path;
    use std::time::Instant;

    use hanzo_npu::{gemma::Gemma, GemmaModel, Times};
    use serde_json::{json, Value};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, cache, cases, units, tokens] = args.as_slice() else {
        anyhow::bail!("usage: gemma <model> <cache> <cases.json> <neural|cpu> <tokens>");
    };
    let model = Path::new(model);
    let tokens: usize = tokens.parse()?;
    std::fs::create_dir_all(cache)?;
    let tokenizer = tokenizers::Tokenizer::from_file(model.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let ids = |text: &str| -> anyhow::Result<Vec<usize>> {
        let encoded = tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(encoded.get_ids().iter().map(|&i| i as usize).collect())
    };
    let cases: Vec<Value> = serde_json::from_slice(&std::fs::read(cases)?)?;
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();

    let start = Instant::now();
    let shape = Gemma::read(model, 64, 4096)?;
    let engine = GemmaModel::load(model, Path::new(cache), shape, units == "neural")?;
    eprintln!("load {:.1} s", start.elapsed().as_secs_f64());
    eprintln!("{:?}", engine.placement()?);

    let mut systems: Vec<String> = Vec::new();
    let mut sessions = Vec::new();
    for (row, case) in cases.iter().enumerate() {
        let system = text(&case["system"]);
        let at = match systems.iter().position(|s| *s == system) {
            Some(at) => at,
            None => {
                // 2 is the start-of-sequence token.
                let mut prefix = vec![2];
                prefix.extend(ids(&format!(
                    "<|turn>system\n{system}<turn|>\n<|turn>user\n"
                ))?);
                let mut session = engine.session()?;
                let start = Instant::now();
                session.push(&prefix)?;
                eprintln!(
                    "prepare {} tokens {:.0} ms",
                    prefix.len(),
                    start.elapsed().as_secs_f64() * 1e3
                );
                systems.push(system);
                sessions.push(session);
                systems.len() - 1
            }
        };
        let question = ids(&format!("{}<turn|>\n<|turn>model\n", text(&case["user"])))?;
        let targets = case["targets"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("a case has no targets"))?;
        let candidates = targets
            .iter()
            .map(|t| Ok(ids(&text(t))?[0]))
            .collect::<anyhow::Result<Vec<_>>>()?;
        sessions[at].times = Times::default();
        let start = Instant::now();
        let scores = sessions[at].choose(&question, &candidates)?;
        let took = start.elapsed().as_secs_f64() * 1e3;
        let t = sessions[at].times;
        let best = (1..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
        // 1 ends the sequence and 106 the turn.
        let generated = sessions[at].greedy(&question, tokens, &[1, 106])?;
        let words: Vec<u32> = generated.iter().map(|&t| t as u32).collect();
        let answer = tokenizer
            .decode(&words, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        println!(
            "{}",
            json!({"case": row, "scores": scores, "pick": text(&targets[best]),
                "answer": case["answer"], "text": answer, "ids": generated,
                "question_tokens": question.len(), "choose_ms": took,
                "stages": {"calls": t.calls, "embed": t.embed, "inputs": t.inputs, "ple": t.ple,
                    "layers": t.layers, "memory": t.memory, "head": t.head}})
        );
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("the Neural Engine is on macOS");
}
