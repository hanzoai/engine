//! Choice-of-N on the Neural Engine, over a cases file of `{system, user, targets, answer}` rows.
//! `choose <model dir> <cache dir> <cases.json> [busy seconds] [idle seconds]`
//! Each distinct system text is prepared once. `mark` lines carry Unix times, to line up with a
//! power log.

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    use std::path::Path;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use serde_json::Value;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, cache, cases, rest @ ..] = args.as_slice() else {
        anyhow::bail!("usage: choose <model> <cache> <cases.json> [busy s] [idle s]");
    };
    let seconds =
        |i: usize| -> anyhow::Result<u64> { Ok(rest.get(i).map_or(Ok(0), |s| s.parse())?) };
    let (busy, idle) = (seconds(0)?, seconds(1)?);
    let mark = |name: &str| {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        println!("mark {name} {}", now.as_secs());
    };
    std::fs::create_dir_all(cache)?;
    let tokenizer = tokenizers::Tokenizer::from_file(Path::new(model).join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let ids = |text: &str| -> anyhow::Result<Vec<usize>> {
        let encoded = tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(encoded.get_ids().iter().map(|&i| i as usize).collect())
    };
    let cases: Vec<Value> = serde_json::from_slice(&std::fs::read(cases)?)?;
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();

    mark("load");
    let start = Instant::now();
    let engine = hanzo_npu::Model::load(Path::new(model), Path::new(cache), 64, 4096)?;
    println!("load {:.2} s", start.elapsed().as_secs_f64());
    println!("{:?}", engine.placement()?);

    let mut systems: Vec<String> = Vec::new();
    let mut sessions = Vec::new();
    let mut rows = Vec::new();
    for case in &cases {
        let system = text(&case["system"]);
        let at = match systems.iter().position(|s| *s == system) {
            Some(at) => at,
            None => {
                let prefix = ids(&format!("<|im_start|>system\n{system}<|im_end|>\n"))?;
                let mut session = engine.session()?;
                let start = Instant::now();
                session.prepare(&prefix)?;
                println!(
                    "prepare {} tokens {:.0} ms",
                    prefix.len(),
                    start.elapsed().as_secs_f64() * 1e3
                );
                systems.push(system);
                sessions.push(session);
                systems.len() - 1
            }
        };
        let question = ids(&format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n[",
            text(&case["user"])
        ))?;
        let targets = case["targets"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("a case has no targets"))?
            .iter()
            .map(|t| Ok((text(t), ids(&text(t))?[0])))
            .collect::<anyhow::Result<Vec<_>>>()?;
        rows.push((at, question, targets, text(&case["answer"])));
    }

    let mut times = Vec::new();
    let mut one = |row: usize| -> anyhow::Result<(bool, String, Vec<f32>)> {
        let (at, question, targets, answer) = &rows[row];
        let candidates: Vec<usize> = targets.iter().map(|t| t.1).collect();
        let start = Instant::now();
        let logits = sessions[*at].choose(question, &candidates)?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
        let best = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap_or(0);
        let right = targets[best].0 == *answer && logits.iter().all(|l| l.is_finite());
        Ok((right, targets[best].0.clone(), logits))
    };
    mark("warm");
    let mut correct = 0;
    for row in 0..cases.len() {
        let (right, pick, logits) = one(row)?;
        correct += usize::from(right);
        println!("case {row} pick {pick} logits {logits:.2?}");
    }
    println!("correct {correct} of {}", cases.len());
    mark("busy");
    let start = Instant::now();
    let mut done = 0;
    while start.elapsed() < Duration::from_secs(busy) {
        one(done % cases.len())?;
        done += 1;
    }
    println!(
        "busy choices {done} seconds {:.1}",
        start.elapsed().as_secs_f64()
    );
    mark("gap");
    std::thread::sleep(Duration::from_secs(if idle > 0 { 3 } else { 0 }));
    mark("idle");
    std::thread::sleep(Duration::from_secs(idle));
    mark("end");
    times.sort_by(f64::total_cmp);
    println!(
        "choose median {:.1} ms p90 {:.1} min {:.1} n={}",
        times[times.len() / 2],
        times[times.len() * 9 / 10],
        times[0],
        times.len()
    );
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("the Neural Engine is on macOS");
}
