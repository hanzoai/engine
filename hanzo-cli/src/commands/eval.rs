//! `hanzo eval`: run written behaviour cases against an OpenAI-compatible server.
//!
//! A case is one JSON object per line:
//! `{"kind", "q", "need": [regex], "never": [regex], "ignore": [regex], "test": "python"}`.
//! Every `need` must match the reply and no `never` may, once `ignore` matches are removed.
//! `test` runs after the reply's Python code, inside the OS sandbox. A pass is not proof of
//! truth: read the replies.

use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::Write,
    path::Path,
    process::Stdio,
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use hanzo_sandbox::{NetworkMode, SandboxPolicy};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

const TEST_SECONDS: u64 = 10;

#[derive(Deserialize, Default)]
struct Case {
    kind: String,
    q: String,
    #[serde(default)]
    need: Vec<String>,
    #[serde(default)]
    never: Vec<String>,
    #[serde(default)]
    ignore: Vec<String>,
    test: Option<String>,
}

#[derive(Serialize)]
struct Verdict<'a> {
    kind: &'a str,
    q: &'a str,
    pass: bool,
    why: &'a [String],
    a: &'a str,
}

fn pattern(source: &str, dot_all: bool) -> Result<Regex> {
    RegexBuilder::new(source)
        .case_insensitive(true)
        .dot_matches_new_line(dot_all)
        .build()
        .with_context(|| format!("bad pattern {source}"))
}

/// A long reply whose 8-character runs keep recurring has fallen into a loop.
fn repeats(reply: &str) -> bool {
    let chars: Vec<char> = reply.chars().collect();
    if chars.len() < 308 {
        return false;
    }
    let distinct: HashSet<&[char]> = chars.windows(8).collect();
    distinct.len() * 5 < (chars.len() - 7) * 4
}

/// Why a reply fails its case's patterns; empty means it passed them.
fn judge(case: &Case, reply: &str) -> Result<Vec<String>> {
    let mut why = Vec::new();
    for source in &case.need {
        if !pattern(source, true)?.is_match(reply) {
            why.push(format!("missing /{source}/"));
        }
    }
    let mut rest = reply.to_string();
    for source in &case.ignore {
        rest = pattern(source, false)?.replace_all(&rest, "").into_owned();
    }
    for source in &case.never {
        if let Some(hit) = pattern(source, false)?.find(&rest) {
            why.push(format!("claims {:?}", hit.as_str()));
        }
    }
    if repeats(reply) {
        why.push("repeats itself".to_string());
    }
    if reply.is_empty() {
        why.push("empty".to_string());
    }
    Ok(why)
}

/// The reply's fenced code, or the whole reply when it has none.
fn code(reply: &str) -> Result<String> {
    let fence = pattern(r"```(?:python)?[ \t]*\n(.*?)```", true)?;
    let blocks: Vec<&str> = fence
        .captures_iter(reply)
        .filter_map(|c| c.get(1).map(|m| m.as_str()))
        .collect();
    Ok(if blocks.is_empty() {
        reply.to_string()
    } else {
        blocks.join("\n")
    })
}

/// Run the case's test against the reply's code, with no network and only the scratch directory
/// writable. Returns the failure, if any.
async fn run_test(reply: &str, test: &str, dir: &Path) -> Result<Option<String>> {
    let mut cmd = tokio::process::Command::new("python3");
    cmd.args(["-I", "-c"])
        .arg(format!("{}\n{test}", code(reply)?))
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let policy = SandboxPolicy {
        network: NetworkMode::None,
        max_cpu_secs: TEST_SECONDS,
        session_workdir: Some(dir.to_path_buf()),
        ..SandboxPolicy::default()
    };
    let sandbox = hanzo_sandbox::detect();
    sandbox.harden(&mut cmd, &policy)?;
    let child = cmd.spawn().context("starting python3")?;
    if let Some(pid) = child.id() {
        sandbox.attach(pid, &policy)?;
    }
    let limit = Duration::from_secs(TEST_SECONDS);
    let Ok(output) = tokio::time::timeout(limit, child.wait_with_output()).await else {
        return Ok(Some("test timed out".to_string()));
    };
    let output = output?;
    Ok((!output.status.success()).then(|| {
        let error = String::from_utf8_lossy(&output.stderr);
        error
            .trim()
            .lines()
            .last()
            .unwrap_or("test failed")
            .to_string()
    }))
}

async fn ask(client: &reqwest::Client, url: &str, model: &str, q: &str) -> Result<String> {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": q}],
        "temperature": 0,
        "max_tokens": 700,
        "enable_thinking": false,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    let text = client
        .post(format!("{}/v1/chat/completions", url.trim_end_matches('/')))
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let reply: Value = serde_json::from_str(&text)?;
    let content = reply["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    Ok(content
        .rsplit("</think>")
        .next()
        .unwrap_or_default()
        .trim()
        .to_string())
}

/// Run every case and write one verdict per line to `out`. Fails unless every case passes.
pub async fn run_eval(url: &str, model: &str, cases: &Path, out: &Path) -> Result<()> {
    let text = fs::read_to_string(cases).with_context(|| cases.display().to_string())?;
    let cases = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(serde_json::from_str::<Case>)
        .collect::<Result<Vec<_>, _>>()?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()?;
    let dir = std::env::temp_dir().join(format!("hanzo-eval-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let mut out = File::create(out).with_context(|| out.display().to_string())?;

    let mut tally: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for case in &cases {
        let (reply, why) = match ask(&client, url, model, &case.q).await {
            Ok(reply) => {
                let mut why = judge(case, &reply)?;
                if let Some(test) = &case.test {
                    why.extend(run_test(&reply, test, &dir).await?);
                }
                (reply, why)
            }
            Err(error) => (String::new(), vec![format!("request: {error:#}")]),
        };
        let verdict = Verdict {
            kind: &case.kind,
            q: &case.q,
            pass: why.is_empty(),
            why: &why,
            a: &reply,
        };
        writeln!(out, "{}", serde_json::to_string(&verdict)?)?;
        let count = tally.entry(&case.kind).or_default();
        count.0 += usize::from(why.is_empty());
        count.1 += 1;
    }
    fs::remove_dir_all(&dir).ok();

    let passed: usize = tally.values().map(|c| c.0).sum();
    for (kind, (ok, n)) in &tally {
        println!("{kind} {ok}/{n}");
    }
    println!("total {passed}/{}", cases.len());
    ensure!(
        passed == cases.len(),
        "{} of {} cases failed",
        cases.len() - passed,
        cases.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn case(need: &[&str], never: &[&str], ignore: &[&str]) -> Case {
        let owned = |list: &[&str]| list.iter().map(|s| s.to_string()).collect();
        Case {
            need: owned(need),
            never: owned(never),
            ignore: owned(ignore),
            ..Case::default()
        }
    }

    #[test]
    fn needs_and_nevers() {
        let c = case(&["yes|elect", "militar"], &[r"^\W*no\b"], &[]);
        assert!(judge(&c, "Yes, with its own\nmilitary.")
            .unwrap()
            .is_empty());
        assert_eq!(judge(&c, "No. It elects a government.").unwrap().len(), 2);
        assert_eq!(judge(&c, "").unwrap().len(), 3);
    }

    #[test]
    fn ignored_phrases_are_not_claims() {
        let c = case(&[], &[r"\bZen\b"], &[r"Zen (garden|master)"]);
        assert!(judge(&c, "Rake the Zen garden.").unwrap().is_empty());
        assert_eq!(judge(&c, "Zen recommends soup.").unwrap().len(), 1);
    }

    #[test]
    fn loops_are_caught() {
        assert!(repeats(&"the same words again ".repeat(30)));
        assert!(!repeats("short and fine"));
    }

    #[test]
    fn code_comes_from_the_fences() {
        let reply = "Here:\n```python\ndef f():\n    return 1\n```\nDone.";
        assert_eq!(code(reply).unwrap(), "def f():\n    return 1\n");
        assert_eq!(code("x = 1").unwrap(), "x = 1");
    }

    #[tokio::test]
    async fn tests_run_against_the_code() {
        let dir = tempfile_dir("run");
        let reply = "```python\ndef f():\n    return 1\n```";
        assert_eq!(
            run_test(reply, "assert f() == 1", &dir).await.unwrap(),
            None
        );
        let failed = run_test(reply, "assert f() == 2", &dir).await.unwrap();
        assert!(failed.unwrap().contains("AssertionError"));
        fs::remove_dir_all(dir).ok();
    }

    fn tempfile_dir(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hanzo-eval-test-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }
}
