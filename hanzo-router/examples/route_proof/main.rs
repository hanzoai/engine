//! Encode a public routing decision and check it against the native static selector.
use hanzo_router::featurize::{FEAT_DIM, NUM_TASKS};
use hanzo_router::heads::Arm;
use hanzo_router::{Heads, Slo};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{self, Read};

const SCHEMA: &str = "hanzo.router.pick/1";
const WIDTH: usize = NUM_TASKS + 4;
const MAX_ARMS: usize = 4;
const MAX_NAME: usize = 64;
const MAX_REQUEST: u64 = 16 * 1024;
const LIMIT: i16 = 1 << 14;
const SCALE: f64 = 256.0;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    model: String,
    feat: Vec<i16>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pick {
    schema: String,
    x: Vec<i16>,
    w: Vec<i16>,
    arms: Vec<Profile>,
    lambda_cost: i16,
    mu_latency: i16,
    selected: String,
}

fn decode(values: &[i16]) -> Vec<f64> {
    values.iter().map(|&v| f64::from(v) / SCALE).collect()
}

fn prepare(pick: Pick) -> Result<Value, &'static str> {
    if pick.schema != SCHEMA || FEAT_DIM != 16 || WIDTH != 12 {
        return Err("unsupported selector version");
    }
    if pick.x.len() != FEAT_DIM
        || pick.w.len() != FEAT_DIM * WIDTH
        || !(2..=MAX_ARMS).contains(&pick.arms.len())
    {
        return Err("bad selector dimensions");
    }
    let mut names = Sha256::new();
    names.update(SCHEMA);
    for (i, arm) in pick.arms.iter().enumerate() {
        if arm.feat.len() != WIDTH
            || arm.model.is_empty()
            || arm.model.len() > MAX_NAME
            || pick.arms[..i].iter().any(|a| a.model == arm.model)
        {
            return Err("invalid or ambiguous arm");
        }
        names.update((arm.model.len() as u32).to_be_bytes());
        names.update(arm.model.as_bytes());
    }
    if pick.lambda_cost < 0 || pick.mu_latency < 0 {
        return Err("negative penalty");
    }
    let mut words = vec![pick.arms.len() as u32];
    for &bytes in names.finalize().as_chunks::<4>().0 {
        words.push(u32::from_be_bytes(bytes));
    }
    for &value in [pick.lambda_cost, pick.mu_latency]
        .iter()
        .chain(&pick.x)
        .chain(&pick.w)
        .chain(pick.arms.iter().flat_map(|a| &a.feat))
    {
        if !(-LIMIT..=LIMIT).contains(&value) {
            return Err("value outside exact domain");
        }
        words.push((i32::from(value) + i32::from(LIMIT)) as u32);
    }

    let arms = pick
        .arms
        .into_iter()
        .map(|a| Arm {
            model: a.model,
            feat: decode(&a.feat),
        })
        .collect();
    let heads = Heads::new(decode(&pick.w), arms);
    let slo = Slo {
        lambda_cost: (f64::from(pick.lambda_cost) / SCALE) as f32,
        mu_latency: (f64::from(pick.mu_latency) / SCALE) as f32,
        ..Slo::default()
    };
    let (selected, _) = heads.best(&decode(&pick.x), &slo).ok_or("no selection")?;
    if selected != pick.selected {
        return Err("unexpected selection");
    }
    let index = heads.arms.iter().position(|a| a.model == selected).unwrap();
    Ok(json!({"words":words, "index":index, "selected":selected}))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut bytes = Vec::new();
    io::stdin().take(MAX_REQUEST + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_REQUEST {
        return Err("statement too large".into());
    }
    println!("{}", prepare(serde_json::from_slice(&bytes)?)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Pick {
        serde_json::from_str(include_str!("decision.json")).unwrap()
    }

    #[test]
    fn native_decision_and_ties() {
        let mut pick = fixture();
        assert_eq!(prepare(fixture()).unwrap()["index"], 1);
        pick.lambda_cost = 0;
        pick.mu_latency = 0;
        pick.selected = pick.arms[0].model.clone();
        let same = pick.arms[0].feat.clone();
        pick.arms[1].feat = same;
        assert_eq!(prepare(pick).unwrap()["index"], 0);
    }

    #[test]
    fn rejects_ambiguous_or_inexact_statements() {
        let mut pick = fixture();
        pick.arms[1].model = pick.arms[0].model.clone();
        assert!(prepare(pick).is_err());
        let mut pick = fixture();
        pick.w[0] = i16::MIN;
        assert!(prepare(pick).is_err());
        let mut pick = fixture();
        pick.x.pop();
        assert!(prepare(pick).is_err());
        let mut pick = fixture();
        pick.selected = pick.arms[0].model.clone();
        assert!(prepare(pick).is_err());
    }
}
