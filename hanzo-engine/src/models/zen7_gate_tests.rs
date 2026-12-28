use half::bf16;
use hanzo_ml::{DType, Device, Result, Tensor};

use super::{GateMode, TokenGateConfig};
use crate::models::zen7_loop::tests::{cfg, file, fill, rewrite, small, with_bias, H, N};
use crate::models::zen7_loop::{LoopConfig, Zen7Loop};
use crate::recurrence::{self, Mixer, Unroll, RMS_EPS};

const TOKENS: usize = 3;
const SHAPE: (usize, usize, usize, usize) = (1, TOKENS, N, H);

fn modes() -> [TokenGateConfig; 3] {
    let gate = |mode, group| TokenGateConfig { mode, group };
    [
        gate(GateMode::Scalar, None),
        gate(GateMode::Stream, None),
        gate(GateMode::Group, Some(2)),
    ]
}

fn gated(passes: usize, gate: &TokenGateConfig) -> LoopConfig {
    let mut c = cfg(passes, (4, 10), &[5]);
    c.token_gate = Some(gate.clone());
    c
}

fn load(c: &LoopConfig, bytes: &[u8]) -> Result<Zen7Loop> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("w.safetensors");
    std::fs::write(&path, bytes).unwrap();
    Zen7Loop::load(&path, c, small(), &Device::Cpu)
}

fn refused(c: &LoopConfig, bytes: &[u8]) -> String {
    load(c, bytes).err().expect("refused").to_string()
}

fn state(seed: u64) -> Tensor {
    Tensor::from_vec(fill(seed, TOKENS * N * H, 1.0), SHAPE, &Device::Cpu).unwrap()
}

fn values(t: &Tensor) -> Vec<f32> {
    t.flatten_all()
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn f32s(bytes: &[u8], name: &str) -> Vec<f64> {
    let st = safetensors::SafeTensors::deserialize(bytes).unwrap();
    let t = st.tensor(name).unwrap();
    t.data()
        .chunks_exact(4)
        .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        .collect()
}

/// The gate of pass `pass` in f64, from the tensors of the file.
fn reference(
    bytes: &[u8],
    gate: &TokenGateConfig,
    prev: &[f32],
    raw: &[f32],
    pass: usize,
) -> Vec<f64> {
    let get = |part: &str| f32s(bytes, &format!("zen7_loop.token_gate.{pass}.{part}"));
    let (norm, weight, bias) = (get("norm"), get("weight"), get("bias"));
    let len = match gate.mode {
        GateMode::Scalar => N * H,
        GateMode::Stream => H,
        GateMode::Group => gate.group.unwrap(),
    };
    let mut out = Vec::new();
    for t in 0..raw.len() / (N * H) {
        let at = t * N * H;
        let x: Vec<f64> = (0..N * H)
            .map(|i| {
                let stream = &raw[at + i / H * H..at + (i / H + 1) * H];
                let ms = stream.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / H as f64;
                f64::from(raw[at + i]) / (ms + RMS_EPS).sqrt() * (1.0 + norm[i])
            })
            .collect();
        for block in 0..N * H / len {
            let range = block * len..(block + 1) * len;
            let z: f64 = range.clone().map(|i| x[i] * weight[i]).sum::<f64>() + bias[block];
            let g = 1.0 / (1.0 + (-z).exp());
            for i in range {
                let s = f64::from(prev[at + i]);
                out.push(s + g * (f64::from(raw[at + i]) - s));
            }
        }
    }
    out
}

fn worst(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(&g, w)| (f64::from(g) - w).abs())
        .fold(0.0, f64::max)
}

#[test]
fn every_mode_matches_the_reference_math() -> Result<()> {
    let (prev, raw) = (state(21), state(22));
    for gate in modes() {
        let c = gated(3, &gate);
        let bytes = file(&c, &small(), false);
        let z = load(&c, &bytes)?;
        for pass in 1..3 {
            let got = values(&z.exit(&prev, raw.clone(), pass)?);
            let want = reference(&bytes, &gate, &values(&prev), &values(&raw), pass);
            let err = worst(&got, &want);
            assert!(err < 1e-5, "{gate:?} pass {pass}: max err {err}");
            assert_ne!(got, values(&raw), "{gate:?}");
        }
    }
    Ok(())
}

#[test]
fn a_bf16_state_is_gated_in_f32_and_stays_bf16() -> Result<()> {
    let (prev, raw) = (state(23), state(24));
    let gate = &modes()[2];
    let c = gated(2, gate);
    let bytes = file(&c, &small(), false);
    let out =
        load(&c, &bytes)?.exit(&prev.to_dtype(DType::BF16)?, raw.to_dtype(DType::BF16)?, 1)?;
    assert_eq!(out.dtype(), DType::BF16);
    let want: Vec<f64> = reference(&bytes, gate, &values(&prev), &values(&raw), 1)
        .into_iter()
        .map(|w| f64::from(bf16::from_f64(w).to_f32()))
        .collect();
    let err = worst(&values(&out), &want);
    assert!(err < 1e-2, "max err {err}");
    Ok(())
}

#[test]
fn the_bias_opens_and_shuts_the_gate() -> Result<()> {
    let (prev, raw) = (state(25), state(26));
    for gate in modes() {
        let c = gated(2, &gate);
        let bytes = file(&c, &small(), false);
        let open = load(&c, &with_bias(&bytes, 200.0))?;
        assert_eq!(values(&open.exit(&prev, raw.clone(), 1)?), values(&raw));
        let shut = load(&c, &with_bias(&bytes, -200.0))?;
        assert_eq!(values(&shut.exit(&prev, raw.clone(), 1)?), values(&prev));
    }
    Ok(())
}

#[test]
fn without_the_field_a_pass_writes_the_exit_state_itself() -> Result<()> {
    let c = cfg(3, (4, 10), &[5]);
    let z = load(&c, &file(&c, &small(), false))?;
    let raw = state(28).to_dtype(DType::BF16)?;
    let out = z.exit(&state(27), raw.clone(), 2)?;
    assert_eq!(out.id(), raw.id());
    assert!(serde_json::to_value(&c)
        .map_err(hanzo_ml::Error::msg)?
        .get("token_gate")
        .is_none());
    Ok(())
}

#[test]
fn passes_past_the_trained_ones_use_the_deepest_gate() -> Result<()> {
    let (prev, raw) = (state(29), state(30));
    for gate in modes() {
        let c = gated(3, &gate);
        let z = load(&c, &file(&c, &small(), false))?.with_max_passes(9);
        let at = |pass| -> Result<Vec<f32>> { Ok(values(&z.exit(&prev, raw.clone(), pass)?)) };
        assert_eq!(at(8)?, at(2)?);
        assert_ne!(at(1)?, at(2)?);
    }
    Ok(())
}

/// The states of the pass loop over a span that adds one to every channel.
fn states(z: &Zen7Loop, passes: usize) -> Result<Vec<Tensor>> {
    let unroll = Unroll::new(12, 4, 10, passes)?;
    recurrence::run(Some(z), &unroll, passes, state(31), |_, h| h + 1.0)
}

#[test]
fn the_pass_loop_gates_every_pass_but_the_first() -> Result<()> {
    let gate = &modes()[1];
    let c = gated(3, gate);
    let bytes = file(&c, &small(), false);

    let shut = states(&load(&c, &with_bias(&bytes, -200.0))?, 3)?;
    assert_eq!(values(&shut[1]), values(&shut[0]));
    assert_eq!(values(&shut[2]), values(&shut[0]));

    let z = load(&c, &bytes)?;
    let one = states(&z, 1)?;
    assert_eq!(values(&one[0]), values(&(state(31) + 6.0)?));

    // Pass 2 enters from, and writes over, the gated state of pass 1.
    let got = states(&z, 3)?;
    assert_eq!(values(&got[0]), values(&one[0]));
    for pass in 1..3 {
        let anchor = state(31);
        let mut h = z.enter(&anchor, &got[pass - 1], pass)?;
        for l in 4..10 {
            if let Some(mixed) = z.carry(l, &h, &got[pass - 1], pass)? {
                h = mixed;
            }
            h = (h + 1.0)?;
        }
        let want = z.exit(&got[pass - 1], h, pass)?;
        assert_eq!(values(&got[pass]), values(&want), "pass {pass}");
    }
    Ok(())
}

#[test]
fn refuses_gates_that_are_not_what_the_config_declares() {
    let [scalar, stream, group] = modes();
    let shape = small();
    let bytes = |g: &TokenGateConfig| file(&gated(3, g), &shape, false);

    // A bias of another mode's shape.
    let err = refused(&gated(3, &stream), &bytes(&scalar));
    assert!(err.contains("token_gate.1.bias"), "{err}");
    let err = refused(&gated(3, &group), &bytes(&stream));
    assert!(err.contains("token_gate.2.bias"), "{err}");

    // A trained pass without its gate.
    let two = file(&gated(2, &scalar), &shape, false);
    let err = refused(&gated(3, &scalar), &two);
    assert!(err.contains("missing zen7_loop.token_gate.2."), "{err}");

    // Gates the config does not declare, and a declaration without gates.
    let err = refused(&cfg(3, (4, 10), &[5]), &bytes(&scalar));
    assert!(err.contains("unexpected zen7_loop.token_gate.1."), "{err}");
    let plain = file(&cfg(3, (4, 10), &[5]), &shape, false);
    let err = refused(&gated(3, &scalar), &plain);
    assert!(err.contains("missing zen7_loop.token_gate.1."), "{err}");

    for part in ["norm", "weight", "bias"] {
        let target = format!("zen7_loop.token_gate.2.{part}");
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let broken = rewrite(&bytes(&stream), |name, data| {
                if name == target {
                    data[..4].copy_from_slice(&bad.to_le_bytes());
                }
            });
            let err = refused(&gated(3, &stream), &broken);
            assert!(err.contains("non-finite") && err.contains(&target), "{err}");
        }
    }
}

#[test]
fn refuses_a_tensor_that_is_not_f32() {
    let c = gated(2, &modes()[0]);
    let bytes = file(&c, &small(), false);
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let half = vec![0u8; N * H * 2];
    let views = st.tensors().into_iter().map(|(name, view)| {
        let view = if name == "zen7_loop.token_gate.1.weight" {
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![N, H], &half)
                .unwrap()
        } else {
            view
        };
        (name, view)
    });
    let err = refused(&c, &safetensors::serialize(views, None).unwrap());
    assert!(err.contains("token_gate.1.weight: BF16"), "{err}");
}

#[test]
fn refuses_a_config_it_cannot_honour() {
    let gate = |mode, group| TokenGateConfig { mode, group };
    for bad in [
        gate(GateMode::Group, None),
        gate(GateMode::Group, Some(0)),
        gate(GateMode::Group, Some(3)),
        gate(GateMode::Scalar, Some(2)),
        gate(GateMode::Stream, Some(2)),
    ] {
        assert!(bad.check(H).is_err(), "{bad:?}");
        let c = gated(2, &bad);
        let err = refused(&c, b"");
        assert!(err.contains("token_gate.group"), "{err}");
    }
    let parse = serde_json::from_str::<TokenGateConfig>;
    assert!(parse(r#"{"mode":"group","group":64}"#).is_ok());
    assert!(parse(r#"{"mode":"token"}"#).is_err());
    assert!(parse(r#"{"mode":"scalar","size":2}"#).is_err());
}
