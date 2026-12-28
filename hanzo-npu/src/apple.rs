//! Running the graph: Core ML with the CPU and Neural Engine only, so the GPU is left alone.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use anyhow::{anyhow, bail, Context, Result};
use block2::RcBlock;
use half::f16;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{AnyThread, Message};
use objc2_core_ml::{
    MLComputePlan, MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue,
    MLModel, MLModelConfiguration, MLMultiArray, MLMultiArrayDataType, MLNeuralEngineComputeDevice,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};

use crate::net::{self, Shape, PREFIX};
use crate::weights::Weights;

fn failed(e: Retained<NSError>) -> anyhow::Error {
    anyhow!("Core ML: {}", e.localizedDescription())
}

fn url(path: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

fn configuration(units: MLComputeUnits) -> Retained<MLModelConfiguration> {
    unsafe {
        let config = MLModelConfiguration::new();
        config.setComputeUnits(units);
        config
    }
}

/// Where Core ML plans to run the graph's operations.
#[derive(Debug, Default, Clone)]
pub struct Placement {
    /// Operations per preferred device.
    pub operations: HashMap<&'static str, usize>,
    /// Share of the estimated cost per preferred device.
    pub cost: HashMap<&'static str, f64>,
    /// Operation types not preferred on the Neural Engine, with counts.
    pub elsewhere: HashMap<String, usize>,
    /// Those of them the Neural Engine does not support at all, constants aside.
    pub unsupported: HashMap<String, usize>,
}

struct Part {
    model: Retained<MLModel>,
    compiled: PathBuf,
    layers: Range<usize>,
}

impl Placement {
    /// Fold in another part's counts; costs stay per-part shares until divided.
    fn add(&mut self, other: Self) {
        for (k, v) in other.operations {
            *self.operations.entry(k).or_default() += v;
        }
        for (k, v) in other.cost {
            *self.cost.entry(k).or_default() += v;
        }
        for (k, v) in other.elsewhere {
            *self.elsewhere.entry(k).or_default() += v;
        }
        for (k, v) in other.unsupported {
            *self.unsupported.entry(k).or_default() += v;
        }
    }
}

pub struct Model {
    parts: Vec<Part>,
    weights: Weights,
    shape: Shape,
    inverse: Vec<f64>,
}

pub(crate) type Array = Retained<MLMultiArray>;

/// One sequence's memory and how many positions it holds.
pub struct Session<'a> {
    model: &'a Model,
    /// Recurrent memory by input name: each call returns its successor.
    carried: Vec<(usize, String, Array)>,
    /// Keys and values by layer and head, `[1, 1, context, head_dim]`.
    past: Vec<Past>,
    len: usize,
}

struct Past {
    layer: usize,
    head: usize,
    keys: Array,
    values: Array,
}

fn array(shape: &[usize], kind: MLMultiArrayDataType) -> Result<Retained<MLMultiArray>> {
    let dims: Vec<_> = shape.iter().map(|&d| NSNumber::new_usize(d)).collect();
    unsafe {
        MLMultiArray::initWithShape_dataType_error(
            MLMultiArray::alloc(),
            &NSArray::from_retained_slice(&dims),
            kind,
        )
        .map_err(failed)
    }
}

/// A new float16 array of `shape`, filled by `fill`, which sees it zeroed and in row-major order.
pub(crate) fn floats(
    shape: &[usize],
    fill: impl FnOnce(&mut [f16]),
) -> Result<Retained<MLMultiArray>> {
    let a = array(shape, MLMultiArrayDataType::Float16)?;
    let strides = unsafe { a.strides() };
    let mut expect = 1;
    for (i, &d) in shape.iter().enumerate().rev() {
        if d != 1 && strides.objectAtIndex(i).as_usize() != expect {
            bail!("Core ML returned a padded array for {shape:?}");
        }
        expect *= d;
    }
    #[allow(deprecated)]
    let data =
        unsafe { std::slice::from_raw_parts_mut(a.dataPointer().as_ptr().cast::<f16>(), expect) };
    data.fill(f16::ZERO);
    fill(data);
    Ok(a)
}

impl Model {
    /// Load the model at `model`, building its Core ML form under `cache` if it is not there.
    pub fn load(model: &Path, cache: &Path, chunk: usize, context: usize) -> Result<Self> {
        let shape = Shape::read(model, chunk, context)?;
        let weights = Weights::open(model)?;
        let parts = shape
            .parts()
            .map(|layers| part(&weights, cache, &shape, layers))
            .collect::<Result<Vec<_>>>()?;
        let half = shape.rotary / 2;
        let inverse = (0..half)
            .map(|i| shape.theta.powf(-(2.0 * i as f64) / shape.rotary as f64))
            .collect();
        Ok(Self {
            parts,
            weights,
            shape,
            inverse,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn session(&self) -> Result<Session<'_>> {
        let s = &self.shape;
        let zeros = |shape: &[usize]| floats(shape, |_| {});
        let mut carried = Vec::new();
        let mut past = Vec::new();
        for layer in 0..s.layers {
            if s.linear(layer) {
                let states = [
                    ("q", s.key_heads * s.key_dim),
                    ("k", s.key_heads * s.key_dim),
                    ("v", s.value_heads * s.value_dim),
                ];
                for (part, width) in states {
                    let shape = [1, width, 1, s.kernel - 1];
                    carried.push((layer, format!("conv{layer}{part}"), zeros(&shape)?));
                }
                let shape = [1, s.key_heads, s.key_dim, s.value_dim];
                carried.push((layer, format!("rec{layer}"), zeros(&shape)?));
            } else {
                for head in 0..s.kv_heads {
                    let shape = [1, 1, s.context, s.head_dim];
                    past.push(Past {
                        layer,
                        head,
                        keys: zeros(&shape)?,
                        values: zeros(&shape)?,
                    });
                }
            }
        }
        Ok(Session {
            model: self,
            carried,
            past,
            len: 0,
        })
    }

    /// Ask Core ML where it will run each operation.
    pub fn placement(&self) -> Result<Placement> {
        place(
            self.parts.iter().map(|p| p.compiled.as_path()),
            MLComputeUnits::CPUAndNeuralEngine,
        )
    }
}

/// Where Core ML will run the operations of the compiled programs, loaded on `units`.
pub(crate) fn place<'a>(
    compiled: impl Iterator<Item = &'a Path>,
    units: MLComputeUnits,
) -> Result<Placement> {
    let mut all = Placement::default();
    let mut parts = 0;
    for path in compiled {
        let (send, receive) = mpsc::channel();
        let handler = RcBlock::new(move |plan: *mut MLComputePlan, error: *mut NSError| {
            let plan = unsafe { plan.as_ref() }.map(|p| p.retain());
            let result = plan.ok_or_else(|| {
                unsafe { error.as_ref() }.map_or_else(
                    || "no plan".into(),
                    |e| e.localizedDescription().to_string(),
                )
            });
            let _ = send.send(result.map(|p| tally(&p)));
        });
        unsafe {
            MLComputePlan::loadContentsOfURL_configuration_completionHandler(
                &url(path),
                &configuration(units),
                &handler,
            );
        }
        let one = receive
            .recv()?
            .map_err(|e| anyhow!("Core ML compute plan: {e}"))??;
        all.add(one);
        parts += 1;
    }
    for cost in all.cost.values_mut() {
        *cost /= f64::from(parts.max(1));
    }
    Ok(all)
}

/// Compile `layers` under `cache` if they are not there, and load them.
fn part(weights: &Weights, cache: &Path, shape: &Shape, layers: Range<usize>) -> Result<Part> {
    let name = format!(
        "{}x{}.{}-{}",
        shape.chunk, shape.context, layers.start, layers.end
    );
    let (model, compiled) = build(
        cache,
        &name,
        MLComputeUnits::CPUAndNeuralEngine,
        |package| net::write(weights, package, shape, layers.clone()),
    )?;
    Ok(Part {
        model,
        compiled,
        layers,
    })
}

/// Load `<cache>/<name>.mlmodelc` on `units`, compiling what `write` puts in a package first
/// if it is not there.
pub(crate) fn build(
    cache: &Path,
    name: &str,
    units: MLComputeUnits,
    write: impl FnOnce(&Path) -> Result<()>,
) -> Result<(Retained<MLModel>, PathBuf)> {
    let compiled = cache.join(format!("{name}.mlmodelc"));
    if !compiled.exists() {
        let package = cache.join(format!("{name}.mlpackage"));
        write(&package)?;
        #[allow(deprecated)]
        let built = unsafe { MLModel::compileModelAtURL_error(&url(&package)) }.map_err(failed)?;
        let built = built
            .path()
            .context("compiled model has no path")?
            .to_string();
        // The compiler writes to a temporary directory on the same volume.
        std::fs::rename(&built, &compiled)?;
        std::fs::remove_dir_all(&package)?;
    }
    let model = unsafe {
        MLModel::modelWithContentsOfURL_configuration_error(&url(&compiled), &configuration(units))
    }
    .map_err(failed)?;
    Ok((model, compiled))
}

fn tally(plan: &MLComputePlan) -> Result<Placement> {
    let mut out = Placement::default();
    unsafe {
        let program = plan
            .modelStructure()
            .program()
            .context("the compiled model is not a program")?;
        let main = program
            .functions()
            .objectForKey(&NSString::from_str("main"))
            .context("the program has no main function")?;
        for op in main.block().operations().iter() {
            let Some(usage) = plan.computeDeviceUsageForMLProgramOperation(&op) else {
                continue;
            };
            let device = usage.preferredComputeDevice();
            let device: &AnyObject = AsRef::<AnyObject>::as_ref(&*device);
            let name = if device
                .downcast_ref::<MLNeuralEngineComputeDevice>()
                .is_some()
            {
                "neural engine"
            } else {
                let class = device.class().name().to_string_lossy().into_owned();
                if class.contains("GPU") {
                    "gpu"
                } else {
                    "cpu"
                }
            };
            *out.operations.entry(name).or_default() += 1;
            if let Some(cost) = plan.estimatedCostOfMLProgramOperation(&op) {
                *out.cost.entry(name).or_default() += cost.weight();
            }
            if name != "neural engine" {
                let kind = op.operatorName().to_string();
                let able = usage.supportedComputeDevices().iter().any(|d| {
                    let d: &AnyObject = AsRef::<AnyObject>::as_ref(&*d);
                    d.downcast_ref::<MLNeuralEngineComputeDevice>().is_some()
                });
                if !able {
                    *out.unsupported.entry(kind.clone()).or_default() += 1;
                }
                *out.elsewhere.entry(kind).or_default() += 1;
            }
        }
    }
    Ok(out)
}

impl Session<'_> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Positions still free.
    pub fn room(&self) -> usize {
        self.model.shape.context - self.len
    }

    /// Add `tokens` to the sequence.
    pub fn prepare(&mut self, tokens: &[usize]) -> Result<()> {
        if tokens.len() > self.room() {
            bail!(
                "{} tokens do not fit in the {} left",
                tokens.len(),
                self.room()
            );
        }
        for chunk in tokens.chunks(self.model.shape.chunk) {
            autoreleasepool(|_| {
                let outputs = self.call(chunk)?;
                self.keep(&outputs, chunk.len())
            })?;
            self.len += chunk.len();
        }
        Ok(())
    }

    /// The logit of each of `candidates` after the sequence followed by `question`. The
    /// sequence itself is left as it was: its recurrent memory is put back, and the key and
    /// value rows the question wrote lie past its end. A question up to a chunk long is one call.
    pub fn choose(&mut self, question: &[usize], candidates: &[usize]) -> Result<Vec<f32>> {
        if question.is_empty() || question.len() > self.room() {
            bail!("a question of {} tokens does not fit", question.len());
        }
        let chunk = self.model.shape.chunk;
        let head = (question.len() - 1) / chunk * chunk;
        let (carried, len) = (self.carried.clone(), self.len);
        let hidden = self.prepare(&question[..head]).and_then(|()| {
            autoreleasepool(|_| {
                let outputs = self.call(&question[head..])?;
                let last = outputs.last().context("the model has no parts")?;
                values(&*feature(last, "hidden")?)
            })
        });
        self.carried = carried;
        self.len = len;
        let hidden = hidden?;
        let name = format!("{PREFIX}embed_tokens.weight");
        candidates
            .iter()
            .map(|&c| {
                let row = self.model.weights.row(&name, c)?;
                Ok(row.iter().zip(&hidden).map(|(a, b)| a * b).sum())
            })
            .collect()
    }

    /// Take the memory a call returned for its first `n` positions.
    fn keep(&mut self, outputs: &[Output], n: usize) -> Result<()> {
        let full = self.model.shape.full;
        for (layer, name, array) in &mut self.carried {
            *array = feature(&outputs[*layer / full], &format!("next_{name}"))?;
        }
        let (d, at) = (self.model.shape.head_dim, self.len);
        let chunk = self.model.shape.chunk;
        for past in &mut self.past {
            for (name, array) in [("new_k", &past.keys), ("new_v", &past.values)] {
                // `[1, heads, chunk, head_dim]`.
                let output = &outputs[past.layer / full];
                let new = values(&*feature(output, &format!("{name}{}", past.layer))?)?;
                let from = past.head * chunk * d;
                data(array)[at * d..(at + n) * d]
                    .iter_mut()
                    .zip(&new[from..from + n * d])
                    .for_each(|(to, &v)| *to = f16::from_f32(v));
            }
        }
        Ok(())
    }

    /// One call over up to a chunk of tokens following the sequence.
    fn call(&self, tokens: &[usize]) -> Result<Vec<Output>> {
        let model = self.model;
        let s = &model.shape;
        let (c, n, at) = (s.chunk, tokens.len(), self.len);
        let carried = s.kernel - 1;
        let name = format!("{PREFIX}embed_tokens.weight");
        let rows = tokens
            .iter()
            .map(|&t| model.weights.row(&name, t))
            .collect::<Result<Vec<_>>>()?;

        let x = floats(&[1, s.hidden, 1, c], |x| {
            for (t, row) in rows.iter().enumerate() {
                for (h, &v) in row.iter().enumerate() {
                    x[h * c + t] = f16::from_f32(v);
                }
            }
        })?;
        let live = floats(&[1, 1, 1, c], |live| live[..n].fill(f16::ONE))?;
        let half = s.rotary / 2;
        let d = s.head_dim;
        let angle = |t: usize, j: usize| (at + t) as f64 * model.inverse[j % half];
        let cos = floats(&[1, 1, c, d], |cos| {
            cos.fill(f16::ONE);
            for t in 0..c {
                for j in 0..s.rotary {
                    cos[t * d + j] = f16::from_f64(angle(t, j).cos());
                }
            }
        })?;
        let sin = floats(&[1, 1, c, d], |sin| {
            for t in 0..c {
                for j in 0..s.rotary {
                    sin[t * d + j] = f16::from_f64(angle(t, j).sin());
                }
            }
        })?;
        // Each position sees the past `at` slots, then the chunk up to itself.
        let len = s.context;
        let mask = floats(&[1, 1, c, len + c], |mask| {
            for (t, row) in mask.chunks_mut(len + c).enumerate() {
                row[at..len].fill(f16::from_f32(-30000.0));
                row[len + t + 1..].fill(f16::from_f32(-30000.0));
            }
        })?;
        let tail = floats(&[1, carried, 1, c + carried], |tail| {
            for k in 0..carried {
                tail[k * (c + carried) + n + k] = f16::ONE;
            }
        })?;
        let pick = floats(&[1, 1, c, 1], |pick| pick[n - 1] = f16::ONE)?;

        let attention = [("cos", cos), ("sin", sin), ("mask", mask)];
        let mut x = x;
        let mut outputs = Vec::with_capacity(model.parts.len());
        for part in &model.parts {
            let mut named: Vec<(String, Array)> =
                vec![("x".into(), x.clone()), ("live".into(), live.clone())];
            if part.layers.clone().any(|i| !s.linear(i)) {
                named.extend(attention.iter().map(|(k, v)| (k.to_string(), v.clone())));
            }
            if part.layers.clone().any(|i| s.linear(i)) {
                named.push(("tail".into(), tail.clone()));
            }
            if part.layers.end == s.layers {
                named.push(("pick".into(), pick.clone()));
            }
            let carried = self.carried.iter().filter(|c| part.layers.contains(&c.0));
            named.extend(carried.map(|(_, k, v)| (k.clone(), v.clone())));
            for p in self.past.iter().filter(|p| part.layers.contains(&p.layer)) {
                named.push((format!("k{}_{}", p.layer, p.head), p.keys.clone()));
                named.push((format!("v{}_{}", p.layer, p.head), p.values.clone()));
            }
            let output = predict(&part.model, &named)?;
            x = feature(&output, "hidden")?;
            outputs.push(output);
        }
        Ok(outputs)
    }
}

pub(crate) fn predict(model: &MLModel, named: &[(String, Array)]) -> Result<Output> {
    let keys: Vec<_> = named.iter().map(|(k, _)| NSString::from_str(k)).collect();
    let keys: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
    let values: Vec<Retained<AnyObject>> = named
        .iter()
        .map(|(_, a)| {
            Retained::into_super(Retained::into_super(unsafe {
                MLFeatureValue::featureValueWithMultiArray(a)
            }))
        })
        .collect();
    let values: Vec<&AnyObject> = values.iter().map(|v| &**v).collect();
    let inputs = NSDictionary::from_slices::<NSString>(&keys, &values);
    let provider = unsafe {
        MLDictionaryFeatureProvider::initWithDictionary_error(
            MLDictionaryFeatureProvider::alloc(),
            &inputs,
        )
    }
    .map_err(failed)?;
    unsafe { model.predictionFromFeatures_error(ProtocolObject::from_ref(&*provider)) }
        .map_err(failed)
}

pub(crate) type Output = Retained<ProtocolObject<dyn MLFeatureProvider>>;

pub(crate) fn feature(output: &Output, name: &str) -> Result<Array> {
    unsafe {
        output
            .featureValueForName(&NSString::from_str(name))
            .and_then(|v| v.multiArrayValue())
    }
    .with_context(|| format!("the model returned no {name}"))
}

/// The elements of an array this crate allocated, which is contiguous.
pub(crate) fn data(a: &Array) -> &mut [f16] {
    let n = unsafe { a.count() } as usize;
    #[allow(deprecated)]
    unsafe {
        std::slice::from_raw_parts_mut(a.dataPointer().as_ptr().cast::<f16>(), n)
    }
}

/// The values of a float16 array in row-major order, whatever its padding.
pub(crate) fn values(a: &MLMultiArray) -> Result<Vec<f32>> {
    if unsafe { a.dataType() } != MLMultiArrayDataType::Float16 {
        bail!("unexpected output type");
    }
    let shape: Vec<usize> = unsafe { a.shape() }.iter().map(|n| n.as_usize()).collect();
    let strides: Vec<usize> = unsafe { a.strides() }
        .iter()
        .map(|n| n.as_usize())
        .collect();
    #[allow(deprecated)]
    let data = unsafe { a.dataPointer() }.cast::<f16>().as_ptr();
    let count = shape.iter().product();
    Ok((0..count)
        .map(|mut i| {
            let mut offset = 0;
            for (&d, &stride) in shape.iter().zip(&strides).rev() {
                offset += (i % d) * stride;
                i /= d;
            }
            // Safety: every index is within the array's shape and strides.
            unsafe { data.add(offset).read() }.to_f32()
        })
        .collect())
}
