//! PixelOne (arXiv 2611.30235): one forward over a screenshot and a request gives one pixel.
//!
//! A decision head scores every visual token against the state at `<|decide|>`; a pixel head
//! then chooses one of the `stride x stride` pixels under the winning token. No text is generated.
//! The screenshot is read at its own resolution, padded to the token stride with white.
//!
//! A request passes through three steps: [`Scene::new`] turns the screenshot and the request
//! into the model's input, [`Pointer::ask`] runs the model, and [`Layout::decode`] turns what
//! it read into a pixel. Only the middle one touches the device.

use std::{ops::Range, sync::Arc, time::Instant};

use hanzo_ml::{DType, Device, IndexOp, Result, Tensor, D};
use hanzo_nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use hanzo_quant::ShardedVarBuilder;
use image::RgbImage;
use tokenizers::Tokenizer;
use tracing::debug;

use super::{config::Config, text::Encoder};
use crate::{device_map::DeviceMapper, vision_models::qwen3_vl::vision::Qwen3VLVisionModel};

/// Side of the square of pixels one visual token covers.
const STRIDE: usize = 32;
const PATCH: usize = 16;
/// Most tokens one request may hold; a larger screenshot is refused, never shrunk.
const CONTEXT: usize = 32768;

/// What the checkpoint's own `pixelone.json` fixes about reading it.
#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct Manifest {
    schema: String,
    recipe: Recipe,
    pub(crate) weight_map: std::collections::HashMap<String, String>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct Recipe {
    decoder: String,
    prompt: String,
    attention_mode: String,
    subdivisions: usize,
    readout_width: usize,
}

impl Manifest {
    /// Refuses a checkpoint whose way of being read this code does not implement.
    pub(crate) fn check(&self) -> anyhow::Result<()> {
        let r = &self.recipe;
        if self.schema != "pixelone-pro-v1"
            || r.decoder != "coarse_first"
            || r.prompt != "valid_click_v1"
            || r.attention_mode != "bidirectional_full_layers"
            || r.subdivisions != STRIDE
        {
            anyhow::bail!(
                "unsupported pointer checkpoint: schema {}, decoder {}, prompt {}, attention {}, \
                 subdivisions {}",
                self.schema,
                r.decoder,
                r.prompt,
                r.attention_mode,
                r.subdivisions
            );
        }
        Ok(())
    }
}

/// `config.json` of the checkpoint: the backbone plus the head's two numbers.
#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct PointConfig {
    pub(crate) backbone_config: Config,
    head_dim: usize,
    head_logit_scale: f64,
}

pub use bounded::Point;

mod bounded {
    /// Where a click goes: the centre of one pixel of the screenshot, in its own pixels.
    /// [`Point::within`] is the only way to make one, so it is always inside the screenshot.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Point {
        x: f32,
        y: f32,
        /// Share of the decision head's probability on the chosen token.
        score: f32,
    }

    impl Point {
        /// The pixel at `column`, `row` of a `width` by `height` screenshot, if it has one.
        pub(super) fn within(
            column: usize,
            row: usize,
            width: usize,
            height: usize,
            score: f32,
        ) -> Option<Self> {
            (column < width && row < height).then(|| Self {
                x: column as f32 + 0.5,
                y: row as f32 + 0.5,
                score,
            })
        }

        /// An answer as the four numbers the engine's vector channel carries:
        /// `[1, x, y, score]` for a point and `[0, 0, 0, 0]` for none.
        pub(crate) fn row(answer: Option<Self>) -> [f32; 4] {
            answer.map_or([0.0; 4], |p| [1.0, p.x, p.y, p.score])
        }
    }
}

/// The token grid over one screenshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    width: usize,
    height: usize,
}

impl Layout {
    fn cols(self) -> usize {
        self.width.div_ceil(STRIDE)
    }

    fn rows(self) -> usize {
        self.height.div_ceil(STRIDE)
    }

    fn count(self) -> usize {
        self.rows() * self.cols()
    }

    /// The best-scored pixel of the screenshot under the token the model chose, or none if no
    /// pixel there has a finite score.
    fn decode(self, reading: &Reading) -> Option<Point> {
        let left = reading.token % self.cols() * STRIDE;
        let top = reading.token / self.cols() * STRIDE;
        reading
            .fine
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_finite())
            .filter_map(|(i, &s)| {
                let (column, row) = (left + i % STRIDE, top + i / STRIDE);
                Point::within(column, row, self.width, self.height, reading.share).map(|p| (p, s))
            })
            // The first of equal scores, as the reference's argmax takes it.
            .reduce(|best, next| if next.1 > best.1 { next } else { best })
            .map(|(point, _)| point)
    }

    /// Patch values in the order the vision tower reads them: by 2x2 block, then row and column
    /// within the block; each patch is `[channel, frame, row, column]` with two equal frames,
    /// normalized to `[-1, 1]`. Pixels past the screenshot are white.
    fn patches(self, image: &RgbImage) -> Vec<f32> {
        let (rows, cols) = (self.rows() * 2, self.cols() * 2);
        let mut out = Vec::with_capacity(rows * cols * 3 * 2 * PATCH * PATCH);
        for block in 0..self.count() {
            let (br, bc) = (block / self.cols(), block % self.cols());
            for inner in 0..4 {
                let top = (br * 2 + inner / 2) * PATCH;
                let left = (bc * 2 + inner % 2) * PATCH;
                for channel in 0..3 {
                    let start = out.len();
                    for y in top..top + PATCH {
                        for x in left..left + PATCH {
                            let v = if x < self.width && y < self.height {
                                image.get_pixel(x as u32, y as u32).0[channel]
                            } else {
                                u8::MAX
                            };
                            out.push(f32::from(v) / 127.5 - 1.0);
                        }
                    }
                    out.extend_from_within(start..);
                }
            }
        }
        out
    }
}

/// The text around the screenshot's tokens, as the checkpoint's chat template writes it. The
/// stamp is the midpoint of the two frames at 2 per second.
fn prompt(instruction: &str) -> anyhow::Result<(&'static str, String)> {
    if instruction.trim().is_empty() || instruction.contains("<|") {
        anyhow::bail!("expected a request in words, without model control tokens");
    }
    Ok((
        "<|im_start|>user\n<0.2 seconds><|vision_start|>",
        format!(
            "<|vision_end|>Locate the UI element for this instruction: \"{instruction}\". Select a \
             valid click position inside that element in the screenshot.\n<|decide|><|im_end|>\n"
        ),
    ))
}

/// Text and screenshot positions on the three rotary axes: the screenshot's tokens share one
/// time step and lie on its grid, and text resumes past the grid's longer side.
fn positions(before: usize, layout: Layout, after: usize) -> Vec<i64> {
    let (rows, cols) = (layout.rows(), layout.cols());
    let resume = before + rows.max(cols);
    let mut out = Vec::with_capacity(3 * (before + layout.count() + after));
    for axis in 0..3 {
        out.extend((0..before).map(|p| p as i64));
        out.extend((0..layout.count()).map(|i| {
            let offset = [0, i / cols, i % cols][axis];
            (before + offset) as i64
        }));
        out.extend((resume..resume + after).map(|p| p as i64));
    }
    out
}

/// The model's input for one screenshot and request, built without the device.
struct Scene {
    layout: Layout,
    patches: Vec<f32>,
    /// Token ids, with a placeholder for each visual token.
    ids: Vec<u32>,
    positions: Vec<i64>,
    /// Where the visual tokens sit in `ids`.
    visual: Range<usize>,
    /// Where the decision token sits in `ids`.
    decide: usize,
}

impl Scene {
    /// `before` and `after` are the tokens around the screenshot; `pad` holds the place of a
    /// visual token and `decide` is the token the heads read.
    fn new(
        image: &RgbImage,
        before: Vec<u32>,
        after: Vec<u32>,
        pad: u32,
        decide: u32,
    ) -> anyhow::Result<Self> {
        let layout = Layout {
            width: image.width() as usize,
            height: image.height() as usize,
        };
        if layout.count() == 0 {
            anyhow::bail!("the screenshot is empty");
        }
        let total = before.len() + layout.count() + after.len();
        if total.div_ceil(64) * 64 > CONTEXT {
            anyhow::bail!(
                "a {}x{} screenshot needs {total} tokens and the model reads {CONTEXT}; point \
                 within one window instead",
                layout.width,
                layout.height
            );
        }
        let visual = before.len()..before.len() + layout.count();
        let decide = after
            .iter()
            .position(|&t| t == decide)
            .map(|at| visual.end + at)
            .ok_or_else(|| anyhow::anyhow!("the prompt holds no decision token"))?;
        let positions = positions(before.len(), layout, after.len());
        let mut ids = before;
        ids.resize(visual.end, pad);
        ids.extend(after);
        Ok(Self {
            patches: layout.patches(image),
            layout,
            ids,
            positions,
            visual,
            decide,
        })
    }
}

/// What the model read in one scene.
struct Reading {
    /// The visual token the decision head chose.
    token: usize,
    /// Share of the decision head's probability on that token.
    share: f32,
    /// One score for each of the token's `STRIDE * STRIDE` pixels, row by row.
    fine: Vec<f32>,
}

/// The first of the highest finite logits and its share of the softmax over the finite ones.
fn choose(logits: &[f32]) -> Option<(usize, f32)> {
    let finite = || {
        logits
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, l)| l.is_finite())
    };
    let (token, best) = finite().reduce(|best, next| if next.1 > best.1 { next } else { best })?;
    let share = 1.0 / finite().map(|(_, l)| (l - best).exp()).sum::<f32>();
    Some((token, share))
}

struct Decision {
    query: Linear,
    key: Linear,
    bias: f32,
    scale: f64,
}

impl Decision {
    /// Cosine of every visual state `[n, hidden]` with the query `[1, hidden]`, scaled.
    fn forward(&self, spatial: &Tensor, query: &Tensor) -> Result<Vec<f32>> {
        let unit = |t: Tensor| -> Result<Tensor> {
            let norm = t.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
            t.broadcast_div(&norm.clamp(1e-6, f64::MAX)?)
        };
        let keys = unit(self.key.forward(spatial)?)?;
        let query = unit(self.query.forward(query)?)?;
        let cos = keys.broadcast_mul(&query)?.sum(D::Minus1)?;
        ((cos * self.scale)? + f64::from(self.bias))?.to_vec1()
    }
}

struct Pixel {
    norm: LayerNorm,
    visual: Linear,
    query: Linear,
    local: Conv2d,
    first: Linear,
    last: Linear,
}

impl Pixel {
    fn load(vb: ShardedVarBuilder, hidden: usize, width: usize) -> Result<Self> {
        let linear = |i: usize, o: usize, vb: ShardedVarBuilder| -> Result<Linear> {
            Ok(Linear::new(
                vb.get((o, i), "weight")?,
                Some(vb.get(o, "bias")?),
            ))
        };
        let local = vb.pp("local");
        Ok(Self {
            norm: LayerNorm::new(
                vb.pp("norm").get(hidden, "weight")?,
                vb.pp("norm").get(hidden, "bias")?,
                1e-5,
            ),
            visual: linear(hidden, width, vb.pp("visual"))?,
            query: linear(hidden, 2 * width, vb.pp("query"))?,
            local: Conv2d::new(
                local.get((width, 1, 3, 3), "weight")?,
                Some(local.get(width, "bias")?),
                Conv2dConfig {
                    padding: 1,
                    groups: width,
                    ..Default::default()
                },
            ),
            first: linear(width, width, vb.pp("mix").pp(0))?,
            last: linear(width, STRIDE * STRIDE, vb.pp("mix").pp(2))?,
        })
    }

    /// Scores for the `STRIDE * STRIDE` pixels under `token`, given every visual state
    /// `[n, hidden]` in grid order and the query `[1, hidden]`.
    fn forward(
        &self,
        spatial: &Tensor,
        query: &Tensor,
        layout: Layout,
        token: usize,
    ) -> Result<Vec<f32>> {
        let values = self.visual.forward(&self.norm.forward(spatial)?)?;
        let gates = self
            .query
            .forward(&self.norm.forward(query)?)?
            .chunk(2, D::Minus1)?;
        let values = values
            .broadcast_mul(&(gates[0].tanh()? + 1.0)?)?
            .broadcast_add(&gates[1])?;
        let width = values.dim(1)?;
        let grid = values
            .t()?
            .reshape((1, width, layout.rows(), layout.cols()))?;
        let near = self.local.forward(&grid)?.reshape((width, ()))?.t()?;
        let row = (values.i(token)? + near.i(token)?)?.unsqueeze(0)?;
        self.last
            .forward(&self.first.forward(&row)?.gelu_erf()?)?
            .i(0)?
            .to_vec1()
    }
}

/// A loaded pointer checkpoint. The backbone runs in BF16 and both heads in FP32, the split
/// the checkpoint was trained in.
pub struct Pointer {
    vision: Qwen3VLVisionModel,
    text: Encoder,
    decision: Decision,
    pixel: Pixel,
    tokenizer: Arc<Tokenizer>,
    pad: u32,
    device: Device,
}

impl Pointer {
    pub(crate) fn load(
        cfg: &PointConfig,
        manifest: &Manifest,
        vb: ShardedVarBuilder,
        tokenizer: Arc<Tokenizer>,
        mapper: &dyn DeviceMapper,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let backbone = &cfg.backbone_config;
        let vision_cfg = &backbone.vision_config;
        if vision_cfg.patch_size != PATCH
            || vision_cfg.spatial_merge_size != 2
            || vision_cfg.temporal_patch_size != 2
            || !vision_cfg.deepstack_visual_indexes.is_empty()
        {
            anyhow::bail!("unsupported pointer vision tower: {vision_cfg:?}");
        }
        let text_cfg = backbone.resolved_text_config();
        let brain = vb.clone().set_dtype(DType::BF16).pp("native");
        let full = vb.set_dtype(DType::F32);
        let heads = full.pp("native");

        let vision = Qwen3VLVisionModel::new(vision_cfg, brain.pp("backbone").pp("visual"))?;
        let text = Encoder::load(
            &text_cfg,
            brain.pp("backbone").pp("language_model"),
            heads.pp("backbone").pp("language_model"),
            mapper,
            device,
        )?;
        let hidden = text_cfg.hidden_size;
        let head = heads.pp("head");
        let linear = |vb: ShardedVarBuilder| -> Result<Linear> {
            Ok(Linear::new(
                vb.get((cfg.head_dim, hidden), "weight")?,
                Some(vb.get(cfg.head_dim, "bias")?),
            ))
        };
        let decision = Decision {
            query: linear(head.pp("q"))?,
            key: linear(head.pp("k"))?,
            bias: head.get(1, "bias")?.to_vec1::<f32>()?[0],
            scale: cfg.head_logit_scale,
        };
        let pixel = Pixel::load(full.pp("spatial"), hidden, manifest.recipe.readout_width)?;
        let pad = tokenizer
            .token_to_id("<|video_pad|>")
            .filter(|&id| id == backbone.video_token_id)
            .ok_or_else(|| anyhow::anyhow!("the tokenizer does not match the backbone"))?;
        Ok(Self {
            vision,
            text,
            decision,
            pixel,
            tokenizer,
            pad,
            device: device.clone(),
        })
    }

    fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode_fast(text, false)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec())
    }

    fn prepare(&self, image: &RgbImage, instruction: &str) -> anyhow::Result<Scene> {
        let (before, after) = prompt(instruction)?;
        let decide = self
            .tokenizer
            .token_to_id("<|decide|>")
            .ok_or_else(|| anyhow::anyhow!("the tokenizer has no decision token"))?;
        Scene::new(
            image,
            self.encode(before)?,
            self.encode(&after)?,
            self.pad,
            decide,
        )
    }

    /// One forward through the backbone and both heads; none if no token has a finite score.
    fn ask(&self, scene: &Scene) -> anyhow::Result<Option<Reading>> {
        let layout = scene.layout;
        let total = scene.ids.len();
        let start = Instant::now();
        // Where the time goes: the device is only made to finish a stage when someone reads it.
        let mark = |stage: &str| -> anyhow::Result<()> {
            if tracing::enabled!(tracing::Level::DEBUG) {
                self.device.synchronize()?;
                debug!(
                    stage,
                    ms = start.elapsed().as_secs_f64() * 1e3,
                    tokens = total
                );
            }
            Ok(())
        };

        let grid = Tensor::from_vec(
            vec![1, layout.rows() as u32 * 2, layout.cols() as u32 * 2],
            (1, 3),
            &self.device,
        )?;
        let pixels = Tensor::from_slice(
            &scene.patches,
            (layout.count() * 4, 3 * 2 * PATCH * PATCH),
            &self.device,
        )?;
        mark("pixels")?;
        let (visual, _) = self.vision.forward(&pixels, &grid)?;
        mark("vision")?;

        let embeds = self
            .text
            .embed(&Tensor::from_slice(&scene.ids, (1, total), &self.device)?)?;
        let Range {
            start: head,
            end: tail,
        } = scene.visual;
        let embeds = Tensor::cat(
            &[
                &embeds.narrow(1, 0, head)?,
                &visual.to_dtype(embeds.dtype())?.unsqueeze(0)?,
                &embeds.narrow(1, tail, total - tail)?,
            ],
            1,
        )?;
        let positions = Tensor::from_slice(&scene.positions, (3, 1, total), &self.device)?;
        let hidden = self.text.forward(embeds, &positions)?;
        mark("backbone")?;

        let spatial = hidden
            .i((0, head..tail))?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let query = hidden
            .i((0, scene.decide..scene.decide + 1))?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let Some((token, share)) = choose(&self.decision.forward(&spatial, &query)?) else {
            return Ok(None);
        };
        let fine = self.pixel.forward(&spatial, &query, layout, token)?;
        mark("heads")?;
        Ok(Some(Reading { token, share, fine }))
    }

    /// The pixel to click in `image` for `instruction`, or none if the model gave no answer.
    pub fn point(&self, image: &RgbImage, instruction: &str) -> anyhow::Result<Option<Point>> {
        let scene = self.prepare(image, instruction)?;
        Ok(self
            .ask(&scene)?
            .and_then(|reading| scene.layout.decode(&reading)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREEN: Layout = Layout {
        width: 100,
        height: 40,
    };

    #[test]
    fn a_screenshot_is_padded_up_to_the_stride() {
        assert_eq!((SCREEN.rows(), SCREEN.cols()), (2, 4));
    }

    fn reading(token: usize, fine: Vec<f32>) -> Reading {
        Reading {
            token,
            share: 0.5,
            fine,
        }
    }

    fn row(layout: Layout, reading: &Reading) -> [f32; 4] {
        Point::row(layout.decode(reading))
    }

    #[test]
    fn the_pixel_is_the_best_one_inside_the_screenshot() {
        // Token 7 is the last: it starts at (96, 32) and only 4x8 of it is on the screen.
        let mut scores = vec![0.0; STRIDE * STRIDE];
        scores[31 * STRIDE + 31] = 9.0;
        scores[2 * STRIDE + 3] = 1.0;
        assert_eq!(
            row(SCREEN, &reading(7, scores.clone())),
            [1.0, 99.5, 34.5, 0.5]
        );
        assert_eq!(row(SCREEN, &reading(0, scores)), [1.0, 31.5, 31.5, 0.5]);
        assert_eq!(
            row(SCREEN, &reading(5, vec![0.0; STRIDE * STRIDE])),
            [1.0, 32.5, 32.5, 0.5]
        );
    }

    #[test]
    fn no_answer_is_not_a_point() {
        assert_eq!(choose(&[f32::NAN, f32::INFINITY]), None);
        assert_eq!(choose(&[f32::NAN, 2.0, 2.0]), Some((1, 0.5)));
        let none = reading(0, vec![f32::NAN; STRIDE * STRIDE]);
        assert_eq!(SCREEN.decode(&none), None);
        // A token past the grid covers no pixel of the screenshot.
        let outside = reading(SCREEN.count(), vec![0.0; STRIDE * STRIDE]);
        assert_eq!(SCREEN.decode(&outside), None);
        assert_eq!(Point::row(None), [0.0; 4]);
    }

    #[test]
    fn a_scene_places_the_screenshot_between_the_text() {
        let image = RgbImage::new(100, 40);
        let scene = Scene::new(&image, vec![1, 2], vec![3, 9, 4], 0, 9).unwrap();
        assert_eq!(scene.ids, [1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 3, 9, 4]);
        assert_eq!((scene.visual, scene.decide), (2..10, 11));
        assert_eq!(scene.positions.len(), 3 * 13);
        assert!(Scene::new(&image, vec![1], vec![3], 0, 9).is_err());
        assert!(Scene::new(&RgbImage::new(0, 0), vec![1], vec![9], 0, 9).is_err());
    }

    #[test]
    fn patches_follow_the_block_order_and_pad_white() {
        let mut image = RgbImage::from_pixel(48, 32, image::Rgb([0, 0, 0]));
        // Row 16, column 0 opens the third patch of the first block.
        image.put_pixel(0, 16, image::Rgb([255, 0, 0]));
        let layout = Layout {
            width: 48,
            height: 32,
        };
        let patch = 3 * 2 * PATCH * PATCH;
        let values = layout.patches(&image);
        assert_eq!(values.len(), 2 * 4 * patch);
        assert_eq!(values[2 * patch], 1.0);
        // The second frame repeats the first.
        assert_eq!(values[2 * patch + PATCH * PATCH], 1.0);
        assert_eq!(values[0], -1.0);
        // The second block's right half is past the screenshot.
        assert_eq!(values[5 * patch], 1.0);
        assert_eq!(values[4 * patch], -1.0);
    }

    #[test]
    fn text_resumes_past_the_longer_side_of_the_grid() {
        let p = positions(2, SCREEN, 2);
        let n = 2 + 8 + 2;
        assert_eq!(&p[0..n], &[0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 6, 7]);
        assert_eq!(&p[n..2 * n], &[0, 1, 2, 2, 2, 2, 3, 3, 3, 3, 6, 7]);
        assert_eq!(&p[2 * n..], &[0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn a_request_may_not_carry_control_tokens() {
        assert!(prompt("  ").is_err());
        assert!(prompt("open <|decide|>").is_err());
        let (_, after) = prompt("Open Notes").unwrap();
        assert!(after.contains("\"Open Notes\""));
        assert!(after.ends_with("<|decide|><|im_end|>\n"));
    }
}
