//! Serving a screen pointer: one screenshot and one request per sequence, answered in one
//! forward with a point or with none. See [`Pointer`] and [`Point::row`].

use std::any::Any;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use hanzo_ml::{DType, Device, Tensor};
use hf_hub::{api::sync::ApiBuilder, Repo, RepoType};
use image::RgbImage;
use rand_isaac::Isaac64Rng;
use tokio::sync::Mutex;
use tracing::info;

use super::inputs_processor::text_models_inputs_processor::PagedAttentionMeta;
use super::inputs_processor::{InputProcessorOutput, InputsProcessor, InputsProcessorType};
use super::processing::{MessagesAction, Processor};
use super::{
    AnyMoePipelineMixin, Cache, CacheManagerMixin, ChatTemplate, EitherCache, ForwardInputsResult,
    GeneralMetadata, IsqPipelineMixin, Loader, MetadataMixin, ModelCategory, ModelKind, ModelPaths,
    PreProcessingMixin, TokenSource,
};
use crate::device_map::{DeviceMapSetting, DeviceMapper};
use crate::pipeline::sampling::sample_and_add_toks;
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::Sequence;
use crate::utils::{
    tokens::get_token,
    varbuilder_utils::{from_mmaped_safetensors, DeviceForLoadTensor},
};
use crate::vision_models::qwen3_5::point::{Manifest, Point, PointConfig, Pointer};
use crate::{IsqType, Modalities, PagedAttentionConfig, Pipeline, SupportedModality, TryIntoDType};

struct PointInputs {
    requests: Vec<(RgbImage, String)>,
}

struct PointInputsProcessor;

impl InputsProcessor for PointInputsProcessor {
    #[allow(clippy::too_many_arguments)]
    fn process_inputs(
        &self,
        _tokenizer: Option<Arc<tokenizers::Tokenizer>>,
        input_seqs: &mut [&mut Sequence],
        _is_prompt: bool,
        _is_xlora: bool,
        _device: &Device,
        _no_kv_cache: bool,
        _last_n_context_len: Option<(usize, usize)>,
        _return_raw_logits: bool,
        _sliding_window: Option<usize>,
        _other_config: Option<Arc<dyn Any>>,
        _paged_attn_metadata: Option<PagedAttentionMeta>,
        _mapper: Option<&dyn DeviceMapper>,
    ) -> Result<InputProcessorOutput> {
        let requests = input_seqs
            .iter_mut()
            .map(|seq| {
                let image = seq
                    .take_images()
                    .and_then(|images| images.into_iter().next())
                    .context("a point request carried no screenshot")?;
                Ok((image.into_rgb8(), seq.get_initial_prompt().to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(InputProcessorOutput {
            seq_indices: (0..requests.len()).collect(),
            inputs: Box::new(PointInputs { requests }),
        })
    }

    fn get_type(&self) -> InputsProcessorType {
        InputsProcessorType::Vision
    }
}

struct PointProcessor;

impl Processor for PointProcessor {
    fn inputs_processor(&self) -> Arc<dyn InputsProcessor> {
        Arc::new(PointInputsProcessor)
    }
    fn get_special_tokens(&self) -> &[&'static str] {
        &[]
    }
    fn template_action(&self) -> MessagesAction {
        MessagesAction::Keep
    }
}

struct PointPipeline {
    model: Pointer,
    model_id: String,
    metadata: Arc<GeneralMetadata>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    processor: Arc<dyn Processor + Send + Sync>,
    device: Device,
    /// The engine asks every pipeline for a cache; a pointer keeps nothing in it.
    cache: EitherCache,
}

impl PreProcessingMixin for PointPipeline {
    fn get_processor(&self) -> Arc<dyn Processor> {
        self.processor.clone()
    }
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        None
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        None
    }
}

impl IsqPipelineMixin for PointPipeline {
    fn re_isq_model(&mut self, _dtype: IsqType) -> Result<()> {
        anyhow::bail!("a pointer is served at the precision it was trained at")
    }
}

impl CacheManagerMixin for PointPipeline {
    fn clone_in_cache(&self, _seqs: &mut [&mut Sequence]) {}
    fn clone_out_cache(&self, _seqs: &mut [&mut Sequence]) {}
    fn set_none_cache(
        &self,
        _seqs: &mut [&mut Sequence],
        _reset_non_granular: bool,
        _modify_draft_cache: bool,
        _load_preallocated_cache: bool,
    ) {
    }
    fn cache(&self) -> &EitherCache {
        &self.cache
    }
}

impl MetadataMixin for PointPipeline {
    fn device(&self) -> Device {
        self.device.clone()
    }
    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        self.metadata.clone()
    }
    fn name(&self) -> String {
        self.model_id.clone()
    }
    fn reset_non_granular_state(&self) {}
    fn tokenizer(&self) -> Option<Arc<tokenizers::Tokenizer>> {
        None
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        Some(&*self.mapper)
    }
}

#[async_trait::async_trait]
impl Pipeline for PointPipeline {
    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        _return_raw_logits: bool,
    ) -> hanzo_ml::Result<ForwardInputsResult> {
        let PointInputs { requests } = *inputs.downcast::<PointInputs>().expect("Downcast failed.");
        let mut points = Vec::with_capacity(requests.len() * 4);
        for (image, instruction) in &requests {
            let answer = self
                .model
                .point(image, instruction)
                .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;
            points.extend(Point::row(answer));
        }
        Ok(ForwardInputsResult::Embeddings {
            embeddings: Tensor::from_vec(points, (requests.len(), 4), &Device::Cpu)?,
        })
    }

    async fn sample_causal_gen(
        &self,
        seqs: &mut [&mut Sequence],
        logits: Vec<Tensor>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> Result<(), hanzo_ml::Error> {
        // Never reached: a one-shot sequence answers before any sampling.
        sample_and_add_toks(self, seqs, logits, prefix_cacher, disable_eos_stop, rng).await
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::Point
    }
}

impl AnyMoePipelineMixin for PointPipeline {}

/// Loads a pointer checkpoint: `config.json`, `pixelone.json`, `tokenizer.json` and the
/// weight shards the manifest names.
pub struct PointLoader {
    model_id: String,
    hf_cache_path: Option<PathBuf>,
}

/// The files of one checkpoint, on disk.
struct Files {
    config: PathBuf,
    manifest: PathBuf,
    tokenizer: PathBuf,
    weights: Vec<PathBuf>,
}

impl PointLoader {
    pub fn new(model_id: String, hf_cache_path: Option<PathBuf>) -> Self {
        Self {
            model_id,
            hf_cache_path,
        }
    }

    fn files(
        &self,
        revision: Option<String>,
        token_source: &TokenSource,
        silent: bool,
    ) -> Result<Files> {
        let mut builder = ApiBuilder::from_cache(
            self.hf_cache_path
                .clone()
                .map(hf_hub::Cache::new)
                .unwrap_or_default(),
        )
        .with_progress(!silent)
        .with_token(get_token(token_source)?);
        if let Some(dir) = crate::hf_hub_cache_dir() {
            builder = builder.with_cache_dir(dir);
        }
        let revision = revision.unwrap_or_else(|| "main".to_string());
        let api = builder.build()?.repo(Repo::with_revision(
            self.model_id.clone(),
            RepoType::Model,
            revision.clone(),
        ));
        let id = Path::new(&self.model_id);
        let get = |file: &str| crate::pipeline::hf::get_file(&api, id, file, &revision);
        let manifest = get("pixelone.json")?;
        let shards: std::collections::BTreeSet<String> = read::<Manifest>(&manifest)?
            .weight_map
            .into_values()
            .collect();
        Ok(Files {
            config: get("config.json")?,
            tokenizer: get("tokenizer.json")?,
            weights: shards.iter().map(|s| get(s)).collect::<Result<_>>()?,
            manifest,
        })
    }

    fn build(
        &self,
        files: Files,
        device: &Device,
        silent: bool,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let config: PointConfig = read(&files.config)?;
        let manifest: Manifest = read(&files.manifest)?;
        manifest.check()?;
        let tokenizer = Arc::new(
            tokenizers::Tokenizer::from_file(&files.tokenizer).map_err(anyhow::Error::msg)?,
        );
        let layers = config.backbone_config.text_config.num_hidden_layers;
        let mapper = DeviceMapSetting::dummy().into_mapper(
            layers,
            device,
            None,
            std::slice::from_ref(device),
        )?;
        let vb = from_mmaped_safetensors(
            files.weights,
            vec![],
            Some(DType::BF16),
            device,
            vec![None],
            silent,
            None,
            |_| true,
            Arc::new(|_| DeviceForLoadTensor::Base),
        )?;
        let model = Pointer::load(&config, &manifest, vb, tokenizer, &*mapper, device)?;
        let metadata = Arc::new(GeneralMetadata {
            max_seq_len: config.backbone_config.text_config.max_position_embeddings,
            llg_factory: None,
            is_xlora: false,
            no_prefix_cache: true,
            num_hidden_layers: layers,
            eos_tok: vec![],
            kind: ModelKind::Normal,
            no_kv_cache: true,
            activation_dtype: DType::BF16,
            sliding_window: None,
            cache_config: None,
            cache_engine: None,
            model_metadata: None,
            modalities: Modalities {
                input: vec![SupportedModality::Text, SupportedModality::Vision],
                output: vec![SupportedModality::Point],
            },
            qsa_sliding_capable: false,
        });
        info!("Screen pointer loaded: {layers} layers.");
        Ok(Arc::new(Mutex::new(PointPipeline {
            model,
            model_id: self.model_id.clone(),
            metadata,
            mapper,
            processor: Arc::new(PointProcessor),
            device: device.clone(),
            cache: EitherCache::Full(Cache::new(0, false)),
        })))
    }
}

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let text = std::fs::read_to_string(path)?;
    serde_json::from_str(&text).with_context(|| format!("unreadable {}", path.display()))
}

impl Loader for PointLoader {
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        _dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        _mapper: DeviceMapSetting,
        _in_situ_quant: Option<IsqType>,
        _paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let files = self.files(revision, &token_source, silent)?;
        self.build(files, device, silent)
    }

    #[allow(
        clippy::type_complexity,
        clippy::too_many_arguments,
        clippy::borrowed_box
    )]
    fn load_model_from_path(
        &self,
        _paths: &Box<dyn ModelPaths>,
        _dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        _mapper: DeviceMapSetting,
        _in_situ_quant: Option<IsqType>,
        _paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let files = self.files(None, &TokenSource::CacheToken, silent)?;
        self.build(files, device, silent)
    }

    fn get_id(&self) -> String {
        self.model_id.clone()
    }

    fn get_kind(&self) -> ModelKind {
        ModelKind::Normal
    }
}
