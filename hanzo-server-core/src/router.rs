//! ## hanzo server router builder.

use std::sync::Arc;

use anyhow::Result;
use axum::{
    extract::DefaultBodyLimit,
    http::{self, header::HeaderName, Method},
    middleware,
    routing::{delete, get, post},
    Extension, Router,
};
use hanzo_engine::vision_models::delta_session::DeltaViTSessionRegistry;
use tower_http::cors::{AllowOrigin, CorsLayer};
#[cfg(feature = "swagger-ui")]
use utoipa_swagger_ui::SwaggerUi;

#[cfg(feature = "swagger-ui")]
use crate::openapi_doc::get_openapi_doc;
use crate::{
    animate::animate,
    approvals::{resolve_agent_approval, ApprovalBroker},
    audio_catalog::get_audio_catalog,
    audio_transcription::audio_transcription,
    chat_completion::chatcompletions,
    completions::completions,
    decisions::{decisions, KaiExtension, KaiRuntime},
    disagg::{disagg_decode, disagg_policy, disagg_prefill, DisaggExtension},
    embeddings::embeddings,
    files::{delete_file, get_file, get_file_content, list_files},
    handlers::{
        cache, delete_lsa_config, delete_session, get_lsa_config, get_model_status, get_session,
        health, metrics, models, put_session, re_isq, reload_model, root, set_lsa_config,
        system_doctor, system_info, tune_model, unload_model,
    },
    image_generation::image_generation,
    music_generation::music_generation,
    ple_adapters::{get_server_ple_bank, ple_bank_status, PleBankExtension, PleBankRuntime},
    realtime::{realtime_ws, RealtimeDuplexRegistry},
    responses::{cancel_response, create_response, delete_response, get_response},
    route::{classify_handler, route_handler},
    route_registry::{
        AGENT_APPROVAL_ROUTE, AI_CHAT_COMPLETIONS_ROUTE, AI_DECISIONS_ROUTE, AI_MODELS_ROUTE,
        ANIMATE_ROUTE, ANTHROPIC_COUNT_TOKENS_ROUTE, ANTHROPIC_MESSAGES_ROUTE,
        AUDIO_CATALOG_ROUTE, AUDIO_TRANSCRIPTION_ROUTE, AUDIO_VOICES_ROUTE,
        AUDIO_VOICE_CLONE_ROUTE, AUDIO_VOICE_DELETE_ROUTE, CACHE_ROUTE, CANCEL_RESPONSE_ROUTE,
        CHAT_COMPLETIONS_ROUTE, CHAT_PREFILL_DELETE_ROUTE, CHAT_PREFILL_ROUTE,
        COMPLETIONS_ROUTE, DECISIONS_ROUTE, DISAGG_DECODE_ROUTE, DISAGG_POLICY_ROUTE,
        DISAGG_PREFILL_ROUTE, EMBEDDINGS_ROUTE, FILES_ROUTE, FILE_CONTENT_ROUTE, FILE_ROUTE,
        HEALTH_ROUTE, IMAGE_GENERATION_ROUTE, LATENT_EDIT_CAPABILITIES_ROUTE,
        LATENT_EDIT_HANDLES_ROUTE, LATENT_EDIT_HANDLE_ROUTE, LEARNING_ACTIVATE_ROUTE,
        LEARNING_CHECKPOINTS_EXPORT_ROUTE, LEARNING_CHECKPOINTS_IMPORT_ROUTE,
        LEARNING_CHECKPOINTS_ROLLBACK_ROUTE, LEARNING_CHECKPOINTS_ROUTE, LEARNING_COMPILE_ROUTE,
        LEARNING_DEACTIVATE_ROUTE, LEARNING_EVALUATE_ROUTE, LEARNING_IDENTITY_ROUTE,
        LEARNING_JOB_ROUTE, LEARNING_MEMORIES_ROUTE, LEARNING_MEMORY_ROUTE, LEARNING_POLICY_ROUTE,
        LEARNING_RESET_ROUTE, LEARNING_SKILLS_INVALIDATE_ROUTE, LEARNING_SKILLS_ROUTE,
        LEARNING_STATUS_ROUTE, LEARNING_SWEEP_ROUTE, LIPSYNC_ROUTE, LSA_CONFIG_ROUTE,
        MEMORY_BANKS_MOUNT_ROUTE, MEMORY_BANKS_ROLLBACK_ROUTE, MEMORY_BANKS_ROUTE,
        MEMORY_BANKS_UNMOUNT_ROUTE, METRICS_ROUTE, MODELS_ROUTE, MODEL_STATUS_ROUTE,
        MUSIC_GENERATION_ROUTE, NEURAL_EDIT_ROUTE, PLE_BANK_STATUS_ROUTE, REALTIME_ROUTE,
        RELOAD_MODEL_ROUTE, RESPONSES_ROUTE, RESPONSE_ROUTE, RE_ISQ_ROUTE, ROOT_ROUTE, ROUTE_ROUTE,
        ROUTING_ROUTE, SESSION_ROUTE, SPEECH_GENERATION_ROUTE, SYSTEM_DOCTOR_ROUTE,
        SYSTEM_INFO_ROUTE, THREED_CONTENT_ROUTE, THREED_GENERATION_ROUTE, THREED_JOB_ROUTE,
        TRAINING_CLIENTS_ROUTE, TRAINING_CLIENT_ROUTE, TRAINING_FORWARD_BACKWARD_ROUTE,
        TRAINING_OPTIM_STEP_ROUTE, TRAINING_SAMPLE_ROUTE, TRAINING_SAVE_WEIGHTS_ROUTE,
        TRYON_GENERATION_ROUTE, TUNE_MODEL_ROUTE, UNLOAD_MODEL_ROUTE, VIDEO_CONTENT_ROUTE,
        VIDEO_GENERATION_ROUTE, VIDEO_JOB_ROUTE, VISION_SESSIONS_ROUTE, VISION_SESSION_ROUTE,
        VOICE_ROUTE, WORLDS_INFERENCE_ROUTE,
    },
    speech_generation::speech_generation,
    speculative_prefill::{
        bind_server_speculative_prefill, chat_prefill, delete_chat_prefill,
        speculative_prefill_coordinator, PrefillTelemetryLayer, SpeculativePrefillCoordinator,
        SpeculativePrefillExtension, HEADER_VOICE_SESSION_ID,
    },
    threed_generation::{create_3d, get_3d, get_3d_content},
    training::{
        create_training_client, delete_training_client, get_training_client, list_training_clients,
        training_forward_backward, training_optim_step, training_sample, training_save_weights,
        TrainingState,
    },
    tryon_generation::tryon_generation,
    types::SharedState,
    video_generation::{create_video, get_video, get_video_content},
    vision_sessions::{
        bind_server_delta_sessions, delete_vision_session, delta_session_registry,
        delta_vit_stream_middleware, get_vision_sessions, DeltaViTSessionExtension,
        HEADER_STREAM_ID,
    },
    voice_clones::{
        bind_server_voice_clones, clone_voice, delete_voice, list_voices, voice_clone_registry,
        VoiceCloneExtension, VoiceCloneRegistry,
    },
    worlds::world_inference,
};
use hanzo_worlds::WorldRegistry;

/// Server-level defaults for agentic features.
/// Injected as an axum Extension so handlers can apply them to incoming requests.
#[derive(Clone, Default)]
pub struct AgenticDefaults {
    pub max_tool_rounds: Option<usize>,
    pub tool_dispatch_url: Option<String>,
    pub agent_permission: Option<hanzo_engine::AgentPermission>,
    pub approval_broker: ApprovalBroker,
}

// NOTE(hanzoai): Accept up to 50mb input
const N_INPUT_SIZE: usize = 50;
const MB_TO_B: usize = 1024 * 1024; // 1024 kb in a mb

/// This is the axum default request body limit for the router. Accept up to 50mb input.
pub const DEFAULT_MAX_BODY_LIMIT: usize = N_INPUT_SIZE * MB_TO_B;

/// A builder for creating a hanzo server router with configurable options.
///
/// ### Examples
///
/// Basic usage:
/// ```ignore
/// use hanzo_server_core::router::RouterBuilder;
///
/// let router = RouterBuilder::new()
///     .with_hanzo(hanzo_instance)
///     .build()
///     .await?;
/// ```
///
/// With custom configuration:
/// ```ignore
/// use hanzo_server_core::router::RouterBuilder;
///
/// let router = RouterBuilder::new()
///     .with_hanzo(hanzo_instance)
///     .with_include_swagger_routes(false)
///     .with_base_path("/engine")
///     .build()
///     .await?;
/// ```
pub struct RouterBuilder {
    /// The shared hanzo instance
    hanzo: Option<SharedState>,
    /// Whether to include Swagger/OpenAPI documentation routes.
    /// Only available when the `swagger-ui` feature is enabled.
    #[cfg(feature = "swagger-ui")]
    include_swagger_routes: bool,
    /// Optional base path prefix for Swagger UI routes.
    /// Only available when the `swagger-ui` feature is enabled.
    #[cfg(feature = "swagger-ui")]
    base_path: Option<String>,
    /// Optional CORS allowed origins
    allowed_origins: Option<Vec<String>>,
    /// Optional axum default request body limit
    max_body_limit: Option<usize>,
    /// Server-level agentic defaults
    agentic_defaults: AgenticDefaults,
    /// Request defaults: budget, cap, sampling and reasoning controls, the served model id
    defaults: crate::defaults::Defaults,
    /// Host-owned multi-tenant registry for `/v1/worlds/{world}/inference`
    worlds: WorldRegistry,
    /// Optional in-process Kai decisions runtime for `/v1/decisions` and `/v1/ai/decisions`
    kai: KaiExtension,
    /// Disaggregated prefill/decode policy and optional runtime for `/v1/internal/disagg/*`
    disagg: DisaggExtension,
    /// Native full-duplex session factories for `/v1/realtime` and `/v1/voice`
    realtime_duplex: RealtimeDuplexRegistry,
    /// Optional shared zero-copy `.plebank` runtime mounted once across all models.
    ple_bank: PleBankExtension,
    /// Optional shared privacy-zeroizing DeltaViT session registry for `/v1/vision/sessions`.
    delta_vit_sessions: Option<Arc<DeltaViTSessionRegistry>>,
    /// Optional shared consent-gated voice clone registry for `/v1/audio/voices*`.
    voice_clones: Option<Arc<VoiceCloneRegistry>>,
    /// Optional shared zero-decode speculative KV-prefill coordinator for `/v1/chat/prefill*`.
    speculative_prefill: Option<Arc<SpeculativePrefillCoordinator>>,
}

impl Default for RouterBuilder {
    /// Creates a new builder with default configuration.
    fn default() -> Self {
        Self {
            hanzo: None,
            #[cfg(feature = "swagger-ui")]
            include_swagger_routes: true,
            #[cfg(feature = "swagger-ui")]
            base_path: None,
            allowed_origins: None,
            max_body_limit: None,
            agentic_defaults: AgenticDefaults::default(),
            defaults: crate::defaults::Defaults::default(),
            worlds: WorldRegistry::new(),
            kai: KaiExtension::default(),
            disagg: DisaggExtension::default(),
            realtime_duplex: RealtimeDuplexRegistry::default(),
            ple_bank: PleBankExtension::default(),
            delta_vit_sessions: None,
            voice_clones: None,
            speculative_prefill: None,
        }
    }
}

impl RouterBuilder {
    /// Creates a new `RouterBuilder` with default settings.
    ///
    /// This is equivalent to calling `Default::default()`.
    ///
    /// ### Examples
    ///
    /// ```ignore
    /// use hanzo_server_core::router::RouterBuilder;
    ///
    /// let builder = RouterBuilder::new();
    /// ```
    pub fn new() -> Self {
        Default::default()
    }

    /// Sets the shared hanzo instance
    pub fn with_hanzo(mut self, hanzo: SharedState) -> Self {
        self.hanzo = Some(hanzo);
        self
    }

    /// Configures whether to include OpenAPI doc routes.
    ///
    /// When enabled (default), the router will include routes for Swagger UI
    /// at `/docs` and the OpenAPI specification at `/api-doc/openapi.json`.
    /// These routes respect the configured base path if one is set.
    ///
    /// Only available when the `swagger-ui` feature is enabled.
    #[cfg(feature = "swagger-ui")]
    pub fn with_include_swagger_routes(mut self, include_swagger_routes: bool) -> Self {
        self.include_swagger_routes = include_swagger_routes;
        self
    }

    /// Sets a base path prefix for Swagger UI routes.
    ///
    /// When set, Swagger UI routes will be prefixed with the given path. This is
    /// useful when including the hanzo server instance in another axum project.
    ///
    /// Only available when the `swagger-ui` feature is enabled.
    #[cfg(feature = "swagger-ui")]
    pub fn with_base_path(mut self, base_path: &str) -> Self {
        self.base_path = Some(base_path.to_owned());
        self
    }

    /// Sets the CORS allowed origins.
    pub fn with_allowed_origins(mut self, origins: Vec<String>) -> Self {
        self.allowed_origins = Some(origins);
        self
    }

    /// Sets the axum default request body limit.
    pub fn with_max_body_limit(mut self, max_body_limit: usize) -> Self {
        self.max_body_limit = Some(max_body_limit);
        self
    }

    /// Sets the default maximum tool-call rounds for the agentic loop.
    pub fn with_max_tool_rounds(mut self, rounds: usize) -> Self {
        self.agentic_defaults.max_tool_rounds = Some(rounds);
        self
    }

    /// Sets the default maximum tool-call rounds if provided.
    pub fn with_max_tool_rounds_optional(mut self, rounds: Option<usize>) -> Self {
        if let Some(rounds) = rounds {
            self = self.with_max_tool_rounds(rounds);
        }
        self
    }

    /// Sets the URL to POST tool calls to for server-side execution.
    pub fn with_tool_dispatch_url(mut self, url: String) -> Self {
        self.agentic_defaults.tool_dispatch_url = Some(url);
        self
    }

    /// Sets the tool dispatch URL if provided.
    pub fn with_tool_dispatch_url_optional(mut self, url: Option<String>) -> Self {
        if let Some(url) = url {
            self = self.with_tool_dispatch_url(url);
        }
        self
    }

    pub fn with_agent_permission(mut self, permission: hanzo_engine::AgentPermission) -> Self {
        self.agentic_defaults.agent_permission = Some(permission);
        self
    }

    pub fn with_code_execution_permission(
        self,
        permission: hanzo_engine::CodeExecutionPermission,
    ) -> Self {
        self.with_agent_permission(permission.into())
    }

    pub fn with_approval_broker(mut self, broker: ApprovalBroker) -> Self {
        self.agentic_defaults.approval_broker = broker;
        self
    }

    /// Sets the request defaults: budget, cap, sampling and reasoning controls, served model id.
    pub fn with_defaults(mut self, defaults: crate::defaults::Defaults) -> Self {
        self.defaults = defaults;
        self
    }

    /// Sets the host-owned multi-tenant world registry for `/v1/worlds/{world}/inference`.
    pub fn with_worlds(mut self, worlds: WorldRegistry) -> Self {
        self.worlds = worlds;
        self
    }

    /// Attaches an in-process Kai decisions runtime for `/v1/decisions` and `/v1/ai/decisions`.
    pub fn with_kai(mut self, runtime: KaiRuntime) -> Self {
        self.kai = KaiExtension(Some(runtime));
        self
    }

    /// Attaches an optional in-process Kai decisions runtime.
    pub fn with_kai_optional(mut self, runtime: Option<KaiRuntime>) -> Self {
        self.kai = KaiExtension(runtime);
        self
    }

    /// Configures the disaggregated prefill/decode policy and optional runtime for
    /// `/v1/internal/disagg/{prefill,decode,policy}`.
    pub fn with_disagg(mut self, disagg: DisaggExtension) -> Self {
        self.disagg = disagg;
        self
    }

    /// Registers custom native [`hanzo_engine::FullDuplexSession`] factories for `/v1/realtime`
    /// and `/v1/voice` (e.g. `Llada3Live`, `MiniCpmO5`, `Qwen3Omni`).
    pub fn with_realtime_duplex(mut self, registry: RealtimeDuplexRegistry) -> Self {
        self.realtime_duplex = registry;
        self
    }

    /// Attaches a shared zero-copy `.plebank` runtime to `/v1/ple-bank/status` and optional
    /// chat context injection.
    pub fn with_ple_bank(mut self, runtime: std::sync::Arc<PleBankRuntime>) -> Self {
        self.ple_bank = PleBankExtension(Some(runtime));
        self
    }

    /// Optionally attaches a shared zero-copy `.plebank` runtime.
    pub fn with_ple_bank_optional(
        mut self,
        runtime: Option<std::sync::Arc<PleBankRuntime>>,
    ) -> Self {
        self.ple_bank = PleBankExtension(runtime);
        self
    }

    /// Attaches a shared privacy-zeroizing [`DeltaViTSessionRegistry`] for `/v1/vision/sessions`
    /// and `/v1/chat/completions` `x-hanzo-stream-id` telemetry headers.
    pub fn with_delta_vit_sessions(mut self, registry: Arc<DeltaViTSessionRegistry>) -> Self {
        self.delta_vit_sessions = Some(registry);
        self
    }

    /// Returns the configured [`DeltaViTSessionRegistry`] if explicitly attached before `build()`.
    pub fn delta_session_registry(&self) -> Option<Arc<DeltaViTSessionRegistry>> {
        self.delta_vit_sessions.clone()
    }

    /// Attaches a shared consent-gated [`VoiceCloneRegistry`] for `/v1/audio/voices*` and
    /// `voice: "clone:<id>"` lookup on `/v1/audio/speech`.
    pub fn with_voice_clones(mut self, registry: Arc<VoiceCloneRegistry>) -> Self {
        self.voice_clones = Some(registry);
        self
    }

    /// Attaches a shared [`SpeculativePrefillCoordinator`] for `/v1/chat/prefill`,
    /// `DELETE /v1/chat/prefill/{session_id}`, and `/v1/chat/completions` KV hit telemetry.
    pub fn with_speculative_prefill(
        mut self,
        coordinator: Arc<SpeculativePrefillCoordinator>,
    ) -> Self {
        self.speculative_prefill = Some(coordinator);
        self
    }

    /// Builds the configured axum router.
    ///
    /// ### Examples
    ///
    /// ```ignore
    /// use hanzo_server_core::router::RouterBuilder;
    ///
    /// let router = RouterBuilder::new()
    ///     .with_hanzo(hanzo_instance)
    ///     .build()
    ///     .await?;
    /// ```
    pub async fn build(self) -> Result<Router> {
        let hanzo = self
            .hanzo
            .ok_or_else(|| anyhow::anyhow!("`hanzo` instance must be set. Use `with_hanzo`."))?;

        let ple_bank = if self.ple_bank.0.is_some() {
            self.ple_bank
        } else {
            PleBankExtension(get_server_ple_bank(&hanzo))
        };

        let delta_registry = match self.delta_vit_sessions {
            Some(reg) => {
                bind_server_delta_sessions(&hanzo, Arc::clone(&reg));
                reg
            }
            None => delta_session_registry(&hanzo),
        };
        let delta_vit_sessions = DeltaViTSessionExtension::new(delta_registry);
        let voice_registry = match self.voice_clones {
            Some(reg) => {
                bind_server_voice_clones(&hanzo, Arc::clone(&reg));
                reg
            }
            None => voice_clone_registry(&hanzo),
        };
        let voice_clones = VoiceCloneExtension::new(voice_registry);
        let prefill_coordinator = match self.speculative_prefill {
            Some(coord) => {
                bind_server_speculative_prefill(&hanzo, Arc::clone(&coord));
                coord
            }
            None => speculative_prefill_coordinator(&hanzo),
        };
        let speculative_prefill =
            SpeculativePrefillExtension::with_hanzo(prefill_coordinator, &hanzo);

        #[allow(unused_mut)]
        let mut router = init_router(
            hanzo,
            self.allowed_origins,
            self.max_body_limit,
            self.agentic_defaults,
            self.defaults,
            self.worlds,
            self.kai,
            self.disagg,
            self.realtime_duplex,
            ple_bank,
            delta_vit_sessions,
            voice_clones,
            speculative_prefill,
        )?;

        #[cfg(feature = "swagger-ui")]
        if self.include_swagger_routes {
            let prefix = self.base_path.as_deref().unwrap_or("");
            let doc = get_openapi_doc(None);
            router = router.merge(
                SwaggerUi::new(format!("{prefix}/docs"))
                    .url(format!("{prefix}/api-doc/openapi.json"), doc),
            );
        }

        Ok(router)
    }
}

/// Initializes and configures the underlying axum router with Hanzo API endpoints.
///
/// This function creates a router with all the necessary API endpoints,
/// CORS configuration, and body size limits.
fn init_router(
    state: SharedState,
    allowed_origins: Option<Vec<String>>,
    max_body_limit: Option<usize>,
    agentic_defaults: AgenticDefaults,
    defaults: crate::defaults::Defaults,
    worlds: WorldRegistry,
    kai: KaiExtension,
    disagg: DisaggExtension,
    realtime_duplex: RealtimeDuplexRegistry,
    ple_bank: PleBankExtension,
    delta_vit_sessions: DeltaViTSessionExtension,
    voice_clones: VoiceCloneExtension,
    speculative_prefill: SpeculativePrefillExtension,
) -> Result<Router> {
    let allow_origin = if let Some(origins) = allowed_origins {
        let parsed_origins: Result<Vec<_>, _> = origins.into_iter().map(|o| o.parse()).collect();

        match parsed_origins {
            Ok(origins) => AllowOrigin::list(origins),
            Err(_) => anyhow::bail!("Invalid origin format"),
        }
    } else {
        AllowOrigin::any()
    };

    let router_max_body_limit = max_body_limit.unwrap_or(DEFAULT_MAX_BODY_LIMIT);

    let cors_layer = CorsLayer::new()
        .allow_methods([Method::GET, Method::POST, Method::PUT, Method::DELETE])
        .allow_headers([
            http::header::CONTENT_TYPE,
            http::header::AUTHORIZATION,
            HeaderName::from_static("x-api-key"),
            HeaderName::from_static("anthropic-version"),
            HeaderName::from_static("anthropic-beta"),
            HeaderName::from_static("x-org-id"),
            HeaderName::from_static("x-org-capabilities"),
            HeaderName::from_static("x-capture"),
            HeaderName::from_static("x-request-id"),
            HeaderName::from_static(HEADER_STREAM_ID),
            HeaderName::from_static(HEADER_VOICE_SESSION_ID),
        ])
        .allow_origin(allow_origin);

    // Every route is registered once, through its route-registry constant; API_ROUTES lists them
    // all (a path registered twice panics axum).
    let router = Router::new()
        .route(
            CHAT_COMPLETIONS_ROUTE.path,
            post(chatcompletions)
                .layer(middleware::from_fn(delta_vit_stream_middleware))
                .layer(PrefillTelemetryLayer),
        )
        .route(
            AI_CHAT_COMPLETIONS_ROUTE.path,
            post(chatcompletions)
                .layer(middleware::from_fn(delta_vit_stream_middleware))
                .layer(PrefillTelemetryLayer),
        )
        .route(CHAT_PREFILL_ROUTE.path, post(chat_prefill))
        .route(CHAT_PREFILL_DELETE_ROUTE.path, delete(delete_chat_prefill))
        .route(
            ANTHROPIC_MESSAGES_ROUTE.path,
            post(crate::anthropic::messages),
        )
        .route(
            ANTHROPIC_COUNT_TOKENS_ROUTE.path,
            post(crate::anthropic::count_tokens),
        )
        .route(COMPLETIONS_ROUTE.path, post(completions))
        .route(DECISIONS_ROUTE.path, post(decisions))
        .route(AI_DECISIONS_ROUTE.path, post(decisions))
        .route(EMBEDDINGS_ROUTE.path, post(embeddings))
        .route(MODELS_ROUTE.path, get(models))
        .route(AI_MODELS_ROUTE.path, get(models))
        .route(UNLOAD_MODEL_ROUTE.path, post(unload_model))
        .route(RELOAD_MODEL_ROUTE.path, post(reload_model))
        .route(MODEL_STATUS_ROUTE.path, post(get_model_status))
        .route(TUNE_MODEL_ROUTE.path, post(tune_model))
        .route(SYSTEM_INFO_ROUTE.path, get(system_info))
        .route(SYSTEM_DOCTOR_ROUTE.path, post(system_doctor))
        .route(
            LSA_CONFIG_ROUTE.path,
            get(get_lsa_config)
                .post(set_lsa_config)
                .delete(delete_lsa_config),
        )
        .route(
            MEMORY_BANKS_ROUTE.path,
            get(crate::memory_banks::list_memory_banks),
        )
        .route(
            MEMORY_BANKS_MOUNT_ROUTE.path,
            post(crate::memory_banks::mount_memory_bank),
        )
        .route(
            MEMORY_BANKS_UNMOUNT_ROUTE.path,
            post(crate::memory_banks::unmount_memory_bank),
        )
        .route(
            MEMORY_BANKS_ROLLBACK_ROUTE.path,
            post(crate::memory_banks::rollback_memory_banks),
        )
        .route(PLE_BANK_STATUS_ROUTE.path, get(ple_bank_status))
        .route(
            LEARNING_IDENTITY_ROUTE.path,
            get(crate::learning::learning_identity),
        )
        .route(
            LEARNING_COMPILE_ROUTE.path,
            post(crate::learning::submit_compile_job),
        )
        .route(
            NEURAL_EDIT_ROUTE.path,
            post(crate::learning::submit_neural_edit_job),
        )
        .route(
            LEARNING_JOB_ROUTE.path,
            get(crate::learning::get_compile_job),
        )
        .route(
            LEARNING_EVALUATE_ROUTE.path,
            post(crate::learning::evaluate_project_revision),
        )
        .route(
            LEARNING_ACTIVATE_ROUTE.path,
            post(crate::learning::activate_project_revision),
        )
        .route(
            LEARNING_DEACTIVATE_ROUTE.path,
            post(crate::learning::deactivate_project_revision),
        )
        .route(
            LEARNING_STATUS_ROUTE.path,
            get(crate::hmem_control::get_learning_status),
        )
        .route(
            LEARNING_POLICY_ROUTE.path,
            axum::routing::put(crate::hmem_control::put_learning_policy),
        )
        .route(
            LEARNING_MEMORIES_ROUTE.path,
            get(crate::hmem_control::list_learning_memories)
                .post(crate::hmem_control::create_learning_memory),
        )
        .route(
            LEARNING_MEMORY_ROUTE.path,
            get(crate::hmem_control::inspect_learning_memory)
                .delete(crate::hmem_control::delete_learning_memory),
        )
        .route(
            LEARNING_SKILLS_ROUTE.path,
            get(crate::hmem_control::list_learning_skills)
                .post(crate::hmem_control::create_learning_skill),
        )
        .route(
            LEARNING_SKILLS_INVALIDATE_ROUTE.path,
            post(crate::hmem_control::invalidate_learning_skill),
        )
        .route(
            LEARNING_SWEEP_ROUTE.path,
            post(crate::hmem_control::sweep_learning_lifecycle),
        )
        .route(
            LEARNING_CHECKPOINTS_ROUTE.path,
            get(crate::hmem_control::list_learning_checkpoints),
        )
        .route(
            LEARNING_CHECKPOINTS_EXPORT_ROUTE.path,
            post(crate::hmem_control::export_learning_checkpoint),
        )
        .route(
            LEARNING_CHECKPOINTS_IMPORT_ROUTE.path,
            post(crate::hmem_control::import_learning_checkpoint),
        )
        .route(
            LEARNING_CHECKPOINTS_ROLLBACK_ROUTE.path,
            post(crate::hmem_control::rollback_learning_checkpoint),
        )
        .route(
            LEARNING_RESET_ROUTE.path,
            axum::routing::delete(crate::hmem_control::reset_learning_state),
        )
        .route(
            LATENT_EDIT_CAPABILITIES_ROUTE.path,
            get(crate::latent_edit::get_latent_edit_capabilities),
        )
        .route(
            LATENT_EDIT_HANDLES_ROUTE.path,
            post(crate::latent_edit::register_latent_edit_handle),
        )
        .route(
            LATENT_EDIT_HANDLE_ROUTE.path,
            axum::routing::delete(crate::latent_edit::delete_latent_edit_handle),
        )
        .route(HEALTH_ROUTE.path, get(health))
        .route(METRICS_ROUTE.path, get(metrics))
        .route(CACHE_ROUTE.path, get(cache))
        .route(ROOT_ROUTE.path, get(root))
        .route(RE_ISQ_ROUTE.path, post(re_isq))
        .route(IMAGE_GENERATION_ROUTE.path, post(image_generation))
        .route(TRYON_GENERATION_ROUTE.path, post(tryon_generation))
        .route(ROUTING_ROUTE.path, post(route_handler))
        .route(ROUTE_ROUTE.path, post(classify_handler))
        .route(VIDEO_GENERATION_ROUTE.path, post(create_video))
        .route(VIDEO_JOB_ROUTE.path, get(get_video))
        .route(VIDEO_CONTENT_ROUTE.path, get(get_video_content))
        .route(THREED_GENERATION_ROUTE.path, post(create_3d))
        .route(THREED_JOB_ROUTE.path, get(get_3d))
        .route(THREED_CONTENT_ROUTE.path, get(get_3d_content))
        .route(FILES_ROUTE.path, get(list_files))
        .route(FILE_ROUTE.path, get(get_file).delete(delete_file))
        .route(FILE_CONTENT_ROUTE.path, get(get_file_content))
        .route(SPEECH_GENERATION_ROUTE.path, post(speech_generation))
        .route(AUDIO_CATALOG_ROUTE.path, get(get_audio_catalog))
        .route(AUDIO_VOICES_ROUTE.path, get(list_voices))
        .route(AUDIO_VOICE_CLONE_ROUTE.path, post(clone_voice))
        .route(AUDIO_VOICE_DELETE_ROUTE.path, delete(delete_voice))
        .route(MUSIC_GENERATION_ROUTE.path, post(music_generation))
        .route(AUDIO_TRANSCRIPTION_ROUTE.path, post(audio_transcription))
        .route(VISION_SESSIONS_ROUTE.path, get(get_vision_sessions))
        .route(VISION_SESSION_ROUTE.path, delete(delete_vision_session))
        .route(REALTIME_ROUTE.path, get(realtime_ws))
        .route(VOICE_ROUTE.path, get(realtime_ws))
        .route(ANIMATE_ROUTE.path, post(animate))
        .route(LIPSYNC_ROUTE.path, post(animate))
        .route(AGENT_APPROVAL_ROUTE.path, post(resolve_agent_approval))
        .route(RESPONSES_ROUTE.path, post(create_response))
        .route(
            RESPONSE_ROUTE.path,
            get(get_response).delete(delete_response),
        )
        .route(CANCEL_RESPONSE_ROUTE.path, post(cancel_response))
        .route(
            SESSION_ROUTE.path,
            get(get_session).put(put_session).delete(delete_session),
        )
        .route(
            TRAINING_CLIENTS_ROUTE.path,
            get(list_training_clients).post(create_training_client),
        )
        .route(
            TRAINING_CLIENT_ROUTE.path,
            get(get_training_client).delete(delete_training_client),
        )
        .route(
            TRAINING_FORWARD_BACKWARD_ROUTE.path,
            post(training_forward_backward),
        )
        .route(TRAINING_OPTIM_STEP_ROUTE.path, post(training_optim_step))
        .route(TRAINING_SAMPLE_ROUTE.path, post(training_sample))
        .route(
            TRAINING_SAVE_WEIGHTS_ROUTE.path,
            post(training_save_weights),
        )
        .route(WORLDS_INFERENCE_ROUTE.path, post(world_inference))
        .route(DISAGG_PREFILL_ROUTE.path, post(disagg_prefill))
        .route(DISAGG_DECODE_ROUTE.path, post(disagg_decode))
        .route(DISAGG_POLICY_ROUTE.path, get(disagg_policy))
        .layer(cors_layer)
        .layer(DefaultBodyLimit::max(router_max_body_limit))
        .layer(Extension(agentic_defaults.approval_broker.clone()))
        .layer(Extension(agentic_defaults))
        .layer(Extension(defaults))
        .layer(Extension(TrainingState::default()))
        .layer(Extension(worlds))
        .layer(Extension(kai))
        .layer(Extension(disagg))
        .layer(Extension(realtime_duplex))
        .layer(Extension(ple_bank))
        .layer(Extension(delta_vit_sessions))
        .layer(Extension(voice_clones))
        .layer(Extension(speculative_prefill))
        .with_state(state);

    Ok(crate::zap_server::with_binary_ws(router))
}
