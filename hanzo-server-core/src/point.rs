//! `POST /v1/point`: a screenshot and a request in words, the pixel to click out.
//! Served by a pointer model; any other model refuses it. When the model gives no answer the
//! response is `204 No Content`.

use anyhow::{anyhow, Error};
use axum::{
    extract::{Json, State},
    http,
    response::IntoResponse,
};
use hanzo_engine::{
    Constraint, Hanzo, NormalRequest, Request, RequestMessage, Response, SamplingParams,
};
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::{
    handler_core::{
        base_process_non_streaming_response, create_response_channel, send_request_with_model,
        ErrorToResponse, JsonError,
    },
    types::{ExtractedState, SharedState},
    util::{parse_image_url, sanitize_error_message, validate_model_name},
};

/// What to click, and on which screenshot.
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
pub struct PointRequest {
    #[serde(default = "default_model")]
    pub model: String,
    /// The screenshot at its own resolution, as a `data:` URL.
    pub image: String,
    /// The control to click, in words.
    pub instruction: String,
}

fn default_model() -> String {
    "default".to_string()
}

/// Where to click, in the screenshot's own pixels.
#[derive(Debug, Clone, Copy, Serialize, ToSchema)]
pub struct PointResponse {
    pub x: f32,
    pub y: f32,
    /// Share of the model's probability on the chosen part of the screenshot.
    pub score: f32,
}

pub enum PointResponder {
    Json(PointResponse),
    Unanswered,
    Refused(Error),
    Failed(Error),
}

impl IntoResponse for PointResponder {
    fn into_response(self) -> axum::response::Response {
        let error = |e: Error, status| {
            JsonError::new(sanitize_error_message(e.root_cause())).to_response(status)
        };
        match self {
            Self::Json(point) => Json(point).into_response(),
            Self::Unanswered => http::StatusCode::NO_CONTENT.into_response(),
            Self::Refused(e) => error(e, http::StatusCode::UNPROCESSABLE_ENTITY),
            Self::Failed(e) => error(e, http::StatusCode::INTERNAL_SERVER_ERROR),
        }
    }
}

#[utoipa::path(
    post,
    tag = "Hanzo",
    path = "/v1/point",
    request_body = PointRequest,
    responses(
        (status = 200, description = "The pixel to click", body = PointResponse),
        (status = 204, description = "The model gave no answer")
    )
)]
pub async fn point(
    State(state): ExtractedState,
    Json(request): Json<PointRequest>,
) -> PointResponder {
    if let Err(e) = validate_model_name(&request.model, state.clone()) {
        return PointResponder::Refused(e.into());
    }
    let image = match parse_image_url(&request.image).await {
        Ok(image) => image,
        Err(e) => return PointResponder::Refused(e),
    };
    let model = (request.model != "default").then_some(request.model);
    ask(state, image, request.instruction, model).await
}

async fn ask(
    state: SharedState,
    image: image::DynamicImage,
    instruction: String,
    model: Option<String>,
) -> PointResponder {
    let (tx, mut rx) = create_response_channel(Some(1));
    let request = Request::Normal(Box::new(NormalRequest {
        id: state.next_request_id(),
        messages: RequestMessage::Point { image, instruction },
        sampling_params: SamplingParams::deterministic(),
        response: tx,
        return_logprobs: false,
        is_streaming: false,
        suffix: None,
        constraint: Constraint::None,
        tool_choice: None,
        tools: None,
        logits_processors: None,
        return_raw_logits: false,
        web_search_options: None,
        enable_code_execution: false,
        code_execution_permission: None,
        code_execution_approval_notifier: None,
        agent_permission: None,
        agent_approval_handler: None,
        agent_approval_notifier: None,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        model_id: model.clone(),
        truncate_sequence: false,
        session_id: None,
        files: None,
        cache_salt: None,
        memory_namespaces: None,
        memory_banks: None,
        passes: None,
        session_memory: None,
        latent_edit: None,
        inference_policy: None,
    }));
    if let Err(e) = send_request_with_model(&state, request, model.as_deref()).await {
        return PointResponder::Failed(e);
    }
    let answer = base_process_non_streaming_response(
        &mut rx,
        state.clone(),
        |_, response| match response {
            Response::Embeddings { embeddings, .. } => match embeddings[..] {
                [found, x, y, score] if found == 1.0 => {
                    PointResponder::Json(PointResponse { x, y, score })
                }
                [found, ..] if found == 0.0 => PointResponder::Unanswered,
                _ => PointResponder::Failed(anyhow!("the model did not answer with a point")),
            },
            Response::ValidationError(e) => PointResponder::Refused(anyhow!(e.to_string())),
            Response::InternalError(e) => PointResponder::Failed(anyhow!(e)),
            Response::ModelError(message, _) => PointResponder::Failed(anyhow!(message)),
            _ => PointResponder::Failed(anyhow!("the model did not answer with a point")),
        },
        |_, e| PointResponder::Failed(anyhow!(e)),
    )
    .await;
    if let PointResponder::Failed(e) = &answer {
        Hanzo::maybe_log_error(state, e.as_ref());
    }
    answer
}
