//! Asynchronous detokenization and streaming response dispatch worker.
//!
//! Decouples two synchronous CPU bottlenecks off the main GPU decode thread:
//! 1. **Streaming SSE response dispatch (`AsyncStreamRelay`)**: interposes a bounded
//!    per-sequence FIFO relay channel between each streaming [`Sequence`] and the downstream
//!    SSE client `Sender<Response>`, so client backpressure never stalls the GPU decode loop.
//!    Terminal chunks/errors flush in strict FIFO order, and downstream disconnects propagate
//!    cancellation back to the sequence immediately. Also offloads `Request::Detokenize`.
//! 2. **Incremental per-token detokenization (`DetokenizeDispatcher`)**: processes sampled
//!    token bytes off-thread via a bounded `tokio::sync::mpsc` worker (`OVERLAP_SCHED=1`) or
//!    synchronously inline (`OVERLAP_SCHED=0`) using the exact same state machine:
//!    - Multi-byte UTF-8 boundary buffering (split CJK/emoji tokens emit only complete UTF-8;
//!      incomplete trailing bytes flush lossily on terminal EOS/stop/max_tokens).
//!    - Multi-token stop-string matching + partial-prefix holding buffer (`galil_seiferas`),
//!      releasing held bytes on non-stop termination.
//!    - Exact EOS, stop-token, `max_tokens`, cancellation, chat leading-whitespace trimming,
//!      and SentencePiece `▁` fixup.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use tokenizers::Tokenizer;
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinHandle,
};

use crate::{
    engine::overlap_scheduler::OverlapTelemetry, request::DetokenizationRequest,
    response::Response, sequence::StopReason,
};

/// Default bounded capacity for per-sequence stream relays and the async detokenize channel.
pub const DEFAULT_DETOK_QUEUE_CAPACITY: usize = 256;

/// Resolve the bounded queue capacity from `ENGINE_OVERLAP_QUEUE_CAPACITY` (clamped to `[1, 4096]`).
pub fn resolve_detok_queue_capacity() -> usize {
    for key in ["ENGINE_OVERLAP_QUEUE_CAPACITY", "OVERLAP_QUEUE_CAPACITY"] {
        if let Ok(raw) = std::env::var(key) {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                if parsed >= 1 {
                    return parsed.min(4096);
                }
            }
        }
    }
    DEFAULT_DETOK_QUEUE_CAPACITY
}

/// Returns the length of the longest suffix of `text` that is a proper prefix of `stop`.
/// Mirrors `Sequence::split_at_stop`'s `partial_stop_len` so stop-string holding is identical.
#[inline]
fn partial_stop_len(text: &[u8], stop: &[u8]) -> usize {
    (1..stop.len().min(text.len() + 1))
        .rev()
        .find(|&k| text.ends_with(&stop[..k]))
        .unwrap_or(0)
}

/// Returns whether a [`Response`] ends the request stream and should mark relay completion.
fn is_terminal_response(resp: &Response) -> bool {
    match resp {
        Response::Done(_)
        | Response::CompletionDone(_)
        | Response::InternalError(_)
        | Response::ValidationError(_)
        | Response::ModelError(_, _)
        | Response::CompletionModelError(_, _)
        | Response::ImageGeneration(_)
        | Response::Speech { .. }
        | Response::Frames { .. }
        | Response::Transcription { .. }
        | Response::Raw { .. }
        | Response::Embeddings { .. } => true,
        Response::Chunk(chunk) => chunk.choices.iter().any(|c| c.finish_reason.is_some()),
        Response::CompletionChunk(chunk) => chunk.choices.iter().any(|c| c.finish_reason.is_some()),
        Response::SpeechChunk { is_final, .. } => *is_final,
        Response::AgenticToolCallProgress { .. }
        | Response::AgenticToolApprovalRequired { .. }
        | Response::File(_) => false,
    }
}

/// Live engine relay decoupling streaming `Sender<Response>` sends and `Request::Detokenize`
/// off the GPU decode thread with bounded backpressure and strict per-sequence FIFO ordering.
#[derive(Clone)]
pub struct AsyncStreamRelay {
    enabled: bool,
    queue_capacity: usize,
    telemetry: Arc<OverlapTelemetry>,
}

impl AsyncStreamRelay {
    pub fn new(enabled: bool, queue_capacity: usize, telemetry: Arc<OverlapTelemetry>) -> Self {
        Self {
            enabled,
            queue_capacity: queue_capacity.max(1),
            telemetry,
        }
    }

    pub fn from_perf_flags(telemetry: Arc<OverlapTelemetry>) -> Self {
        Self::new(
            crate::perf_flags::overlap_sched_enabled(),
            resolve_detok_queue_capacity(),
            telemetry,
        )
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Wrap a streaming request's downstream `Sender<Response>` with a bounded async relay task.
    ///
    /// - When disabled (`OVERLAP_SCHED=0`), returns `downstream` directly (legacy inline path).
    /// - When enabled (`OVERLAP_SCHED=1`), spawns a per-stream FIFO relay backed by a bounded
    ///   channel of size `self.queue_capacity`. The GPU decode loop writes to the bounded relay
    ///   without stalling on slow SSE consumers, terminal responses flush cleanly in order, and
    ///   downstream client disconnects drop the internal receiver immediately so `Sequence`
    ///   cancels on the next token.
    pub fn wrap_streaming_responder(
        &self,
        downstream: mpsc::Sender<Response>,
    ) -> (mpsc::Sender<Response>, Option<JoinHandle<()>>) {
        if !self.enabled {
            return (downstream, None);
        }
        let (tx, mut rx) = mpsc::channel::<Response>(self.queue_capacity);
        let telemetry = Arc::clone(&self.telemetry);
        let handle = tokio::spawn(async move {
            while let Some(resp) = rx.recv().await {
                telemetry.record_detok_enqueue();
                let terminal = is_terminal_response(&resp);
                let send_ok = match downstream.try_send(resp) {
                    Ok(()) => true,
                    Err(mpsc::error::TrySendError::Full(resp)) => {
                        telemetry.record_detok_backpressure_wait();
                        downstream.send(resp).await.is_ok()
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => false,
                };
                telemetry.record_detok_complete();
                if !send_ok {
                    // Downstream client disconnected: drop `rx` immediately so the sequence's
                    // next send sees `SendError` and cancels without wasting GPU steps.
                    break;
                }
                if terminal {
                    // Keep draining any trailing non-chunk frames (if any), then exit when closed.
                    continue;
                }
            }
        });
        (tx, Some(handle))
    }

    /// Offload a standalone `Request::Detokenize` off the main engine loop onto a blocking worker
    /// when overlap is enabled, or run it inline when disabled.
    pub async fn dispatch_detokenize_request(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        request: DetokenizationRequest,
    ) {
        let Some(tokenizer) = tokenizer else {
            let _ = request
                .response
                .send(Err(anyhow::Error::msg(
                    "Pipeline does not include a tokenizer.",
                )))
                .await;
            return;
        };

        if !self.enabled {
            let res = tokenizer
                .decode(&request.tokens, request.skip_special_tokens)
                .map_err(anyhow::Error::msg);
            let _ = request.response.send(res).await;
            return;
        }

        let telemetry = Arc::clone(&self.telemetry);
        telemetry.record_detok_enqueue();
        tokio::spawn(async move {
            let tokens = request.tokens;
            let skip_special = request.skip_special_tokens;
            let decoded = tokio::task::spawn_blocking(move || {
                tokenizer
                    .decode(&tokens, skip_special)
                    .map_err(anyhow::Error::msg)
            })
            .await
            .unwrap_or_else(|e| Err(anyhow::Error::msg(format!("detokenize task failed: {e}"))));
            telemetry.record_detok_complete();
            let _ = request.response.send(decoded).await;
        });
    }
}

/// Static configuration for one sequence registered with [`DetokenizeDispatcher`].
#[derive(Clone, Debug)]
pub struct SequenceDetokenizeConfig {
    pub seq_id: usize,
    pub is_chat: bool,
    pub stop_strings: Vec<String>,
    pub stop_tokens: Vec<u32>,
    pub eos_tokens: Vec<u32>,
    pub max_tokens: Option<usize>,
}

/// One sampled token event fed from the decode step into the detokenize pipeline.
#[derive(Clone, Debug)]
pub struct DetokenizeTokenEvent {
    pub seq_id: usize,
    pub token_id: u32,
    pub token_bytes: Vec<u8>,
    pub canceled: bool,
}

/// One formatted streaming chunk emitted by the detokenize pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetokenizeChunkOutput {
    pub seq_id: usize,
    pub text: String,
    pub finish_reason: Option<String>,
    pub emitted_tokens: usize,
}

/// Per-sequence incremental detokenization state machine.
/// Shared identically by the synchronous (`OVERLAP_SCHED=0`) and asynchronous (`OVERLAP_SCHED=1`)
/// paths so both modes produce byte-identical, chunk-identical outputs.
struct SequenceDetokenizeState {
    config: SequenceDetokenizeConfig,
    downstream: mpsc::Sender<DetokenizeChunkOutput>,
    completion_bytes: Vec<u8>,
    held_stop_bytes: Vec<u8>,
    stream_idx: usize,
    generated_tokens: usize,
    finished: bool,
    canceled: Arc<AtomicBool>,
}

impl SequenceDetokenizeState {
    fn new(
        config: SequenceDetokenizeConfig,
        downstream: mpsc::Sender<DetokenizeChunkOutput>,
        canceled: Arc<AtomicBool>,
    ) -> Self {
        Self {
            config,
            downstream,
            completion_bytes: Vec::new(),
            held_stop_bytes: Vec::new(),
            stream_idx: 0,
            generated_tokens: 0,
            finished: false,
            canceled,
        }
    }

    fn split_at_stop(&mut self, bytes: Vec<u8>) -> (Vec<u8>, Option<StopReason>) {
        if self.config.stop_strings.is_empty() {
            return (bytes, None);
        }
        let mut text = std::mem::take(&mut self.held_stop_bytes);
        text.extend_from_slice(&bytes);
        let hit = self
            .config
            .stop_strings
            .iter()
            .enumerate()
            .filter(|(_, stop)| !stop.is_empty())
            .filter_map(|(idx, stop)| {
                galil_seiferas::gs_find(&text, stop.as_bytes()).map(|pos| (pos, idx))
            })
            .min();
        if let Some((pos, stop_string_idx)) = hit {
            text.truncate(pos);
            let reason = StopReason::StopString {
                stop_string_idx,
                completion_bytes_pos: self.completion_bytes.len() + pos,
            };
            return (text, Some(reason));
        }
        let keep = self
            .config
            .stop_strings
            .iter()
            .map(|stop| partial_stop_len(&text, stop.as_bytes()))
            .max()
            .unwrap_or(0);
        self.held_stop_bytes = text.split_off(text.len() - keep);
        (text, None)
    }

    fn take_utf8_delta(&mut self, force_flush: bool) -> Option<String> {
        let pending = &self.completion_bytes[self.stream_idx..];
        if pending.is_empty() {
            return None;
        }
        let is_first = self.stream_idx == 0;
        let emitted = match std::str::from_utf8(pending) {
            Ok(valid) => {
                self.stream_idx = self.completion_bytes.len();
                valid.to_string()
            }
            Err(err) => {
                if err.error_len().is_none() && !force_flush {
                    // Incomplete multi-byte UTF-8 sequence at the tail: emit any complete prefix
                    // before it and buffer the trailing incomplete bytes until the next token.
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to == 0 {
                        return None;
                    }
                    let prefix = std::str::from_utf8(&pending[..valid_up_to])
                        .expect("valid_up_to is guaranteed valid UTF-8")
                        .to_string();
                    self.stream_idx += valid_up_to;
                    prefix
                } else {
                    // Terminal flush or invalid byte sequence: flush lossily without dropping.
                    self.stream_idx = self.completion_bytes.len();
                    String::from_utf8_lossy(pending).into_owned()
                }
            }
        };

        let text = if is_first && self.config.is_chat {
            emitted.trim_start().to_string()
        } else {
            emitted
        };
        Some(text.replace('▁', " "))
    }

    /// Process one token event and produce an optional streaming chunk (in strict order).
    fn process_token(&mut self, event: DetokenizeTokenEvent) -> Option<DetokenizeChunkOutput> {
        if self.finished {
            return None;
        }

        let mut stop_reason = if event.canceled || self.canceled.load(Ordering::Acquire) {
            Some(StopReason::Canceled)
        } else if self.config.eos_tokens.contains(&event.token_id) {
            Some(StopReason::Eos)
        } else if self.config.stop_tokens.contains(&event.token_id) {
            Some(StopReason::StopTok(event.token_id))
        } else if self
            .config
            .max_tokens
            .is_some_and(|max| self.generated_tokens + 1 >= max)
        {
            Some(StopReason::Length(self.config.max_tokens.unwrap()))
        } else {
            None
        };

        let stopped_by_token = matches!(
            stop_reason,
            Some(StopReason::Eos | StopReason::StopTok(_) | StopReason::Canceled)
        );

        if !stopped_by_token {
            let (committed, stop_hit) = self.split_at_stop(event.token_bytes);
            self.completion_bytes.extend_from_slice(&committed);
            if let Some(hit) = stop_hit {
                stop_reason = Some(hit);
            }
        }
        if stop_reason.is_some()
            && !matches!(
                stop_reason,
                Some(StopReason::StopString { .. } | StopReason::Canceled)
            )
        {
            let held = std::mem::take(&mut self.held_stop_bytes);
            self.completion_bytes.extend_from_slice(&held);
        }

        if !matches!(stop_reason, Some(StopReason::Canceled)) {
            self.generated_tokens += 1;
        }

        let is_done = stop_reason.is_some();
        let delta = if matches!(stop_reason, Some(StopReason::Canceled)) {
            None
        } else {
            self.take_utf8_delta(is_done)
        };

        if is_done {
            self.finished = true;
        }

        if delta.is_none() && !is_done {
            return None;
        }

        let text = delta.unwrap_or_default();
        if text.is_empty() && !is_done {
            return None;
        }

        Some(DetokenizeChunkOutput {
            seq_id: self.config.seq_id,
            text,
            finish_reason: stop_reason.map(|r| r.to_string()),
            emitted_tokens: self.generated_tokens,
        })
    }
}

enum WorkerCommand {
    Register {
        config: SequenceDetokenizeConfig,
        downstream: mpsc::Sender<DetokenizeChunkOutput>,
        canceled: Arc<AtomicBool>,
    },
    Token(DetokenizeTokenEvent),
    Cancel {
        seq_id: usize,
    },
    Flush {
        seq_id: Option<usize>,
        ack: oneshot::Sender<()>,
    },
    Shutdown {
        ack: oneshot::Sender<()>,
    },
}

/// Dual-mode incremental detokenize & chunk dispatcher controlled by `OVERLAP_SCHED`.
///
/// - When `overlap_enabled == true` (`OVERLAP_SCHED=1`), enqueues token events onto a bounded
///   `mpsc` channel processed by a dedicated async worker task—strictly preserving per-sequence
///   FIFO order, backpressure bounds, and clean flush barriers on EOS/stop/error/cancel.
/// - When `overlap_enabled == false` (`OVERLAP_SCHED=0`), runs the exact same state machine
///   synchronously inline on the caller's task (legacy mode for A/B parity & benchmarking).
pub struct DetokenizeDispatcher {
    mode: DispatcherMode,
    telemetry: Arc<OverlapTelemetry>,
}

enum DispatcherMode {
    Async {
        tx: mpsc::Sender<WorkerCommand>,
        handle: Option<JoinHandle<()>>,
    },
    Sync {
        states: HashMap<usize, SequenceDetokenizeState>,
    },
}

impl DetokenizeDispatcher {
    pub fn new(
        overlap_enabled: bool,
        queue_capacity: usize,
        telemetry: Arc<OverlapTelemetry>,
    ) -> Self {
        let cap = queue_capacity.max(1);
        if !overlap_enabled {
            return Self {
                mode: DispatcherMode::Sync {
                    states: HashMap::new(),
                },
                telemetry,
            };
        }

        let (tx, mut rx) = mpsc::channel::<WorkerCommand>(cap);
        let worker_telemetry = Arc::clone(&telemetry);
        let handle = tokio::spawn(async move {
            let mut states: HashMap<usize, SequenceDetokenizeState> = HashMap::new();
            while let Some(cmd) = rx.recv().await {
                match cmd {
                    WorkerCommand::Register {
                        config,
                        downstream,
                        canceled,
                    } => {
                        let seq_id = config.seq_id;
                        states.insert(
                            seq_id,
                            SequenceDetokenizeState::new(config, downstream, canceled),
                        );
                    }
                    WorkerCommand::Token(event) => {
                        let seq_id = event.seq_id;
                        if let Some(state) = states.get_mut(&seq_id) {
                            if let Some(chunk) = state.process_token(event) {
                                let finished = chunk.finish_reason.is_some();
                                if state.downstream.send(chunk).await.is_err() {
                                    state.canceled.store(true, Ordering::Release);
                                    state.finished = true;
                                } else if finished {
                                    state.finished = true;
                                }
                            }
                            if state.finished {
                                states.remove(&seq_id);
                            }
                        }
                        worker_telemetry.record_detok_complete();
                    }
                    WorkerCommand::Cancel { seq_id } => {
                        if let Some(mut state) = states.remove(&seq_id) {
                            state.canceled.store(true, Ordering::Release);
                            if let Some(chunk) = state.process_token(DetokenizeTokenEvent {
                                seq_id,
                                token_id: 0,
                                token_bytes: Vec::new(),
                                canceled: true,
                            }) {
                                let _ = state.downstream.send(chunk).await;
                            }
                        }
                    }
                    WorkerCommand::Flush { seq_id, ack } => {
                        if let Some(id) = seq_id {
                            if states.get(&id).is_some_and(|s| s.finished) {
                                states.remove(&id);
                            }
                        }
                        let _ = ack.send(());
                    }
                    WorkerCommand::Shutdown { ack } => {
                        states.clear();
                        let _ = ack.send(());
                        break;
                    }
                }
            }
        });

        Self {
            mode: DispatcherMode::Async {
                tx,
                handle: Some(handle),
            },
            telemetry,
        }
    }

    pub fn is_async(&self) -> bool {
        matches!(self.mode, DispatcherMode::Async { .. })
    }

    pub async fn register_sequence(
        &mut self,
        config: SequenceDetokenizeConfig,
        downstream: mpsc::Sender<DetokenizeChunkOutput>,
    ) -> Arc<AtomicBool> {
        let canceled = Arc::new(AtomicBool::new(false));
        match &mut self.mode {
            DispatcherMode::Async { tx, .. } => {
                let _ = tx
                    .send(WorkerCommand::Register {
                        config,
                        downstream,
                        canceled: Arc::clone(&canceled),
                    })
                    .await;
            }
            DispatcherMode::Sync { states } => {
                let seq_id = config.seq_id;
                states.insert(
                    seq_id,
                    SequenceDetokenizeState::new(config, downstream, Arc::clone(&canceled)),
                );
            }
        }
        canceled
    }

    pub async fn enqueue_token(&mut self, event: DetokenizeTokenEvent) {
        match &mut self.mode {
            DispatcherMode::Async { tx, .. } => {
                self.telemetry.record_detok_enqueue();
                match tx.try_send(WorkerCommand::Token(event)) {
                    Ok(()) => {}
                    Err(mpsc::error::TrySendError::Full(cmd)) => {
                        self.telemetry.record_detok_backpressure_wait();
                        let _ = tx.send(cmd).await;
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => {
                        self.telemetry.record_detok_complete();
                    }
                }
            }
            DispatcherMode::Sync { states } => {
                let seq_id = event.seq_id;
                if let Some(state) = states.get_mut(&seq_id) {
                    if let Some(chunk) = state.process_token(event) {
                        let finished = chunk.finish_reason.is_some();
                        if state.downstream.send(chunk).await.is_err() {
                            state.canceled.store(true, Ordering::Release);
                            state.finished = true;
                        } else if finished {
                            state.finished = true;
                        }
                    }
                    if state.finished {
                        states.remove(&seq_id);
                    }
                }
            }
        }
    }

    pub async fn cancel_sequence(&mut self, seq_id: usize) {
        match &mut self.mode {
            DispatcherMode::Async { tx, .. } => {
                let _ = tx.send(WorkerCommand::Cancel { seq_id }).await;
            }
            DispatcherMode::Sync { states } => {
                if let Some(mut state) = states.remove(&seq_id) {
                    state.canceled.store(true, Ordering::Release);
                    if let Some(chunk) = state.process_token(DetokenizeTokenEvent {
                        seq_id,
                        token_id: 0,
                        token_bytes: Vec::new(),
                        canceled: true,
                    }) {
                        let _ = state.downstream.send(chunk).await;
                    }
                }
            }
        }
    }

    pub async fn flush(&mut self, seq_id: Option<usize>) {
        if let DispatcherMode::Async { tx, .. } = &mut self.mode {
            let (ack_tx, ack_rx) = oneshot::channel();
            if tx
                .send(WorkerCommand::Flush {
                    seq_id,
                    ack: ack_tx,
                })
                .await
                .is_ok()
            {
                let _ = ack_rx.await;
            }
        }
    }

    pub async fn shutdown(mut self) {
        if let DispatcherMode::Async { tx, mut handle } = self.mode {
            let (ack_tx, ack_rx) = oneshot::channel();
            if tx
                .send(WorkerCommand::Shutdown { ack: ack_tx })
                .await
                .is_ok()
            {
                let _ = ack_rx.await;
            }
            if let Some(h) = handle.take() {
                let _ = h.await;
            }
        }
    }
}
