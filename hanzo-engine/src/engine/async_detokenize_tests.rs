//! Unit tests for `AsyncStreamRelay` and `DetokenizeDispatcher`:
//! - Exact token-for-token and chunk-for-chunk parity between `OVERLAP_SCHED=1` and `OVERLAP_SCHED=0`
//!   (UTF-8 multi-byte split tokens, stop strings, EOS, stop tokens, max_tokens, cancellation).
//! - Concurrency stress test with 8 interleaved sequences.
//! - Stream relay ordering, flush, backpressure telemetry, and disconnect propagation.

use std::{collections::HashMap, sync::Arc};
use tokio::sync::mpsc;

use crate::{
    engine::{
        async_detokenize::{
            AsyncStreamRelay, DetokenizeChunkOutput, DetokenizeDispatcher, DetokenizeTokenEvent,
            SequenceDetokenizeConfig,
        },
        overlap_scheduler::OverlapTelemetry,
    },
    response::{ChatCompletionChunkResponse, ChunkChoice, Delta, Response, SYSTEM_FINGERPRINT},
};

fn ev(seq_id: usize, token_id: u32, bytes: &[u8]) -> DetokenizeTokenEvent {
    DetokenizeTokenEvent {
        seq_id,
        token_id,
        token_bytes: bytes.to_vec(),
        canceled: false,
    }
}

async fn run_scenario(
    overlap_enabled: bool,
    configs: Vec<SequenceDetokenizeConfig>,
    events: Vec<DetokenizeTokenEvent>,
    cancel_after: Option<(usize, usize)>,
) -> (
    HashMap<usize, Vec<DetokenizeChunkOutput>>,
    Arc<OverlapTelemetry>,
) {
    let telemetry = Arc::new(OverlapTelemetry::default());
    let mut dispatcher = DetokenizeDispatcher::new(overlap_enabled, 16, Arc::clone(&telemetry));
    let mut receivers = HashMap::new();
    for cfg in configs {
        let seq_id = cfg.seq_id;
        let (tx, rx) = mpsc::channel(256);
        dispatcher.register_sequence(cfg, tx).await;
        receivers.insert(seq_id, rx);
    }

    for (idx, event) in events.into_iter().enumerate() {
        dispatcher.enqueue_token(event).await;
        if let Some((trigger_idx, cancel_seq)) = cancel_after {
            if idx == trigger_idx {
                dispatcher.cancel_sequence(cancel_seq).await;
            }
        }
    }
    dispatcher.flush(None).await;
    dispatcher.shutdown().await;

    let mut collected = HashMap::new();
    for (seq_id, mut rx) in receivers {
        let mut chunks = Vec::new();
        while let Some(c) = rx.recv().await {
            chunks.push(c);
        }
        collected.insert(seq_id, chunks);
    }
    (collected, telemetry)
}

#[tokio::test]
async fn parity_utf8_multibyte_split_tokens_eos_stop_strings_max_tokens_and_cancel() {
    let configs = vec![
        // Seq 1: Split UTF-8 4-byte emoji + 3-byte CJK + SentencePiece + chat trim + EOS.
        SequenceDetokenizeConfig {
            seq_id: 1,
            is_chat: true,
            stop_strings: vec![],
            stop_tokens: vec![],
            eos_tokens: vec![2],
            max_tokens: None,
        },
        // Seq 2: Stop string "</END>" split across 3 tokens + false-positive partial "</E".
        SequenceDetokenizeConfig {
            seq_id: 2,
            is_chat: false,
            stop_strings: vec!["</END>".to_string()],
            stop_tokens: vec![],
            eos_tokens: vec![2],
            max_tokens: None,
        },
        // Seq 3: Hits max_tokens=3 while holding a partial stop prefix "</E" (must flush held!).
        SequenceDetokenizeConfig {
            seq_id: 3,
            is_chat: false,
            stop_strings: vec!["</END>".to_string()],
            stop_tokens: vec![],
            eos_tokens: vec![2],
            max_tokens: Some(3),
        },
        // Seq 4: Canceled mid-stream; subsequent tokens must be ignored cleanly.
        SequenceDetokenizeConfig {
            seq_id: 4,
            is_chat: true,
            stop_strings: vec![],
            stop_tokens: vec![],
            eos_tokens: vec![2],
            max_tokens: None,
        },
    ];

    let events = vec![
        // Seq 1: chat trim, 4-byte emoji 🦀 [F0 9F | A6 80], 3-byte CJK 漢 [E6 | BC A2], SentencePiece, EOS
        ev(1, 10, b"  hello"),
        ev(1, 11, &[0xF0, 0x9F]),
        ev(1, 12, &[0xA6, 0x80]),
        ev(1, 13, &[0xE6]),
        ev(1, 14, &[0xBC, 0xA2]),
        ev(1, 15, "▁ok".as_bytes()),
        ev(1, 2, b"</s>"),
        // Seq 2: false positive "</E" -> "X", then real stop "</" + "EN" + "D>ignored"
        ev(2, 20, b"pre</E"),
        ev(2, 21, b"Xmid</"),
        ev(2, 22, b"EN"),
        ev(2, 23, b"D>ignored"),
        ev(2, 24, b"never"),
        // Seq 3: max_tokens=3 with held partial stop prefix on token 3
        ev(3, 30, b"abc"),
        ev(3, 31, b"def"),
        ev(3, 32, b"</E"),
        // Seq 4: canceled after idx 16; token 42 must be dropped
        ev(4, 40, b" part1"),
        ev(4, 41, b" part2"),
        ev(4, 42, b" dropped"),
    ];

    let (sync_out, _) = run_scenario(false, configs.clone(), events.clone(), Some((16, 4))).await;
    let (async_out, telemetry) = run_scenario(true, configs, events, Some((16, 4))).await;

    assert_eq!(async_out, sync_out);

    let text_of = |seq_id: usize| -> String {
        async_out[&seq_id]
            .iter()
            .map(|c| c.text.as_str())
            .collect::<String>()
    };
    assert_eq!(text_of(1), "hello🦀漢 ok");
    assert_eq!(
        async_out[&1].last().unwrap().finish_reason.as_deref(),
        Some("stop")
    );
    assert!(!async_out[&1].iter().any(|c| c.text.contains('\u{FFFD}')));

    assert_eq!(text_of(2), "pre</EXmid");
    assert_eq!(
        async_out[&2].last().unwrap().finish_reason.as_deref(),
        Some("stop")
    );

    assert_eq!(text_of(3), "abcdef</E");
    assert_eq!(
        async_out[&3].last().unwrap().finish_reason.as_deref(),
        Some("length")
    );

    assert_eq!(text_of(4), "part1 part2");
    assert_eq!(
        async_out[&4].last().unwrap().finish_reason.as_deref(),
        Some("canceled")
    );

    let stats = telemetry.snapshot();
    assert_eq!(stats.async_detok_enqueued, 18);
    assert_eq!(stats.async_detok_completed, 18);
    assert_eq!(stats.async_detok_queue_depth, 0);
    assert!(stats.async_detok_max_queue_depth >= 1);
}

#[tokio::test]
async fn concurrency_stress_eight_interleaved_sequences_exact_parity() {
    const NUM_SEQS: usize = 8;
    const TOKENS_PER_SEQ: usize = 40;

    let mut configs = Vec::with_capacity(NUM_SEQS);
    for s in 0..NUM_SEQS {
        configs.push(SequenceDetokenizeConfig {
            seq_id: s,
            is_chat: s % 2 == 0,
            stop_strings: if s == 3 {
                vec!["STOP_ME".to_string()]
            } else {
                vec![]
            },
            stop_tokens: if s == 5 { vec![999] } else { vec![] },
            eos_tokens: vec![2],
            max_tokens: if s == 6 { Some(18) } else { None },
        });
    }

    let mut events = Vec::new();
    for step in 0..TOKENS_PER_SEQ {
        for s in 0..NUM_SEQS {
            let item = if s == 3 && step == 12 {
                ev(s, 100, b"hi_STO")
            } else if s == 3 && step == 13 {
                ev(s, 101, b"P_ME_tail")
            } else if s == 5 && step == 20 {
                ev(s, 999, b"<stop>")
            } else if s == 7 && step == 15 {
                DetokenizeTokenEvent {
                    seq_id: s,
                    token_id: 77,
                    token_bytes: Vec::new(),
                    canceled: true,
                }
            } else if step == TOKENS_PER_SEQ - 1 {
                ev(s, 2, b"</s>")
            } else if step % 4 == 1 {
                ev(s, 500, &[0xF0, 0x9F])
            } else if step % 4 == 2 {
                ev(s, 501, &[0x9A, 0x80])
            } else {
                let tok = u32::try_from(1000 + s * 100 + step).unwrap();
                ev(s, tok, format!(" s{s}t{step}").as_bytes())
            };
            events.push(item);
        }
    }

    let (sync_out, _) = run_scenario(false, configs.clone(), events.clone(), None).await;
    let (async_out, telemetry) = run_scenario(true, configs, events, None).await;

    assert_eq!(async_out.len(), NUM_SEQS);
    for s in 0..NUM_SEQS {
        assert_eq!(
            async_out[&s], sync_out[&s],
            "sequence {s} diverged between OVERLAP_SCHED=1 and OVERLAP_SCHED=0"
        );
        assert!(!async_out[&s].is_empty());
        assert!(async_out[&s].last().unwrap().finish_reason.is_some());
    }
    assert_eq!(
        async_out[&3].last().unwrap().finish_reason.as_deref(),
        Some("stop")
    );
    assert!(async_out[&3].iter().all(|c| !c.text.contains("STOP_ME")));
    assert_eq!(
        async_out[&5].last().unwrap().finish_reason.as_deref(),
        Some("stop")
    );
    assert_eq!(
        async_out[&6].last().unwrap().finish_reason.as_deref(),
        Some("length")
    );
    assert_eq!(async_out[&6].last().unwrap().emitted_tokens, 18);
    assert_eq!(
        async_out[&7].last().unwrap().finish_reason.as_deref(),
        Some("canceled")
    );

    let stats = telemetry.snapshot();
    assert_eq!(stats.async_detok_enqueued, stats.async_detok_completed);
    assert_eq!(stats.async_detok_queue_depth, 0);
}

#[tokio::test]
async fn async_stream_relay_preserves_order_flushes_and_propagates_disconnect() {
    let telemetry = Arc::new(OverlapTelemetry::default());
    let relay = AsyncStreamRelay::new(true, 4, Arc::clone(&telemetry));

    let (downstream_tx, mut downstream_rx) = mpsc::channel::<Response>(2);
    let (relay_tx, handle) = relay.wrap_streaming_responder(downstream_tx);
    assert!(handle.is_some());

    for i in 0..6usize {
        let chunk = Response::Chunk(ChatCompletionChunkResponse {
            id: "seq-1".to_string(),
            choices: vec![ChunkChoice {
                finish_reason: (i == 5).then(|| "stop".to_string()),
                index: 0,
                delta: Delta {
                    content: Some(format!("tok-{i}")),
                    role: "assistant".to_string(),
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
            }],
            created: 0,
            model: "test".to_string(),
            system_fingerprint: SYSTEM_FINGERPRINT.to_string(),
            object: "chat.completion.chunk".to_string(),
            usage: None,
            session_id: None,
        });
        relay_tx.send(chunk).await.unwrap();
    }
    drop(relay_tx);

    let mut received = Vec::new();
    while let Some(resp) = downstream_rx.recv().await {
        if let Response::Chunk(c) = resp {
            received.push(c.choices[0].delta.content.clone().unwrap());
        }
    }
    handle.unwrap().await.unwrap();

    assert_eq!(
        received,
        vec!["tok-0", "tok-1", "tok-2", "tok-3", "tok-4", "tok-5"]
    );
    let stats = telemetry.snapshot();
    assert_eq!(stats.async_detok_enqueued, 6);
    assert_eq!(stats.async_detok_completed, 6);
    assert_eq!(stats.async_detok_queue_depth, 0);

    // Dropping downstream receiver closes the relay promptly so the producer cancels.
    let (down_tx2, down_rx2) = mpsc::channel::<Response>(1);
    let (relay_tx2, handle2) = relay.wrap_streaming_responder(down_tx2);
    drop(down_rx2);
    let _ = relay_tx2
        .send(Response::InternalError("probe".into()))
        .await;
    handle2.unwrap().await.unwrap();
    assert!(relay_tx2.is_closed());
}
