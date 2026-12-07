# Qwen4 Metal Qualification Baseline

## Overview
This document outlines the research protocol for qualifying Qwen4 on Apple Silicon (M1 Max 64GB baseline). The goal is to establish performance metrics for native Engine vs. oMLX/llama.cpp references.

## Configuration
- **Model:** Qwen4 (Pinned SHA: TBD)
- **Quantization:** 4-bit (reference), 3-bit (exploratory)
- **Runtime:** Metal-enabled Hanzo Engine
- **Context Windows:** 512, 8K, 32K, 64K
- **Concurrency:** 1, 4

## Metrics to Report
- **Throughput:** Prefill tok/s, Decode tok/s
- **Latency:** TTFT, p50/p95 inter-token latency
- **Efficiency:** Peak resident memory (GB), Joules/token
- **Correctness:** 20-turn agent fixture consistency

## Execution
1. **Cold/Warm Load:** Measure both states to account for cache/mmap overhead.
2. **MTP:** Run comparative tests with MTP enabled and disabled.
3. **Reporting:** Submit raw JSON receipts via the existing Science evidence contract.

*Note: Aspiration target is 60–80 tok/s for short-context scenarios.*