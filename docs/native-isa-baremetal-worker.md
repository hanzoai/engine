# Experimental native inference appliance

Status: research proposal; not production-qualified.

## Scope
Evaluate llm.asm (MIT, Alexey Fateev) on an isolated RTX 3090 before
considering any port. Keep Hanzo Engine on Linux/Kubernetes as the supported
general-purpose runtime. Do not expose the upstream Ring-0 HTTP server to the
Internet or arbitrary tenants. Treat GPU firmware as a separate dependency.

## Qualification sequence
1. Pin source and firmware revisions; record license and binary hashes.
2. Reproduce the upstream Linux benchmark with identical weights/input IDs.
3. Boot a dedicated lab system, or an isolated VM with exclusive GPU
   passthrough. Verify memory DMA boundaries, reset/recovery and telemetry.
4. Compare identical logits, token counts, throughput, energy, cold start,
   concurrent requests, and failure recovery against Linux.
5. Define a signed image and rollback mechanism, authenticated external
   gateway, workload authorization, network segmentation, resource limits,
   and safe telemetry. Threat-model the custom network/driver code.
6. Require independent security review, reproducible builds and operations
   acceptance before any cloud enrollment.

## Porting
SM86 first. SM89 scaffold is not equivalent to verified support. SM120 and
SM121 require independent ISA/firmware qualification; DGX Spark also needs
a different host architecture. Do not claim compatibility from the SM86
prototype. Do not port the full scheduler or server where Hanzo already
provides those capabilities.

## Exit criteria
No unresolved correctness drift, bounded failure modes, measured advantage
over a minimal Linux node, verifiable identity and workload authorization,
and an explicit release decision. No production rollout in this RFC.

Upstream: https://github.com/alesha-pro/llm.asm/tree/main/00-engine
