/**
 * Hanzo WebGPU Compute Worker (`navigator.gpu`)
 *
 * Zero-dependency TypeScript runner loading the exact same 5 core WGSL shaders
 * from `hanzo-wgpu/shaders/` (`matmul_f32`, `q4_gemv`, `rmsnorm`, `sdpa`,
 * `lora_backward`) for zero-install browser participation in the Zen 8 Open
 * Network on Safari/iOS WebKit, Chrome, Edge, and Firefox.
 *
 * Enforces the `community-zen8/v1` fail-closed task policy:
 *   - Only typed workloads: `inference_shard`, `lora_step`, `hmem_embed`, `verifier_eval`.
 *   - Strictly rejects arbitrary shell commands and blind/sealed holdouts.
 */

export const PROTOCOL_VERSION = "community-zen8/v1" as const;
export const Q4_DEFAULT_GROUP_SIZE = 32;

export type ShaderName =
  | "matmul_f32"
  | "q4_gemv"
  | "rmsnorm"
  | "sdpa"
  | "lora_backward";

export const SHADER_FILES: Record<ShaderName, string> = {
  matmul_f32: "matmul_f32.wgsl",
  q4_gemv: "q4_gemv.wgsl",
  rmsnorm: "rmsnorm.wgsl",
  sdpa: "sdpa.wgsl",
  lora_backward: "lora_backward.wgsl",
};

export type TaskKind =
  | "inference_shard"
  | "lora_step"
  | "hmem_embed"
  | "verifier_eval";

export interface Q4MatrixHost {
  m: number;
  k: number;
  group_size: number;
  num_groups: number;
  packed: Uint32Array;
  scales: Float32Array;
  zeros: Float32Array;
}

export interface LoraGradientsHost {
  h: Float32Array;
  db: Float32Array;
  da: Float32Array;
}

export interface CommunityTaskRequest {
  protocol_version: string;
  task_id: string;
  kind: string;
  dataset_split?: string | null;
  command?: string | null;
  shell?: string | null;
  payload:
    | {
        type: "inference_shard";
        hidden: number[];
        norm_weight: number[];
        eps: number;
        proj_q4: {
          m: number;
          k: number;
          group_size: number;
          num_groups: number;
          packed: number[];
          scales: number[];
          zeros: number[];
        };
      }
    | {
        type: "lora_step";
        batch: number;
        in_dim: number;
        out_dim: number;
        rank: number;
        alpha: number;
        x: number[];
        a: number[];
        b: number[];
        dy: number[];
      }
    | {
        type: "hmem_embed";
        rows: number;
        in_dim: number;
        embed_dim: number;
        x: number[];
        proj_w: number[];
        norm_weight: number[];
        eps: number;
      }
    | {
        type: "verifier_eval";
        num_heads: number;
        seq_q: number;
        seq_kv: number;
        head_dim: number;
        q: number[];
        k: number[];
        v: number[];
        reference_out: number[];
      };
}

export interface WebGpuBackendInfo {
  adapterInfo: Record<string, unknown>;
  shaderDigests: Record<ShaderName, string>;
  maxStorageBufferBindingSize: number;
  maxComputeInvocationsPerWorkgroup: number;
}

export interface RunnerOptions {
  /** Base URL where the 5 `.wgsl` files are served (defaults to `./shaders`). */
  shaderBaseUrl?: string;
  /** Optional preloaded WGSL shader sources (bypasses `fetch`). */
  shaderSources?: Partial<Record<ShaderName, string>>;
  /** Adapter power preference (use `"low-power"` for iOS/mobile battery preservation). */
  powerPreference?: "low-power" | "high-performance";
}

// Minimal ambient WebGPU interfaces so this file compiles cleanly with zero npm deps.
interface GpuNavigator {
  gpu?: {
    requestAdapter(options?: {
      powerPreference?: "low-power" | "high-performance";
    }): Promise<GpuAdapterLike | null>;
  };
}

interface GpuAdapterLike {
  info?: Record<string, unknown>;
  limits: {
    maxStorageBufferBindingSize: number;
    maxComputeInvocationsPerWorkgroup: number;
  };
  requestDevice(descriptor?: {
    label?: string;
  }): Promise<GpuDeviceLike>;
}

interface GpuDeviceLike {
  limits: {
    maxStorageBufferBindingSize: number;
    maxComputeInvocationsPerWorkgroup: number;
  };
  queue: {
    writeBuffer(buffer: GpuBufferLike, offset: number, data: ArrayBufferView): void;
    submit(commands: unknown[]): void;
  };
  createShaderModule(desc: { label?: string; code: string }): unknown;
  createComputePipeline(desc: {
    label?: string;
    layout: "auto";
    compute: { module: unknown; entryPoint: string };
  }): GpuComputePipelineLike;
  createBuffer(desc: { label?: string; size: number; usage: number }): GpuBufferLike;
  createBindGroup(desc: {
    label?: string;
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: GpuBufferLike } }>;
  }): unknown;
  createCommandEncoder(desc?: { label?: string }): GpuCommandEncoderLike;
}

interface GpuComputePipelineLike {
  getBindGroupLayout(index: number): unknown;
}

interface GpuBufferLike {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface GpuCommandEncoderLike {
  beginComputePass(desc?: { label?: string }): {
    setPipeline(pipeline: GpuComputePipelineLike): void;
    setBindGroup(index: number, bindGroup: unknown): void;
    dispatchWorkgroups(x: number, y?: number, z?: number): void;
    end(): void;
  };
  copyBufferToBuffer(
    src: GpuBufferLike,
    srcOffset: number,
    dst: GpuBufferLike,
    dstOffset: number,
    size: number
  ): void;
  finish(): unknown;
}

// Standard WebGPU buffer usage & map mode bitmasks (W3C WebGPU spec).
const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

const GPU_MAP_MODE_READ = 0x0001;

const FORBIDDEN_SHELL_KINDS = new Set([
  "shell",
  "exec",
  "bash",
  "sh",
  "cmd",
  "command",
  "script",
  "eval_code",
]);

function isForbiddenHoldout(value: string): boolean {
  const lower = value.toLowerCase();
  return lower.includes("holdout") || lower.includes("blind") || lower.includes("sealed");
}

/** Fail-closed `community-zen8/v1` policy validator matching Rust `worker::validate_task_policy`. */
export function validateCommunityTaskPolicy(req: CommunityTaskRequest): TaskKind {
  if (!req.task_id || req.task_id.length > 128 || !/^[A-Za-z0-9._:-]+$/.test(req.task_id)) {
    throw new Error("community-zen8 policy violation: invalid task_id");
  }
  if (req.protocol_version !== PROTOCOL_VERSION) {
    throw new Error(
      `community-zen8 policy violation: unsupported protocol_version '${req.protocol_version}'`
    );
  }
  if (req.command != null || req.shell != null) {
    throw new Error(
      "community-zen8 policy violation: arbitrary shell commands are strictly prohibited"
    );
  }
  if (FORBIDDEN_SHELL_KINDS.has(req.kind.toLowerCase())) {
    throw new Error(`community-zen8 policy violation: forbidden task kind '${req.kind}'`);
  }
  if (req.dataset_split && isForbiddenHoldout(req.dataset_split)) {
    throw new Error(
      `community-zen8 policy violation: sealed/blind holdout '${req.dataset_split}' rejected`
    );
  }
  if (isForbiddenHoldout(req.task_id)) {
    throw new Error("community-zen8 policy violation: task_id references a holdout");
  }

  const allowed: TaskKind[] = ["inference_shard", "lora_step", "hmem_embed", "verifier_eval"];
  if (!allowed.includes(req.kind as TaskKind)) {
    throw new Error(`community-zen8 policy violation: unsupported task kind '${req.kind}'`);
  }
  if (req.payload.type !== req.kind) {
    throw new Error(
      `community-zen8 policy violation: payload type '${req.payload.type}' != kind '${req.kind}'`
    );
  }
  return req.kind as TaskKind;
}

/** Quantize a row-major Float32 matrix W[M, K] into Q4 packed blocks matching `q4_gemv.wgsl`. */
export function q4PackHost(
  weights: Float32Array,
  m: number,
  k: number,
  groupSize: number = Q4_DEFAULT_GROUP_SIZE
): Q4MatrixHost {
  if (m <= 0 || k <= 0 || groupSize <= 0 || groupSize % 8 !== 0) {
    throw new Error("q4PackHost: invalid dimensions or groupSize");
  }
  if (weights.length !== m * k) {
    throw new Error(`q4PackHost: weights.length (${weights.length}) !== m*k (${m * k})`);
  }

  const numGroups = Math.ceil(k / groupSize);
  const wordsPerGroup = groupSize / 8;
  const totalGroups = m * numGroups;

  const packed = new Uint32Array(totalGroups * wordsPerGroup);
  const scales = new Float32Array(totalGroups);
  const zeros = new Float32Array(totalGroups);

  for (let row = 0; row < m; row++) {
    for (let g = 0; g < numGroups; g++) {
      const colStart = g * groupSize;
      const colEnd = Math.min(colStart + groupSize, k);

      let minV = Infinity;
      let maxV = -Infinity;
      for (let col = colStart; col < colEnd; col++) {
        const v = weights[row * k + col];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }

      const range = maxV - minV;
      const scale = range > 0 ? range / 15.0 : 0.0;
      const invScale = scale > 0 ? 1.0 / scale : 0.0;

      const metaIdx = row * numGroups + g;
      scales[metaIdx] = scale;
      zeros[metaIdx] = minV;

      const wordBase = metaIdx * wordsPerGroup;
      for (let w = 0; w < wordsPerGroup; w++) {
        let word = 0;
        for (let n = 0; n < 8; n++) {
          const col = colStart + w * 8 + n;
          if (col < k) {
            const v = weights[row * k + col];
            const q =
              invScale > 0 ? Math.max(0, Math.min(15, Math.round((v - minV) * invScale))) : 0;
            word |= (q & 0xf) << (n * 4);
          }
        }
        packed[wordBase + w] = word >>> 0;
      }
    }
  }

  return { m, k, group_size: groupSize, num_groups: numGroups, packed, scales, zeros };
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await crypto.subtle.digest("SHA-256", copy);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

/**
 * Browser WebGPU compute runner executing all 5 Hanzo WGSL kernels on `navigator.gpu`.
 */
export class HanzoWebGpuRunner {
  private readonly device: GpuDeviceLike;
  public readonly info: WebGpuBackendInfo;
  private readonly pipelines: {
    matmulF32: GpuComputePipelineLike;
    q4Gemv: GpuComputePipelineLike;
    rmsnorm: GpuComputePipelineLike;
    sdpaCausal: GpuComputePipelineLike;
    loraComputeH: GpuComputePipelineLike;
    loraGradB: GpuComputePipelineLike;
    loraGradA: GpuComputePipelineLike;
  };

  private constructor(
    device: GpuDeviceLike,
    info: WebGpuBackendInfo,
    pipelines: HanzoWebGpuRunner["pipelines"]
  ) {
    this.device = device;
    this.info = info;
    this.pipelines = pipelines;
  }

  /** Request a WebGPU adapter/device and compile all 5 WGSL shader modules. */
  static async create(options: RunnerOptions = {}): Promise<HanzoWebGpuRunner> {
    const gpu = (globalThis.navigator as unknown as GpuNavigator | undefined)?.gpu;
    if (!gpu) {
      throw new Error(
        "WebGPU (navigator.gpu) is unavailable in this browser context. Enable WebGPU on Safari/iOS WebKit, Chrome, Edge, or Firefox."
      );
    }

    const adapter = await gpu.requestAdapter({
      powerPreference: options.powerPreference ?? "high-performance",
    });
    if (!adapter) {
      throw new Error("navigator.gpu.requestAdapter() returned null");
    }

    const device = await adapter.requestDevice({ label: "hanzo-webgpu-worker" });
    const baseUrl = (options.shaderBaseUrl ?? "./shaders").replace(/\/$/, "");
    const sources = {} as Record<ShaderName, string>;
    const shaderDigests = {} as Record<ShaderName, string>;
    const encoder = new TextEncoder();

    for (const name of Object.keys(SHADER_FILES) as ShaderName[]) {
      const provided = options.shaderSources?.[name];
      if (provided !== undefined) {
        sources[name] = provided;
      } else {
        const resp = await fetch(`${baseUrl}/${SHADER_FILES[name]}`);
        if (!resp.ok) {
          throw new Error(`Failed to fetch WGSL shader '${name}': HTTP ${resp.status}`);
        }
        sources[name] = await resp.text();
      }
      shaderDigests[name] = await sha256Hex(encoder.encode(sources[name]));
    }

    const matmulMod = device.createShaderModule({ label: "matmul_f32", code: sources.matmul_f32 });
    const q4Mod = device.createShaderModule({ label: "q4_gemv", code: sources.q4_gemv });
    const rmsMod = device.createShaderModule({ label: "rmsnorm", code: sources.rmsnorm });
    const sdpaMod = device.createShaderModule({ label: "sdpa", code: sources.sdpa });
    const loraMod = device.createShaderModule({
      label: "lora_backward",
      code: sources.lora_backward,
    });

    const pipelines = {
      matmulF32: device.createComputePipeline({
        label: "matmul_f32",
        layout: "auto",
        compute: { module: matmulMod, entryPoint: "matmul_f32" },
      }),
      q4Gemv: device.createComputePipeline({
        label: "q4_gemv",
        layout: "auto",
        compute: { module: q4Mod, entryPoint: "q4_gemv" },
      }),
      rmsnorm: device.createComputePipeline({
        label: "rmsnorm",
        layout: "auto",
        compute: { module: rmsMod, entryPoint: "rmsnorm" },
      }),
      sdpaCausal: device.createComputePipeline({
        label: "sdpa_causal",
        layout: "auto",
        compute: { module: sdpaMod, entryPoint: "sdpa_causal" },
      }),
      loraComputeH: device.createComputePipeline({
        label: "lora_compute_h",
        layout: "auto",
        compute: { module: loraMod, entryPoint: "lora_compute_h" },
      }),
      loraGradB: device.createComputePipeline({
        label: "lora_grad_b",
        layout: "auto",
        compute: { module: loraMod, entryPoint: "lora_grad_b" },
      }),
      loraGradA: device.createComputePipeline({
        label: "lora_grad_a",
        layout: "auto",
        compute: { module: loraMod, entryPoint: "lora_grad_a" },
      }),
    };

    const info: WebGpuBackendInfo = {
      adapterInfo: adapter.info ?? {},
      shaderDigests,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxComputeInvocationsPerWorkgroup: device.limits.maxComputeInvocationsPerWorkgroup,
    };

    return new HanzoWebGpuRunner(device, info, pipelines);
  }

  private createUniformBuffer(label: string, data: ArrayBufferView): GpuBufferLike {
    const buf = this.device.createBuffer({
      label,
      size: data.byteLength,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, data);
    return buf;
  }

  private createStorageReadBuffer(label: string, data: ArrayBufferView): GpuBufferLike {
    const buf = this.device.createBuffer({
      label,
      size: Math.max(4, data.byteLength),
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, data);
    return buf;
  }

  private createStorageOutputBuffer(label: string, numFloats: number): GpuBufferLike {
    return this.device.createBuffer({
      label,
      size: Math.max(4, numFloats * 4),
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC,
    });
  }

  private async readbackF32(
    encoder: GpuCommandEncoderLike,
    src: GpuBufferLike,
    numFloats: number
  ): Promise<Float32Array> {
    const byteLength = numFloats * 4;
    const staging = this.device.createBuffer({
      label: "readback_staging",
      size: Math.max(4, byteLength),
      usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
    });
    encoder.copyBufferToBuffer(src, 0, staging, 0, byteLength);
    this.device.queue.submit([encoder.finish()]);

    await staging.mapAsync(GPU_MAP_MODE_READ);
    const out = new Float32Array(staging.getMappedRange().slice(0, byteLength));
    staging.unmap();
    staging.destroy();
    return out;
  }

  /** Tiled 16x16 matrix multiplication `C[M,N] = A[M,K] @ B[K,N]`. */
  async matmulF32(
    a: Float32Array,
    b: Float32Array,
    m: number,
    n: number,
    k: number
  ): Promise<Float32Array> {
    const params = new Uint32Array([m, n, k, 0]);
    const uBuf = this.createUniformBuffer("matmul_params", params);
    const aBuf = this.createStorageReadBuffer("matmul_a", a);
    const bBuf = this.createStorageReadBuffer("matmul_b", b);
    const cBuf = this.createStorageOutputBuffer("matmul_c", m * n);

    const bg = this.device.createBindGroup({
      label: "matmul_bg",
      layout: this.pipelines.matmulF32.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: aBuf } },
        { binding: 2, resource: { buffer: bBuf } },
        { binding: 3, resource: { buffer: cBuf } },
      ],
    });

    const enc = this.device.createCommandEncoder({ label: "matmul_enc" });
    const pass = enc.beginComputePass({ label: "matmul_pass" });
    pass.setPipeline(this.pipelines.matmulF32);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(n / 16), Math.ceil(m / 16), 1);
    pass.end();

    try {
      return await this.readbackF32(enc, cBuf, m * n);
    } finally {
      uBuf.destroy();
      aBuf.destroy();
      bBuf.destroy();
      cBuf.destroy();
    }
  }

  /** 4-bit block-quantized GEMV `y[M] = dequant(W_q4[M,K]) @ x[K]`. */
  async q4Gemv(mat: Q4MatrixHost, x: Float32Array): Promise<Float32Array> {
    const params = new Uint32Array([mat.m, mat.k, mat.group_size, mat.num_groups]);
    const uBuf = this.createUniformBuffer("q4_params", params);
    const pBuf = this.createStorageReadBuffer("q4_packed", mat.packed);
    const sBuf = this.createStorageReadBuffer("q4_scales", mat.scales);
    const zBuf = this.createStorageReadBuffer("q4_zeros", mat.zeros);
    const xBuf = this.createStorageReadBuffer("q4_x", x);
    const yBuf = this.createStorageOutputBuffer("q4_y", mat.m);

    const bg = this.device.createBindGroup({
      label: "q4_bg",
      layout: this.pipelines.q4Gemv.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: pBuf } },
        { binding: 2, resource: { buffer: sBuf } },
        { binding: 3, resource: { buffer: zBuf } },
        { binding: 4, resource: { buffer: xBuf } },
        { binding: 5, resource: { buffer: yBuf } },
      ],
    });

    const enc = this.device.createCommandEncoder({ label: "q4_enc" });
    const pass = enc.beginComputePass({ label: "q4_pass" });
    pass.setPipeline(this.pipelines.q4Gemv);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(mat.m, 1, 1);
    pass.end();

    try {
      return await this.readbackF32(enc, yBuf, mat.m);
    } finally {
      uBuf.destroy();
      pBuf.destroy();
      sBuf.destroy();
      zBuf.destroy();
      xBuf.destroy();
      yBuf.destroy();
    }
  }

  /** Parallel workgroup-reduction fused RMSNorm. */
  async rmsnorm(
    x: Float32Array,
    weight: Float32Array,
    rows: number,
    cols: number,
    eps: number = 1e-6
  ): Promise<Float32Array> {
    const paramBytes = new ArrayBuffer(16);
    const dv = new DataView(paramBytes);
    dv.setUint32(0, rows, true);
    dv.setUint32(4, cols, true);
    dv.setFloat32(8, eps, true);
    dv.setUint32(12, 0, true);

    const uBuf = this.createUniformBuffer("rmsnorm_params", new Uint8Array(paramBytes));
    const xBuf = this.createStorageReadBuffer("rmsnorm_x", x);
    const wBuf = this.createStorageReadBuffer("rmsnorm_w", weight);
    const yBuf = this.createStorageOutputBuffer("rmsnorm_y", rows * cols);

    const bg = this.device.createBindGroup({
      label: "rmsnorm_bg",
      layout: this.pipelines.rmsnorm.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: wBuf } },
        { binding: 3, resource: { buffer: yBuf } },
      ],
    });

    const enc = this.device.createCommandEncoder({ label: "rmsnorm_enc" });
    const pass = enc.beginComputePass({ label: "rmsnorm_pass" });
    pass.setPipeline(this.pipelines.rmsnorm);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(rows, 1, 1);
    pass.end();

    try {
      return await this.readbackF32(enc, yBuf, rows * cols);
    } finally {
      uBuf.destroy();
      xBuf.destroy();
      wBuf.destroy();
      yBuf.destroy();
    }
  }

  /** Causal scaled dot-product attention with online max subtraction. */
  async sdpaCausal(
    q: Float32Array,
    k: Float32Array,
    v: Float32Array,
    numHeads: number,
    seqQ: number,
    seqKv: number,
    headDim: number,
    causal: boolean = true,
    kvOffset: number = 0
  ): Promise<Float32Array> {
    const paramBytes = new ArrayBuffer(32);
    const dv = new DataView(paramBytes);
    dv.setUint32(0, numHeads, true);
    dv.setUint32(4, seqQ, true);
    dv.setUint32(8, seqKv, true);
    dv.setUint32(12, headDim, true);
    dv.setFloat32(16, 1.0 / Math.sqrt(headDim), true);
    dv.setUint32(20, causal ? 1 : 0, true);
    dv.setUint32(24, kvOffset, true);
    dv.setUint32(28, 0, true);

    const outLen = numHeads * seqQ * headDim;
    const uBuf = this.createUniformBuffer("sdpa_params", new Uint8Array(paramBytes));
    const qBuf = this.createStorageReadBuffer("sdpa_q", q);
    const kBuf = this.createStorageReadBuffer("sdpa_k", k);
    const vBuf = this.createStorageReadBuffer("sdpa_v", v);
    const oBuf = this.createStorageOutputBuffer("sdpa_o", outLen);

    const bg = this.device.createBindGroup({
      label: "sdpa_bg",
      layout: this.pipelines.sdpaCausal.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: qBuf } },
        { binding: 2, resource: { buffer: kBuf } },
        { binding: 3, resource: { buffer: vBuf } },
        { binding: 4, resource: { buffer: oBuf } },
      ],
    });

    const enc = this.device.createCommandEncoder({ label: "sdpa_enc" });
    const pass = enc.beginComputePass({ label: "sdpa_pass" });
    pass.setPipeline(this.pipelines.sdpaCausal);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(seqQ, numHeads, 1);
    pass.end();

    try {
      return await this.readbackF32(enc, oBuf, outLen);
    } finally {
      uBuf.destroy();
      qBuf.destroy();
      kBuf.destroy();
      vBuf.destroy();
      oBuf.destroy();
    }
  }

  /** Edge LoRA backward gradients (`H`, `dB`, `dA`) for Tier-0 browser training. */
  async loraBackward(
    x: Float32Array,
    a: Float32Array,
    b: Float32Array,
    dy: Float32Array,
    batch: number,
    inDim: number,
    outDim: number,
    rank: number,
    alpha: number
  ): Promise<LoraGradientsHost> {
    const paramBytes = new ArrayBuffer(32);
    const dv = new DataView(paramBytes);
    dv.setUint32(0, batch, true);
    dv.setUint32(4, inDim, true);
    dv.setUint32(8, outDim, true);
    dv.setUint32(12, rank, true);
    dv.setFloat32(16, alpha, true);
    dv.setUint32(20, 0, true);
    dv.setUint32(24, 0, true);
    dv.setUint32(28, 0, true);

    const hLen = batch * rank;
    const dbLen = outDim * rank;
    const daLen = rank * inDim;

    const uBuf = this.createUniformBuffer("lora_params", new Uint8Array(paramBytes));
    const xBuf = this.createStorageReadBuffer("lora_x", x);
    const aBuf = this.createStorageReadBuffer("lora_a", a);
    const bBuf = this.createStorageReadBuffer("lora_b", b);
    const dyBuf = this.createStorageReadBuffer("lora_dy", dy);
    const hBuf = this.createStorageOutputBuffer("lora_h", hLen);
    const dbBuf = this.createStorageOutputBuffer("lora_db", dbLen);
    const daBuf = this.createStorageOutputBuffer("lora_da", daLen);

    const bgH = this.device.createBindGroup({
      label: "lora_bg_h",
      layout: this.pipelines.loraComputeH.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: aBuf } },
        { binding: 5, resource: { buffer: hBuf } },
      ],
    });
    const bgDb = this.device.createBindGroup({
      label: "lora_bg_db",
      layout: this.pipelines.loraGradB.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 4, resource: { buffer: dyBuf } },
        { binding: 5, resource: { buffer: hBuf } },
        { binding: 6, resource: { buffer: dbBuf } },
      ],
    });
    const bgDa = this.device.createBindGroup({
      label: "lora_bg_da",
      layout: this.pipelines.loraGradA.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 3, resource: { buffer: bBuf } },
        { binding: 4, resource: { buffer: dyBuf } },
        { binding: 7, resource: { buffer: daBuf } },
      ],
    });

    const enc = this.device.createCommandEncoder({ label: "lora_enc" });
    {
      const pass = enc.beginComputePass({ label: "lora_h_pass" });
      pass.setPipeline(this.pipelines.loraComputeH);
      pass.setBindGroup(0, bgH);
      pass.dispatchWorkgroups(Math.ceil(rank / 16), Math.ceil(batch / 16), 1);
      pass.end();
    }
    {
      const pass = enc.beginComputePass({ label: "lora_db_pass" });
      pass.setPipeline(this.pipelines.loraGradB);
      pass.setBindGroup(0, bgDb);
      pass.dispatchWorkgroups(Math.ceil(rank / 16), Math.ceil(outDim / 16), 1);
      pass.end();
    }
    {
      const pass = enc.beginComputePass({ label: "lora_da_pass" });
      pass.setPipeline(this.pipelines.loraGradA);
      pass.setBindGroup(0, bgDa);
      pass.dispatchWorkgroups(Math.ceil(inDim / 16), Math.ceil(rank / 16), 1);
      pass.end();
    }

    const stagingH = this.device.createBuffer({
      label: "staging_h",
      size: Math.max(4, hLen * 4),
      usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
    });
    const stagingDb = this.device.createBuffer({
      label: "staging_db",
      size: Math.max(4, dbLen * 4),
      usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
    });
    const stagingDa = this.device.createBuffer({
      label: "staging_da",
      size: Math.max(4, daLen * 4),
      usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
    });

    enc.copyBufferToBuffer(hBuf, 0, stagingH, 0, hLen * 4);
    enc.copyBufferToBuffer(dbBuf, 0, stagingDb, 0, dbLen * 4);
    enc.copyBufferToBuffer(daBuf, 0, stagingDa, 0, daLen * 4);
    this.device.queue.submit([enc.finish()]);

    try {
      await Promise.all([
        stagingH.mapAsync(GPU_MAP_MODE_READ),
        stagingDb.mapAsync(GPU_MAP_MODE_READ),
        stagingDa.mapAsync(GPU_MAP_MODE_READ),
      ]);
      const h = new Float32Array(stagingH.getMappedRange().slice(0, hLen * 4));
      const db = new Float32Array(stagingDb.getMappedRange().slice(0, dbLen * 4));
      const da = new Float32Array(stagingDa.getMappedRange().slice(0, daLen * 4));
      stagingH.unmap();
      stagingDb.unmap();
      stagingDa.unmap();
      return { h, db, da };
    } finally {
      stagingH.destroy();
      stagingDb.destroy();
      stagingDa.destroy();
      uBuf.destroy();
      xBuf.destroy();
      aBuf.destroy();
      bBuf.destroy();
      dyBuf.destroy();
      hBuf.destroy();
      dbBuf.destroy();
      daBuf.destroy();
    }
  }

  /** Execute a typed `community-zen8/v1` task with fail-closed policy enforcement. */
  async executeCommunityTask(req: CommunityTaskRequest): Promise<Record<string, unknown>> {
    const kind = validateCommunityTaskPolicy(req);

    if (req.payload.type === "inference_shard") {
      const p = req.payload;
      const normed = await this.rmsnorm(
        new Float32Array(p.hidden),
        new Float32Array(p.norm_weight),
        1,
        p.norm_weight.length,
        p.eps
      );
      const logits = await this.q4Gemv(
        {
          m: p.proj_q4.m,
          k: p.proj_q4.k,
          group_size: p.proj_q4.group_size,
          num_groups: p.proj_q4.num_groups,
          packed: new Uint32Array(p.proj_q4.packed),
          scales: new Float32Array(p.proj_q4.scales),
          zeros: new Float32Array(p.proj_q4.zeros),
        },
        normed
      );
      return {
        protocol_version: PROTOCOL_VERSION,
        task_id: req.task_id,
        kind,
        tier: "tier0_browser",
        backend: "browser_web_gpu",
        shader_digests: this.info.shaderDigests,
        output: { type: "inference_shard", logits: Array.from(logits) },
      };
    }

    if (req.payload.type === "lora_step") {
      const p = req.payload;
      const grads = await this.loraBackward(
        new Float32Array(p.x),
        new Float32Array(p.a),
        new Float32Array(p.b),
        new Float32Array(p.dy),
        p.batch,
        p.in_dim,
        p.out_dim,
        p.rank,
        p.alpha
      );
      return {
        protocol_version: PROTOCOL_VERSION,
        task_id: req.task_id,
        kind,
        tier: "tier0_browser",
        backend: "browser_web_gpu",
        shader_digests: this.info.shaderDigests,
        output: {
          type: "lora_step",
          gradients: {
            h: Array.from(grads.h),
            db: Array.from(grads.db),
            da: Array.from(grads.da),
          },
        },
      };
    }

    if (req.payload.type === "hmem_embed") {
      const p = req.payload;
      const projected = await this.matmulF32(
        new Float32Array(p.x),
        new Float32Array(p.proj_w),
        p.rows,
        p.embed_dim,
        p.in_dim
      );
      const normed = await this.rmsnorm(
        projected,
        new Float32Array(p.norm_weight),
        p.rows,
        p.embed_dim,
        p.eps
      );
      for (let r = 0; r < p.rows; r++) {
        const off = r * p.embed_dim;
        let sq = 0;
        for (let c = 0; c < p.embed_dim; c++) {
          sq += normed[off + c] * normed[off + c];
        }
        const inv = sq > 0 ? 1.0 / Math.sqrt(sq) : 0.0;
        for (let c = 0; c < p.embed_dim; c++) {
          normed[off + c] *= inv;
        }
      }
      return {
        protocol_version: PROTOCOL_VERSION,
        task_id: req.task_id,
        kind,
        tier: "tier0_browser",
        backend: "browser_web_gpu",
        shader_digests: this.info.shaderDigests,
        output: { type: "hmem_embed", embeddings: Array.from(normed) },
      };
    }

    const p = req.payload;
    const attentionOut = await this.sdpaCausal(
      new Float32Array(p.q),
      new Float32Array(p.k),
      new Float32Array(p.v),
      p.num_heads,
      p.seq_q,
      p.seq_kv,
      p.head_dim,
      true,
      0
    );
    let maxAbsDiff = 0;
    let sumAbsDiff = 0;
    for (let i = 0; i < attentionOut.length; i++) {
      const d = Math.abs(attentionOut[i] - p.reference_out[i]);
      if (d > maxAbsDiff) maxAbsDiff = d;
      sumAbsDiff += d;
    }
    return {
      protocol_version: PROTOCOL_VERSION,
      task_id: req.task_id,
      kind,
      tier: "tier0_browser",
      backend: "browser_web_gpu",
      shader_digests: this.info.shaderDigests,
      output: {
        type: "verifier_eval",
        attention_out: Array.from(attentionOut),
        max_abs_diff: maxAbsDiff,
        mean_abs_diff: sumAbsDiff / Math.max(1, attentionOut.length),
      },
    };
  }
}

/**
 * Attach a Web Worker message loop so a browser page can offload Zen 8 Open Network
 * compute tasks to a dedicated background worker thread.
 */
export function attachWorkerMessageHandler(options: RunnerOptions = {}): void {
  let runnerPromise: Promise<HanzoWebGpuRunner> | null = null;
  const scope = globalThis as unknown as {
    onmessage: ((event: MessageEvent) => void) | null;
    postMessage: (msg: unknown) => void;
  };

  scope.onmessage = async (event: MessageEvent) => {
    const { id, task } = event.data as { id: string; task: CommunityTaskRequest };
    try {
      if (!runnerPromise) {
        runnerPromise = HanzoWebGpuRunner.create(options);
      }
      const runner = await runnerPromise;
      const receipt = await runner.executeCommunityTask(task);
      scope.postMessage({ id, ok: true, receipt });
    } catch (err) {
      scope.postMessage({
        id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  };
}
