// Shared types for the inference calculator core.

export type QuantPrecision = 'fp32' | 'fp16' | 'bf16' | 'fp8' | 'int8' | 'int4' | 'fp4';

// Bytes per parameter under each quantization precision.
export const BYTES_PER_PARAM: Record<QuantPrecision, number> = {
  fp32: 4,
  fp16: 2,
  bf16: 2,
  fp8: 1,
  int8: 1,
  int4: 0.5,
  fp4: 0.5,
};

// Activation / communication message precision is independent of weight
// quantization; weights at INT4 still all-reduce bf16 activations.
export const B_ACT = 2;

export type MoeExecution = 'shared_routed' | 'top1_routed' | 'parallel_dense_routed';

export interface MoeSpec {
  experts: number;
  expertsPerToken: number; // top-k routed experts per token
  activeParamsB: number; // active params per token, in billions
  execution: MoeExecution;
}

export interface LoopSpec {
  loopLayers: number; // physical layers in the repeated block
  cycles: number; // total passes through the repeated block (>= 2)
  // Fraction of physical transformer weights/active params inside the looped
  // block. Defaults to loopLayers / layers (uniform per-layer weight share).
  loopWeightFraction?: number;
  // Attention-layer counts inside the looped block when the model mixes
  // attention and linear/SSM/MLP layers. Defaults to uniform share.
  loopGlobalLayers?: number;
  loopLocalLayers?: number;
  // When true, repeated passes reuse / overwrite the first pass's growing KV
  // cache (e.g. GLM-5.4 cross-loop KV reuse, Dory 2.0 Last-Loop KV Caching).
  // When false (default), each pass allocates independent KV cache slots.
  reuseKv?: boolean;
  // Extra local sliding-window cache (tokens) stored per looped global layer
  // on each additional pass (e.g. GLM-5.4 loop_swa_window = 128).
  loopSwaWindow?: number;
}

export interface ModelSpec {
  id: string;
  name: string;
  type: 'dense' | 'moe';
  paramsB: number; // total params in billions (MoE: all experts included)
  layers: number;
  hiddenSize: number;
  kvHeads: number; // KV heads of standard / local layers
  headDim: number;
  qHeads?: number; // query heads; falls back to hiddenSize / headDim when absent
  moe?: MoeSpec;
  loop?: LoopSpec;
  ced?: {
    encoderLayers: number;
    encoderActiveParamsB: number;
    replayTokens: number; // decoder tail replay during prefill; decode still runs all layers
  };
  // --- KV-cache shape variants (all optional; absent = standard GQA/MHA) ---
  mlaRatio?: number; // MLA compression factor applied to KV (e.g. DeepSeek V3 ~0.0176)
  linearAttentionLayers?: number; // layers contributing zero standard KV cache
  mambaRatio?: number; // fraction of SSM layers (constant state, no growing KV)
  localLayers?: number; // sliding-window layers (paired with slidingWindow > 0)
  slidingWindow?: number; // per-layer KV token cap for local layers
  globalKvHeads?: number; // KV heads of global layers when they differ from local
  globalHeadDim?: number;
  kvSharing?: {
    sourceLayers: number[]; // consumer layer -> owning layer; owners point to themselves
    layerTypes: ('global' | 'local')[]; // ordered attention layers, same length as layers
    tpReplicated?: boolean; // e.g. shared MLA latent is replicated across TP ranks
  };
  kvApproximation?: {
    mainDim: number;
    indexDim: number;
    fp4ScaleBlocks?: { main: number; index: number }; // one byte of scale per block
    groups: {
      firstLayer: number;
      layers: number; // main-KV consumers, distinct from cache owners and index evaluations
      owners: number;
      indexers: number;
      compression?: number; // sequence positions per compressed entry; default 1
      limitedIndexers?: number; // later index evaluations restricted to candidate blocks
    }[];
    windowBytesPerToken: number; // native-format window state summed over all layers
    windowSize: number;
    selectedTokens?: number; // main attention reads top-k compressed entries, not the whole bank
    indexHeads?: number; // query heads for sparse-index selection FLOPs
    indexCandidateLimit?: number; // candidate blocks * positions per block
  };
  ngramParamsB?: number; // N-gram module params (not transformer; adds to VRAM but not FLOPs)
  ngramLookupParamsPerToken?: number; // row lookup elements; absent = legacy dense-read estimate
  maxCtx: number;
  hf?: string; // HuggingFace model URL
}

export interface GpuSpec {
  id: string;
  name: string;
  vramGb: number;
  bwGbps: number; // HBM bandwidth
  peakTflops: Partial<Record<QuantPrecision, number>>; // dense peak per precision
  nvlinkBwGbps?: number; // intra-node link bandwidth; undefined => PCIe
}

export interface Interconnect {
  intraNodeBwGbps: number; // resolved from GpuSpec.nvlinkBwGbps or PCIe fallback
  interNodeBwGbps: number; // user input (InfiniBand etc.)
}

export interface ParallelLayout {
  tp: number; // physical ranks per stage; also attention TP (no Attention DP)
  pp: number; // disjoint pipeline stages
  ep: number; // divides tp; expert TP = tp/ep; dense requires 1
  dp: number; // independent full-model replicas; GPUs = tp * pp * dp
}

// Prefill-Decode disaggregation: two independent GPU pools.
export interface PdDisaggConfig {
  prefillGpus: number;
  decodeGpus: number;
  prefillLayout: ParallelLayout;
  decodeLayout: ParallelLayout;
  // Fraction of KV transfer time overlapped with prefill compute (ideal = 1).
  kvTransferOverlap: number;
}

// Speculative decoding: a small draft model proposes γ tokens that the main
// model verifies in a single parallel forward pass. Both models reside in GPU
// memory simultaneously; they alternate on the same GPU cluster.
export interface SpeculativeConfig {
  draftModel: ModelSpec;
  draftTp: number; // 1 ≤ draftTp ≤ numGpus (or decodeGpus if PD disagg)
  gamma: number; // draft steps per verification round (typically 4-8)
  acceptanceRate: number; // user-supplied, 0..1
}

export interface Workload {
  batchSize: number;
  inputLen: number;
  outputLen: number;
  // Steady-state workload composition: fraction of requests in prefill.
  // Decode fraction is (1 - prefillRatio). When undefined, the steady-state
  // contention model is disabled entirely (no batch splitting, no queuing
  // delay between prefill and decode phases).
  // Typical reasoning model: ~0.2 (prefill 20%, decode 80%).
  prefillRatio?: number;
}

export interface SystemSpec {
  model: ModelSpec;
  gpu: GpuSpec;
  gpusPerNode: number;
  interNodeBwGbps: number;
  // Optional intra-node bandwidth override (e.g. an explicit NVLink/PCIe
  // choice from the UI). Absent => resolved from GpuSpec.nvlinkBwGbps or
  // the PCIe fallback.
  intraNodeBwGbps?: number;
  workload: Workload;
  weightQuant: QuantPrecision;
  kvQuant: QuantPrecision; // KV cache precision, independent of weight quant
  layout: ParallelLayout;
  flashAttention: boolean;
  headroom: number; // reserved VRAM fraction, e.g. 0.1
  disagg?: PdDisaggConfig;
  speculative?: SpeculativeConfig; // speculative decoding configuration
  // Internal hint used by the layout solver: when evaluating a single layout
  // for a PD pool (without a full disagg config), tells evaluate() which
  // pool-specific seqLen to use for VRAM sizing. Never set by the UI.
  solverPdMode?: 'prefill' | 'decode';
}

export const GB = 1e9;
export const GiB = 2 ** 30;

// Default steady-state prefill ratio: 0.2 for reasoning models (prefill ~20%,
// decode ~80% of steady-state requests). Used when Workload.prefillRatio is absent.
export const DEFAULT_PREFILL_RATIO = 0.2;
