// ModelSpec -> derived constants (W_bytes, kv geometry, flops_per_token).

import type { ModelSpec, ParallelLayout, QuantPrecision } from './types';
import { BYTES_PER_PARAM } from './types';
import { CalcError } from './errors';

function indexScanPositions(positions: number, indexers: number, limited = 0, limit = Infinity): number {
  return (indexers - limited) * positions + limited * Math.min(positions, limit);
}

interface ResolvedLoop {
  loopLayers: number;
  cycles: number;
  extraCycles: number;
  effectiveLayers: number;
  weightReadMultiplier: number;
  reuseKv: boolean;
  loopSwaWindow: number;
}

function resolveLoop(model: ModelSpec): ResolvedLoop | undefined {
  const loop = model.loop;
  if (!loop) return undefined;
  const invalid = (reason: string): never => {
    throw new CalcError('invalid-model-approximation', `Model '${model.id}': ${reason}`);
  };
  if (model.kvSharing || model.kvApproximation || model.ced) {
    invalid('loop cannot be combined with kvSharing, kvApproximation, or ced');
  }
  if (!Number.isInteger(loop.loopLayers) || loop.loopLayers <= 0 || loop.loopLayers > model.layers) {
    invalid(`loopLayers must be an integer in [1, ${model.layers}] (got ${loop.loopLayers})`);
  }
  if (!Number.isInteger(loop.cycles) || loop.cycles < 2) {
    invalid(`loop cycles must be an integer >= 2 (got ${loop.cycles})`);
  }
  const weightFraction = loop.loopWeightFraction ?? (loop.loopLayers / model.layers);
  if (!Number.isFinite(weightFraction) || weightFraction <= 0 || weightFraction > 1) {
    invalid(`loopWeightFraction must be in (0, 1] (got ${weightFraction})`);
  }
  if (loop.reuseKv !== undefined && typeof loop.reuseKv !== 'boolean') {
    invalid('loop reuseKv must be a boolean');
  }
  const reuseKv = loop.reuseKv ?? false;
  if (loop.loopSwaWindow !== undefined) {
    if (!Number.isInteger(loop.loopSwaWindow) || loop.loopSwaWindow <= 0) {
      invalid(`loopSwaWindow must be a positive integer (got ${loop.loopSwaWindow})`);
    }
    if (!reuseKv) {
      invalid('loopSwaWindow requires reuseKv=true');
    }
  }
  const extraCycles = loop.cycles - 1;
  return {
    loopLayers: loop.loopLayers,
    cycles: loop.cycles,
    extraCycles,
    effectiveLayers: model.layers + extraCycles * loop.loopLayers,
    weightReadMultiplier: 1 + extraCycles * weightFraction,
    reuseKv,
    loopSwaWindow: loop.loopSwaWindow ?? 0,
  };
}

export interface KvGeometry {
  // Unique-owner bytes per position; static profiles expose only their growing slope.
  bytesPerToken: number;
  // Unique logical cache bytes for one sequence (before placement replication).
  totalBytes: (seqLen: number) => number;
  // Logical attention reads, counting every consumer; sharing does not hide HBM reads.
  readBytes: (seqLen: number) => number;
  // Peak per-rank stage capacity and reads, including TP/PP replication.
  bytesPerGpu: (seqLen: number, layout: ParallelLayout) => number;
  readBytesPerGpu: (seqLen: number, layout: ParallelLayout) => number;
  // Layers with standard quadratic attention (global + local/sliding-window).
  fullAttentionLayers: number;
  globalLayers: number;
  localLayers: number;
  effectiveGlobalLayers: number;
  effectiveLocalLayers: number;
  loopSwaLayers: number;
  loopSwaWindow: number;
  linearLayers: number;
  ssmLayers: number;
  slidingWindow: number; // 0 when none
}

// Partition layers into KV-shape groups. Ordering does not matter because
// only aggregate sums enter the model.
export function buildKvGeometry(model: ModelSpec, bKv: number): KvGeometry {
  const ced = model.ced;
  if (ced && (!Number.isInteger(ced.encoderLayers) || ced.encoderLayers <= 0 || ced.encoderLayers >= model.layers ||
      !Number.isInteger(ced.replayTokens) || ced.replayTokens <= 0 ||
      !Number.isFinite(ced.encoderActiveParamsB) || ced.encoderActiveParamsB <= 0 ||
      ced.encoderActiveParamsB >= (model.moe?.activeParamsB ?? model.paramsB) || !model.kvApproximation?.selectedTokens)) {
    throw new CalcError('invalid-model-approximation', 'CED requires valid phase layers/parameters/replay and sparse KV groups');
  }
  const window = model.slidingWindow ?? 0;
  // tps convention: local_layers + sliding_window === 0 encodes linear attention.
  const linearLayers =
    model.linearAttentionLayers ??
    (model.localLayers != null && window === 0 ? model.localLayers : 0);
  const ssmLayers = Math.round((model.mambaRatio ?? 0) * model.layers);
  const localLayers = model.localLayers != null && window > 0 ? model.localLayers : 0;
  const globalLayersRaw = model.layers - linearLayers - ssmLayers - localLayers;
  if (globalLayersRaw < 0) {
    throw new CalcError(
      'contradictory-layers',
      `Model '${model.id}' has contradictory layer counts: ` +
        `layers=${model.layers} but linearAttentionLayers=${linearLayers} + ` +
        `ssmLayers=${ssmLayers} (mambaRatio=${model.mambaRatio ?? 0}) + ` +
        `localLayers=${localLayers} sums to ${linearLayers + ssmLayers + localLayers}, ` +
        `leaving ${globalLayersRaw} global layers. ` +
        `Special layers must not exceed total layers.`,
    );
  }
  const globalLayers = globalLayersRaw;

  const compress = model.mlaRatio ?? 1;
  const gKvHeads = model.globalKvHeads ?? model.kvHeads;
  const gHeadDim = model.globalHeadDim ?? model.headDim;

  // Elements per token, single side (K or V), per layer group.
  const globalElems = gKvHeads * gHeadDim;
  const localElems = model.kvHeads * model.headDim;

  const loopInfo = resolveLoop(model);
  let effectiveGlobalLayers = globalLayers;
  let effectiveLocalLayers = localLayers;
  let loopSwaLayers = 0;
  let loopSwaWindow = 0;

  let bytesPerToken = 2 * bKv * compress * (globalLayers * globalElems + localLayers * localElems);

  let readBytes = (seqLen: number): number => {
    if (seqLen < 0) {
      throw new CalcError(
        'negative-seqlen',
        `totalBytes called with negative seqLen=${seqLen}. ` +
          `Sequence length must be non-negative; this is a caller bug.`,
      );
    }
    const s = seqLen;
    const globalPart = globalLayers * globalElems * s;
    const localPart = localLayers * localElems * Math.min(s, window);
    return 2 * bKv * compress * (globalPart + localPart);
  };

  let totalBytes = readBytes;
  if (loopInfo && model.loop) {
    const invalid = (reason: string): never => {
      throw new CalcError('invalid-model-approximation', `Model '${model.id}': ${reason}`);
    };
    const defaultLoopGlobal = globalLayers === model.layers
      ? loopInfo.loopLayers
      : Math.round(globalLayers * loopInfo.loopLayers / model.layers);
    const defaultLoopLocal = localLayers === model.layers
      ? loopInfo.loopLayers
      : Math.round(localLayers * loopInfo.loopLayers / model.layers);
    const loopGlobal = model.loop.loopGlobalLayers ?? defaultLoopGlobal;
    const loopLocal = model.loop.loopLocalLayers ?? Math.min(defaultLoopLocal, loopInfo.loopLayers - loopGlobal);
    if (!Number.isInteger(loopGlobal) || loopGlobal < 0 || loopGlobal > globalLayers ||
        !Number.isInteger(loopLocal) || loopLocal < 0 || loopLocal > localLayers ||
        loopGlobal + loopLocal > loopInfo.loopLayers) {
      invalid(
        `loop attention counts (global=${loopGlobal}, local=${loopLocal}) ` +
        `must fit within loopLayers=${loopInfo.loopLayers} and model attention layers ` +
        `(global=${globalLayers}, local=${localLayers})`,
      );
    }
    if (loopInfo.loopSwaWindow > 0 && loopGlobal <= 0) {
      invalid('loopSwaWindow requires at least one global attention layer in the loop block');
    }
    const extraGlobal = loopInfo.extraCycles * loopGlobal;
    const extraLocal = loopInfo.extraCycles * loopLocal;
    effectiveGlobalLayers = globalLayers + extraGlobal;
    effectiveLocalLayers = localLayers + extraLocal;
    loopSwaLayers = loopInfo.loopSwaWindow > 0 ? extraGlobal : 0;
    loopSwaWindow = loopInfo.loopSwaWindow;

    const storedGlobal = loopInfo.reuseKv ? globalLayers : effectiveGlobalLayers;
    const storedLocal = loopInfo.reuseKv ? localLayers : effectiveLocalLayers;
    bytesPerToken = 2 * bKv * compress * (storedGlobal * globalElems + storedLocal * localElems);

    const checkSeqLen = (seqLen: number) => {
      if (seqLen < 0) {
        throw new CalcError(
          'negative-seqlen',
          `totalBytes called with negative seqLen=${seqLen}. ` +
            `Sequence length must be non-negative; this is a caller bug.`,
        );
      }
    };
    totalBytes = (seqLen: number): number => {
      checkSeqLen(seqLen);
      const s = seqLen;
      const globalPart = storedGlobal * globalElems * s;
      const localPart = storedLocal * localElems * Math.min(s, window);
      const swaPart = loopSwaLayers * globalElems * Math.min(s, loopSwaWindow);
      return 2 * bKv * compress * (globalPart + localPart + swaPart);
    };
    readBytes = (seqLen: number): number => {
      checkSeqLen(seqLen);
      const s = seqLen;
      const globalPart = effectiveGlobalLayers * globalElems * s;
      const localPart = effectiveLocalLayers * localElems * Math.min(s, window);
      const swaPart = loopSwaLayers * globalElems * Math.min(s, loopSwaWindow);
      return 2 * bKv * compress * (globalPart + localPart + swaPart);
    };
  }

  let bytesPerGpu = (s: number, layout: ParallelLayout) => totalBytes(s) / (layout.tp * layout.pp);
  let readBytesPerGpu = (s: number, layout: ParallelLayout) => readBytes(s) / (layout.tp * layout.pp);
  const sharing = model.kvSharing;
  if (sharing && model.kvApproximation) {
    throw new CalcError('invalid-model-approximation', 'kvSharing and kvApproximation are mutually exclusive');
  }
  if (sharing) {
    const { sourceLayers, layerTypes } = sharing;
    const invalid = (reason: string): never => {
      throw new CalcError('invalid-kv-sharing', `Model '${model.id}': ${reason}`);
    };
    if (!Array.isArray(sourceLayers) || !Array.isArray(layerTypes) ||
        sourceLayers.length !== model.layers || layerTypes.length !== model.layers) {
      invalid('KV sourceLayers and layerTypes must contain one entry per layer');
    }
    if (sharing.tpReplicated !== undefined && typeof sharing.tpReplicated !== 'boolean') {
      invalid('KV sharing tpReplicated must be a boolean');
    }
    if (layerTypes.some((t) => t !== 'global' && t !== 'local') ||
        layerTypes.filter((t) => t === 'global').length !== globalLayers ||
        layerTypes.filter((t) => t === 'local').length !== localLayers) {
      invalid('KV sharing layer types must match the global/local attention counts');
    }
    for (let layer = 0; layer < model.layers; layer++) {
      const source = sourceLayers[layer]!;
      if (!Number.isInteger(source) || source < 0 || source > layer || sourceLayers[source] !== source) {
        invalid(`layer ${layer} must reference an earlier owning layer or itself (got ${source})`);
      }
      if (layerTypes[source] !== layerTypes[layer]) invalid(`layer ${layer} cannot share a different attention type`);
    }
    // Copy metadata so later caller mutation cannot change the resolved geometry.
    const sources = [...sourceLayers];
    const types = [...layerTypes];
    const replicated = sharing.tpReplicated ?? false;
    const elements = (layer: number) => types[layer] === 'local' ? localElems : globalElems;
    const layerBytes = (layer: number, s: number) =>
      2 * bKv * compress * elements(layer) * (types[layer] === 'local' ? Math.min(s, window) : s);
    const owners = [...new Set(sources)];
    bytesPerToken = owners.reduce((sum, owner) => sum + 2 * bKv * compress * elements(owner), 0);
    totalBytes = (s) => {
      readBytes(s); // preserve sequence-length validation, including S=0
      return owners.reduce((sum, owner) => sum + layerBytes(owner, s), 0);
    };
    const placedBytes = (s: number, layout: ParallelLayout, reads: boolean): number => {
      readBytes(s);
      const stages = Array.from({ length: layout.pp }, () => ({ seen: new Set<number>(), bytes: 0 }));
      for (let layer = 0; layer < model.layers; layer++) {
        const source = sources[layer]!;
        const stage = stages[Math.floor(layer * layout.pp / model.layers)]!;
        if (!reads && stage.seen.has(source)) continue;
        stage.seen.add(source);
        const heads = types[source] === 'local' ? model.kvHeads : gKvHeads;
        const shards = replicated ? 1 : Math.min(layout.tp, heads);
        stage.bytes += layerBytes(source, s) / shards;
      }
      // shortcut: stage-local copies for cross-stage sharing; transport cost is not modeled.
      return Math.max(...stages.map((stage) => stage.bytes));
    };
    bytesPerGpu = (s, layout) => placedBytes(s, layout, false);
    readBytesPerGpu = (s, layout) => placedBytes(s, layout, true);
  }

  const approx = model.kvApproximation;
  if (approx) {
    const invalid = (reason: string): never => {
      throw new CalcError('invalid-model-approximation', `Model '${model.id}': ${reason}`);
    };
    for (const value of [approx.mainDim, approx.indexDim, approx.windowBytesPerToken, approx.windowSize]) {
      if (!Number.isFinite(value) || value <= 0) invalid('KV dimensions and window coefficients must be positive');
    }
    if (!approx.groups.length) invalid('KV groups must not be empty');
    for (const value of [approx.selectedTokens, approx.indexHeads, approx.indexCandidateLimit]) {
      if (value !== undefined && (!Number.isInteger(value) || value <= 0)) invalid('Sparse top-k, index heads and candidate limit must be positive integers');
    }
    let end = 0;
    for (const group of approx.groups) {
      const { firstLayer, layers, owners, indexers } = group;
      if (![firstLayer, layers, owners, indexers].every(Number.isInteger) || firstLayer < end ||
          layers <= 0 || owners <= 0 || owners > indexers || indexers > layers || firstLayer + layers > model.layers) {
        invalid('KV groups must be ordered, non-overlapping and have valid owner/indexer/consumer counts');
      }
      end = firstLayer + layers;
      if (ced && firstLayer < ced.encoderLayers && end > ced.encoderLayers) invalid('KV group cannot straddle the CED boundary');
      if (group.compression !== undefined && (!Number.isInteger(group.compression) || group.compression < 1)) {
        invalid('KV sequence compression must be a positive integer');
      }
      if (group.limitedIndexers !== undefined && (!Number.isInteger(group.limitedIndexers) ||
          group.limitedIndexers < 0 || group.limitedIndexers >= indexers || !approx.indexCandidateLimit)) {
        invalid('Limited indexers require a candidate limit and at least one full indexer');
      }
    }
    const blocks = approx.fp4ScaleBlocks;
    if (blocks && [blocks.main, blocks.index].some(v => !Number.isInteger(v) || v <= 0)) {
      invalid('FP4 scale block sizes must be positive integers');
    }
    const mainBytes = approx.mainDim * bKv + (bKv === 0.5 && blocks ? Math.ceil(approx.mainDim / blocks.main) : 0);
    const indexBytes = approx.indexDim * bKv + (bKv === 0.5 && blocks ? Math.ceil(approx.indexDim / blocks.index) : 0);
    const growing = approx.groups.reduce((sum, g) => sum + g.owners * (mainBytes + indexBytes) / (g.compression ?? 1), 0);
    const windowBytes = (s: number) => approx.windowBytesPerToken * Math.min(s, approx.windowSize);
    const reads = (s: number) => approx.groups.reduce((sum, g) => sum + g.layers * mainBytes *
      Math.min(s / (g.compression ?? 1), approx.selectedTokens ?? Infinity), 0);
    const scans = (s: number) => approx.groups.reduce((sum, g) => sum + indexBytes *
      indexScanPositions(s / (g.compression ?? 1), g.indexers, g.limitedIndexers, approx.indexCandidateLimit), 0);
    const check = (s: number) => {
      if (s < 0) throw new CalcError('negative-seqlen', `KV approximation called with negative seqLen=${s}`);
      if (!Number.isFinite(s)) invalid(`Invalid sequence length ${s}`);
    };
    bytesPerToken = growing;
    totalBytes = (s) => { check(s); return growing * s + windowBytes(s); };
    // Latent banks replicate across TP; EP only partitions experts, never these caches.
    // shortcut: all PP stages retain every global bank/scan; refine if stage placement is modeled.
    bytesPerGpu = (s, layout) => {
      check(s);
      return growing * s + windowBytes(s) * Math.ceil(model.layers / layout.pp) / model.layers;
    };
    readBytesPerGpu = (s, layout) => {
      check(s);
      return scans(s) + (windowBytes(s) + reads(s)) * Math.ceil(model.layers / layout.pp) / model.layers;
    };
  }

  return {
    bytesPerToken,
    totalBytes,
    readBytes: approx ? (s) => readBytesPerGpu(s, { tp: 1, pp: 1, ep: 1, dp: 1 }) : readBytes,
    bytesPerGpu,
    readBytesPerGpu,
    fullAttentionLayers: globalLayers + localLayers,
    globalLayers,
    localLayers,
    effectiveGlobalLayers,
    effectiveLocalLayers,
    loopSwaLayers,
    loopSwaWindow,
    linearLayers,
    ssmLayers,
    slidingWindow: window,
  };
}

// Number of query heads. q_heads is absent from the dataset; fall back to
// hidden / head_dim (see README 3.4).
export function qHeadsOf(model: ModelSpec): number {
  return model.qHeads ?? Math.max(1, Math.round(model.hiddenSize / model.headDim));
}

// Query-side dimension used by the attention quadratic FLOP term.
export function qDimOf(model: ModelSpec): number {
  return qHeadsOf(model) * model.headDim;
}

// Quadratic attention FLOPs for one sequence of length N, all layers:
//   global layers: 4 * N^2 * qDim   (QK^T + AV)
//   local layers:  4 * N * min(N, window) * qDim
//   linear / SSM layers contribute 0.
export function attentionQuadFlops(
  model: ModelSpec, kv: KvGeometry, seqLen: number,
  layerRange: readonly [number, number] = [0, model.layers],
): number {
  const qDim = qDimOf(model);
  if (seqLen < 0) {
    throw new CalcError(
      'negative-seqlen',
      `attentionQuadFlops called with negative seqLen=${seqLen}. ` +
        `Sequence length must be non-negative; this is a caller bug.`,
    );
  }
  const n = seqLen;
  const approx = model.kvApproximation;
  if (approx?.selectedTokens !== undefined) {
    const overlap = (start: number, end: number) => Math.max(0, Math.min(end, layerRange[1]) - Math.max(start, layerRange[0]));
    const ced = model.ced;
    const replay = ced ? Math.min(n, ced.replayTokens) : n;
    const encoderLayers = ced ? overlap(0, ced.encoderLayers) : overlap(0, model.layers);
    const decoderLayers = ced ? overlap(ced.encoderLayers, model.layers) : 0;
    const windowPositions = encoderLayers * n * Math.min(n, approx.windowSize) +
      decoderLayers * replay * Math.min(replay, approx.windowSize);
    let mainPositions = 0;
    let indexPositions = 0;
    for (const g of approx.groups) {
      const layers = overlap(g.firstLayer, g.firstLayer + g.layers);
      const queries = ced && g.firstLayer >= ced.encoderLayers ? replay : n;
      mainPositions += layers * queries * Math.min(n / (g.compression ?? 1), approx.selectedTokens);
      // shortcut: index work is uniform within each group when PP cuts that group.
      indexPositions += layers / g.layers * queries *
        indexScanPositions(n / (g.compression ?? 1), g.indexers, g.limitedIndexers, approx.indexCandidateLimit);
    }
    return 4 * qDim * (windowPositions + mainPositions) +
      2 * (approx.indexHeads ?? 0) * approx.indexDim * indexPositions;
  }
  const globalPart = kv.effectiveGlobalLayers * n * n;
  const localPart =
    kv.effectiveLocalLayers * n * (kv.slidingWindow > 0 ? Math.min(n, kv.slidingWindow) : n);
  const loopSwaPart = kv.loopSwaLayers * n * Math.min(n, kv.loopSwaWindow);
  return 4 * qDim * (globalPart + localPart + loopSwaPart);
}

// Non-expert params of a MoE model (weights not sharded by EP, i.e. attention,
// shared experts, embeddings). Solved from:
//   P = N + experts * per_expert,  A = N + k * per_expert
//   => N = (P*k - experts*A) / (k - experts)
export function nonExpertParamsB(model: ModelSpec): number {
  if (model.type !== 'moe' || !model.moe) return model.paramsB;
  const { experts, expertsPerToken: k, activeParamsB } = model.moe;
  if (k >= experts) return activeParamsB; // top-all degenerates to dense
  const denom = k - experts;
  const n = (model.paramsB * k - experts * activeParamsB) / denom;
  if (!Number.isFinite(n) || n < 0 || n > activeParamsB) {
    // The algebraic solution is non-finite, negative, or exceeds activeParamsB,
    // meaning the MoE data (paramsB, activeParamsB, experts, expertsPerToken)
    // is self-contradictory. Refuse to invent a plausible-looking number.
    throw new CalcError(
      'inconsistent-moe',
      `Model '${model.id}' has inconsistent MoE parameters: ` +
        `paramsB=${model.paramsB}, activeParamsB=${activeParamsB}, ` +
        `experts=${experts}, expertsPerToken=${k}. ` +
        `Solved nonExpertParamsB=${n} (expected 0 <= N <= ${activeParamsB}). ` +
        `Check that paramsB, activeParamsB, experts, and expertsPerToken are consistent.`,
    );
  }
  return n;
}

export interface DerivedConstants {
  totalParams: number; // raw param count (MoE: all experts + n-gram)
  activeParams: number; // effective active per token (includes loop passes, excludes n-gram)
  nonExpertParams: number; // not sharded by EP (includes n-gram)
  expertParams: number; // routed experts, sharded by EP
  wBytesTotal: number;
  wNonexpertBytes: number;
  wExpertBytes: number;
  effectiveLayers: number; // executed layer passes per token (equals layers when not looped)
  weightReadMultiplier: number; // transformer weight-read & FLOP multiplier across loop passes
  flopsPerToken: number;
  kv: KvGeometry;
  qHeads: number; // number of query heads
  qDim: number; // qHeads * headDim
}

export function deriveConstants(
  model: ModelSpec,
  weightQuant: QuantPrecision,
  kvQuant: QuantPrecision,
): DerivedConstants {
  if (model.ngramLookupParamsPerToken !== undefined &&
      (!Number.isInteger(model.ngramLookupParamsPerToken) || model.ngramLookupParamsPerToken <= 0 ||
       !Number.isFinite(model.ngramParamsB) || !(model.ngramParamsB! > 0))) {
    throw new CalcError('invalid-model-approximation', 'N-gram lookups require positive row elements and resident table size');
  }
  const loopInfo = resolveLoop(model);
  const effectiveLayers = loopInfo?.effectiveLayers ?? model.layers;
  const weightReadMultiplier = loopInfo?.weightReadMultiplier ?? 1;
  const bW = BYTES_PER_PARAM[weightQuant];
  const bKv = BYTES_PER_PARAM[kvQuant];

  const ngramParams = (model.ngramParamsB ?? 0) * 1e9;
  const transformerParams = model.paramsB * 1e9;
  const totalParams = transformerParams + ngramParams;
  const activeParams = (model.moe?.activeParamsB ?? model.paramsB) * 1e9 * weightReadMultiplier;
  const transformerNonExpert = nonExpertParamsB(model) * 1e9;
  const nonExpertParams = transformerNonExpert + ngramParams;
  const expertParams = transformerParams - transformerNonExpert;

  return {
    totalParams,
    activeParams,
    nonExpertParams,
    expertParams,
    wBytesTotal: totalParams * bW,
    wNonexpertBytes: nonExpertParams * bW,
    wExpertBytes: expertParams * bW,
    effectiveLayers,
    weightReadMultiplier,
    flopsPerToken: 2 * activeParams,
    kv: buildKvGeometry(model, bKv),
    qHeads: qHeadsOf(model),
    qDim: qDimOf(model),
  };
}
