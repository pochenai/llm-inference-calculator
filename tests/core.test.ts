// Sanity tests for the calculator core (ideal-value mode).

import { describe, expect, it } from 'vitest';
import type { ModelSpec, SystemSpec } from '../src/core/types.js';
import { model } from '../src/data/models/index.js';
import { gpu } from '../src/data/gpus/nvidia/index.js';
import { deriveConstants, nonExpertParamsB, buildKvGeometry, attentionQuadFlops } from '../src/core/model.js';
import { activationBytesPerGpu, activationBytesPerSeq } from '../src/core/memory.js';
import { gpuCount, shardFactors, validateLayout } from '../src/core/layout.js';
import { expertCoverage, ringAllreduceMs } from '../src/core/latency.js';
import { evaluate as evaluateResult } from '../src/core/metrics.js';
import type { EvaluationResult } from '../src/core/metrics.js';
import { BYTES_PER_PARAM } from '../src/core/types.js';
import { IDEAL } from '../src/core/calibration.js';
import type { Calibration } from '../src/core/calibration.js';
import { unwrap } from '../src/core/errors.js';

// evaluate() now returns Result<EvaluationResult> so a UI can branch on r.ok.
// Success-path tests unwrap it (throws if the calculator unexpectedly errors).
function evaluate(spec: SystemSpec, cal?: Calibration): EvaluationResult {
  return unwrap(evaluateResult(spec, cal));
}

// Fixtures come straight from the bundled data catalog (src/data).
const llama70b = model('llama3_1_70b');
const qwen3Moe = model('qwen3_235b');
const gemma3_27b = model('gemma3_27b');
const h100 = gpu('h100_sxm');

function llama8xH100(over?: Partial<SystemSpec>): SystemSpec {
  return {
    model: llama70b,
    gpu: h100,
    gpusPerNode: 8,
    interNodeBwGbps: 50,
    workload: { batchSize: 8, inputLen: 2048, outputLen: 512 },
    weightQuant: 'fp16',
    kvQuant: 'fp16',
    layout: { tp: 8, pp: 1, ep: 1, dp: 1 },
    flashAttention: true,
    headroom: 0.1,
    ...over,
  };
}

describe('model derived constants', () => {
  it('KV per token for Llama 3.1 70B (fp16 KV) is 320 KB', () => {
    const kv = buildKvGeometry(llama70b, BYTES_PER_PARAM.fp16);
    // 2 (K+V) * 2 bytes * 80 layers * 8 kv heads * 128 head_dim = 327,680
    expect(kv.bytesPerToken).toBe(327680);
    expect(kv.totalBytes(1000)).toBe(327680 * 1000);
    expect(kv.globalLayers).toBe(80);
    expect(kv.localLayers).toBe(0);
  });

  it('weight bytes respect quantization', () => {
    const d16 = deriveConstants(llama70b, 'fp16', 'fp16');
    expect(d16.wBytesTotal).toBeCloseTo(70.6e9 * 2, -3);
    const d8 = deriveConstants(llama70b, 'fp8', 'fp16');
    expect(d8.wBytesTotal).toBeCloseTo(70.6e9, -3);
  });

  it('solves MoE non-expert params for Qwen3 235B', () => {
    // N = (P*k - E*A) / (k - E) = (235*8 - 128*22) / (8 - 128) = 7.8
    expect(nonExpertParamsB(qwen3Moe)).toBeCloseTo(7.8, 6);
  });

  it('sliding-window layers cap KV at the window', () => {
    const kv = buildKvGeometry(gemma3_27b, BYTES_PER_PARAM.fp16);
    expect(kv.globalLayers).toBe(10);
    expect(kv.localLayers).toBe(52);
    const elemsPerLayer = 16 * 128; // kv_heads * head_dim
    const beyondWindow = 100000;
    const expected =
      2 * 2 * (10 * elemsPerLayer * beyondWindow + 52 * elemsPerLayer * 1024);
    expect(kv.totalBytes(beyondWindow)).toBe(expected);
    // bytesPerToken is the small-S marginal cost (all layers still filling);
    // sub-linearity shows up in totalBytes capping local layers at the window.
    expect(kv.bytesPerToken).toBe(2 * 2 * (10 + 52) * elemsPerLayer);
  });

  it('attention quadratic FLOPs scale as 4 * N^2 * qDim per full layer', () => {
    const kv = buildKvGeometry(llama70b, 2);
    const n = 2048;
    const flops = attentionQuadFlops(llama70b, kv, n);
    const qDim = (8192 / 128) * 128; // q_heads ~= hidden / head_dim
    expect(flops).toBe(4 * qDim * 80 * n * n);
  });
});

describe('layout validation', () => {
  it('rejects product mismatch, EP on dense, and cross-node TP', () => {
    expect(validateLayout({ tp: 4, pp: 1, ep: 1, dp: 1 }, llama70b, 8, 8)).toEqual([
      'TP*PP*DP = 4 but N_gpu = 8',
    ]);
    expect(validateLayout({ tp: 8, pp: 1, ep: 2, dp: 1 }, llama70b, 8, 8)[0]).toContain(
      'requires a MoE model',
    );
    expect(validateLayout({ tp: 16, pp: 1, ep: 1, dp: 1 }, llama70b, 16, 8)[0]).toContain(
      'exceeds gpusPerNode',
    );
    expect(validateLayout({ tp: 8, pp: 1, ep: 1, dp: 1 }, llama70b, 8, 8)).toEqual([]);
  });
});

describe('shared TP/EP placement', () => {
  it('counts physical ranks once and requires EP to divide stage TP', () => {
    const layout = { tp: 8, pp: 1, ep: 8, dp: 1 };
    expect(gpuCount(layout)).toBe(8);
    expect(validateLayout(layout, qwen3Moe, 8, 8)).toEqual([]);
    expect(gpuCount({ ...layout, pp: 2, dp: 2 })).toBe(32);
    expect(shardFactors(layout)).toEqual({ weightNonExpert: 8, weightExpert: 8, kvAndActivation: 8 });
    expect(validateLayout({ ...layout, ep: 3 }, qwen3Moe, 8, 8).join()).toContain('must divide TP');
    expect(validateLayout({ ...layout, tp: 1 }, qwen3Moe, 1, 8).join()).toContain('must divide TP');
  });

  it('uses full TP reductions with no extra all-gather or all-to-all for any EP', () => {
    const spec = llama8xH100({ model: qwen3Moe });
    const tpOnly = evaluate(spec, { ...IDEAL, tpCommOverlap: 0, epCommOverlap: 0, alphaIntraMs: 0.01 });
    for (const ep of [2, 4, 8]) {
      const result = evaluate({ ...spec, layout: { ...spec.layout, ep } },
        { ...IDEAL, tpCommOverlap: 0, epCommOverlap: 0, alphaIntraMs: 0.01 });
      expect(result.memory).toEqual(tpOnly.memory);
      expect(result.decode.weightsReadBytes).toBe(tpOnly.decode.weightsReadBytes);
      expect(result.prefill.tComputeMs).toBe(tpOnly.prefill.tComputeMs);
      expect(result.prefillPeakFlops).toBe(tpOnly.prefillPeakFlops);
      expect(result.decode.tCommMs).toBe(tpOnly.decode.tCommMs);
    }
    const fullEp = evaluate({ ...spec, layout: { ...spec.layout, ep: 8 } });
    const comm = { intraBwBps: 900e9, interBwBps: 50e9, alphaIntraMs: 0, alphaInterMs: 0 };
    const msg = spec.workload.batchSize * spec.model.hiddenSize * 2;
    const expectedDecode = 2 * spec.model.layers * ringAllreduceMs(msg, 8, comm);
    expect(fullEp.decode.tCommMs).toBeCloseTo(expectedDecode, 9);
    expect(fullEp.prefill.tCommMs).toBeCloseTo(expectedDecode * spec.workload.inputLen, 9);
    const calibrated = evaluate({ ...spec, layout: { ...spec.layout, ep: 8 } },
      { ...IDEAL, tpCommOverlap: 0, epCommOverlap: 0, alphaIntraMs: 0.01 });
    expect(calibrated.decode.tpotMs - calibrated.decode.tBandwidthMs).toBeCloseTo(
      expectedDecode + 2 * spec.model.layers * 0.01, 9);
    // The MoE reduction still spans TP when each expert is whole (EP=TP).
    const noMoeOverlap = evaluate(spec, { ...IDEAL, epCommOverlap: 0 });
    expect(noMoeOverlap.decode.tpotMs - noMoeOverlap.decode.tBandwidthMs).toBeCloseTo(expectedDecode / 2, 9);
  });

  it('accepts multi-stage hybrid layouts directly and in both PD pools', () => {
    const layout = { tp: 8, ep: 2, pp: 4, dp: 1 };
    const spec = llama8xH100({ model: qwen3Moe, layout });
    expect(evaluateResult(spec).ok).toBe(true);
    const singleStage = { ...layout, pp: 1 };
    for (const pool of ['prefill', 'decode'] as const) {
      const pd = evaluateResult({ ...spec, disagg: {
        prefillGpus: pool === 'prefill' ? 32 : 8,
        decodeGpus: pool === 'decode' ? 32 : 8,
        prefillLayout: pool === 'prefill' ? layout : singleStage,
        decodeLayout: pool === 'decode' ? layout : singleStage,
        kvTransferOverlap: 1,
      } });
      expect(pd.ok).toBe(true);
    }
  });

  it('accounts for live MoE input/output buffers once per rank in VRAM and batch limits', () => {
    const spec = llama8xH100({ model: qwen3Moe });
    const derived = deriveConstants(qwen3Moe, spec.weightQuant, spec.kvQuant);
    const perSeq = 2 * spec.workload.inputLen * qwen3Moe.hiddenSize * 2;
    expect(activationBytesPerGpu(qwen3Moe, derived, spec.layout, spec.workload, true)).toBe(perSeq);
    // Neither TP nor layer-wise PP partitions a live full hidden buffer.
    expect(activationBytesPerGpu(qwen3Moe, derived, { ...spec.layout, pp: 2 }, spec.workload, true)).toBe(perSeq);
    expect(activationBytesPerGpu(qwen3Moe, derived, { tp: 1, ep: 1, pp: 8, dp: 1 }, spec.workload, true)).toBe(perSeq);
    const result = evaluate(spec);
    expect(result.memory.activationBytes).toBe(perSeq * spec.workload.batchSize);
    const budget = result.memory.capacityBytes - result.memory.weightsBytes - result.memory.overheadBytes;
    const kvPerSeq = result.memory.kvBytes / spec.workload.batchSize;
    expect(result.memory.bMax).toBe(Math.floor(budget / (kvPerSeq + perSeq)));
    const fullKv = derived.kv.totalBytes(spec.workload.inputLen + spec.workload.outputLen) / 8;
    expect(result.memory.bMaxFullLen).toBe(Math.floor(budget / (fullKv + perSeq)));
    // The replicated buffer changes the actual feasibility boundary.
    const capacity = result.memory.totalBytes - perSeq;
    const almostFits = evaluate({ ...spec, gpu: { ...h100, vramGb: capacity / (1 - spec.headroom) / 1e9 } });
    expect(almostFits.feasible).toBe(false);
    // FlashAttention-off score storage can dominate; do not add disjoint peaks.
    const scorePeak = activationBytesPerSeq(qwen3Moe, derived, spec.workload, false) / 8;
    expect(activationBytesPerGpu(qwen3Moe, derived, spec.layout, spec.workload, false)).toBe(Math.max(perSeq, scorePeak));
    const pd = evaluate({ ...spec, disagg: {
      prefillGpus: 8, decodeGpus: 8, prefillLayout: spec.layout, decodeLayout: spec.layout,
      kvTransferOverlap: 1,
    } });
    expect(pd.memoryPrefillPool!.activationBytes).toBe(perSeq * spec.workload.batchSize);
    expect(pd.memory.activationBytes).toBe(2 * qwen3Moe.hiddenSize * 2 * spec.workload.batchSize);
    const single = evaluate({ ...spec, layout: { tp: 1, pp: 1, ep: 1, dp: 1 } });
    expect(single.decode.tCommMs).toBe(0);
  });

  it('uses per-replica batch and compute without double-counting DP', () => {
    const single = evaluate(llama8xH100());
    const replicated = evaluate(llama8xH100({
      layout: { tp: 8, ep: 1, pp: 1, dp: 2 },
      workload: { batchSize: 16, inputLen: 2048, outputLen: 512 },
    }));
    expect(replicated.memory).toEqual(single.memory);
    expect(replicated.prefill.ttftMs).toBe(single.prefill.ttftMs);
    expect(replicated.decode.tpotMs).toBe(single.decode.tpotMs);
    expect(replicated.prefillComputeUtilization).toBe(single.prefillComputeUtilization);
    expect(replicated.prefillActualFlops).toBe(2 * single.prefillActualFlops);
    expect(replicated.throughputTps).toBe(2 * single.throughputTps);
  });

  it('validates shared EP layouts independently in both PD pools', () => {
    const layout = { tp: 8, ep: 8, pp: 1, dp: 1 };
    const spec = llama8xH100({ model: qwen3Moe, layout, disagg: {
      prefillGpus: 8, decodeGpus: 8, prefillLayout: layout, decodeLayout: layout, kvTransferOverlap: 1,
    } });
    expect(evaluateResult(spec).ok).toBe(true);
    const invalid = evaluateResult({ ...spec, disagg: { ...spec.disagg!, decodeGpus: 64 } });
    expect(invalid.ok).toBe(false);
    if (!invalid.ok) expect(invalid.error.code).toBe('invalid-layout');
  });
});

describe('expert coverage', () => {
  it('covers k/E of experts at batch 1 and saturates at large batch', () => {
    expect(expertCoverage(128, 8, 1)).toBeCloseTo(8 / 128, 10);
    expect(expertCoverage(128, 8, 10000)).toBeGreaterThan(0.999);
  });
});

describe('VRAM model', () => {
  it('fits Llama 70B fp16 on 8xH100 TP=8', () => {
    const r = evaluate(llama8xH100());
    expect(r.feasible).toBe(true);
    // weights per GPU = 141.2 GB / 8 = 17.65 GB
    expect(r.memory.weightsBytes).toBeCloseTo((70.6e9 * 2) / 8, -6);
  });

  it('reports infeasible on a single H100 with B_max = 0', () => {
    const r = evaluate(llama8xH100({ layout: { tp: 1, pp: 1, ep: 1, dp: 1 } }));
    expect(r.feasible).toBe(false);
    expect(r.memory.bMax).toBe(0);
  });

  it('inverts B_max on a single A100-sized budget', () => {
    // Shrink the model so weights fit; B_max should be KV-limited and positive.
    const small: ModelSpec = { ...llama70b, paramsB: 7, layers: 32 };
    const r = evaluate(
      llama8xH100({ model: small, layout: { tp: 1, pp: 1, ep: 1, dp: 1 } }),
    );
    expect(r.feasible).toBe(true);
    expect(r.memory.bMax).toBeGreaterThan(8);
  });

  it('no-FA activation adds q_heads*N^2 score matrix (not qDim*N^2)', () => {
    const derived = deriveConstants(llama70b, 'fp16', 'fp16');
    const wl = { batchSize: 1, inputLen: 1024, outputLen: 0 };
    const withFA = activationBytesPerSeq(llama70b, derived, wl, true);
    const noFA = activationBytesPerSeq(llama70b, derived, wl, false);
    // llama70b q_heads = 8192/128 = 64. The [q_heads, N, N] score matrix adds
    // q_heads*N^2*b_act; using qDim (= q_heads*head_dim) would overstate 128x.
    expect(noFA - withFA).toBe(64 * 1024 * 1024 * 2);
  });
});

describe('latency model (ideal values)', () => {
  it('TTFT lands in the expected roofline range for 8xH100', () => {
    const r = evaluate(llama8xH100({ workload: { batchSize: 1, inputLen: 2048, outputLen: 512 } }));
    // FLOPs ~= 2048 * 2 * 70.6e9 (+ ~1.1e13 attention) ~= 3.0e14
    // 8 * 989 TFLOPS -> ~38 ms
    // Check raw prefill time (ttftMs in non-PD mode includes decode contention).
    expect(r.prefill.ttftMs).toBeGreaterThan(30);
    expect(r.prefill.ttftMs).toBeLessThan(50);
    // Effective TTFT should be >= raw prefill (contention adds decode wait).
    expect(r.ttftMs).toBeGreaterThanOrEqual(r.prefill.ttftMs);
  });

  it('TPOT is bandwidth-bound near W_bytes / (8 * BW_H100)', () => {
    const r = evaluate(llama8xH100({ workload: { batchSize: 1, inputLen: 2048, outputLen: 512 } }));
    // 141.2 GB / 8 / 3350 GB/s ~= 5.3 ms (KV adds a little)
    expect(r.tpotMs).toBeGreaterThan(4);
    expect(r.tpotMs).toBeLessThan(7);
  });

  it('E2E = TTFT + N_out * TPOT and throughput follows', () => {
    const r = evaluate(llama8xH100());
    expect(r.e2eMs).toBeCloseTo(r.ttftMs + 512 * r.tpotMs, 6);
    expect(r.throughputTps).toBeCloseTo((8 * 512) / (r.e2eMs / 1000), 6);
  });

  it('counts PP point-to-point comm in TTFT when exposed (multi-node)', () => {
    // 16 GPUs with gpusPerNode=8 => multi-node, so PP P2P uses inter-node BW.
    const spec: SystemSpec = {
      model: llama70b,
      gpu: h100,
      gpusPerNode: 8,
      interNodeBwGbps: 50,
      workload: { batchSize: 4, inputLen: 2048, outputLen: 64 },
      weightQuant: 'fp16',
      kvQuant: 'fp16',
      layout: { tp: 2, pp: 8, ep: 1, dp: 1 },
      flashAttention: true,
      headroom: 0.1,
    };
    const hidden = evaluate(spec, { ...IDEAL, ppCommOverlap: 1 });
    const exposed = evaluate(spec, { ...IDEAL, ppCommOverlap: 0 });
    // ppMsgBytes = B * N_in * h * b_act = 4*2048*8192*2; over 50 GB/s.
    const expectedPpCommMs = ((4 * 2048 * 8192 * 2) / (50 * 1e9)) * 1e3;
    // Compare raw prefill time (not ttftMs, which includes non-PD decode contention).
    expect(exposed.prefill.ttftMs - hidden.prefill.ttftMs).toBeCloseTo(expectedPpCommMs, 6);
  });

  it('MoE decode reads only covered experts (small batch)', () => {
    const spec: SystemSpec = {
      model: qwen3Moe,
      gpu: h100,
      gpusPerNode: 8,
      interNodeBwGbps: 50,
      workload: { batchSize: 1, inputLen: 1024, outputLen: 128 },
      weightQuant: 'fp16',
      kvQuant: 'fp16',
      layout: { tp: 8, pp: 1, ep: 4, dp: 1 },
      flashAttention: true,
      headroom: 0.1,
    };
    const r = evaluate(spec);
    expect(r.decode.expertCoverage).toBeCloseTo(8 / 128, 10);
    // non-expert and routed expert bytes both sharded across 8 stage ranks
    const expectRead =
      (7.8e9 * 2) / 8 + ((235 - 7.8) * 1e9 * 2 * (8 / 128)) / 8;
    expect(r.decode.weightsReadBytes).toBeCloseTo(expectRead, -6);
  });

  it('ring all-reduce returns ms: bandwidth term + alpha', () => {
    const comm = {
      intraBwBps: 900 * 1e9,
      interBwBps: 50 * 1e9,
      alphaIntraMs: 0.006,
      alphaInterMs: 0.025,
    };
    // 1 MB message, tp=8: 2*(7/8)*1e6/(900e9) s = 1.944e-6 s = 0.001944 ms
    const t = ringAllreduceMs(1e6, 8, comm);
    expect(t).toBeCloseTo(0.001944 + 0.006, 6);
    expect(ringAllreduceMs(1e6, 1, comm)).toBe(0);
  });

  it('calibrated alpha lengthens decode TPOT but not ideal mode', () => {
    const base = llama8xH100({ workload: { batchSize: 1, inputLen: 2048, outputLen: 512 } });
    const ideal = evaluate(base);
    const withAlpha = evaluate(base, { ...IDEAL, tpCommOverlap: 0, alphaIntraMs: 0.006 });
    // decode TP message = B * h * b_act; bandwidth term is tiny but nonzero.
    const msg = 1 * 8192 * 2;
    const bwTermMs = ((2 * (8 - 1)) / 8) * (msg / (900 * 1e9)) * 1e3;
    const expectedExtraMs = 80 * 2 * (bwTermMs + 0.006);
    // Compare raw decode step time (not tpotMs, which includes non-PD prefill contention).
    expect(withAlpha.decode.tpotMs - ideal.decode.tpotMs).toBeCloseTo(expectedExtraMs, 6);
  });

  it('PD disaggregation hides fully overlapped KV transfer', () => {
    const base = llama8xH100();
    const disagg = evaluate({
      ...base,
      disagg: {
        prefillGpus: 8,
        decodeGpus: 8,
        prefillLayout: { tp: 8, pp: 1, ep: 1, dp: 1 },
        decodeLayout: { tp: 8, pp: 1, ep: 1, dp: 1 },
        kvTransferOverlap: 1,
      },
    });
    // With ideal overlap=1, KV transfer is fully hidden from TTFT.
    expect(disagg.kvTransferExposedMs).toBe(0);
    expect(disagg.ttftMs).toBe(disagg.prefill.ttftMs);
  });

  it('PD disaggregation lowers TTFT under steady-state load', () => {
    const base = llama8xH100({
      workload: { batchSize: 8, inputLen: 2048, outputLen: 512, prefillRatio: 0.5 },
    });
    const disagg = evaluate({
      ...base,
      disagg: {
        prefillGpus: 8,
        decodeGpus: 8,
        prefillLayout: { tp: 8, pp: 1, ep: 1, dp: 1 },
        decodeLayout: { tp: 8, pp: 1, ep: 1, dp: 1 },
        kvTransferOverlap: 1,
      },
    });
    const colocated = evaluate(base);

    expect(disagg.prefillBatchSize).toBe(4);
    expect(disagg.decodeBatchSize).toBe(4);
    expect(disagg.ttftMs).toBeLessThan(colocated.ttftMs);
    expect(disagg.tpotMs).toBeGreaterThan(0);
    expect(disagg.optimalPrefillFraction).toBeDefined();
    expect(disagg.optimalPrefillFraction!).toBeGreaterThan(0);
    expect(disagg.optimalPrefillFraction!).toBeLessThan(1);
    expect(disagg.optimalPrefillGpus).toBeDefined();
    expect(disagg.optimalPrefillGpus!).toBeGreaterThanOrEqual(1);
  });
});
