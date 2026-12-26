import { describe, expect, it } from 'vitest';
import { model } from '../src/data/models';
import { gpu } from '../src/data/gpus/nvidia';
import type { ModelSpec, SystemSpec } from '../src/core/types';
import { attentionQuadFlops, buildKvGeometry, deriveConstants, nonExpertParamsB } from '../src/core/model';
import { evaluate } from '../src/core/metrics';
import { unwrap } from '../src/core/errors';
import { IDEAL } from '../src/core/calibration';
import { buildCommModel, expertCoverage, ringAllreduceMs } from '../src/core/latency';
import { resolveInterconnect } from '../src/core/hardware';

function spec(m: ModelSpec, over: Partial<SystemSpec> = {}): SystemSpec {
  return {
    model: m,
    gpu: gpu('h100_sxm'),
    gpusPerNode: 8,
    interNodeBwGbps: 50,
    workload: { batchSize: 1, inputLen: 4096, outputLen: 1024 },
    layout: { tp: 8, ep: 1, pp: 1, dp: 1 },
    weightQuant: 'bf16',
    kvQuant: 'bf16',
    flashAttention: true,
    headroom: 0.1,
    ...over,
  };
}

describe('Loop Transformer static model', () => {
  it('models GLM-5.4 physical VRAM, undistorted MoE split, 106-layer compute/comm, and large-batch weight re-reads', () => {
    const glm54 = model('glm5_4');
    const derived = deriveConstants(glm54, 'fp8', 'bf16');
    const mult = 1 + 28 / 78;

    // Physical weights stay at 78 layers (754B), not inflated to 106 layers
    expect(derived.wBytesTotal).toBe(754e9);
    expect(derived.effectiveLayers).toBe(106);
    expect(derived.weightReadMultiplier).toBeCloseTo(mult, 12);

    // nonExpertParamsB uses physical 1-pass activeParamsB (40B), not distorted 31.4B
    const expectedNonExpertB = (754 * 8 - 256 * 40) / (8 - 256);
    expect(nonExpertParamsB(glm54)).toBeCloseTo(expectedNonExpertB, 10);
    expect(nonExpertParamsB(glm54)).toBeLessThan(18);

    // Effective active FLOPs scale by 1 + 28/78 (~54.36B effective active)
    expect(derived.activeParams).toBeCloseTo(40e9 * mult, 0);
    expect(derived.flopsPerToken).toBeCloseTo(2 * 40e9 * mult, 0);

    // Decode weight reads scale accurately from B=1 (~54.4B) up to large B (~1025B > 754B physical)
    const b1 = unwrap(evaluate(spec(glm54, { weightQuant: 'fp8', workload: { batchSize: 1, inputLen: 4096, outputLen: 1024 } })));
    const b16 = unwrap(evaluate(spec(glm54, { weightQuant: 'fp8', workload: { batchSize: 16, inputLen: 4096, outputLen: 1024 } })));
    const b512 = unwrap(evaluate(spec(glm54, { weightQuant: 'fp8', workload: { batchSize: 512, inputLen: 4096, outputLen: 1024 } })));

    expect(b1.memory.weightsBytes).toBe(754e9 / 8);
    expect(b512.memory.weightsBytes).toBe(754e9 / 8);

    // Per-GPU decode weight read at B=1 equals (40B * mult) / 8
    expect(b1.decode.weightsReadBytes).toBeCloseTo((40e9 * mult) / 8, -3);

    // Per-GPU decode weight read at B=16 uses physical non-expert + expertCoverage(256, 8, 16) * physical expert, times mult
    const cov16 = expertCoverage(256, 8, 16);
    const expectedB16 = ((derived.wNonexpertBytes + cov16 * derived.wExpertBytes) / 8) * mult;
    expect(b16.decode.weightsReadBytes).toBeCloseTo(expectedB16, -3);

    // At large batch (B=512, coverage ~ 1), total cluster decode weight reads exceed physical 754B (~1025B)
    expect(b512.decode.weightsReadBytes * 8).toBeGreaterThan(1020e9);
    expect(b512.decode.weightsReadBytes * 8).toBeLessThanOrEqual(754e9 * mult + 1);

    // TP/EP communication counts all 106 executed layers (both prefill and decode)
    const comm = buildCommModel(resolveInterconnect(gpu('h100_sxm'), 50), IDEAL);
    const prefillMsg = 4096 * 6144 * 2;
    const decodeMsg = 6144 * 2;
    expect(b1.prefill.tCommMs).toBeCloseTo(2 * 106 * ringAllreduceMs(prefillMsg, 8, comm), 10);
    expect(b1.decode.tCommMs).toBeCloseTo(2 * 106 * ringAllreduceMs(decodeMsg, 8, comm), 10);
  });

  it('models GLM-5.4 cross-loop KV reuse plus pass-2 128-token local sliding window', () => {
    const glm54 = model('glm5_4');
    const kv = buildKvGeometry(glm54, 2); // bf16: 576 elems * 2 bytes = 1152 B/layer/token
    const s = 4096;

    // Growing capacity stays at 78 unique global MLA layers + 28 pass-2 128-token local windows
    expect(kv.bytesPerToken).toBe(78 * 576 * 2);
    expect(kv.totalBytes(s)).toBe(78 * 576 * 2 * s + 28 * 576 * 2 * 128);
    // Decode KV reads count all 106 global passes + 28 pass-2 local windows
    expect(kv.readBytes(s)).toBe(106 * 576 * 2 * s + 28 * 576 * 2 * 128);
    // Zero sequence length produces zero bytes
    expect(kv.totalBytes(0)).toBe(0);
    expect(kv.readBytes(0)).toBe(0);

    // Prefill attention FLOPs count 106 global passes + 28 pass-2 128-token windows
    const qDim = 64 * 256;
    expect(attentionQuadFlops(glm54, kv, s)).toBe(4 * qDim * (106 * s * s + 28 * s * 128));

    // PD disaggregation transfers only unique stored KV (totalBytes), not consumer readBytes
    const pd = unwrap(evaluate(spec(glm54, {
      weightQuant: 'fp8',
      kvQuant: 'bf16',
      disagg: {
        prefillGpus: 8,
        decodeGpus: 8,
        prefillLayout: { tp: 8, ep: 1, pp: 1, dp: 1 },
        decodeLayout: { tp: 8, ep: 1, pp: 1, dp: 1 },
        kvTransferOverlap: 0,
      },
    })));
    expect(pd.kvTransferExposedMs).toBeCloseTo((kv.totalBytes(4096) / 50e9) * 1e3, 10);
  });

  it('models Dory 2.0 4B dense loop: physical 4.12B VRAM vs 2.38x compute/reads and Last-Loop KV Caching', () => {
    const dory2 = model('nemotron_dory_2_4b');
    const derived = deriveConstants(dory2, 'bf16', 'bf16');
    const mult = 1 + 3 * (24 / 52);

    expect(derived.effectiveLayers).toBe(124);
    expect(derived.weightReadMultiplier).toBeCloseTo(mult, 12);
    expect(derived.wBytesTotal).toBeCloseTo(4.116202816e9 * 2, -1);
    expect(derived.flopsPerToken).toBeCloseTo(2 * 4.116202816e9 * mult, -1);

    // Last-Loop KV Caching: 6 stored global layers, 15 read/attention global layers
    expect(derived.kv.globalLayers).toBe(6);
    expect(derived.kv.effectiveGlobalLayers).toBe(15);
    const kvPerLayerPerTok = 2 * 2 * 8 * 128; // 2 (K+V) * 2B * 8 kvHeads * 128 headDim = 4096 B
    expect(derived.kv.totalBytes(4096)).toBe(6 * kvPerLayerPerTok * 4096);
    expect(derived.kv.readBytes(4096)).toBe(15 * kvPerLayerPerTok * 4096);

    const r = unwrap(evaluate(spec(dory2, {
      gpu: gpu('rtx4090'),
      gpusPerNode: 1,
      layout: { tp: 1, ep: 1, pp: 1, dp: 1 },
      workload: { batchSize: 1, inputLen: 2048, outputLen: 512 },
    })));
    // VRAM weights are physical 4.12B (~8.23 GB in BF16), fitting easily on a single 24GB GPU
    expect(r.feasible).toBe(true);
    expect(r.memory.weightsBytes).toBeCloseTo(4.116202816e9 * 2, -1);
    // Decode weight reads reflect all 4 loop passes (~2.38x physical weights)
    expect(r.decode.weightsReadBytes).toBeCloseTo(r.memory.weightsBytes * mult, -1);
    // Prefill attention FLOPs use all 15 executed full-attention passes
    expect(attentionQuadFlops(dory2, derived.kv, 2048)).toBe(4 * (24 * 128) * 15 * 2048 * 2048);
  });

  it('allocates independent KV capacity across loops when reuseKv is false', () => {
    const base: ModelSpec = {
      id: 'test_loop_noreuse',
      name: 'Test Loop No-Reuse',
      type: 'dense',
      paramsB: 10,
      layers: 20,
      hiddenSize: 4096,
      kvHeads: 8,
      headDim: 128,
      qHeads: 32,
      maxCtx: 32768,
      loop: { loopLayers: 10, cycles: 3, reuseKv: false },
    };
    const kv = buildKvGeometry(base, 2);
    // 20 + 2 * 10 = 40 effective layers; both stored capacity and reads count 40 layers
    expect(kv.effectiveGlobalLayers).toBe(40);
    expect(kv.totalBytes(1024)).toBe(40 * 2 * 2 * 8 * 128 * 1024);
    expect(kv.readBytes(1024)).toBe(kv.totalBytes(1024));
  });

  it('rejects malformed loop configurations', () => {
    const base = model('glm5_4');
    const badLoops: ModelSpec[] = [
      { ...base, loop: { loopLayers: 0, cycles: 2 } },
      { ...base, loop: { loopLayers: 79, cycles: 2 } },
      { ...base, loop: { loopLayers: 28, cycles: 1 } },
      { ...base, loop: { loopLayers: 28, cycles: 2.5 } },
      { ...base, loop: { loopLayers: 28, cycles: 2, loopWeightFraction: 0 } },
      { ...base, loop: { loopLayers: 28, cycles: 2, loopWeightFraction: 1.2 } },
      { ...base, loop: { loopLayers: 28, cycles: 2, reuseKv: false, loopSwaWindow: 128 } },
      { ...base, loop: { loopLayers: 28, cycles: 2, reuseKv: true, loopSwaWindow: 0 } },
      { ...base, loop: { loopLayers: 28, cycles: 2, loopGlobalLayers: 29 } },
      { ...base, loop: { loopLayers: 28, cycles: 2, loopGlobalLayers: 0, reuseKv: true, loopSwaWindow: 128 } },
    ];
    for (const bad of badLoops) {
      const r = evaluate(spec(bad));
      expect(r.ok).toBe(false);
      if (!r.ok) expect(r.error.code).toBe('invalid-model-approximation');
    }
  });
});
