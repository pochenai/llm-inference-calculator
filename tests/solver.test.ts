// Tests for the automatic parallel-layout solver.

import { describe, expect, it } from 'vitest';
import type { ModelSpec } from '../src/core/types.js';
import { solveParallelLayout } from '../src/core/solver.js';
import type { SolverInput } from '../src/core/solver.js';
import { model } from '../src/data/models/index.js';
import { gpu } from '../src/data/gpus/nvidia/index.js';

// Fixtures come straight from the bundled data catalog (src/data).
const llama70b = model('llama3_1_70b');
const qwen3Moe = model('qwen3_235b');
const h100 = gpu('h100_sxm');

function baseInput(over?: Partial<SolverInput>): SolverInput {
  return {
    model: llama70b,
    gpu: h100,
    gpusPerNode: 8,
    numGpus: 8,
    dp: 1,
    ep: 1,
    intraNodeBwGbps: 900,
    interNodeBwGbps: 50,
    workload: { batchSize: 8, inputLen: 2048, outputLen: 512 },
    weightQuant: 'fp16',
    kvQuant: 'fp16',
    flashAttention: true,
    headroom: 0.1,
    ...over,
  };
}

describe('solveParallelLayout', () => {
  it('picks the largest feasible TP for Llama 70B fp16 on 8xH100', () => {
    const r = solveParallelLayout(baseInput());
    expect(r.issues).toEqual([]);
    expect(r.chosen).toEqual({ tp: 8, pp: 1, ep: 1, dp: 1 });
    // Smaller-TP layouts (TP=4 PP=2, ...) fit too and are offered as options.
    expect(r.feasibleLayouts.length).toBeGreaterThanOrEqual(1);
    expect(r.feasibleLayouts[0]?.tp).toBe(8);
  });

  it('returns bestEffort (largest TP) when nothing fits at all', () => {
    // 400B fp16 = 800 GB weights > 8 x 72 GB usable, so no layout fits.
    const big: ModelSpec = { ...llama70b, paramsB: 400 };
    const r = solveParallelLayout(baseInput({ model: big, numGpus: 8 }));
    expect(r.chosen).toBeNull();
    expect(r.bestEffort).toEqual({ tp: 8, pp: 1, ep: 1, dp: 1 });
  });

  it('uses PP across nodes when TP hits the gpusPerNode cap', () => {
    // 16 GPUs, 8 per node. 400B fp16 needs >= 10 shards of 80 GB capacity,
    // so the solver must combine TP=8 with PP=2.
    const big: ModelSpec = { ...llama70b, paramsB: 400 };
    const r = solveParallelLayout(baseInput({ model: big, numGpus: 16 }));
    expect(r.chosen).toEqual({ tp: 8, pp: 2, ep: 1, dp: 1 });
  });

  it('sanitizes DP that does not divide the GPU count', () => {
    const r = solveParallelLayout(baseInput({ dp: 3 }));
    expect(r.dp).toBe(1);
    expect(r.issues.some((s) => s.includes('DP=3'))).toBe(true);
    expect(r.chosen).toEqual({ tp: 8, pp: 1, ep: 1, dp: 1 });
  });

  it('rejects EP on dense models and clamps EP to a divisor', () => {
    // Dense model: EP is forced to 1 with a note.
    const dense = solveParallelLayout(baseInput({ ep: 4 }));
    expect(dense.ep).toBe(1);
    expect(dense.issues.some((s) => s.includes('requires a MoE model'))).toBe(true);

    // MoE, 8 GPUs: EP=3 does not divide 8 -> clamp to the largest divisor <= 3.
    const moe = solveParallelLayout(baseInput({ model: qwen3Moe, ep: 3, numGpus: 8 }));
    expect(moe.ep).toBe(2);
    expect(moe.issues.some((s) => s.includes('EP=3'))).toBe(true);
  });

  it('keeps user EP for MoE when it divides and shards expert weights', () => {
    // Qwen3 235B fp16 = 470 GB total. On 8xH100 (72 GB usable each = 576 GB)
    // TP=8, EP=4 uses expert TP=2 and divides all weights by 8.
    const r = solveParallelLayout(
      baseInput({ model: qwen3Moe, ep: 4, weightQuant: 'fp16', kvQuant: 'fp16' }),
    );
    expect(r.ep).toBe(4);
    expect(r.chosen).not.toBeNull();
    expect(r.chosen!.tp * r.chosen!.pp * r.chosen!.dp).toBe(8);
  });

  it('keeps TP=8 when EP=8 shares the same 8 GPUs', () => {
    const r = solveParallelLayout(baseInput({ model: qwen3Moe, ep: 8 }));
    expect(r.issues).toEqual([]);
    expect(r.chosen).toEqual({ tp: 8, ep: 8, pp: 1, dp: 1 });
    expect(r.feasibleLayouts).toEqual([r.chosen]);
    const multi = solveParallelLayout(baseInput({ model: qwen3Moe, ep: 8, numGpus: 16 }));
    expect(multi.chosen).toEqual({ tp: 8, ep: 8, pp: 2, dp: 1 });
  });

  it('clamps EP to stage capacity and preserves valid non-power-of-two EP', () => {
    const clamped = solveParallelLayout(baseInput({ model: qwen3Moe, ep: 16, numGpus: 16 }));
    expect(clamped.ep).toBe(8);
    expect(clamped.issues.length).toBe(1);
    const hybrid = solveParallelLayout(baseInput({ model: qwen3Moe, ep: 3, numGpus: 24 }));
    expect(hybrid.ep).toBe(3);
    expect(hybrid.issues).toEqual([]);
    expect(hybrid.chosen).toEqual({ tp: 6, ep: 3, pp: 4, dp: 1 });
  });

  it('automatically allocates PP across nodes for hybrid EP/TP', () => {
    const singleNode = solveParallelLayout(baseInput({ model: qwen3Moe, ep: 2 }));
    expect(singleNode.chosen).toEqual({ tp: 8, pp: 1, ep: 2, dp: 1 });
    const multiNode = solveParallelLayout(baseInput({ model: qwen3Moe, ep: 2, numGpus: 32 }));
    expect(multiNode.chosen).toEqual({ tp: 8, pp: 4, ep: 2, dp: 1 });
    expect(multiNode.issues).toEqual([]);
  });

  it('retains a best-effort MoE layout when VRAM is insufficient', () => {
    const oversized: ModelSpec = { ...qwen3Moe, paramsB: 400 };
    const result = solveParallelLayout(baseInput({ model: oversized, ep: 8 }));
    expect(result.chosen).toBeNull();
    expect(result.bestEffort).toEqual({ tp: 8, pp: 1, ep: 8, dp: 1 });
    expect(result.issues).toEqual([]);
  });

  it('does not invent a memory advantage for TP=1 PP=8 on the reported Qwen/L4 workload', () => {
    const input = baseInput({ model: model('qwen3_6_35b_a3b'), gpu: gpu('l4'),
      workload: { batchSize: 1000, inputLen: 1024, outputLen: 1024 },
      weightQuant: 'bf16', kvQuant: 'bf16',
    });
    for (const ep of [1, 2]) {
      const result = solveParallelLayout({ ...input, ep });
      expect(result.chosen).toBeNull();
      expect(result.feasibleLayouts).toEqual([]);
      expect(result.issues).toEqual([]);
      const reducedBatch = solveParallelLayout({ ...input, ep, workload: { ...input.workload, batchSize: 950 } });
      expect(reducedBatch.chosen).toEqual({ tp: 8, ep, pp: 1, dp: 1 });
    }
  });

  it('respects DP partitioning when DP divides the GPU count', () => {
    // 8 GPUs with DP=2 => 4 GPUs per replica, TP capped at 4.
    const small: ModelSpec = { ...llama70b, paramsB: 7, layers: 32 };
    const r = solveParallelLayout(baseInput({ model: small, dp: 2 }));
    expect(r.dp).toBe(2);
    expect(r.chosen).toEqual({ tp: 4, pp: 1, ep: 1, dp: 2 });
  });

  it('reports infeasible with bestEffort for an oversized model on one GPU', () => {
    const r = solveParallelLayout(baseInput({ numGpus: 1 }));
    expect(r.chosen).toBeNull();
    expect(r.bestEffort).toEqual({ tp: 1, pp: 1, ep: 1, dp: 1 });
    expect(r.feasibleLayouts).toEqual([]);
  });

  it('produces layouts that pass validateLayout (product = N_gpu, TP <= gpusPerNode)', () => {
    const r = solveParallelLayout(baseInput({ model: qwen3Moe, ep: 2, numGpus: 16, dp: 2 }));
    for (const l of r.feasibleLayouts) {
      expect(l.tp * l.pp * l.dp).toBe(16);
      expect(l.tp).toBeLessThanOrEqual(8);
      expect(l.tp % l.ep).toBe(0);
    }
  });
});
