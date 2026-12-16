import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { model } from '../src/data/models';
import { gpu } from '../src/data/gpus/nvidia';
import { DEEPSEEK_V41_APPROXIMATION as approx } from '../src/data/models/approximations';
import type { ModelSpec, SystemSpec } from '../src/core/types';
import { attentionQuadFlops, buildKvGeometry, deriveConstants } from '../src/core/model';
import { evaluate } from '../src/core/metrics';
import { unwrap } from '../src/core/errors';
import { IDEAL } from '../src/core/calibration';
import { buildCommModel, ringAllreduceMs } from '../src/core/latency';
import { peakFlopsOf, resolveInterconnect } from '../src/core/hardware';

const sources = JSON.parse(readFileSync(new URL('./fixtures/deepseek-v41-configs.json', import.meta.url), 'utf8')) as Record<string, {
  revision: string;
  config: { num_hidden_layers: number; hidden_size: number; num_attention_heads: number; num_key_value_heads?: number; max_position_embeddings?: number;
    n_routed_experts?: number; num_experts_per_tok?: number; head_dim: number; index_head_dim: number; sliding_window: number; index_topk: number; index_n_heads: number;
    engram_layer_ids: number[]; engram_max_ngram_size: number; engram_n_heads: number; engram_head_dim: number;
    candidate_source_layer: number; candidate_topk_blocks: number; candidate_block_size: number;
    kv_source_layer_ids: number[]; index_source_layer_ids: number[]; compress_ratios: number[] };
}>;
const m = () => model('deepseek_v4_1_flash');
function withoutCed(): ModelSpec {
  const { ced, ...base } = m();
  return base;
}
function spec(over: Partial<SystemSpec> = {}): SystemSpec {
  return { model: m(), gpu: gpu('h100_sxm'), gpusPerNode: 8, interNodeBwGbps: 50,
    workload: { batchSize: 2, inputLen: 4096, outputLen: 1024 },
    layout: { tp: 8, ep: 8, pp: 1, dp: 1 }, weightQuant: 'bf16', kvQuant: 'fp4',
    flashAttention: true, headroom: 0.1, ...over };
}

describe('DeepSeek V4.1 static model', () => {
  it.each(Object.entries(sources))('%s cache groups match the pinned official configuration', (_, { config: c }) => {
    const p = approx.kvApproximation;
    expect(approx.ngramLookupParamsPerToken).toBe(c.engram_layer_ids.length * (c.engram_max_ngram_size - 1) * c.engram_n_heads * c.engram_head_dim);
    expect(p.mainDim).toBe(c.head_dim);
    expect(p.indexDim).toBe(c.index_head_dim);
    expect(p.windowSize).toBe(c.sliding_window);
    expect(p.selectedTokens).toBe(c.index_topk);
    expect(p.indexHeads).toBe(c.index_n_heads);
    expect(p.indexCandidateLimit).toBe(c.candidate_topk_blocks * c.candidate_block_size);
    expect(p.windowBytesPerToken).toBe(c.num_hidden_layers * (c.head_dim + c.head_dim / 32));
    for (const g of p.groups) {
      const within = (layer: number) => layer >= g.firstLayer && layer < g.firstLayer + g.layers;
      expect(g.owners).toBe(c.kv_source_layer_ids.filter(within).length);
      expect(c.compress_ratios.slice(g.firstLayer, g.firstLayer + g.layers).every(r => r === g.compression)).toBe(true);
      expect(g.indexers).toBe(c.index_source_layer_ids.filter(within).length);
      expect(g.limitedIndexers ?? 0).toBe(c.index_source_layer_ids.filter(layer => within(layer) && layer > c.candidate_source_layer).length);
      expect(c.compress_ratios.slice(g.firstLayer, g.firstLayer + g.layers).every(r => r > 0)).toBe(true);
    }
    for (const id of ['deepseek_v4_1_flash_1017', 'deepseek_v4_1_flash_1214']) {
      expect(model(id).kvApproximation).toEqual(m().kvApproximation);
      expect(model(id).ngramParamsB).toBe(m().ngramParamsB);
    }
  });

  it('maps the 1214 checkpoint to the matching public architecture', () => {
    const c = sources['deepseek-ai/DeepSeek-V4.1-Flash-1214']!.config;
    const latest = model('deepseek_v4_1_flash_1214');
    expect(latest.hf).toBe('https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214');
    expect(latest.layers).toBe(c.num_hidden_layers);
    expect(latest.hiddenSize).toBe(c.hidden_size);
    expect(latest.qHeads).toBe(c.num_attention_heads);
    expect(latest.kvHeads).toBe(c.num_key_value_heads);
    expect(latest.headDim).toBe(c.head_dim);
    expect(latest.maxCtx).toBe(c.max_position_embeddings);
    expect(latest.moe!.experts).toBe(c.n_routed_experts);
    expect(latest.moe!.expertsPerToken).toBe(c.num_experts_per_tok);
    expect(latest.paramsB).toBe(552);
    expect(latest.moe!.activeParamsB).toBe(16);
  });

  it('deduplicates capacity without deduplicating consumer reads', () => {
    const shared = buildKvGeometry(m(), 2);
    const independent: ModelSpec = { ...m(), kvApproximation: { ...approx.kvApproximation,
      groups: approx.kvApproximation.groups.map(g => ({ ...g, owners: g.layers, indexers: g.layers })) } };
    const unshared = buildKvGeometry(independent, 2);
    const s = 4096;
    expect(shared.bytesPerToken).toBe(2.5 * (512 + 128) * 2);
    expect(shared.totalBytes(s)).toBe(shared.bytesPerToken * s + 21120 * 128);
    expect(shared.readBytes(s)).toBe(38 * 512 * 512 * 2 + 6.5 * 128 * 2 * s + 21120 * 128);
    expect(unshared.totalBytes(s)).toBeGreaterThan(shared.totalBytes(s));
    expect(shared.totalBytes(0)).toBe(0);
    expect(shared.readBytes(0)).toBe(0);
    expect(() => shared.totalBytes(-1)).toThrow();
  });

  it('counts FP4 scales in capacity and every consumer read', () => {
    const kv = buildKvGeometry(m(), 0.5);
    expect(kv.bytesPerToken).toBe(2.5 * (288 + 68));
    expect(kv.readBytes(4096)).toBe(38 * 288 * 512 + 6.5 * 68 * 4096 + 21120 * 128);
    const { fp4ScaleBlocks, ...withoutScales } = approx.kvApproximation;
    const payload = { ...m(), kvApproximation: withoutScales };
    expect(kv.bytesPerToken - buildKvGeometry(payload, 0.5).bytesPerToken).toBe(2.5 * (32 + 4));
    expect(buildKvGeometry(m(), 1).bytesPerToken).toBe(2.5 * 640);
    expect(() => buildKvGeometry({ ...m(), kvApproximation: { ...approx.kvApproximation,
      fp4ScaleBlocks: { main: 0, index: 32 } } }, 0.5)).toThrow();
  });

  it('reproduces 890 bytes/token and changes growing caches without changing windows', () => {
    const compressed = buildKvGeometry(m(), 0.5);
    const noCompression = buildKvGeometry({ ...m(), kvApproximation: { ...approx.kvApproximation,
      groups: approx.kvApproximation.groups.map(g => ({ ...g, compression: 1 })) } }, 0.5);
    expect(compressed.bytesPerToken).toBe(890);
    expect(noCompression.bytesPerToken).toBe(1424);
    expect(compressed.totalBytes(4096)).toBe(890 * 4096 + 2703360);
    expect(compressed.totalBytes(8192) - compressed.totalBytes(4096)).toBe(890 * 4096);
    expect(compressed.totalBytes(1)).toBe(890 + 21120);
    expect(compressed.totalBytes(4096) - compressed.bytesPerToken * 4096)
      .toBe(noCompression.totalBytes(4096) - noCompression.bytesPerToken * 4096);
    for (const compression of [0, -1, NaN, 1.5]) {
      expect(() => buildKvGeometry({ ...m(), kvApproximation: { ...approx.kvApproximation,
        groups: approx.kvApproximation.groups.map(g => ({ ...g, compression })) } }, 0.5)).toThrow();
    }
  });

  it('bounds main reads and FLOPs while retaining the whole history and index scan', () => {
    const kv = buildKvGeometry(withoutCed(), 0.5);
    const { selectedTokens, ...withoutSelection } = approx.kvApproximation;
    const dense: ModelSpec = { ...withoutCed(), kvApproximation: withoutSelection };
    const full = buildKvGeometry(dense, 0.5);
    expect(full.totalBytes(8192)).toBe(kv.totalBytes(8192));
    expect(full.readBytes(8192)).toBeGreaterThan(kv.readBytes(8192));
    expect(kv.readBytes(8192) - kv.readBytes(4096)).toBe(6.5 * 68 * 4096);
    expect(kv.readBytes(512)).toBe(18 * 288 * 256 + 20 * 288 * 512 + 6.5 * 68 * 512 + 21120 * 128);
    for (const n of [0, 1, 512, 4096]) {
      const main = n * (18 * Math.min(n / 2, 512) + 20 * Math.min(n, 512));
      const window = 40 * n * Math.min(n, 128);
      const index = 2 * 32 * 128 * 6.5 * n * n;
      expect(attentionQuadFlops(withoutCed(), kv, n)).toBe(4 * 64 * 512 * (main + window) + index);
    }
    expect(unwrap(evaluate(spec({ model: withoutCed() }))).prefill.flops).toBe(2 * (4096 * 32e9 + attentionQuadFlops(withoutCed(), kv, 4096)));
    for (const selectedTokens of [0, NaN, -1, 1.5]) {
      expect(() => buildKvGeometry({ ...withoutCed(), kvApproximation: { ...approx.kvApproximation, selectedTokens } }, 0.5)).toThrow();
    }
  });

  it('caps later index scans at 16384 candidates without changing stored capacity', () => {
    const kv = buildKvGeometry(withoutCed(), 0.5);
    const flat: ModelSpec = { ...withoutCed(), kvApproximation: { ...approx.kvApproximation,
      groups: approx.kvApproximation.groups.map(({ limitedIndexers, ...g }) => g) } };
    const full = buildKvGeometry(flat, 0.5);
    for (const n of [0, 8192, 16384, 32768, 1048576]) {
      expect(kv.totalBytes(n)).toBe(full.totalBytes(n));
      const savedPositions = 4 * Math.max(0, n - 16384);
      expect(full.readBytes(n) - kv.readBytes(n)).toBe(savedPositions * 68);
      expect(attentionQuadFlops(flat, full, n) - attentionQuadFlops(withoutCed(), kv, n))
        .toBe(2 * 32 * 128 * n * savedPositions);
    }
    const slope = kv.readBytes(1048576) - kv.readBytes(1048575);
    expect(slope).toBe(2.5 * 68); // three half-length encoder scans + first full decoder scan
    for (const limitedIndexers of [-1, 5, 1.5]) {
      expect(() => buildKvGeometry({ ...withoutCed(), kvApproximation: { ...approx.kvApproximation,
        groups: [{ firstLayer: 20, layers: 20, owners: 1, indexers: 5, limitedIndexers }] } }, 0.5)).toThrow();
    }
    expect(() => buildKvGeometry({ ...withoutCed(), kvApproximation: { ...approx.kvApproximation, indexCandidateLimit: 0 } }, 0.5)).toThrow();
  });

  it('runs full-prompt encoder work plus bounded decoder replay, with unchanged decode and residency', () => {
    for (const n of [1, 64, 128, 1024, 4096, 131072]) {
      const s = spec({ workload: { batchSize: 2, inputLen: n, outputLen: 128 } });
      const r = unwrap(evaluate(s));
      const full = unwrap(evaluate({ ...s, model: withoutCed() }));
      const replay = Math.min(n, 128);
      const main = 18 * n * Math.min(n / 2, 512) + 20 * replay * Math.min(n, 512);
      const window = 20 * n * Math.min(n, 128) + 20 * replay * replay;
      const index = 2 * 32 * 128 * (1.5 * n * n + replay * (n + 4 * Math.min(n, 16384)));
      const attention = 4 * 64 * 512 * (main + window) + index;
      expect(r.prefill.flops).toBe(2 * (16e9 * (n + replay) + attention));
      expect(r.memory.weightsBytes).toBe(full.memory.weightsBytes);
      expect(r.memory.kvBytes).toBe(full.memory.kvBytes);
      expect(r.decode).toEqual(full.decode);
      if (n <= 128) expect(r.prefill).toEqual(full.prefill);
      else expect(r.prefill.flops).toBeLessThan(full.prefill.flops);
      const comm = buildCommModel(resolveInterconnect(s.gpu, s.interNodeBwGbps), IDEAL);
      const collective = (tokens: number) => ringAllreduceMs(2 * tokens * 5120 * 2, 8, comm);
      expect(r.prefill.tCommMs).toBe(2 * (20 * collective(n) + 20 * collective(replay)));
    }
  });

  it('uses the busiest CED pipeline stage rather than assuming balanced PP compute', () => {
    const s = spec();
    const n = s.workload.inputLen;
    const kv = buildKvGeometry(s.model, 0.5);
    const encoder = 2 * (16e9 * n + attentionQuadFlops(s.model, kv, n, [0, 20]));
    const decoder = 2 * (16e9 * 128 + attentionQuadFlops(s.model, kv, n, [20, 40]));
    const full = unwrap(evaluate(s));
    expect(encoder + decoder).toBe(full.prefill.flops);
    const pp = unwrap(evaluate({ ...s, layout: { tp: 4, ep: 4, pp: 2, dp: 1 } }));
    expect(pp.prefill.flops).toBe(full.prefill.flops);
    expect(pp.prefill.tComputeMs).toBe(Math.max(encoder, decoder) / (4 * peakFlopsOf(s.gpu, 'bf16')) * 1e3);
    expect(pp.prefill.tComputeMs).toBeGreaterThan(full.prefill.tComputeMs);
    for (const stages of [1, 2, 4, 8]) {
      const stagesAttention = Array.from({ length: stages }, (_, i) => attentionQuadFlops(s.model, kv, n,
        [Math.ceil(i * 40 / stages), Math.ceil((i + 1) * 40 / stages)])).reduce((sum, x) => sum + x, 0);
      expect(stagesAttention / attentionQuadFlops(s.model, kv, n)).toBeCloseTo(1, 12);
    }
  });

  it('rejects invalid CED phase metadata and groups crossing the phase boundary', () => {
    for (const ced of [
      { ...approx.ced, encoderLayers: 0 }, { ...approx.ced, encoderLayers: 40 },
      { ...approx.ced, replayTokens: 0 }, { ...approx.ced, replayTokens: NaN },
      { ...approx.ced, encoderActiveParamsB: 16 }, { ...approx.ced, encoderActiveParamsB: -1 },
      { ...approx.ced, encoderLayers: 21 },
    ]) {
      const r = evaluate(spec({ model: { ...m(), ced } }));
      expect(r.ok).toBe(false);
      if (!r.ok) expect(r.error.code).toBe('invalid-model-approximation');
    }
  });

  it('keeps Engram resident while charging only row lookups to decode bandwidth', () => {
    const s = spec();
    const current = unwrap(evaluate(s));
    const { ngramLookupParamsPerToken, ...denseRead } = s.model;
    const legacy = unwrap(evaluate({ ...s, model: denseRead }));
    expect(current.memory.weightsBytes).toBe(748e9 * 2 / 8);
    expect(current.memory.weightsBytes).toBe(legacy.memory.weightsBytes);
    expect(legacy.decode.weightsReadBytes - current.decode.weightsReadBytes)
      .toBeCloseTo((196e9 - 2 * 12288) * 2 / 8, -3);
    const cap = unwrap(evaluate({ ...s, model: { ...s.model, ngramLookupParamsPerToken: 196e9 } }));
    expect(cap.decode.weightsReadBytes).toBe(legacy.decode.weightsReadBytes);
    for (const patch of [{ ngramLookupParamsPerToken: 0 }, { ngramLookupParamsPerToken: NaN },
      { ngramLookupParamsPerToken: -1 }, { ngramParamsB: 0 }]) {
      const result = evaluate({ ...s, model: { ...s.model, ...patch } });
      expect(result.ok).toBe(false);
      if (!result.ok) expect(result.error.code).toBe('invalid-model-approximation');
    }
  });

  it('replicates latent caches across TP and EP and conservatively places PP copies', () => {
    const kv = buildKvGeometry(m(), 2);
    for (const tp of [1, 2, 4, 8]) for (const ep of [1, tp]) {
      expect(kv.bytesPerGpu(4096, { tp, ep, pp: 1, dp: 1 })).toBe(kv.totalBytes(4096));
      expect(kv.readBytesPerGpu(4096, { tp, ep, pp: 1, dp: 1 })).toBe(kv.readBytes(4096));
    }
    expect(kv.bytesPerGpu(4096, { tp: 4, ep: 2, pp: 2, dp: 1 }))
      .toBe(kv.bytesPerToken * 4096 + 21120 * 128 / 2);
    const ep1 = unwrap(evaluate(spec({ layout: { tp: 8, ep: 1, pp: 1, dp: 1 } })));
    const ep8 = unwrap(evaluate(spec()));
    expect(ep1.memory.kvBytes).toBe(ep8.memory.kvBytes);
    expect(ep1.decode.kvReadBytes).toBe(ep8.decode.kvReadBytes);
    expect(ep1.memory.weightsBytes).toBeCloseTo(ep8.memory.weightsBytes, -3);
  });

  it('propagates capacity through DP, PD transfer, batch limits and feasibility', () => {
    const s = spec({ gpu: { ...gpu('h100_sxm'), vramGb: 256 } });
    const kv = deriveConstants(s.model, s.weightQuant, s.kvQuant).kv;
    const r = unwrap(evaluate(s));
    const avg = s.workload.inputLen + s.workload.outputLen / 2;
    expect(r.memory.kvBytes).toBe(kv.totalBytes(avg) * 2);
    expect(r.decode.kvReadBytes).toBe(kv.readBytes(avg + 0.5) * 2);
    const dp = unwrap(evaluate({ ...s, layout: { tp: 8, ep: 8, pp: 1, dp: 2 } }));
    expect(dp.memory.kvBytes).toBe(r.memory.kvBytes / 2);
    const pd = unwrap(evaluate({ ...s, disagg: { prefillGpus: 8, decodeGpus: 8,
      prefillLayout: s.layout, decodeLayout: s.layout, kvTransferOverlap: 0 } }));
    expect(pd.memoryPrefillPool!.kvBytes).toBe(kv.totalBytes(s.workload.inputLen) * 2);
    expect(pd.kvTransferExposedMs).toBe(kv.totalBytes(s.workload.inputLen) * 2 / 50e9 * 1e3);
    const memory = r.memory;
    const budget = memory.capacityBytes - memory.weightsBytes - memory.overheadBytes;
    const activation = memory.activationBytes / s.workload.batchSize;
    expect(memory.bMax).toBe(Math.floor(budget / (kv.totalBytes(avg) + activation)));
    expect(memory.bMaxFullLen).toBe(Math.floor(budget / (kv.totalBytes(5120) + activation)));
    expect(unwrap(evaluate({ ...s, workload: { ...s.workload, batchSize: memory.bMax } })).feasible).toBe(true);
    expect(unwrap(evaluate({ ...s, workload: { ...s.workload, batchSize: memory.bMax + 1 } })).feasible).toBe(false);
  });

  it('rejects malformed metadata instead of producing plausible NaN results', () => {
    for (const bad of [NaN, Infinity, -1, 0]) {
      const r = evaluate(spec({ model: { ...m(), kvApproximation: { ...approx.kvApproximation, mainDim: bad } } }));
      expect(r.ok).toBe(false);
      if (!r.ok) expect(r.error.code).toBe('invalid-model-approximation');
    }
    const bad = { ...approx.kvApproximation, groups: [{ firstLayer: 20, layers: 21, owners: 1, indexers: 5 }] };
    expect(() => buildKvGeometry({ ...m(), kvApproximation: bad }, 2)).toThrow();
  });
});
