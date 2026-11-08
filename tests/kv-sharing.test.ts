import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { ModelSpec } from '../src/core/types';
import { attentionQuadFlops, buildKvGeometry, deriveConstants } from '../src/core/model';
import { evaluate } from '../src/core/metrics';
import { unwrap } from '../src/core/errors';
import { model } from '../src/data/models';
import { gpu } from '../src/data/gpus/nvidia';

function sharedModel(over: Partial<ModelSpec> = {}): ModelSpec {
  return { id: 'shared-test', name: 'shared-test', type: 'dense', paramsB: 1,
    layers: 4, hiddenSize: 8, kvHeads: 2, headDim: 4, qHeads: 2, maxCtx: 4096,
    kvSharing: { sourceLayers: [0, 0, 2, 2], layerTypes: ['global', 'global', 'global', 'global'] },
    ...over };
}
const layout = { tp: 2, ep: 1, pp: 1, dp: 1 };

describe('shared KV capacity versus reads', () => {
  it('deduplicates owners without removing attention reads or FLOPs', () => {
    const shared = sharedModel();
    const ordinary = { ...shared };
    delete ordinary.kvSharing;
    const kv = buildKvGeometry(shared, 2);
    const original = buildKvGeometry(ordinary, 2);
    // Each layer's K+V position: 2 sides * 2 bytes * 2 heads * 4 dims = 32 bytes.
    expect(kv.totalBytes(10)).toBe(2 * 32 * 10);
    expect(kv.bytesPerToken).toBe(2 * 32);
    expect(kv.readBytes(10)).toBe(4 * 32 * 10);
    expect(kv.bytesPerGpu(10, layout)).toBe(320);
    expect(kv.readBytesPerGpu(10, layout)).toBe(640);
    expect(kv.readBytes(10)).toBe(original.totalBytes(10));
    expect(attentionQuadFlops(shared, kv, 10)).toBe(attentionQuadFlops(ordinary, original, 10));
    expect(kv.totalBytes(0)).toBe(0);
    expect(() => kv.readBytesPerGpu(-1, layout)).toThrow(/negative/i);
    expect(() => kv.totalBytes(-1)).toThrow(/negative/i);
  });

  it('copies shared caches across PP stages and uses the busiest stage', () => {
    const across = buildKvGeometry(sharedModel({ kvSharing: {
      sourceLayers: [0, 0, 0, 0], layerTypes: ['global', 'global', 'global', 'global'],
    } }), 2);
    const pp = { ...layout, pp: 2 };
    expect(across.totalBytes(10)).toBe(320);
    expect(across.bytesPerGpu(10, pp)).toBe(160); // one local owner copy per stage, /TP only
    expect(across.readBytesPerGpu(10, pp)).toBe(320); // two reads per stage
    const uneven = buildKvGeometry(sharedModel({ kvSharing: {
      sourceLayers: [0, 1, 2, 2], layerTypes: ['global', 'global', 'global', 'global'],
    } }), 2);
    expect(uneven.bytesPerGpu(10, pp)).toBe(320); // stage 0 has two unique owners
  });

  it('honors replicated latent caches and finite KV-head sharding', () => {
    const kv = buildKvGeometry(sharedModel(), 2);
    expect(kv.bytesPerGpu(10, { ...layout, tp: 8 })).toBe(320); // two KV heads, not eight shards
    const replicated = buildKvGeometry(sharedModel({ kvSharing: {
      ...sharedModel().kvSharing!, tpReplicated: true,
    } }), 2);
    expect(replicated.bytesPerGpu(10, { ...layout, tp: 8 })).toBe(640);
    expect(replicated.readBytesPerGpu(10, { ...layout, tp: 8 })).toBe(1280);
  });

  it('retains local window caps and independent global shapes', () => {
    const kv = buildKvGeometry(sharedModel({ localLayers: 2, slidingWindow: 8,
      globalHeadDim: 8, kvSharing: {
        sourceLayers: [0, 1, 0, 1], layerTypes: ['local', 'global', 'local', 'global'],
      } }), 2);
    expect(kv.totalBytes(16)).toBe(32 * 8 + 64 * 16);
    expect(kv.readBytes(16)).toBe(2 * (32 * 8 + 64 * 16));
  });

  it('propagates capacity and reads independently through OOM, batch limits, PD and draft memory', () => {
    const shared = sharedModel();
    const independent = sharedModel({ kvSharing: {
      sourceLayers: [0, 1, 2, 3], layerTypes: ['global', 'global', 'global', 'global'],
    } });
    const spec = { model: shared, gpu: gpu('h100_sxm'), gpusPerNode: 8, interNodeBwGbps: 50,
      workload: { batchSize: 4, inputLen: 1024, outputLen: 1024 }, layout,
      weightQuant: 'bf16' as const, kvQuant: 'bf16' as const, flashAttention: true, headroom: 0.1 };
    const result = unwrap(evaluate(spec));
    const baseline = unwrap(evaluate({ ...spec, model: independent }));
    expect(result.memory.kvBytes).toBe(baseline.memory.kvBytes / 2);
    expect(result.decode.kvReadBytes).toBe(baseline.decode.kvReadBytes);
    expect(result.memory.bMax).toBeGreaterThan(baseline.memory.bMax);
    expect(result.memory.bMaxFullLen).toBeGreaterThan(baseline.memory.bMaxFullLen);
    const capacity = (baseline.memory.totalBytes + result.memory.totalBytes) / 2;
    const constrainedGpu = { ...spec.gpu, vramGb: capacity / 0.9 / 1e9 };
    expect(unwrap(evaluate({ ...spec, gpu: constrainedGpu })).feasible).toBe(true);
    expect(unwrap(evaluate({ ...spec, gpu: constrainedGpu, model: independent })).feasible).toBe(false);
    const pd = unwrap(evaluate({ ...spec, disagg: { prefillGpus: 2, decodeGpus: 2,
      prefillLayout: layout, decodeLayout: layout, kvTransferOverlap: 0 } }));
    const logicalKv = deriveConstants(shared, 'bf16', 'bf16').kv;
    expect(pd.memoryPrefillPool!.kvBytes).toBe(logicalKv.bytesPerGpu(1024, layout) * 4);
    expect(pd.kvTransferExposedMs).toBe(logicalKv.totalBytes(1024) * 4 / 50e9 * 1e3);
    const draft = unwrap(evaluate({ ...spec, speculative: {
      draftModel: shared, draftTp: 2, gamma: 5, acceptanceRate: 0.7,
    } }));
    expect(draft.memory.draftKvBytes).toBe(result.memory.kvBytes);
    const invalid = evaluate({ ...spec, layout: { ...layout, pp: 0 } });
    expect(invalid.ok).toBe(false);
    if (!invalid.ok) expect(invalid.error.code).toBe('invalid-layout');
  });

  it('rejects malformed mappings at the model boundary', () => {
    for (const sources of [[0], [0, -1, 2, 3], [0, 2, 2, 3], [0, 0, 1, 3], [0, 0.5, 2, 3], [0, NaN, 2, 3]]) {
      expect(() => buildKvGeometry(sharedModel({ kvSharing: {
        sourceLayers: sources, layerTypes: ['global', 'global', 'global', 'global'],
      } }), 2)).toThrow(/layer|sourceLayers/i);
    }
    expect(() => buildKvGeometry(sharedModel({ localLayers: 2, slidingWindow: 8, kvSharing: {
      sourceLayers: [0, 0, 2, 3], layerTypes: ['local', 'global', 'local', 'global'],
    } }), 2)).toThrow(/different attention type/);
    expect(() => buildKvGeometry(sharedModel({ kvSharing: {
      ...sharedModel().kvSharing!, tpReplicated: 'yes' as unknown as boolean,
    } }), 2)).toThrow(/boolean/);
    const rejected = evaluate({ model: sharedModel({ kvSharing: {
      sourceLayers: [0], layerTypes: ['global'],
    } }), gpu: gpu('h100_sxm'), gpusPerNode: 8, interNodeBwGbps: 50,
      workload: { batchSize: 1, inputLen: 16, outputLen: 16 }, layout,
      weightQuant: 'bf16', kvQuant: 'bf16', flashAttention: true, headroom: 0.1 });
    expect(rejected.ok).toBe(false);
    if (!rejected.ok) expect(rejected.error.code).toBe('invalid-kv-sharing');
    const mutable = sharedModel();
    const kv = buildKvGeometry(mutable, 2);
    mutable.kvSharing!.sourceLayers[1] = 1;
    expect(kv.totalBytes(10)).toBe(640);
  });
});

const sources: Record<string, { config: {
  num_hidden_layers: number; num_kv_shared_layers?: number; kv_source_layers?: number[]; layer_types: string[];
} }> = JSON.parse(readFileSync(new URL('./fixtures/kv-sharing-configs.json', import.meta.url), 'utf8'));

describe('published shared-KV architectures', () => {
  it.each(Object.entries(sources))('%s matches official owner selection', (id, { config: c }) => {
    const m = model(id);
    const firstShared = c.num_hidden_layers - (c.num_kv_shared_layers ?? 0);
    const last = new Map<string, number>();
    const expected = c.kv_source_layers ?? c.layer_types.map((type, layer) => {
      if (layer < firstShared) last.set(type, layer);
      return last.get(type)!;
    });
    expect(m.kvSharing!.sourceLayers).toEqual(expected);
    expect(m.kvSharing!.layerTypes).toEqual(c.layer_types.map((t) => t === 'sliding_attention' ? 'local' : 'global'));
    const kv = buildKvGeometry(m, 2);
    expect(kv.totalBytes(4096)).toBeLessThan(kv.readBytes(4096));
  });

  it('keeps Mistral MLA reads replicated while removing nine duplicate cache banks', () => {
    const kv = buildKvGeometry(model('mistral_large_4'), 2);
    expect(kv.totalBytes(1024)).toBe(63 * 576 * 2 * 1024);
    expect(kv.readBytesPerGpu(1024, { ...layout, tp: 8 })).toBe(72 * 576 * 2 * 1024);
    expect(kv.bytesPerGpu(1024, { ...layout, tp: 8, pp: 2 })).toBe(36 * 576 * 2 * 1024);
  });
});
