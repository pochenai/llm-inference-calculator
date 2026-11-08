import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { ALL_MODELS, MODEL_SIZE_TIER } from '../src/data/models';
import { QIANWEN_MODEL_ALIASES } from '../src/data/models/qianwen-aliases';

interface MarketEntry {
  marketModel: string;
  status: 'covered' | 'service_alias' | 'family_covered' | 'no_public_checkpoint_verified' | 'unsupported_workload';
  reason: string;
  modelIds?: string[];
}
const audit: { textServiceCount: number; records: MarketEntry[] } = JSON.parse(
  readFileSync(new URL('./fixtures/qianwen-market-coverage.json', import.meta.url), 'utf8'),
);

describe('Qianwen public model market coverage', () => {
  it('accounts for every captured text service with coverage or an explicit exclusion', () => {
    expect(audit.records).toHaveLength(audit.textServiceCount);
    expect(new Set(audit.records.map((r) => r.marketModel)).size).toBe(audit.textServiceCount);
    for (const entry of audit.records) {
      expect(entry.reason.length).toBeGreaterThan(0);
      if (['covered', 'service_alias', 'family_covered'].includes(entry.status)) {
        expect(entry.modelIds!.length).toBeGreaterThan(0);
        for (const id of entry.modelIds!) {
          expect(ALL_MODELS[id], `${entry.marketModel} → ${id}`).toBeDefined();
          expect(ALL_MODELS[id]!.hf).toMatch(/^https:\/\/huggingface\.co\/.+\/.+/);
          expect(MODEL_SIZE_TIER.has(id)).toBe(true);
        }
        if (entry.status !== 'family_covered') {
          expect(QIANWEN_MODEL_ALIASES[entry.marketModel]).toBe(entry.modelIds![0]);
        }
      } else {
        expect(entry.modelIds).toBeUndefined();
        expect(QIANWEN_MODEL_ALIASES[entry.marketModel]).toBeUndefined();
        expect(['no_public_checkpoint_verified', 'unsupported_workload']).toContain(entry.status);
      }
    }
  });

  it('distinguishes open checkpoints, hosted aliases and unverified API variants', () => {
    const find = (id: string) => audit.records.find((r) => r.marketModel === id)!;
    expect(find('qwen3.8-2.4t-a95b').modelIds).toEqual(['qwen38_max']);
    expect(find('qwen3.8-max').status).toBe('no_public_checkpoint_verified');
    expect(find('qwen3.8-flash').status).toBe('no_public_checkpoint_verified');
    expect(find('kimi/kimi-k3.1-pro-highspeed').modelIds).toEqual(['kimi_k3_1_pro']);
    expect(find('siliconflow/deepseek-v3.1-terminus').modelIds).toEqual(['deepseek_v3_1_terminus']);
    expect(find('MiniMax/MiniMax-M2.1').modelIds).toEqual(['minimax_m2_1']);
    expect(find('ZHIPU/GLM-5.3-FlashX').status).toBe('no_public_checkpoint_verified');
  });
});
