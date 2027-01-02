import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { ALL_MODELS, MODEL_SIZE_TIER, model } from '../src/data/models';
import { deriveConstants } from '../src/core/model';
import { evaluate } from '../src/core/metrics';
import { gpu } from '../src/data/gpus/nvidia';

// Pinned official config snapshots; tests run offline, without model weights.
type ConfigSources = Record<string, { repo: string; revision: string; repositoryCreatedAt: string; checkpointParameters?: number; config: Record<string, unknown> }>;
const recentSources: ConfigSources = JSON.parse(readFileSync(new URL('./fixtures/recent-model-configs.json', import.meta.url), 'utf8'));
const marketSources: ConfigSources = JSON.parse(readFileSync(new URL('./fixtures/qianwen-market-configs.json', import.meta.url), 'utf8'));
const sources = { ...recentSources, ...marketSources };

describe('verified model catalog', () => {
  it.each(Object.entries(sources))('%s matches its official config and evaluates', (id, source) => {
    const m = model(id);
    const c = source.config;
    if (id in recentSources) expect(recentSources[id]!.repositoryCreatedAt >= '2026-05-01').toBe(true);
    expect(source.repositoryCreatedAt < '2026-11-09').toBe(true);
    expect(source.revision).toMatch(/^[a-f0-9]{40}$/);
    expect(m.hf).toBe(`https://huggingface.co/${source.repo}`);
    expect(m.layers).toBe(c.num_hidden_layers ?? (c.num_layers ? Number(c.num_layers) * 2 : (c.layers_block_type as string[]).length));
    expect(m.hiddenSize).toBe(c.hidden_size);
    expect(m.qHeads).toBe(c.num_attention_heads);
    expect(m.kvHeads).toBe(c.num_key_value_heads ?? c.num_attention_groups ?? c.num_attention_heads);
    expect(m.headDim).toBe(c.qk_head_dim || c.head_dim || (c.qk_nope_head_dim ? Number(c.qk_nope_head_dim) + Number(c.qk_rope_head_dim) : Number(c.hidden_size) / Number(c.num_attention_heads)));
    expect(m.maxCtx).toBe(id === 'lfm2_5_230m' ? 32768 : c.max_position_embeddings);
    if (m.moe) {
      expect(m.moe.experts).toBe(Number(c.n_routed_experts ?? c.num_experts ?? c.num_local_experts ?? c.moe_num_experts) + Number(c.zero_expert_num ?? 0));
      expect(m.moe.expertsPerToken).toBe(c.num_experts_per_tok ?? c.num_experts_per_token ?? c.moe_top_k ?? c.moe_topk ?? (c.block_configs as { num_experts_per_tok?: number }[]).find((b) => b.num_experts_per_tok)?.num_experts_per_tok);
    }
    const types = (c.layer_types ?? []) as string[];
    if (types.some((t) => ['linear_attention', 'conv', 'mlp'].includes(t))) {
      expect(m.linearAttentionLayers).toBe(types.slice(0, m.layers).filter((t) => ['linear_attention', 'conv', 'mlp'].includes(t)).length);
    } else if (c.linear_attn_config) {
      expect(m.linearAttentionLayers).toBe((c.linear_attn_config as { kda_layers: number[] }).kda_layers.length);
    }
    if (c.layer_group_size) {
      expect(m.linearAttentionLayers).toBe(m.layers - m.layers / Number(c.layer_group_size));
    }
    if (c.gqa_layers) expect(m.linearAttentionLayers).toBe(m.layers - (c.gqa_layers as number[]).length);
    if (c.layers_block_type) {
      const blocks = c.layers_block_type as string[];
      expect(m.linearAttentionLayers).toBe(blocks.filter((t) => t === 'moe').length);
      expect(m.mambaRatio).toBe(blocks.filter((t) => t === 'mamba').length / m.layers);
    }
    if (types.includes('sliding_attention')) {
      expect(m.localLayers).toBe(types.slice(0, m.layers).filter((t) => t === 'sliding_attention').length);
    } else if (c.hybrid_layer_pattern) {
      expect(m.localLayers).toBe((c.hybrid_layer_pattern as number[]).filter((v) => v === 1).length);
    }
    const derived = deriveConstants(m, 'bf16', 'bf16');
    if (source.checkpointParameters) expect(derived.wBytesTotal).toBeCloseTo(source.checkpointParameters * 2, -1);
    if (c.kv_lora_rank) {
      const growingLayers = m.layers - (m.linearAttentionLayers ?? 0);
      expect(derived.kv.readBytes(1024)).toBe(
        growingLayers * (Number(c.kv_lora_rank) + Number(c.qk_rope_head_dim)) * 2 * 1024,
      );
    }
    expect(evaluate({ model: m, gpu: gpu('h100_sxm'), gpusPerNode: 8, interNodeBwGbps: 50,
      workload: { batchSize: 1, inputLen: 1024, outputLen: 128 },
      weightQuant: 'bf16', kvQuant: 'bf16', flashAttention: true, headroom: 0.1,
      layout: { tp: 8, ep: 1, pp: 1, dp: 1 },
    }).ok).toBe(true);
    const expectedTier = m.paramsB <= 6 ? '6B' : m.paramsB <= 24 ? '24B' : m.paramsB <= 32 ? '32B' : m.paramsB <= 128 ? '128B' : m.paramsB <= 500 ? '500B' : '5000B';
    expect(MODEL_SIZE_TIER.get(id)).toBe(expectedTier);
    expect(ALL_MODELS[id]).toBe(m);
  });

  it('keeps mainstream recent families discoverable in the exported catalog', () => {
    for (const id of ['deepseek_v4_1_flash', 'deepseek_v4_1_flash_1214', 'qwen38_flash_next', 'kimi_k3_1_pro', 'glm5_3_flash', 'glm5_4',
      'minimax_m3_1_flash', 'mistral_large_4', 'mistral_5_nano', 'mistral_5_flash', 'step_5_preview', 'mimo_v2_6_flash_rl',
      'qwen4_35b_a3b', 'minicpm5_15b_a2_5b', 'longcat2_5', 'amazon_ergo',
      'inkling', 'inkling_small', 'inkling2_small', 'inkling2_mini',
      'inkling2_mini_base', 'tml_d24_varloop_research',
      'nemotron_3_5_super_vl', 'nemotron_3_5_bolt', 'nemotron_cascade_3_30b', 'nemotron_dory_2_4b',
      'muse_glimmer_1_5_30b', 'hydra_1_flash', 'gemma4_12b', 'lfm3_1_7b',
      'minicpm5_2b', 'ling3_1_flash', 'ling3_3_flash', 'granite4_2_30b', 'hy3', 'hy4', 'hy4_flash', 'hy4_1_flash',
      'ernie5_5_flash', 'longcat2', 'beam_1_501b', 'nex_n2_5_mini', 'nanbeige4_3_33b', 'k_exaone2_750b',
      'command_a_plus', 'solar_open2', 'river_1_base']) {
      expect(ALL_MODELS[id], id).toBeDefined();
      expect(MODEL_SIZE_TIER.has(id), id).toBe(true);
    }
  });

  it('evaluates December 2026 additions with expected tier, KV, and Engram accounting', () => {
    const dec2026Ids = [
      'glm5_4', 'hy4', 'hy4_flash', 'hy4_1_flash', 'mistral_5_nano', 'mistral_5_flash',
      'muse_glimmer_1_5_30b', 'nemotron_cascade_3_30b', 'nemotron_dory_2_4b',
      'ling3_3_flash', 'hydra_1_flash', 'river_1_base',
    ];
    for (const id of dec2026Ids) {
      const m = model(id);
      const expectedTier = m.paramsB <= 6 ? '6B' : m.paramsB <= 24 ? '24B' : m.paramsB <= 32 ? '32B' : m.paramsB <= 128 ? '128B' : m.paramsB <= 500 ? '500B' : '5000B';
      expect(MODEL_SIZE_TIER.get(id), id).toBe(expectedTier);
      expect(evaluate({
        model: m, gpu: gpu('h100_sxm'), gpusPerNode: 8, interNodeBwGbps: 50,
        workload: { batchSize: 1, inputLen: 1024, outputLen: 128 },
        weightQuant: 'bf16', kvQuant: 'bf16', flashAttention: true, headroom: 0.1,
        layout: { tp: 8, ep: 1, pp: 1, dp: 1 },
      }).ok, id).toBe(true);
    }

    // GLM-5.4: 78 physical layers (26 + 28x2 + 24 = 106 executed), cross-loop MLA KV reuse + 28x128 local SWA
    const glm54 = deriveConstants(model('glm5_4'), 'bf16', 'bf16');
    expect(glm54.effectiveLayers).toBe(106);
    expect(glm54.kv.totalBytes(1024)).toBe(78 * 576 * 2 * 1024 + 28 * 576 * 2 * 128);
    expect(glm54.kv.readBytes(1024)).toBe(106 * 576 * 2 * 1024 + 28 * 576 * 2 * 128);
    expect(glm54.wBytesTotal).toBe(754e9 * 2);

    // Hy4.1-flash: 156B backbone + 64B resident Engram with 6144-element row lookups, 12 global + 30 SWA-512 MLA layers
    const hy41 = deriveConstants(model('hy4_1_flash'), 'bf16', 'bf16');
    expect(hy41.wBytesTotal).toBe(220e9 * 2);
    expect(hy41.kv.globalLayers).toBe(12);
    expect(hy41.kv.localLayers).toBe(30);
    expect(hy41.kv.totalBytes(1024)).toBe((12 * 1024 + 30 * 512) * 576 * 2);
    expect(model('hy4_1_flash').ngramLookupParamsPerToken).toBe(6144);

    // Mistral 5 Nano & Flash: 8 / 12 sparse MQA global layers (1 kvHead, headDim 256)
    const m5Nano = deriveConstants(model('mistral_5_nano'), 'bf16', 'bf16');
    expect(m5Nano.kv.globalLayers).toBe(8);
    expect(m5Nano.kv.bytesPerToken).toBe(8 * 2 * 256 * 2);
    const m5Flash = deriveConstants(model('mistral_5_flash'), 'bf16', 'bf16');
    expect(m5Flash.kv.globalLayers).toBe(12);
    expect(m5Flash.kv.bytesPerToken).toBe(12 * 2 * 256 * 2);

    // Muse Glimmer 1.5 30B: 13 full + 39 SWA-2048 layers
    const muse = deriveConstants(model('muse_glimmer_1_5_30b'), 'bf16', 'bf16');
    expect(muse.kv.globalLayers).toBe(13);
    expect(muse.kv.localLayers).toBe(39);

    // Nemotron Cascade-3 & Dory 2.0 4B: 6 global attention layers each
    expect(deriveConstants(model('nemotron_cascade_3_30b'), 'bf16', 'bf16').kv.globalLayers).toBe(6);
    expect(deriveConstants(model('nemotron_dory_2_4b'), 'bf16', 'bf16').kv.globalLayers).toBe(6);

    // River-1-Base: 2426.5B backbone + 235B resident Engram (7680-element row lookups),
    // 46 SWA-2048 GQA (16 KV heads x 128) + 16 NoPE MLA global layers (512-element latent).
    const river = deriveConstants(model('river_1_base'), 'bf16', 'fp8');
    expect(river.wBytesTotal).toBe(2661.5e9 * 2);
    expect(river.flopsPerToken).toBe(2 * 52.8e9);
    expect(river.kv.globalLayers).toBe(16);
    expect(river.kv.localLayers).toBe(46);
    expect(river.kv.bytesPerToken).toBe(2 * (16 * 256 + 46 * 16 * 128));
    expect(river.kv.totalBytes(4096)).toBe(16 * 512 * 4096 + 46 * 4096 * 2048);
    expect(model('river_1_base').ngramLookupParamsPerToken).toBe(2 * 3 * 8 * 160);
  });

  it('uses nominal parameter counts rather than packed checkpoint sizes', () => {
    expect(model('glm5_3_flash').paramsB).toBe(320);
    expect(model('glm5_3_flash').moe!.activeParamsB).toBe(18);
    expect(model('minimax_m3_1_flash').paramsB).toBe(428);
    const flash = model('qwen38_flash_next');
    expect(flash.moe!.activeParamsB).toBe(6);
    expect(deriveConstants(flash, 'bf16', 'bf16').wBytesTotal).toBe(176e9 * 2);
    expect(model('deepseek_v4_1_flash').ngramParamsB).toBe(196);
  });
});
