# 千问模型市场覆盖检查

检查日期：2026-11-08。来源：[模型市场](https://www.qianwenai.com/models)及其公开的
`AliyunDeliveryService/ListModelSeries` 返回值，共 126 个分组。筛选 TG / VU / Reasoning
能力后得到 114 个服务项。声音、图片/视频生成、embedding、rerank 等不属于当前模型计算场景。

市场服务名不等于公开 checkpoint 名。服务清单的 OpenSource 标记不能单独作为权重开放证明；
本检查以发布方的公开仓库、模型卡和 config 为依据。本文不声称复现云厂商服务的吞吐或调度。

这次按用户指定页面补齐公开权重模型，不受此前“2026 年 5 月以后”的时间筛选限制。

## 检查结果

- `covered`：53 项。
- `family_covered`：1 项。
- `no_public_checkpoint_verified`：51 项。
- `service_alias`：2 项。
- `unsupported_workload`：7 项。

- `covered`：公开权重架构已收录；供应商前缀不构成新架构。
- `service_alias`：官方明确为同模型高速服务；复用基础模型，不承诺相同部署速度。
- `family_covered`：公开系列可计算，具体云服务权重版本无法一一确认。
- `no_public_checkpoint_verified`：尚未核实该服务名对应的公开权重，不虚构结构参数。
- `unsupported_workload`：该任务不适用于当前自回归文本生成模型。

例如 `qwen3.8-max` 与 `qwen3.8-2.4t-a95b` 在市场上是独立服务项。目录中的
`qwen38_max` 保留历史 ID，但显示名改为公开 checkpoint 的 `Qwen3.8 2.4T-A95B`，
不把它与闭源 Max 服务等同。`qwen3.8-flash` 也不自动等同于 Flash-Next。

Kimi 高速版依据：[Kimi 文档](https://platform.qianwenai.com/docs/developer-guides/third-party-models/kimi)。
其余服务规格可参阅[文本生成与视觉理解](https://platform.qianwenai.com/docs/developer-guides/getting-started/text-generation-models)。

## 逐项清单

| 市场服务 ID | 状态 | Calculator 模型 ID |
|---|---|---|
| `qwen3.8-max` | no_public_checkpoint_verified |  |
| `qwen3.8-max-0902` | no_public_checkpoint_verified |  |
| `qwen3.8-flash` | no_public_checkpoint_verified |  |
| `qwen3.8-2.4t-a95b` | covered | `qwen38_max` |
| `qwen3.8-27b` | covered | `qwen38_27b` |
| `ZHIPU/GLM-5.3-FlashX` | no_public_checkpoint_verified |  |
| `ZHIPU/GLM-5.3-Flash` | covered | `glm5_3_flash` |
| `ZHIPU/GLM-5.3` | covered | `glm5_3` |
| `ZHIPU/GLM-5.2` | covered | `glm5_2` |
| `ZHIPU/GLM-5.1` | covered | `glm5_1` |
| `ZHIPU/GLM-5` | covered | `glm5` |
| `deepseek-v4.1-flash` | covered | `deepseek_v4_1_flash` |
| `deepseek-v4.1-flash-1017` | covered | `deepseek_v4_1_flash_1017` |
| `deepseek-v4-pro-0813` | covered | `deepseek_v4_pro_0813` |
| `deepseek-v4-flash-0731` | covered | `deepseek_v4_flash_0731` |
| `deepseek-v4-pro` | covered | `deepseek_v4_pro` |
| `deepseek-r1-distill-qwen-1.5b` | covered | `deepseek_r1_distill_qwen_1_5b` |
| `kimi/kimi-k3.1-pro-highspeed` | service_alias | `kimi_k3_1_pro` |
| `kimi/kimi-k3.1-pro` | covered | `kimi_k3_1_pro` |
| `kimi/kimi-k2.8-preview` | no_public_checkpoint_verified |  |
| `kimi/kimi-k3` | covered | `kimi_k3` |
| `kimi/kimi-k2.7-code-highspeed` | service_alias | `kimi_k2_7_code` |
| `kimi/kimi-k2.7-code` | covered | `kimi_k2_7_code` |
| `kimi/kimi-k2.6` | covered | `kimi_k2_6` |
| `kimi-k3.1-pro` | covered | `kimi_k3_1_pro` |
| `kimi-k3` | covered | `kimi_k3` |
| `kimi-k2.7-code` | covered | `kimi_k2_7_code` |
| `kimi-k2.6` | covered | `kimi_k2_6` |
| `kimi-k2.5` | covered | `kimi_k2_5` |
| `qwen3.7-plus` | no_public_checkpoint_verified |  |
| `qwen3.7-plus-2026-05-26` | no_public_checkpoint_verified |  |
| `glm-5.2-fast-preview` | no_public_checkpoint_verified |  |
| `qwen3.7-max` | no_public_checkpoint_verified |  |
| `qwen3.7-max-2026-06-08` | no_public_checkpoint_verified |  |
| `qwen3.7-max-2026-05-20` | no_public_checkpoint_verified |  |
| `qwen3.7-max-preview` | no_public_checkpoint_verified |  |
| `qwen3.7-max-2026-05-17` | no_public_checkpoint_verified |  |
| `qwen3.7-flash` | no_public_checkpoint_verified |  |
| `qwen3.7-flash-2026-07-15` | no_public_checkpoint_verified |  |
| `qwen3.6-plus` | no_public_checkpoint_verified |  |
| `qwen3.6-plus-2026-04-02` | no_public_checkpoint_verified |  |
| `qwen3.5-plus` | no_public_checkpoint_verified |  |
| `qwen3.5-plus-2026-04-20` | no_public_checkpoint_verified |  |
| `qwen3.5-plus-2026-02-15` | no_public_checkpoint_verified |  |
| `qwen3.5-ocr` | unsupported_workload |  |
| `glm-5.3-prime` | no_public_checkpoint_verified |  |
| `glm-5.3` | covered | `glm5_3` |
| `glm-5.2` | covered | `glm5_2` |
| `glm-5.1` | covered | `glm5_1` |
| `glm-5` | covered | `glm5` |
| `qwen3.5-flash` | no_public_checkpoint_verified |  |
| `qwen3.5-flash-2026-02-23` | no_public_checkpoint_verified |  |
| `vanchin/deepseek-v4.1-flash-1017` | covered | `deepseek_v4_1_flash_1017` |
| `vanchin/deepseek-v4.1-flash` | covered | `deepseek_v4_1_flash` |
| `vanchin/deepseek-v4-pro-0813` | covered | `deepseek_v4_pro_0813` |
| `vanchin/deepseek-v4-pro` | covered | `deepseek_v4_pro` |
| `vanchin/deepseek-v3.2-think` | covered | `deepseek_v3_2` |
| `vanchin/deepseek-v3.1-terminus` | covered | `deepseek_v3_1_terminus` |
| `vanchin/deepseek-v3` | covered | `deepseek_v3` |
| `vanchin/deepseek-r1` | covered | `deepseek_r1` |
| `vanchin/deepseek-ocr` | unsupported_workload |  |
| `qwen3.6-27b` | covered | `qwen3_6_27b` |
| `qwen3.6-35b-a3b` | covered | `qwen3_6_35b_a3b` |
| `siliconflow/deepseek-v3.2` | covered | `deepseek_v3_2` |
| `siliconflow/deepseek-v3.1-terminus` | covered | `deepseek_v3_1_terminus` |
| `siliconflow/deepseek-v3-0324` | covered | `deepseek_v3_0324` |
| `siliconflow/deepseek-r1-0528` | covered | `deepseek_r1_0528` |
| `qwen3.6-flash` | no_public_checkpoint_verified |  |
| `qwen3.6-flash-2026-04-16` | no_public_checkpoint_verified |  |
| `qwen-vl-ocr` | unsupported_workload |  |
| `qwen-vl-ocr-2025-11-20` | unsupported_workload |  |
| `qwen-mt-lite` | no_public_checkpoint_verified |  |
| `qwen-mt-flash` | no_public_checkpoint_verified |  |
| `qwen-deep-research` | unsupported_workload |  |
| `qwen-deep-research-2025-12-15` | unsupported_workload |  |
| `qwen-mt-plus` | no_public_checkpoint_verified |  |
| `xiaomi/mimo-v2.6-pro-ultraspeed` | family_covered | `mimo_v2_6_pro`, `mimo_v2_6_pro_rl` |
| `qwen3-coder-flash` | no_public_checkpoint_verified |  |
| `qwen3-coder-flash-2025-07-28` | no_public_checkpoint_verified |  |
| `qwen-flash-character` | no_public_checkpoint_verified |  |
| `qwen-flash-character-2026-02-26` | no_public_checkpoint_verified |  |
| `qwen3.5-27b` | covered | `qwen35_27b` |
| `qwen3.5-122b-a10b` | covered | `qwen35_122b_a10b` |
| `qwen3.5-35b-a3b` | covered | `qwen35_35b_a3b` |
| `qwen3.5-397b-a17b` | covered | `qwen35_397b_a17b` |
| `qwen3-vl-plus` | no_public_checkpoint_verified |  |
| `MiniMax/MiniMax-M3.1-Flash` | covered | `minimax_m3_1_flash` |
| `MiniMax/MiniMax-M3` | covered | `minimax_m3` |
| `MiniMax/MiniMax-M2.7` | covered | `minimax_m2_7` |
| `MiniMax/MiniMax-M2.1` | covered | `minimax_m2_1` |
| `MiniMax/MiniMax-M2.5` | covered | `minimax_m2_5` |
| `qwen-flash` | no_public_checkpoint_verified |  |
| `qwen-flash-2025-07-28` | no_public_checkpoint_verified |  |
| `qwen-doc-turbo` | no_public_checkpoint_verified |  |
| `MiniMax-M2.5` | covered | `minimax_m2_5` |
| `qwen-plus` | no_public_checkpoint_verified |  |
| `qwen-plus-latest` | no_public_checkpoint_verified |  |
| `qwen-plus-2025-12-01` | no_public_checkpoint_verified |  |
| `qwen-plus-2025-07-14` | no_public_checkpoint_verified |  |
| `qwen-plus-2025-04-28` | no_public_checkpoint_verified |  |
| `qwen-plus-2025-01-25` | no_public_checkpoint_verified |  |
| `gui-plus` | no_public_checkpoint_verified |  |
| `gui-plus-2026-02-26` | no_public_checkpoint_verified |  |
| `qwen-long` | no_public_checkpoint_verified |  |
| `qwen-plus-character` | no_public_checkpoint_verified |  |
| `qwen-max` | no_public_checkpoint_verified |  |
| `tongyi-xiaomi-analysis-flash` | no_public_checkpoint_verified |  |
| `tongyi-xiaomi-analysis-pro` | no_public_checkpoint_verified |  |
| `tongyi-intent-detect-v3` | no_public_checkpoint_verified |  |
| `stepfun/step-5-preview` | covered | `step_5_preview` |
| `stepfun/step-3.7-flash` | covered | `step_3_7_flash` |
| `decision-model-preview` | unsupported_workload |  |
| `antdigital/Ling-3.1-flash` | covered | `ling3_1_flash` |
| `unisound/unisound-u2` | no_public_checkpoint_verified |  |

## 本次核实的官方配置

| Calculator ID | 固定版本来源 |
|---|---|
| `deepseek_r1_distill_qwen_1_5b` | [deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/tree/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562) |
| `qwen3_6_27b` | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B/tree/8f33b98937c6031bb49e713dee3e8e185aafd26f) |
| `qwen3_6_35b_a3b` | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7) |
| `qwen35_27b` | [Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/tree/fc05daec18b0a78c049392ed2e771dde82bdf654) |
| `qwen35_122b_a10b` | [Qwen/Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/tree/dc4d348443bc740c68e2d77492492c11606384d5) |
| `qwen35_35b_a3b` | [Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/59d61f3ce65a6d9863b86d2e96597125219dc754) |
| `qwen35_397b_a17b` | [Qwen/Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/tree/8472618112abcbd45acbcdc58436aff4233c23f7) |
| `glm5_1` | [zai-org/GLM-5.1](https://huggingface.co/zai-org/GLM-5.1/tree/26e1bd6e011feb778d25ae34b09b07074139d92d) |
| `glm5` | [zai-org/GLM-5](https://huggingface.co/zai-org/GLM-5/tree/c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2) |
| `kimi_k2_6` | [moonshotai/Kimi-K2.6](https://huggingface.co/moonshotai/Kimi-K2.6/tree/7eb5002f6aadc958aed6a9177b7ed26bb94011bb) |
| `kimi_k2_5` | [moonshotai/Kimi-K2.5](https://huggingface.co/moonshotai/Kimi-K2.5/tree/4d01dfe0332d63057c186e0b262165819efb6611) |
| `minimax_m2_7` | [MiniMaxAI/MiniMax-M2.7](https://huggingface.co/MiniMaxAI/MiniMax-M2.7/tree/0a6536713b0b03f3be97494e5cf8d22f668a3164) |
| `minimax_m2_5` | [MiniMaxAI/MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/tree/2515a3ea0afec1dd22d0c7794b3a91557804d195) |
| `deepseek_v4_pro` | [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1) |
| `mimo_v2_5_pro` | [XiaomiMiMo/MiMo-V2.5-Pro](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro/tree/98e90df48208087a2eb974866a736a20f8122d2a) |
| `qwen3_coder_next_80b` | [Qwen/Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next/tree/a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb) |
| `minimax_m2_1` | [MiniMaxAI/MiniMax-M2.1](https://huggingface.co/MiniMaxAI/MiniMax-M2.1/tree/917dbb7d0761e24d8623c0a5d97624550181c8e6) |
| `deepseek_v3_1_terminus` | [deepseek-ai/DeepSeek-V3.1-Terminus](https://huggingface.co/deepseek-ai/DeepSeek-V3.1-Terminus/tree/19510d6dc61f79dbd925bd51ee8a9081c509a4b6) |
| `deepseek_v3_0324` | [deepseek-ai/DeepSeek-V3-0324](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324/tree/e9b33add76883f293d6bf61f6bd89b497e80e335) |
| `qwen3_coder_30b_a3b` | [Qwen/Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/tree/b2cff646eb4bb1d68355c01b18ae02e7cf42d120) |

新增 MiniMax-M2.1、DeepSeek-V3-0324、DeepSeek-V3.1-Terminus，另补齐公开的
Qwen3-Coder-30B-A3B-Instruct。后者不与缺乏权重对应证据的 Coder-Flash API 强行等同。
复核并修正了页面中其他公开系列的 query heads、QK head dimension、MLA 缓存比例、
线性/滑窗层数、上下文窗口；Qwen3-Coder-Next 旧条目的 28 层/64 专家也修正为
官方的 48 层/512 专家。复杂架构沿用 [README](./README.md) 中说明的近似范围。
