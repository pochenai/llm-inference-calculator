# Recent open-weight model catalog refresh

Verified on 2026-12-26. Scope: model releases after April 2026 (May onward),
including corrections to already-present recent entries. No precision-only duplicates.
The later [Qianwen market audit](./qianwen-market.md) additionally covers public
checkpoints listed by that market regardless of release date.

Config shapes come from official publisher repositories; parameter totals and active
counts use their model cards. Repository creation dates below establish repository
availability, not exact public release dates. The original May-November 8 entries have
config snapshots for offline regression in `tests/fixtures/recent-model-configs.json`;
later additions are pinned to their official repositories below.

| Calculator ID | Official source (pinned revision) | Repository created |
|---|---|---|
| `deepseek_v4_1_flash` | [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) | 2026-09-10 |
| `deepseek_v4_1_flash_1017` | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) | 2026-10-17 |
| `deepseek_v4_1_flash_1214` | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | 2026-12-12 (repository); released 2026-12-14 |
| `deepseek_v4_flash_0731` | [deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/tree/7872f01b1d1fe23eabc4c98b48bffcef5a386062) | 2026-07-31 |
| `deepseek_v4_pro_0813` | [deepseek-ai/DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/tree/72e1d3230f6c080a530b0a1d46f8eb4602340597) | 2026-08-13 |
| `qwen38_max` | [Qwen/Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/tree/4f885e51d6bbfee5866446d56d3f96f336c39723) | 2026-08-08 |
| `qwen38_flash_next` | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) | 2026-08-24 |
| `qwen38_27b` | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) | 2026-08-05 |
| `kimi_k3` | [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3/tree/f831ab66814297da540d832a5235f8e904f29d06) | 2026-06-13 |
| `kimi_k3_1_pro` | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/d9e99b0792a5e93b78ea9bea62a68167e36ddd9e) | 2026-11-02 |
| `kimi_k2_7_code` | [moonshotai/Kimi-K2.7-Code](https://huggingface.co/moonshotai/Kimi-K2.7-Code/tree/74797c9c62378b951a1f6fcf5c4631024e9b8bef) | 2026-06-11 |
| `glm5_2` | [zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2/tree/cf457fa734ab149ffef225f80893eb38c6ff5cdc) | 2026-06-16 |
| `glm5_3` | [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/tree/ba32f8c19c8738e2c57c71798c601d477a7bf844) | 2026-08-25 |
| `glm5_3_flash` | [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) | 2026-08-25 |
| `minimax_m3` | [MiniMaxAI/MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/tree/d95e30cb912fe3021bb9c2ba66a8ce60b6c937a9) | 2026-06-02 |
| `minimax_m3_1_flash` | [MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/ce7f4df87d2e05262f5775f373dac4772f134041) | 2026-10-17 |
| `mistral_large_4` | [mistralai/Mistral-Large-4-1T-A52B](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/tree/af26e7869af601441d5cdf75a1272469ddc3d059) | 2026-09-30 |
| `step_5_preview` | [stepfun-ai/Step-5-Preview](https://huggingface.co/stepfun-ai/Step-5-Preview/tree/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc) | 2026-09-20 |
| `step_3_7_flash` | [stepfun-ai/Step-3.7-Flash](https://huggingface.co/stepfun-ai/Step-3.7-Flash/tree/5f6244077ac62e04eec3f320501ff8c2b293373a) | 2026-05-23 |
| `mimo_v2_6_pro` | [XiaomiMiMo/MiMo-V2.6-Pro-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD/tree/da71ee15e76a8849bd1a9610195c452007a79678) | 2026-09-27 |
| `mimo_v2_6_flash` | [XiaomiMiMo/MiMo-V2.6-Flash-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/tree/5220c3f513065a0426be5e094571cbed0983386e) | 2026-09-27 |
| `lfm3_1_7b` | [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/0dc4268b561499c648c7ba7c9466bf3d8d01517a) | 2026-10-23 |
| `lfm2_5_24b_a2b` | [LiquidAI/LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/tree/3dc4cd09c9a2a99e1e819693e79d3aba5e9bb4f2) | 2026-10-12 |
| `lfm2_5_8b_a1b` | [LiquidAI/LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/tree/dd83f5cb02aa2938b66bba9a9998d38d0517c1f3) | 2026-05-28 |
| `lfm2_5_2_6b` | [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B/tree/7141b56cd4650af95c7c7b86983443aed050c96a) | 2026-07-28 |
| `lfm2_5_230m` | [LiquidAI/LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M/tree/40cb2ad3b3044d5a41eee083a6103c8b523afa45) | 2026-06-24 |
| `minicpm5_2b` | [openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B/tree/f97400052a43d642bbc6e9975e2397e3ae6a6b52) | 2026-09-06 |
| `minicpm5_1b` | [openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B/tree/87179e5c1f455ef22e6223592d2d61351b525bfc) | 2026-05-21 |
| `minicpm_v4_7_35b_a3b` | [openbmb/MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B/tree/98e79ba972b586ac6146d3505771ce1467e199ba) | 2026-10-07 |
| `minicpm_v4_7_1b` | [openbmb/MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B/tree/ad9bf379feb71204c888b22923d63322452407f9) | 2026-10-06 |
| `ling3_1_flash` | [inclusionAI/Ling-3.1-flash](https://huggingface.co/inclusionAI/Ling-3.1-flash/tree/dde57b1c6a365aa0e0a33e15cecce0f2be96f5a3) | 2026-10-13 |
| `ling3_1_flash_1019` | [inclusionAI/Ling-3.1-flash-1019](https://huggingface.co/inclusionAI/Ling-3.1-flash-1019/tree/2109a6863fb14361eecc346ef98b3db88b8cdaee) | 2026-10-27 |
| `ling3_flash` | [inclusionAI/Ling-3.0-flash](https://huggingface.co/inclusionAI/Ling-3.0-flash/tree/fcc60a52b34c69c6271d0ac8a8cb0815020b6a43) | 2026-08-02 |
| `ling3_tiny` | [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) | 2026-08-10 |
| `nemotron_3_5_bolt` | [nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16/tree/e09a4cedb1787db1760375ee5539f222cae0c672) | 2026-10-09 |
| `nemotron_3_5_lightning` | [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) | 2026-08-01 |
| `nemotron_3_ultra` | [nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498) | 2026-06-03 |
| `nemotron_dory_4b` | [nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/tree/f6c832e6963ddb74f62c75813a3e8c74b1af67b1) | 2026-10-16 |
| `granite4_2_3b` | [ibm-granite/granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b/tree/4e9c275e232f10211ec88644d106a1f6a1b60e06) | 2026-08-07 |
| `granite4_2_8b` | [ibm-granite/granite-4.2-8b](https://huggingface.co/ibm-granite/granite-4.2-8b/tree/a7042144125ce5ae64f89610e8289647fc000b9a) | 2026-08-07 |
| `granite4_2_30b` | [ibm-granite/granite-4.2-30b](https://huggingface.co/ibm-granite/granite-4.2-30b/tree/9e668ce1c538387ef24d3644e9b0606647762636) | 2026-08-07 |
| `gemma4_12b` | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) | 2026-05-23 |
| `hy3` | [tencent/Hy3](https://huggingface.co/tencent/Hy3/tree/a960ebc3da325ba167f069f76c41eb62c9280d22) | 2026-07-02 |
| `hy4_preview` | [tencent/Hy4-preview](https://huggingface.co/tencent/Hy4-preview/tree/705d81ee51566a186d645b74c974d642ef2828fe) | 2026-08-27 |
| `ernie5_5_flash` | [baidu/ERNIE-5.5-Flash-Base](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base/tree/028544b2ffceea189b2d8768ed2b9d09b06f2343) | 2026-10-21 |
| `longcat2` | [meituan-longcat/LongCat-2.0](https://huggingface.co/meituan-longcat/LongCat-2.0/tree/834bf5ffe3047aa9f6cc7a64a9bc068b146b8274) | 2026-07-05 |
| `longcat_flash_lite_sparse` | [meituan-longcat/LongCat-Flash-Lite-Sparse](https://huggingface.co/meituan-longcat/LongCat-Flash-Lite-Sparse/tree/35de83a18b5838ec1657edb3f885a59bbdd7888f) | 2026-07-31 |
| `beam_1_501b` | [reflection/Beam-1.0-501B-A23B](https://huggingface.co/reflection/Beam-1.0-501B-A23B/tree/12950ae640b48cbbe9b5bb7735bf197507d6383f) | 2026-10-07 |
| `nex_n2_5_mini` | [nex-agi/Nex-N2.5-mini](https://huggingface.co/nex-agi/Nex-N2.5-mini/tree/87420286149d9cce9bd46cd335ef9bda33c37c1b) | 2026-09-08 |
| `nex_n2_5_pro` | [nex-agi/Nex-N2.5-Pro](https://huggingface.co/nex-agi/Nex-N2.5-Pro/tree/99842a1e9a40904a671c3cbabbf0530e2a88d002) | 2026-09-08 |
| `nex_n2_5_max` | [nex-agi/Nex-N2.5-Max](https://huggingface.co/nex-agi/Nex-N2.5-Max/tree/e45b5be454592dcd1ffa82640904747a6b11b7fa) | 2026-09-07 |
| `nex_n2_pro` | [nex-agi/Nex-N2-Pro](https://huggingface.co/nex-agi/Nex-N2-Pro/tree/e7e4a4a29eb46a41a730d0b283ec5af0f16185d9) | 2026-06-03 |
| `nex_n2_mini` | [nex-agi/Nex-N2-mini](https://huggingface.co/nex-agi/Nex-N2-mini/tree/ca218dcb1fbe05f84d1807d180cb5d9bcb1c5c93) | 2026-06-04 |
| `nanbeige4_2_3b` | [Nanbeige/Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/tree/b82e54bd609793562a75cbf9337970a93369eab5) | 2026-07-21 |
| `nanbeige4_3_33b` | [Nanbeige/Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/tree/df919e1e2cf077a22204c78b6c826bf3db18bc08) | 2026-10-24 |
| `k_exaone2_750b` | [LGAI-EXAONE/K-EXAONE-2.0-750B-A37B](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B/tree/fec0c8dd25fdd20ffd09869d5af5277966d5523d) | 2026-07-29 |
| `mimo_v2_6_pro_rl` | [XiaomiMiMo/MiMo-V2.6-Pro-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/tree/a066ba0057192126bd5d255f37138265fc1a435e) | 2026-09-21 |
| `mimo_v2_6_flash_rl` | [XiaomiMiMo/MiMo-V2.6-Flash-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/tree/f657ba2f7d24c9adc5730675baaa2d34de878a49) | 2026-09-21 |
| `nemotron_3_5_bolt_e4b` | [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/tree/49843eed8db1f1c616c47af75cfd36e07aec0667) | 2026-10-05 |
| `nemotron_3_5_super_vl` | [nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/tree/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe) | 2026-10-12 |
| `command_a_plus` | [CohereLabs/command-a-plus-05-2026-bf16](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/tree/5fb6fde5fd12ff89356aae552e11883bc49f069b) | 2026-05-11 |
| `solar_open2` | [upstage/Solar-Open2-250B](https://huggingface.co/upstage/Solar-Open2-250B/tree/9190fbe63a2ad8e17fc766ccceb36de7c66f004b) | 2026-07-22 |
| `qwen4_35b_a3b` | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) | 2026-12-03 |
| `minicpm5_15b_a2_5b` | [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/tree/7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6) | 2026-11-18 |
| `longcat2_5` | [meituan-longcat/LongCat-2.5](https://huggingface.co/meituan-longcat/LongCat-2.5/tree/60032d966e6369b822f0e61d2eff01368d38b111) | 2026-11-04 (repository); config present by 2026-11-10 |
| `amazon_ergo` | [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26) | 2026-11-23 (repository); released 2026-12-01 |
| `inkling2_small` | [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) | 2026-11-04 (repository); weights released 2026-11-12 |
| `inkling2_mini` | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) | 2026-11-17 (repository); released 2026-11-20 |
| `inkling` | [thinkingmachines/Inkling](https://huggingface.co/thinkingmachines/Inkling/tree/828496eeae4c243ff1a22f7f28ff83694f2f7bc9) | 2026-07-14 (repository); released 2026-07-15 |
| `inkling_small` | [thinkingmachines/Inkling-Small](https://huggingface.co/thinkingmachines/Inkling-Small/tree/8cc5877b44d343f88b92086aa1fb72897950f06a) | 2026-07-27 (repository); released 2026-07-30 |
| `inkling2_mini_base` | [thinkingmachines/Inkling-2-Mini-Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a) | 2026-12-09 (repository); released 2026-12-11 |
| `tml_d24_varloop_research` | [thinkingmachines/TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/tree/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c) | 2026-11-18 (repository); released 2026-11-20 |
| `glm5_4` | [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4/tree/e123c583d8cea643b7fec941d9b4b925a4ca4c2b) | 2026-12-01 (repository); weights released 2026-12-23 |
| `hy4` | [tencent/Hy4](https://huggingface.co/tencent/Hy4/tree/d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d) | 2026-10-29 |
| `hy4_flash` | [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash/tree/2c4299ecfbd53930f020d0ce4068d6682bf6e41d) | 2026-11-17 |
| `hy4_1_flash` | [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash/tree/e08355106a4203e212bc512c809912a28d2509ff) | 2026-12-22 (repository); released 2026-12-24 |
| `mistral_5_nano` | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18) | 2026-12-16 (repository); released 2026-12-17 |
| `mistral_5_flash` | [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29) | 2026-12-16 (repository); released 2026-12-17 |
| `muse_glimmer_1_5_30b` | [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) | 2026-12-10 (repository); released 2026-12-18 |
| `nemotron_cascade_3_30b` | [nvidia/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/382ac0c782af4bf77e1648df08cbfd219b99dcf1) | 2026-12-18 |
| `nemotron_dory_2_4b` | [nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be) | 2026-12-20 (repository); released 2026-12-22 |
| `ling3_3_flash` | [inclusionAI/Ling-3.3-flash](https://huggingface.co/inclusionAI/Ling-3.3-flash/tree/dc830a57e4d00d675978946b7a48f33115a6af6c) | 2026-12-24 |
| `hydra_1_flash` | [perplexity-ai/hydra-1-flash](https://huggingface.co/perplexity-ai/hydra-1-flash/tree/02cce39a617fd3aff4d5dfe307e9d51d48fb88de) | 2026-12-15 (repository); released 2026-12-17 |
| `river_1_base` | [riverai-org/River-1-Base](https://huggingface.co/riverai-org/River-1-Base/tree/89ec1a28776df17cd27a4289a83b4ff00e93e298) | 2026-12-31 |

## Modeling boundaries

- Multimodal entries estimate text inference. Vision/audio encoder work and media tokens are not modeled. Step-3.7 uses its 196B language backbone, excluding the 1.8B vision encoder.
- Parameter totals generally use nominal/rounded model-card values. Pure BF16 text checkpoints for MiniCPM5, Granite 4.2 and Nanbeige use their published safetensors parameter counts (including embeddings). Packed low-bit element counts are not parameter counts. In particular MiniMax-M3.1-Flash has approximately 428B parameters despite its mixed FP4/FP8 checkpoint reporting about 220B stored elements. GLM-5.2/5.3 use the approximately 753B stored checkpoint total (including auxiliary/MTP weights); active inference uses the published 40B estimate.
- Qwen3.8-Flash-Next uses 125B transformer + 51B N-gram weights and 6B active transformer parameters. Its separate 4B MTP module is excluded. Existing N-gram modeling charges all N-gram weights to VRAM and dense decode reads; it does not implement sparse lookup locality or offload.
- Qwen4-35B-A3B follows the same N-gram accounting convention: 35B transformer, 20B N-gram weights and 3B active transformer parameters; the separate 2B MTP module is excluded. Sparse-attention indexer work is not modeled. LongCat-2.5 uses its published 1.6T total and 48B active counts with an MLA cache approximation; vision work and sparse-indexer costs are omitted.
- Amazon Ergo uses its published 1.1T total and 55B active counts. Its 48 local-attention layers (512-token window) are modeled; the one dense first layer and other implementation-specific details are approximated.
- Inkling 2 Small uses its published 594B total and 17B active counts with 40 local-attention layers and a 1024-token window. Inkling 2 Mini uses 48 effective layer applications, 26.4B physical weights and 5.4B effective active parameters to approximate its three-pass loop; tied weights and exact cache behavior are not modeled. Both entries omit vision and MTP work.
- Inkling and Inkling-Small use published 975B/41B and 276B/12B total/active counts, respectively. Inkling 2 Mini Base uses the Mini three-pass approximation at 512K context. TML-d24-varloop-research uses the same 3-pass approximation, although its inference-time loop count is variable. Vision work is omitted for these models.
- GLM-5.4 stores 78 physical layers (754B checkpoint: 26 prelude, 28 looped × 2 cycles, 24 coda) for 106 executed layer passes. It uses native `loop` modeling (`loopLayers=28, cycles=2, reuseKv=true, loopSwaWindow=128`) with physical 1-pass `activeParamsB=40`: VRAM holds only the 78 physical layers (754B) and 78 unique MLA global caches plus 28 pass-2 128-token local windows, while prefill FLOPs, TP/EP communication, KV reads, and decode HBM weight re-reads scale across all 106 executed passes (`weightReadMultiplier = 1 + 28/78 ≈ 1.359×`). DSA sparse top-2048 selection/indexer costs, vision, and MTP weights remain omitted.
- Tencent Hy4 (GA) uses its published 770B/49B total/active counts with 78 MLA layers (DSA sparse selection, DFly2 drafter, and vision omitted). Hy4-flash and Hy4.1-flash split the 220B checkpoint into 156B transformer backbone + 64B resident Engram table (`ngramLookupParamsPerToken = 4 * 2 * 768 = 6144` row lookups per token) and 12B active parameters across 12 global DSA MLA + 30 SWA-512 MLA layers. SWA layers use 64 query heads vs 32 for DSA (modeled with `qHeads=32`); IndexPool sparse selection, DFly2/DFly2.1 drafters, and vision are omitted.
- Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) and Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) count all non-attention sublayers (Gated DeltaProduct linear attention, standalone MoE, dense MLP) in `linearAttentionLayers`, leaving 8 and 12 global MQA (`kvHeads=1, headDim=256`) layers respectively. Sparse top-2048 DSA indexing, GDP recurrent state, Shortcut MoE attention overlap, native MXFP4/FP8 mixed precision, MTP-3, and vision are omitted.
- Meta Muse Glimmer 1.5 30B uses its published 29.6B count with 39 SWA-2048 + 13 full-attention layers (vision encoder omitted). NVIDIA Nemotron-Labs Cascade-3 follows the Nemotron-H sublayer convention (23 Mamba + 23 MoE + 6 GQA, 1M context). NVIDIA Nemotron-Labs Dory 2.0 4B uses native `loop` modeling (`loopLayers=24, cycles=4, loopGlobalLayers=3, loopLocalLayers=0, reuseKv=true`) for its default 4-pass Elastic Latent Recurrence (52 physical → 124 executed layers, 4.12B physical VRAM vs `~9.82B` effective compute/decode weight reads, Last-Loop KV Caching with 6 stored global layers and 15 read/attention passes).
- inclusionAI Ling-3.3-flash uses 560B/25B with 63 linear + 9 MLA layers at 1M context (upgraded from Ling-3.1-flash's 256K). Perplexity Hydra 1 Flash uses 321B/18B on the GLM-5.3-Flash architecture (34 linear + 11 MLA layers). MiniMax M4 weights remain unavailable on Hugging Face as of 2026-12-26.
- MLA cache uses `(kv_lora_rank + qk_rope_head_dim) * kvBytes` per growing-KV layer. This is encoded through `mlaRatio = (rank + rope) / (2 * kvHeads * headDim)`. Query FLOPs use the actual query-head count and QK head dimension.
- Kimi K3/K3.1 and GLM-5.3-Flash combine linear attention with MLA/DSA. Linear layers contribute no growing KV in the current core; recurrent/convolution state and DSA indexer buffers are omitted. Linear-layer compute remains approximated by active-parameter FLOPs.
- DeepSeek V4.x entries other than V4.1 use an uncompressed latent-cache approximation: `kvHeads=1, headDim=512, mlaRatio=0.5625` represents 576 cached elements per layer/token. CSA compression, sliding-plus-compressed multi-branch caches, indexers and cross-layer sharing are not represented. These entries are visibly labeled `KV approx.`; this is not a measured memory bound.
- DeepSeek V4.1 uses 552B backbone + 196B Engram weights. Decode uses 16B active parameters; CED prefill uses 8B over the full prompt plus 8B over its last 128 tokens. V4.1 now counts four unique global cache owners separately from 38 consumers and eight index evaluations, plus native FP8 window state. TP replicates these latent caches; EP does not shard them. PP retains conservative global-bank copies. Native FP4 growing KV is 890 bytes/token plus windows; sparse reads and hierarchical index work are separate. CED phase work and PP imbalance are estimated with static coefficients. The full Engram table stays resident, but decode charges only 12288 lookup parameters/token. Host offload and DSpark are not modeled. The 1017 and 1214 variants use the same architecture assumption.
- River-1-Base splits its 2,661.5B checkpoint into a 2,426.5B transformer backbone + 235B resident Engram table (`ngramLookupParamsPerToken = 2 layers * 3 N-gram orders * 8 heads * 160 dims = 7680` row-lookup elements per token, from the pinned `engram.json`: 24 prime-hash tables per site). Active inference uses the published 52.8B headline, which excludes ~0.3B Engram projection work and the untied 1.05B LM head. Attention is 46 SWA-2048 GQA layers (64 Q / 16 KV heads, head dim 128) + 16 NoPE projected-MLA global layers (`global_every=4` plus the final layer); the 512-element latent cache (no RoPE sidecar) is encoded as `globalKvHeads=1, globalHeadDim=256`, so local layers keep uncompressed GQA KV. FP16 norm-scale bytes (64 B/token/layer in FP8 serving) and TP replication of the MLA latent are omitted, as with other MLA entries. The 4,096-dim latent expert bottleneck (halved EP dispatch traffic), 1,536-expert top-16 loss-free routing details, DS-mHC 4-stream hyper-connections, XSA/SSMax, Engram host-memory offload over NVLink-C2C, and native NVFP4/MXFP8 mixed precision are not modeled; the full Engram table stays resident in VRAM.
- Mistral Large 4 is labeled `KV approx.` because sparse-attention selection/indexer compute remains approximate; cross-layer KV ownership is now modeled. MiniMax M3/M3.1 similarly retain full GQA cache and dense attention FLOPs rather than modeling sparse block selection.
- Sliding/linear layer counts include only the main transformer layers. For Step models, configuration arrays also contain MTP layers; those extra entries are excluded. MiMo hybrid patterns use `1` for sliding attention.

The refresh changes catalog data, not the core algorithms. Old model IDs remain stable;
`glm5_3_flash` moves from the <=128B file to the <=500B file to match its corrected size.

## Coverage audit (2026-11-08)

The second pass checked official publisher catalogs (recent releases and downloads),
then cross-checked the public Hugging Face text-generation trending list. This is a
snapshot of mainstream public autoregressive model families after April 2026, not a
claim to enumerate every fine-tune or future release.

| Publisher / family | Recent catalog coverage |
|---|---|
| DeepSeek | V4 Flash 0731, V4 Pro 0813, V4.1 Flash / 1017 |
| Qwen | 3.8 27B, Flash-Next, Max; older 3.6 / 3.5 already present |
| Moonshot | K2.7 Code, K3, K3.1 Pro |
| Z.ai | GLM-5.2, GLM-5.3, GLM-5.3-Flash |
| MiniMax | M3, M3.1-Flash |
| Mistral | Large 4 |
| StepFun | 3.7-Flash, 5-Preview |
| Xiaomi | MiMo-V2.6 Pro / Flash, each in RL and MOPD variants |
| NVIDIA | Nemotron 3 Ultra, 3.5 Lightning, Super VL, Bolt 74B, Bolt E4B, Dory 4B |
| Google | Gemma 4 12B Unified; earlier E2B / E4B / 26B / 31B already present |
| Liquid AI | LFM3 1.7B; LFM2.5 230M, 2.6B, 8B-A1B, 24B-A2B |
| OpenBMB | MiniCPM5 1B / 2B; MiniCPM-V 4.7 1B / 35B-A3B |
| inclusionAI | Ling 3.0 tiny / flash; Ling 3.1 flash / 1019 |
| IBM | Granite 4.2 3B / 8B / 30B |
| Tencent | Hy3, Hy4-preview |
| Baidu | ERNIE-5.5-Flash-Base |
| Meituan | LongCat 2.0, Flash-Lite-Sparse |
| Reflection | Beam 1.0 501B-A23B |
| Nex AGI | N2 mini / Pro; N2.5 mini / Pro / Max |
| Nanbeige | 4.2-3B, 4.3-33B |
| LG | K-EXAONE 2.0 750B-A37B |
| Cohere | Command A+ May 2026 |
| Upstage | Solar Open2 250B |

OLMo 3.1, EXAONE 4.5, Tiny Aya and Hy3-preview were checked but their public
repositories predate May 2026. Quantization-only mirrors, base/intermediate training
checkpoints, draft heads, embeddings/rerankers, OCR-only, speech/video generators and
closed API-only products are not duplicated as new general LLM architectures here.
Diffusion LLMs such as LLaDA need a different execution model and are outside the
current autoregressive calculator.

Additional approximation notes:

- LFM convolution blocks, Dory MLP-only blocks, and Nemotron standalone MoE blocks
  contribute no growing KV. Nemotron Mamba blocks use `mambaRatio`; their constant
  recurrent state is not included. Dory's repeated-loop compute is approximated.
- Bolt 74B has different expert widths/counts by block. The catalog uses the nominal
  expert population and published total/active parameters; its expert-coverage
  calculation is approximate. The source points to BF16, not its packed 24GB variant.
- Gemma 4 12B uses 8 local KV heads and 1 global head; shared global K=V storage is
  represented by an effective global cache head dimension of 256 instead of 512.
  Its differing local/global query FLOPs remain approximate. Bolt E4B's cross-layer
  KV sharing is now modeled using its official owner mapping.
- Ling linear layers follow the configured layer-group interval. Its config-native
  context limit is retained even where the card advertises a longer serving context.
  LFM2.5-230M uses the model card's 32,768-token context rather than the larger config ceiling.
- LongCat blocks contain two attention modules, so `layers = 2 * num_layers` counts
  cache banks. LongCat 2.0 separates its 135B N-gram module from the 1.6T total.
  Virtual zero experts are included in the uniform coverage population; real routing,
  expert-weight decomposition and sparse attention are approximate. LongCat Lite
  retains its total nominal weight count without a separate N-gram split.
- K-EXAONE has both 4,096- and 128-token local windows. The core supports one cap,
  so it uses 4,096 for local layers as a conservative cache approximation.
- ERNIE 5.5 Flash and Nex N2.5 Max retain the uncompressed latent-cache approximation;
  sparse/compressed multi-branch attention is not reproduced.

## Shared KV ownership support

Shared cache capacity, consumer reads and per-rank stage placement are modeled separately
for Gemma 4 E2B/E4B, Nemotron 3.5 Bolt E4B, and Mistral Large 4. Pinned config snapshots are
in `tests/fixtures/kv-sharing-configs.json`. Gemma consumer layers reuse the last unshared
producer of the same attention type; Mistral uses `kv_source_layers` directly. Gemma E2B's
actual query head count is included. The main modeling documents describe TP replication,
PP-local copies and the remaining prefill/transport/sparse-attention approximations.
V4.1's approximation marker remains in place.
