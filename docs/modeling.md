# LLM Inference Performance Modeling: Deriving TTFT / TPOT / Throughput from First Principles, with Web Calculator

> [中文版](./modeling_zh.md)

## Motivation

When deploying LLMs locally or doing LLM capacity planning at a company, two questions are unavoidable:

1. **Is there enough VRAM**: which GPU, how many cards, what batch size can fit, and how to choose the parallelism strategy?
2. **If yes, what are the latency and throughput**: Time To First Token (TTFT, latency to the first token), Time Per Output Token (TPOT, time per output token, equivalent to Inter-Token Latency / ITL), end-to-end latency, and system throughput.

The problem is that latency and throughput involve too many variables — batch size, input length, output length, the ratio of prefill to decode, and other parameters are all dynamic. The cross-interactions between different parallelism strategies are even more tangled. Existing estimation tools (such as [vram-calculator](https://apxml.com/tools/vram-calculator), [tps](https://tps.bunai.cc/), etc.) either support too narrow a parameter range or introduce too many complex assumptions, making their rough estimates insufficiently accurate and hard to validate.

So we take a different approach: **use the simplest possible assumptions to compute the static ideal inference performance of LLMs — given a model and hardware configuration, quickly derive theoretical upper bounds for throughput and latency**. We also provide a web-based calculator so you can try it hands-on.

> Readers who are not interested in the computation details can jump straight to the [web calculator](https://llm-inference-calculator-delta.vercel.app/) to get a feel for it.  If you find it useful, please ⭐ the [github repo](https://github.com/pochenai/llm-inference-calculator)!


## Terminology

The following sections use various symbols and abbreviations. They are collected here for easy reference. You may also skip directly to the [next section](#1-simplifying-assumptions).

**Workload and Model Specifications**

| Symbol | Meaning |
|---|---|
| `B` | batch size (number of requests processed concurrently) |
| `N_in` / `N_out` | input / output sequence length (number of tokens) |
| `S` | sequence length (including historical tokens); during decode, `S = N_in + number of generated tokens` |
| `h` | hidden size (width of the residual stream) |
| `L` | number of model layers |
| `P_total` / `P_active` | total parameter count / active parameters per token (equal for dense models; `P_active < P_total` for MoE models) |
| `q_heads` / `kv_heads` | number of query attention heads / KV attention heads (`kv_heads < q_heads` in GQA) |
| `head_dim` | dimension per head |
| `qDim` | query projection dimension `= q_heads × head_dim`. In standard MHA, `qDim = h`; in MLA, it may be `< h` |
| `r` / `prefillRatio` | fraction of requests that are prefill (0~1); used in non-PD mode to estimate GPU time allocation between the two phases |
| `ρ_prefill` / `ρ_decode` | fraction of GPU time spent in prefill / decode respectively (derived from `r` and each phase's throughput rate; `ρ_prefill + ρ_decode = 1`) |

**Parallelism Dimensions** (`TP × PP × DP = N_gpu; EP | TP`)

| Symbol | Meaning |
|---|---|
| `t` / `TP` | Tensor Parallelism size — intra-layer weight sharding, intra-node only |
| `p` / `PP` | Pipeline Parallelism size — layer-wise partitioning, can span nodes |
| `e` / `EP` | Expert Parallelism size — expert dispatching, MoE models only |
| `d` / `DP` | Data Parallelism size — full model replication, no weight sharding |
| `N_gpu` | total number of GPUs |
| `gpusPerNode` | GPUs per node (typically 8, e.g., NVIDIA HGX baseboard) |

**Precision and Byte Counts**

| Symbol | Meaning |
|---|---|
| `b_w` | bytes per parameter for weights, determined by quantization precision (FP16=2, FP8=1, FP4=0.5) |
| `b_kv` | bytes per element for KV cache, determined by KV cache precision, independent of `b_w` (e.g., INT4 weights + FP8 KV) |
| `b_act` | bytes for activation / communication message precision, typically bf16=2, independent of weight quantization precision |

**Communication**

| Symbol | Meaning |
|---|---|
| `BW` | link bandwidth (separate values for intra-node / inter-node) |
| `α` | fixed total latency per collective call (see Assumption 7) |
| `*CommOverlap` | compute-communication overlap coefficient for each parallelism dimension (1 = fully hidden, 0 = fully exposed) |

**MoE**

| Symbol | Meaning |
|---|---|
| `E` / `experts` | total number of experts |
| `k` / `expertsPerToken` | number of experts routed to per token (top-k) |
| `coverage` | expert coverage within a batch: `1 - (1 - k/E)^B` |

**Latency Metrics**

| Abbreviation | Full Name / Meaning |
|---|---|
| TTFT | Time To First Token, latency to the first token (= total prefill time) |
| TPOT | Time Per Output Token, time per output token |
| ITL | Inter-Token Latency, latency between tokens (equivalent to TPOT) |
| E2E | End-to-End latency |
| MFU | Model FLOPs Utilization |

**Architecture Abbreviations**

| Abbreviation | Full Name |
|---|---|
| MHA | Multi-Head Attention |
| GQA | Grouped Query Attention |
| MLA | Multi-head Latent Attention |
| SSM | State Space Model |
| MoE | Mixture of Experts |
| PD Disaggregation | Prefill-Decode Disaggregation (two phases deployed on separate GPU pools) |

**Attention Computation**

| Term | Meaning |
|---|---|
| QK^T | Query-Key dot product — computes the attention score matrix (`Q × K^T`), FLOPs = `2 * N² * qDim` |
| AV | Attention-Value weighted sum — weights Value by attention scores (`Attn × V`), FLOPs also `2 * N² * qDim` |
| QK^T + AV | total of the attention quadratic term, `4 * N² * qDim` FLOPs per layer |

**Derived Constants and Intermediate Performance Quantities**

| Symbol | Meaning |
|---|---|
| `W_bytes` | total bytes of model weights `= P_total × b_w` |
| `flops_per_token` | linear-term FLOPs per token `≈ 2 × P_active` (excluding the attention quadratic term) |
| `kv_per_token` | KV cache bytes per token (see §3 for the formula) |
| `Peak_FLOPs` | per-GPU peak compute (FLOPS), depends on the data type column corresponding to quantization precision |
| `T_compute` | pure prefill compute time `= FLOPs_prefill / ((N_gpu/DP) × Peak_FLOPs × MFU)` |
| `T_comm` | prefill / decode communication time (sum of attention/MLP all-reduce + PP P2P) |
| `T_step` | time for one decode step (= TPOT = ITL) |
| `T_tp_comm` | communication time for TP all-reduce within one decode step |
| `S_history` | number of history tokens generated so far during decode (`S = N_in + number generated`) |
| `BW_eff` | per-GPU effective memory bandwidth `= bwGbps × bwEffDecode` (bytes/s) |
| `bwGbps` | GPU raw HBM bandwidth (GB/s, hardware specification) |
| `bwEffDecode` | memory bandwidth utilization calibration parameter for the decode phase (0~1; IDEAL mode uses 1) |
| `W_read_per_step` | weight bytes to read per decode step (dense = `W_bytes`; for MoE, depends on expert coverage) |


## 1. Simplifying Assumptions

The goal of performance estimation is only a rough upper-bound reference, so this project simplifies real-system complexity as much as possible, keeping only the factors that have the greatest impact on latency and throughput:

1. **No modeling of Continuous Batching or Paged Attention**: we assume one batch of inputs is sent in all at once and computed to completion; sequence lengths are uniform, with no dynamic request arrivals/departures and no padding overhead. These two engineering optimizations primarily address memory fragmentation and dynamic sequence lengths; under the uniform batch assumption, they do not affect throughput conclusions.
2. **Single quantization precision**: all model weights are quantized to the same precision (one of FP4 / FP8 / FP16 / FP32), described by a single bytes-per-parameter value.
3. **Workload execution model**: the workload uses a simplified model supporting two prefill/decode coexistence modes:
   - **Non-PD (Colocated)**: prefill and decode share the same set of GPUs, time-sharing based on the prefill request ratio `r` (`prefillRatio`). Resource contention between the two phases is estimated using a probabilistic model: prefill and decode each occupy a GPU-time fraction `ρ_prefill` and `ρ_decode`; TTFT and TPOT each add an expected wait from the other phase (when randomly landing in the other phase, average wait = other phase duration / 2).
   - **PD Disaggregated**: prefill and decode are deployed on separate GPU pools; the two phases do not contend for resources. TTFT = prefill compute time + the exposed portion of KV cache cross-pool transfer (`kvTransferOverlap` controls the overlap ratio); TPOT is unaffected by prefill.

   Therefore, this model only evaluates from a **single-request perspective**: in IDEAL mode, TTFT is determined solely by the total number of GPUs (total FLOPs ÷ total compute), independent of the layout; in calibrated mode, cross-node PP affects TTFT through exposed communication time (bandwidth term × `(1 - ppCommOverlap)` + α), but this remains a simplified assumption — it does not account for overlap differences caused by non-uniform inputs (varying input/output lengths within a batch). In real serving systems, the throughput and tail-latency (P99) benefits of PP + Chunked Prefill come from the continuous batching scheduling layer (mixing long and short requests, eliminating head-of-line blocking). Multi-turn conversation scenarios are not covered by this assumption.
4. **Multi-node results are not intended to be precise**: single-node is strictly calibrated; multi-node adds only a low-order correction factor.
5. **Pipeline bubble is not modeled**: real schedulers use finer microbatch splitting, interleaved execution, chunked prefill, and other techniques to greatly compress pipeline fill/drain emptiness. A pessimistic estimate like `(B+pp-1)/B` would significantly overestimate actual overhead. The IDEAL model assumes bubble ≈ 0, counting only inter-stage P2P activation transfers in TTFT (see the generic communication cost model).
6. **Activation memory is roughly estimated**: MoE also retains full input/output collective boundary buffers on each rank (see §5); with FlashAttention enabled, activations are approximated as a single `O(N×h)` residual buffer; with FlashAttention disabled, the `N²` attention score matrix is added (the real OOM cliff). We do not precisely model the number of buffers and fragmentation — relative to weights + KV, activations are a small term; and unlike "scheduling inefficiency," activations represent real physical occupancy, so the ideal model keeps their lower bound rather than zeroing them out.
7. **Semantics and values of α (small-message collective communication latency)**: α is the **fixed total latency per collective call** — all rounds and all hops within a single all-reduce are included; it is not per-hop. The hop-dependent data volume is handled by the bandwidth term `2(t-1)/t`. IDEAL mode uses α=0, outputting a strict pure-bandwidth upper bound; practical calibrated values are ≈ 0.01 ms intra-node / ≈ 0.03 ms cross-node, consistent with measured NCCL small-message all-reduce totals of 6–11 μs (we do not adopt the overestimated per-hop × hop-count approach). α takes effect only when the corresponding `*CommOverlap < 1` (collective communication in small-batch decode cannot be overlapped). We do not reverse-engineer α from batch=1 inference latency (which mixes in small GEMM kernel latency and would overestimate by an order of magnitude).


## 2. Modeling Framework: Two Phases (PD) + Four Resource Axes

Despite the extensive simplifications, LLM inference still involves many variables: different attention architectures, KV cache computation methods, cross-interactions of DP/TP/PP/EP/PD disaggregation parallelism strategies, the role of FlashAttention, workload modeling for input/output lengths and prefill/decode ratios...

How do we organize all these factors into a unified framework?

The core idea is actually simple. We are building a **static model** — assuming the system is already in steady state, we only need to compute how the current batch's inputs and outputs affect KV cache / throughput / latency; the next batch will automatically refresh the KV cache, and each batch's memory footprint is the same. This greatly simplifies the entire modeling process.

Specifically, the data flow of LLM inference can be divided into **two phases — prefill and decode** — whose performance bottlenecks are entirely different:

| Phase | Bottleneck Axis | Physical Reason | Main Time Formula |
|---|---|---|---|
| **Prefill** (determines TTFT) | Compute-bound | Weights are read only once, amortized over `B × N_in` tokens, yielding high arithmetic intensity | `T_prefill ≈ FLOPs / (MFU × Peak_FLOPs)` |
| **Decode** (determines TPOT / ITL) | Memory bandwidth-bound | Each generated token requires re-reading all weights + all historical KV cache; arithmetic intensity ≈ 2 FLOP/byte | `T_step ≈ (W_bytes + KV_read_bytes) / BW_eff` |

At the system level, we only need to focus on **four resource axes**:

1. **Memory capacity** — determines "whether it can run" (VRAM check)
2. **Memory bandwidth** — determines how fast decode is
3. **Compute FLOPs** — determines how fast prefill is
4. **Communication bandwidth** — the fourth axis introduced by parallelism, affecting latency

Combining these four axes with the two phases, the entire modeling flow becomes clear:

```
(model, quant)      --> three derived constants: W_bytes, kv_per_token, flops_per_token
(hardware, layout)  --> per-GPU capacity / bandwidth / communication cost
(B, N_in, N_out)    --> workload
        |
        v
  [1] VRAM check (capacity axis) --fails--> report OOM + back-solve B_max
        | passes
        v
  [2] Prefill (compute axis + communication)  --> TTFT
  [3] Decode    (bandwidth axis + communication)  --> TPOT = ITL
        |
        v
  [4] E2E = TTFT + N_out * TPOT
      throughput = B * N_out / E2E
```

### From Model Specifications to Three Derived Constants

Regardless of the model — Dense or Mixture of Experts (MoE), standard attention or Multi-head Latent Attention (MLA) — the first step is to compress the model specifications into **three derived constants**. All subsequent computation is built on these three numbers:

```
W_bytes         = P_total * b_w
                  └──┬──┘   └┬┘
                     │       └ bytes per parameter (determined by quantization precision)
                     └ total parameter count (MoE includes all experts)

kv_per_token    → see §3 for the generic KV cache formula

flops_per_token ~= 2 * P_active
                   └┬┘  └───┬───┘
                    │       └ active parameters per token (dense = total params; MoE = top-k experts + always-on shared expert)
                    └ approximately 2 floating-point ops per parameter (one multiply + one add)
```

Input model specifications include: number of layers `L`, hidden dimension `h`, attention head configuration (`kv_heads`, `head_dim`), MoE configuration (`experts`, `experts_per_token`, `active_params`), `max_ctx`, etc.

Attention also has a **quadratic term** that must be handled separately: during the prefill phase, each layer's attention costs `4 * N_in² * (q_heads * head_dim)` FLOPs (QK^T + AV each contribute `2 * N² * qDim`, where `qDim = q_heads * head_dim`). This is the only component that scales quadratically with sequence length. For standard MHA, `qDim = h`; for GQA this is approximately true; for MLA (e.g., DeepSeek V3), qDim is the compressed query projection dimension, which may be less than `h`. **This FLOP count is independent of whether FlashAttention is enabled** — FlashAttention only changes the memory access pattern (avoiding writing out the `N²` attention matrix), not the number of floating-point operations.

Symbol conventions are defined in the Terminology section. Layer indices use the subscript `_l` to denote the value at layer `l`, and `Σ_l` denotes summation over all layers.

This is how we compress the two complex inputs — "model specifications" and "hardware configuration" — into three simple constants (`W_bytes`, `kv_per_token`, `flops_per_token`) plus four resource axes. Everything that follows — VRAM check, prefill time, decode time — is just filling in numbers within this framework.

**Key design principle**: all scenario switches (FlashAttention, quantization, Prefill-Decode Disaggregation, various parallelism strategies) do not change the structure of this framework; they only change a specific value on one of the four axes.


## 3. KV Cache Modeling

KV cache is the bridge connecting model architecture to performance computation — it affects both memory capacity (whether it fits) and decode bandwidth (how much data to read per step). Different attention architectures compute KV cache in vastly different ways, so it deserves its own dedicated modeling.

### Generic Formula

These formulas apply to models without cross-layer sharing; shared models separate cache owners from consumers as described below.

For standard attention, the generic KV cache computation formula is:

```
kv_per_token = 2 * b_kv * Σ_l (kv_heads_l * head_dim_l * compress_l)
              └┬┘  └─┬─┘   └───────────┬────────────┘   └────┬───┘
               │     │                 │                     │
               │     │                 │                     └ KV compression coefficient for this layer (ordinary layers = 1)
               │     │                 └ number of elements for this layer, a single token, one copy (K or V)
               │     └ bytes per element (FP16=2, FP8=1)
               └ two copies: K and V

KV_total(S) = Σ_l 2 * b_kv * kv_heads_l * head_dim_l * min(S, cap_l)
               └┬┘ └┬┘ └─┬─┘ └────────────┬──────────┘   └───┬────┘
                │   │    │                │                  │
                │   │    │                │                  └ number of tokens actually cached at this layer
                │   │    │                │                      (ordinary layers = S; sliding-window layers capped at window size)
                │   │    │                └ number of elements per token for one copy (K or V) at this layer
                │   │    └ bytes per element
                │    └ two copies: K and V
                └ sum over all layers
```

Where:

- `compress_l`: for MLA layers, takes `mla_ratio`; for all others, takes 1
- `cap_l`: for sliding-window layers, takes `sliding_window`; for all others, takes ∞
- Linear attention / State Space Model (SSM) layers: contribution is 0 (state is constant, does not grow with S)

### Five KV Forms

The project's model library currently supports the following five KV forms:

| KV Form | Representative Model | Dataset Fields | Effect on KV_total |
|---|---|---|---|
| Standard MHA / GQA | Llama 3.1 | `kv_heads`, `head_dim` | Base formula, grows linearly with S |
| MLA | DeepSeek V3 | `mla_ratio ≈ 0.0176` | Compressed to about 1/57 of baseline |
| Linear attention layers | Qwen3-Next (GatedDeltaNet) | `linear_attention_layers` | KV = 0 for these layers |
| SSM hybrid layers | Jamba, Nemotron H | `mamba_ratio` | Constant state, does not grow with S |
| Sliding window attention | Gemma 3 (52/62 layers, window=1024) | `local_layers` + `sliding_window` | Per-layer KV capped at window; long sequences grow sub-linearly |

A noteworthy observation: KV cache growth behavior varies dramatically across models. Standard MHA grows linearly with sequence length, MLA compresses to about 1/57, linear attention and SSM layers contribute zero or a constant, and sliding windows grow sub-linearly for long sequences. These differences directly determine "how large a batch fits in a given amount of VRAM" and "whether decode is slowed down by KV reads in long-context scenarios."



### Cross-Layer KV Sharing: Separate Capacity and Reads

`ModelSpec.kvSharing` specifies each layer's `sourceLayers`, ordered global/local types,
and whether the cache is replicated across TP ranks. A source must own itself and precede
its consumers with the same attention type; alias chains are rejected. Models without
this field retain the existing uniform-sharding approximation. No UI option is added.

```
bytes(source,S) = 2 * b_kv * heads(source) * dim(source) * mlaRatio * min(S, cap(source))
capacity(S) = sum(bytes(source,S))                 # each unique owner once
reads(S)    = sum(bytes(source(layer),S))          # each consumer layer once
```

`kv.totalBytes(S)` is unique logical capacity; `kv.readBytes(S)` sums consumer reads.
`kv.bytesPerGpu(S,layout)` feeds VRAM and `kv.readBytesPerGpu(S,layout)` feeds decode bandwidth.
Sharing does not remove consumer attention FLOPs or imply persistent L2 residency.

For the supported shared models, GQA shards by KV heads, capped at the KV-head count;
shared MLA latents are replicated across TP ranks. PP partitions contiguous layers into
approximately balanced stages. Each stage retains local copies of every source it consumes,
deduplicates capacity by source, sums reads by consumer, and the busiest stage sets the
per-GPU estimate. Cross-stage sharing cannot simply divide by PP. DP still splits batch
per replica. Ordinary models without sharing keep the prior `TP*PP` approximation.

Pinned official configurations are integrated for Gemma 4 E2B/E4B, Nemotron 3.5 Bolt E4B,
and Mistral Large 4. E4B has 42 consuming layers but 24 cache owners; Mistral has 72 layers
but 63 owners. Reads still count all consumers. Capacity changes reflect deduplication,
TP replication and PP placement together, rather than a single sharing multiplier.

PD transfer counts unique logical caches, excluding internal target TP/PP distribution.
Extra cross-PP producer-to-consumer transfer time is omitted. Sliding-cache producers may
retain full temporary KV during whole-prompt prefill; activation peaks remain approximate.
Sparse indexer buffers and engine scheduling remain omitted. V4.1 uses the static approximations below.


### Loop Transformer Modeling (`ModelSpec.loop`)

Looped / recurrent-depth architectures (such as GLM-5.4 and NVIDIA Nemotron-Labs Dory 2.0) execute a subset of physical layers multiple times per token without duplicating weights in VRAM. `ModelSpec.loop` separates physical residency from multi-pass execution:

```
effectiveLayers      = layers + (cycles - 1) * loopLayers
weightReadMultiplier = 1 + (cycles - 1) * loopWeightFraction   # defaults to loopLayers / layers
```

- **VRAM weights**: retain only physical `paramsB` (`wBytesTotal`), unaffected by `cycles`. MoE `nonExpertParamsB` is solved from physical 1-pass `paramsB` and `activeParamsB`, avoiding distortion across batch sizes.
- **Prefill FLOPs & Decode HBM weight reads**: transformer linear FLOPs (`flopsPerToken`) and decode transformer weight reads (both dense and MoE `nonExpert + coverage(B) * expert`) scale by `weightReadMultiplier`, reflecting that repeated block weights exceed GPU L2 cache and must be re-read from HBM on each loop pass.
- **Communication**: TP/EP all-reduce calls scale with `effectiveLayers` in both prefill and decode.
- **KV cache**: when `reuseKv=true` (GLM-5.4 cross-loop reuse; Dory 2.0 Last-Loop KV Caching), stored growing KV capacity stays at the 1-pass physical layer count (plus optional `loopSwaWindow` local windows on repeated passes, e.g. 128 tokens for GLM-5.4), while decode KV reads and prefill attention quadratic FLOPs count all executed passes. When `reuseKv=false`, each pass allocates independent KV capacity.

### DeepSeek V4.1: Shared Latent Banks

V4.1/1017 use `kvApproximation` in `src/data/models/approximations.ts`.
The [pinned official configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/config.json)
contains three encoder cache owners for 18 consumers and one decoder owner for 20 consumers.
Eight index evaluations read four shared index-K banks. Capacity counts owners; main attention reads count consumers.
The two remaining layers use only sliding windows. All 40 windows retain native FP8 plus one scale per 32 elements:
`40*(512+512/32)*min(S,128)` bytes. This fixed window format is independent of the growing-cache precision.

Latent banks replicate across TP ranks; EP partitions expert weights within TP (`expert TP=TP/EP`), not KV.
Each PP stage conservatively retains all global banks/index scans; window state and consumer reads are apportioned
by the busiest stage's layer count. This can overestimate PP capacity/reads, and excludes cross-stage cache traffic.
DP splits batch per replica; PD transfers unique logical caches before target placement.
Coefficients are static, without new UI options or an execution-graph simulator.

### V4.1 FP4 Storage and Scale Bytes

Growing main KV stores 512 FP4 values plus one scale byte per 16 values: `512/2+512/16=288` bytes/entry.
Index K stores 128 FP4 values plus one scale byte per 32: `128/2+128/32=68` bytes/entry.
`fp4ScaleBlocks` includes these bytes in both resident capacity and HBM reads; window state remains native FP8.
The same packed-byte estimate applies to the UI's INT4 choice; it does not claim native INT4 kernel support.
Other KV precision choices use their payload bytes without extra scales. Weight precision is unchanged.
Block rounding is applied to channels; allocator alignment and temporary dequantization buffers are omitted.
See the pinned revision's [quantization implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py).

### V4.1 Encoder Sequence Compression

Each encoder bank represents two original positions per entry (`compression=2`); the decoder bank has ratio 1.
Unique growing capacity is `sum(owners/compression)*(mainBytes+indexBytes)*S`.
With native FP4 and scales this is `(3/2+1)*(288+68)*S=890*S` bytes, separately from window state.
Compared with four uncompressed banks (1424 B/token), encoder compression reduces growing capacity by 37.5%.
Consumer reads and index scans use compressed position counts too; windows retain original-token positions.
Sequence positions are fractional averages, including short/odd lengths, rather than exact compressor rounding/state.

### V4.1 Sparse Main Attention

`selectedTokens=512` caps each main-attention consumer at `min(S/compression,512)` compressed entries.
All 40 layers also read `min(S,128)` window entries. This reduces decode HBM reads, not retained global capacity.
Main/index reads include their FP4 scales. Index keys still require scans independently of main top-k reads.

For prefill, with query dimension `qDim`, the attention work for each group is
`4*qDim*layers*N*min(N/compression,512)`, plus `4*qDim*40*N*min(N,128)` for windows.
Selection adds `2*indexHeads*indexDim*sum(indexers*N*N/compression)` FLOPs, so sparse attention does not erase indexer work.
Like ordinary attention in this calculator, this is a rectangular operation-count approximation rather than an exact causal triangle.
Top-k sorting, extra collective latency, index buffers, compressor state and kernel-specific overhead remain omitted.

### V4.1 Hierarchical Index Selection

The first decoder indexer scans all history; four later decoder indexers score only candidates from at most
2048 blocks of 8 positions (`C=16384`). Encoder indexers still scan their three half-length histories.
Total index positions per decode query are `2.5*S + 4*min(S,C)`, rather than `6.5*S`.
Multiply by index-entry bytes (68 at native FP4) for HBM reads. Stored capacity stays unchanged.
Prefill selection FLOPs replace each limited scan's history length by `min(N/compression,C)`.
At 64K/1M, aggregate index positions fall by approximately 46.2%/60.6%; these are not end-to-end speedups.

This follows the [report's optimized hierarchy](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS2),
not the reference Python path that computes dense index scores before masking. It assumes candidate gathers
avoid full scans; block selection/sorting and candidate-buffer overhead are omitted.
TP replicas still read local index banks while index query-head compute is partitioned by TP.

### V4.1 CED Prefill and Pipeline Stages

CED runs all prompt tokens through 20 encoder layers (8B active parameters) and only the last
`R=min(N,128)` through 20 decoder layers (another 8B). Decode keeps the full 16B activation count.
Prefill linear work is `2*B*(8e9*N+8e9*R)`, without reducing resident model weights or expert-weight coverage.
Consumer attention and index FLOPs use N encoder queries and R decoder queries against the full prompt's banks.
Decoder window replay attends within the replay segment. Encoder selection retains the quadratic `12288*B*N²` term.
For N<=128 this estimate recovers full-depth execution; for long prompts linear work approaches half.
This models the [report's bounded replay](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2), which approximates decoder SWA states.

TP reductions also use N encoder tokens and R decoder tokens, including latency for both layer sets.
With PP, contiguous stages may be imbalanced: compute time is `max(stage FLOPs)/(TP*GPU FLOPS*MFU)`.
Linear parameters are uniform within each phase; consumer layers follow their stage, and index work is apportioned
uniformly within each cache group if PP splits it. PP activation transfer conservatively retains the full-prompt size.
No pipeline bubbles, replay scheduling, extra indexer collectives, prefix-hit reconstruction or DSpark are simulated.
EP remains the existing shared-rank MoE model (`GPUs=TP*PP*DP`, `expert TP=TP/EP`); CED never divides
resident expert weights by the prefill activation ratio. Weight reads and decode communication retain all 40 layers.

### V4.1 Engram Lookup Bandwidth

The 196B Engram table remains fully resident and sharded with non-expert weights. Per-token lookup elements are
`2 layers * 3 N-gram orders * 8 heads * 256 dimensions = 12288`, derived from the pinned configuration.
Decode replaces the table's dense read with `min(tableBytes,B*12288*b_weight)/(TP*PP)` bytes per rank.
This does not reduce VRAM or transformer FLOPs. Models without `ngramLookupParamsPerToken` keep the legacy formula.
No lookup deduplication, locality, host offload/prefetch, table scale bytes or cache-hit performance is modeled;
weight precision remains the user's uniform choice rather than reproducing native mixed formats.

## 4. VRAM Capacity Modeling

In the memory and latency formulas below, B is the per-replica batch = total batch / DP. Compute capacity uses N_gpu/DP GPUs per replica, avoiding double-counting DP.

With the KV cache computation in place, all components of memory usage are accounted for. Per-GPU memory usage:

```
KV_total     = kv_per_token * (N_in + N_out / 2) * B
               └─────┬────┘   └────────┬────────┘   └┬┘
                     │                 │             └ batch size
                     │                 └ steady-state average sequence length per request (input + average half of output)
                     └ KV bytes per token (see §3)

# weight sharding: EP and expertTP partition the same TP ranks
dense:  W_per_gpu = W_bytes / (TP * PP)
MoE:    W_per_gpu = W_nonexpert / (TP * PP) + W_expert / (EP * expertTP * PP)
                 = W_bytes / (TP * PP)       # expertTP = TP / EP

A_attention = Activation / (TP * PP)
A_moe       = 2 * B * N * h * b_act          # MoE (including TP=1); otherwise 0
A_gpu       = max(A_attention, A_moe)
VRAM_per_gpu = W_per_gpu + KV_per_gpu + A_gpu + overhead
# Ordinary: KV_per_gpu = KV_total / (TP * PP); shared KV: see owner/placement model above.
```

- Sharding details and shared TP/EP rules are in §5
- **Activation memory is the sole landing point for the FlashAttention on/off switch**:
  - FlashAttention on: `O(B * N * h)`, grows linearly with sequence length
  - FlashAttention off: attention score matrix `O(B * n_heads * N²)`, causing a memory cliff for long sequences, leading directly to Out Of Memory (OOM)

Feasibility check and back-solving:

```
feasible = VRAM_per_gpu <= VRAM_capacity * (1 - headroom)
           └─────┬─────┘  └──────┬──────┘    └────┬────┘
                 │               │                └ reserved headroom (fragmentation, activation peaks, etc.)
                 │               └ per-GPU physical memory
                 └ actual usage per GPU (see above)

B_max = upper bound on B from the VRAM constraint (reported when infeasible)
```


## 5. Parallelism Modeling = Split Operators + Communication Terms

Tensor Parallelism (TP), Pipeline Parallelism (PP), Expert Parallelism (EP), Data Parallelism (DP) — they look complicated, but they are actually four instances of the same pattern: **split a certain type of memory usage + add a communication cost term**.

| Parallelism | What is Split (Memory Benefit) | What Communication is Added (Cost) | Applicable Scenario |
|---|---|---|---|
| **TP** (size = t) | Weights, KV cache, activations ÷ t | Two full-TP all-reduces per layer (attention + MLP/MoE), message size ∝ `B × N × h` | Intra-node only (relies on high bandwidth); large benefit for prefill / large batch |
| **PP** (size = p) | Weights, KV cache ÷ p (split by layer) | Point-to-point activation transfer between stages (see the generic communication cost model) | Cheap across nodes; pipeline bubble not modeled (see Assumption 5) |
| **EP** (size = e) | Distribute experts by EP; shard each by TP/EP; total divisor stays TP | One full-TP MoE output all-reduce; input already replicated | MoE models only |
| **DP** (size = d) | No splitting (full weight replication) | No communication during inference | Pure throughput × d |
| **PD Disaggregation** | Split by phase, not by model | KV cache moves from prefill pool to decode pool, cost `KV_total / BW_inter-node` | Allows each pool to independently choose optimal parallelism and hardware configuration |

Constraint equation:

```
N_gpu = TP * PP * DP
expertTP = TP / EP              # EP must divide TP
```

### TP and EP Share Stage GPUs (MoE Only)

The calculator uses uniform, disjoint PP stages: each replica has PP stages, each with TP GPUs. Attention TP equals TP. MoE distributes experts by EP and shards each expert by expertTP over the same stage ranks. EP adds neither GPUs nor another expert-weight divisor. DP means independent full-model replicas, distinct from SGLang Attention DP.

Comparison on 8 GPUs (PP=DP=1):

| Layout | expertTP | Expert Weights / GPU | Non-Expert Weights / GPU | MoE Communication |
|---|---|---|---|---|
| TP=8, EP=1 | 8 | W_expert/8 | W_nonexpert/8 | full-TP output all-reduce |
| TP=8, EP=4 | 2 | W_expert/8 | W_nonexpert/8 | full-TP output all-reduce |
| TP=8, EP=8 | 1 | W_expert/8 | W_nonexpert/8 | full-TP output all-reduce |

Attention still communicates across the 8-GPU group. At fixed TP/PP/DP, changing EP leaves ideal memory, weight reads and compute unchanged; the standard output reduction still spans full TP. EP alone cannot resolve OOM. EP=8 with TP=1 is invalid in this model.

PP stages use different GPUs: `TP=8, EP=8, PP=2, DP=1` uses 16 GPUs; `TP=4, EP=4, PP=2` uses 8. [SGLang source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/distributed/parallel_state.py) likewise checks `world_size = TP * PP`; its [EP documentation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/expert_parallelism.mdx) uses `--tp 8 --ep 8` over a shared 8-GPU stage. PD pool GPU counts are calculated separately and added.

This is the calculator's supported placement convention; general systems can express more complex colocated layouts with explicit rank membership. Attention DP, cross-node TP/EP and virtual PP stages are unsupported here. The solver preserves valid DP, clamps EP to a replica divisor that fits within one node, then enumerates TP divisible by EP with PP=N_gpu/(TP*DP), choosing the largest TP that fits VRAM.

### Default Hybrid EP/TP and Automatic Layout

The calculator always uses SGLang's `none` communication path. Users set total GPUs, GPUs per node, DP and EP; expert TP is derived as `TP/EP`, with no backend or expert TP limit options. The solver enumerates TP values within the per-node limit that are divisible by EP, automatically assigns remaining GPUs through `PP = N_gpu / (TP * DP)`, and chooses the largest TP that fits VRAM. PD pools are solved separately; manual layouts use the same topology validation.

### none Path: Replicated Inputs and Full-TP Output Reduction

There is no Attention-DP or sequence-parallel token partitioning in this model. Following the attention TP all-reduce, every rank already holds the same `[B*N, h]` input, so no additional dispatch all-gather is needed. Each rank computes its local experts and expert-TP shards, producing a full-shaped partial output. One full-TP all-reduce combines both expert-TP and EP contributions. This output reduction remains necessary even at EP=TP, expertTP=1.

[SGLang StandardDispatcher](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/token_dispatcher/standard.py) explicitly all-gathers only for a specific DP/FP4 path; [FusedMoE](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/fused_moe_triton/layer.py) uses `tensor_model_parallel_all_reduce` when output reduction is needed. This model selects the ordinary replicated-input path, excluding partitioned-input paths such as DPA.

```
X = (B / DP) * N * h * b_act       # B here is system batch
AR(X,t) = 2*(t-1)/t * X/BW + alpha
T_attention = L * AR(X, TP)
T_moe       = L * AR(X, TP)
T_comm      = T_attention + T_moe + T_pp
```

Ring all-reduce includes both reduce-scatter and all-gather; adding a dispatch all-gather or EP all-to-all would double-count/misrepresent this path. TP=1 has zero communication. `tpCommOverlap` applies to attention reductions, while the historical `epCommOverlap` field applies to MoE output reductions, including EP=1. Dense attention and MLP reductions both use `tpCommOverlap`.

For memory, the MoE boundary retains full input and partial output activation buffers of shape `[B/DP*N,h]`, with an in-place output reduction approximation. These are not divided by TP or PP, nor multiplied by layers or top-k. Take the peak of these buffers and attention temporary activations, rather than summing disjoint peaks. Use N=inputLen for colocated/Prefill pools and N=1 for Decode-only pools. Buffers feed `activationBytes`, OOM, `bMax` and `bMaxFullLen`; Draft/Main alternate, so their activation peaks are combined with max.

Expert GEMM workspace, routing indices, NCCL internal scratch, allocator overhead and imbalance are not modeled precisely. This is a static live-layer buffer estimate, not a measured peak-memory guarantee.

### Generic Communication Cost Model (Bandwidth Term + Latency Term, Both Required)

Communication time is uniformly expressed in LogP form: `T = msg / BW + α × hops`. Modeling only the bandwidth term will systematically misestimate in the small-message decode scenario.

- **TP (ring all-reduce)**:

```
T_ar = n_ar * ( 2(t-1)/t * msg / BW + α )
        └┬┘     └──┬───┘   └┬┘  └┬┘  └┬┘
         │         │        │    │    └ fixed total latency per collective call (including all rounds and hops)
         │         │        │    └ link bandwidth
         │         │        └ message size per call (prefill: B*N*h*b_act; decode: B*h*b_act)
         │         └ total transfer volume for one ring all-reduce (reduce-scatter + all-gather)
         └ Dense/MoE: 2 per layer, both on full TP
```
- **MoE output**: one full-TP all-reduce per layer, combining both EP and expert-TP partials; no extra all-to-all.
- **PP**: point-to-point activation transfer between stages. Each inter-stage link transfers the entire batch's hidden state `B × N_in × h × b_act`; `(pp-1)` links operate in parallel, so makespan = `B × N_in × h × b_act / BW`. Bandwidth is selected heuristically: "single-node → intra-node, multi-node → inter-node." Pipeline fill/drain (bubble) is not modeled (see Assumption 5); P2P latency is a low-order term and is omitted
- **PD Disaggregation**: one-shot KV cache transfer, `KV_total / BW_inter-node`

Two physical details are worth expanding on:

**1. Per-hop latency α must be modeled separately.** Communication time = bandwidth term + `α × hops`. The bandwidth term only accounts for moving bytes; each step's handshake (doorbell transaction, DMA initiation, switch forwarding, completion synchronization) is a fixed cost independent of message size. The small-message world is dominated by hops — the most direct evidence is that NCCL switches algorithms by message size: large messages use ring (bandwidth-optimal, latency `2(t-1)` steps), small messages use tree (latency `2×log₂(t)` steps: bottom-up reduce `log₂(t)` + top-down broadcast `log₂(t)`). For t=64, that is 126 steps vs 12 steps — a full order of magnitude difference in small-message latency. Two refinements: NCCL actually uses double binary tree (two complementary trees each moving half the data, bandwidth near ring, latency stays logarithmic); on NVSwitch hardware, NVLS (NVLink SHARP) reduces within the switch, further collapsing to about 1 hop.

- **Modeling implication**: the effective hop count for small messages is determined by algorithm / hardware (ring / tree / NVLS auto-switch), and cannot be accurately derived from first principles; this document directly measures the target machine's small-message (8-byte) all-reduce **total latency** using `nccl-tests` during calibration, as a single constant `α_collective(t, topology)`, without per-hop decomposition.
- During the decode phase, TP messages are extremely small (`B × h`); communication time is dominated by α rather than bandwidth — this is precisely the quantitative source of "TP is disadvantageous at small batch sizes." The crossover point is `msg = α_total × BW` (roughly MB-scale intra-node): above it, bandwidth dominates; below it, latency dominates.
- **α numerical modeling**: measured intra-node 8-GPU small-message all-reduce **total latency** is ~6–11 μs (NCCL 2.27 reports ~6.3 μs; LL/LL128 protocol ~1–2 μs per step); IB NDR point-to-point hardware latency <1 μs. α is a calibration parameter: use nccl-tests on the target machine to measure small-message latency for calibration; IDEAL mode uses α=0, outputting a strict pure-bandwidth upper bound.

**2. Message precision uses activation precision `b_act`** (typically bf16), independent of weight quantization precision `b_w`: INT4 weights do not make all-reduce messages smaller.


## 6. Latency Modeling

With the infrastructure in place (derived constants, KV cache model, VRAM check, parallelism/communication model), latency computation is just plugging everything together.

**TTFT (prefill, compute axis):**

```
FLOPs_prefill = B * N_in * flops_per_token + 4 * L * N_in^2 * (q_heads * head_dim) * B
                └────────┬───────────────┘   └─────────────────┬─────────────────────┘
                         │                                     └ attention quadratic term (QK^T + AV): the only term
                         │                                        that grows quadratically with sequence length
                         │                                        (independent of FlashAttention, see §2)
                         └ matrix multiplication term: total token count × FLOPs per token

T_compute = FLOPs_prefill / ((N_gpu / DP) * Peak_FLOPs * MFU)
                            └────────────┬────────────┘
                                         └ per-replica effective compute (GPU count / DP × per-GPU peak × utilization)

T_comm = attention/MLP all-reduce per layer + PP P2P
TTFT   = T_compute + non_overlapped_comm (+ KV transfer if PD-disaggregated)
```

**TPOT (decode, bandwidth axis):**

```
bytes_per_step = W_read_per_step / (t * p) + KV_read_per_gpu
# KV_read_per_gpu = B * kv.readBytesPerGpu(S_history, layout)
# Ordinary: equivalent to kv_per_token / (t*p) * S_history * B, subject to window caps.

T_step = bytes_per_step / BW_eff + T_comm_exposed
         └───────┬──────┘ └─┬─┘    └───┬───┘
                 │          │          └ TP communication time (see §5 generic formula)
                 │          └ per-GPU effective memory bandwidth (= gpu.bwGbps × bwEffDecode)
                 └ total bytes read per GPU per step

TPOT = ITL = T_step
```

**MoE note**: the first term is not the full weight count. Non-expert weights (attention, shared expert, embedding) must be read every step; expert weight reads depend on the batch's expert coverage `1 - (1 - k/E)^B` — when B is small, only top-k hit experts are read; as B increases, it approaches the full expert set. This coverage is a **hard lower bound on per-step reads that pipelining cannot reduce**: the current step must finish computing FFN for all B tokens before proceeding to the next step, and hit experts must be read at least once; overlap can only hide latency, not reduce bytes, and decode is precisely bottlenecked by bytes (bandwidth). The only way to go below this is cross-step expert caching (which relies on routing locality); this document does not model it and assumes full re-read per step. Dense models do not have this issue; `W_read_per_step = W_bytes` always holds.

**TP note**: during the decode phase, TP all-reduce messages are very small (`B × h`); communication is latency-limited rather than bandwidth-limited — this is precisely the source of "TP being disadvantageous at small batch sizes." TP's benefit for decode lies in aggregating multi-GPU HBM bandwidth; whether the tradeoff is worthwhile is automatically computed by the model.

### Speculative Decoding

Speculative Decoding uses a small, fast draft model to first autoregressively generate γ candidate tokens, then the main model verifies them all in parallel. Accepted tokens are kept; rejected ones are re-drafted from the divergence point.

```
expected_tokens_per_cycle = γ * acceptance_rate + 1
                            └┬┘  └────┬─────┘    └┬┘
                             │        │            └ the verification step itself also produces 1 confirmed token
                             │        └ acceptance rate of draft tokens (depends on draft model quality)
                             └ number of draft steps (1 token per step)

cycle_time = γ * draft_step_ms + verify_step_ms
             └┬┘  └─────┬────┘    └─────┬────┘
              │         │               └ main model verification step (1 forward pass, equivalent to 1 decode step)
              │         └ time per draft model step (typically much less than the main model)
              └ proposal length

TPOT_sd = cycle_time / expected_tokens_per_cycle
```

Key tradeoff: the larger γ is, the more expected tokens per cycle, but acceptance rate decreases as γ increases (probability of draft diverging from the main model accumulates), and the verification step's memory and compute overhead remain the same. The optimal γ depends on how close the two models' distributions are. Both models must reside in memory simultaneously; the VRAM check must additionally account for the draft model weights.


## 7. Metric Summary: Throughput and End-to-End Latency

The final step is to chain the prefill and decode times together to obtain system-level metrics:

**PD Disaggregated mode** (each phase has a dedicated GPU pool, no contention):

```
E2E_latency = TTFT + N_out * TPOT
              └┬┘    └────┬─────┘
               │          └ total decode time (time per step × output length)
               └ first token latency (= prefill compute + exposed portion of KV transfer)
```

**Non-PD mode** (two phases share GPUs, probabilistic contention):

```
TTFT_eff = TTFT + ρ_decode * TPOT * N_out / 2
           └┬┘    └───────────┬──────────────┘
            │                 └ expected wait when prefill randomly lands in the decode phase
            │                        (ρ_decode = fraction of GPU time occupied by decode)
            └ pure prefill compute time

TPOT_eff = TPOT + ρ_prefill * TTFT / 2
           └┬┘    └────────┬──────────┘
            │              └ expected wait when a decode step randomly lands in the prefill phase
            │                      (ρ_prefill = fraction of GPU time occupied by prefill)
            └ pure decode single-step time

E2E_latency = TTFT_eff + N_out * TPOT_eff
```

Where `ρ_prefill` and `ρ_decode` are derived from `prefillRatio` (`r`) and each phase's throughput rate (see §1, Assumption 3).

**Throughput (common to both modes)**:

```
throughput = B * N_out / E2E_latency      # output tokens per second
             └────┬───┘   └────┬────┘
                  │            └ total time (substituting the E2E of the corresponding mode)
                  └ total output tokens (macroscopic throughput = total output ÷ total time)
```

Two perspectives — microscopic and macroscopic — must be distinguished to avoid conceptual confusion during modeling:

- **Microscopic perspective (Per-Request Latency)**: how long a single request spends from arrival to departure. Core metrics are TTFT and TPOT, corresponding to user experience and Service Level Agreements (SLA).
- **Macroscopic perspective (System Throughput)**: how many effective tokens this set of GPUs produces per second. Core metric is output tokens/sec, corresponding to hardware utilization and cost-effectiveness.

### Utilization Metrics

In addition to latency and throughput, the calculator also outputs two utilization metrics to help identify which resource axis is the system bottleneck:

- **Prefill compute utilization**: actual FLOPS/s ÷ peak FLOPS/s. Below the MFU calibration value indicates communication or scheduling is dragging performance down; approaching 1 indicates compute is the bottleneck.
- **Decode bandwidth utilization**: actual bytes/s ÷ peak bytes/s. Below the `bwEffDecode` calibration value indicates exposed communication or insufficient KV cache reads; approaching 1 indicates bandwidth is the bottleneck.

### A Key Insight: Switches Only Change Constants, Not the Modeling Structure

Looking back, the entire framework has a very important property — all "scenario switches" do not change the computation flow; they only change certain values on the four axes:

| Switch | Which Axis is Affected | Manifestation in the Model |
|---|---|---|
| FlashAttention on / off | Capacity axis | Off: activations introduce an `O(B * n_heads * N²)` term, causing a memory cliff for long sequences (prone to OOM); FLOPs are unaffected |
| Quantization precision | Capacity axis + both phase times | Choosing precision simultaneously determines two quantities: `b_w` (scales `W_bytes`) and the `Peak_FLOPs` column for the corresponding GPU data type (bf16 / fp8 / int4 / fp4); KV cache quantization is controlled independently by `b_kv` |
| PD Disaggregation | Communication axis | TTFT adds KV cache transfer term; prefill / decode pools use independent parallel layouts |
| MoE | Derived constants | `W_bytes` includes all experts, `flops_per_token` uses active parameters; EP becomes optional |
| Speculative Decoding | Bandwidth axis (decode) | TPOT is replaced by `(γ × draft_step + verify_step) / (γ × α + 1)`; VRAM additionally includes draft model weights |
| PD / Non-PD coexistence mode | Latency axis | TTFT / TPOT add expected wait from the other phase (see §1, Assumption 3) |

This means: adding a new scenario switch (e.g., supporting some new attention variant in the future) only requires identifying which axis it affects and which value it changes; the entire computation flow remains unchanged.


## 8. Calibration Methodology

The modeling computations above use theoretical peak upper bounds (compute fully saturated, bandwidth fully saturated, communication perfectly overlapped). Pure peaks are strict upper bounds, typically several times higher than measured values, so the following **physical-layer** efficiency constants are provided for user adjustment:

- `mfuPrefill`: actual compute utilization during the prefill phase
- `bwEffDecode`: effective memory bandwidth utilization during the decode phase
- `commEffIntra` / `commEffInter`: intra-node / inter-node communication bandwidth efficiency
- `tpCommOverlap` / `epCommOverlap` / `ppCommOverlap`: compute-communication overlap coefficients for each parallelism method (1 = fully hidden, 0 = fully exposed)
- `alphaIntraMs` / `alphaInterMs`: fixed latency for small-message collective communication (IDEAL mode uses 0)

Calibration only introduces hardware / physical-layer corrections; **it does not introduce engine-level calibration factors for frameworks like vLLM / SGLang** — their steady-state throughput assumes continuous batching, which is not comparable to this model's single-batch assumption (see Appendix). Single-node can fit these constants using measured data; the parameter space is small, making calibration a well-conditioned problem. Multi-node does not pursue precision; it only introduces an additional correction factor for communication volume / hop count, limited to linear or at most quadratic form (corresponding to Simplifying Assumption 4 in §1).

### Calibration Parameter Fitting

We have collected publicly available measured data (NVIDIA series, with source links and protocol classification) in [`src/data/calibration`](../src/data/calibration). Based on this model, we computed both ideal and calibrated values and compared them against measured results. Detailed data is available in the [calibration README](../calibration/README.md).

Based on the above comparison, we fitted the following set of calibration presets as the calculator's defaults (adjustable manually in the UI, with the option to reset to ideal values):

```
mfuPrefill:            0.6       # anchor: ~0.17 (llama.cpp) / ~0.5 (TRT-LLM), conservative value chosen
bwEffDecode:           0.55      # anchor: ~0.53
commEff(Intra/Inter):  0.9       # typical NCCL large-message efficiency; no nccl-tests measured anchor yet
(TP/Ep/PP)CommOverlap: 0.5       # conservative starting point; can be increased with measured data
alphaIntraMs:          0.01      # ~10μs (NVLink small-message all-reduce total latency)
alphaInterMs:          0.03      # ~30μs (InfiniBand small-message all-reduce total latency)
```

## 9. Calculator Demo

Theory is done — let's try it hands-on.

![demo](../assets/demo.gif)

- → **Try it online**: [llm-inference-calculator](https://llm-inference-calculator-delta.vercel.app/)
- → **Source code**: [GitHub](https://github.com/hny0305lin/llm-inference-calculator) (Star ⭐ and PR contributions welcome)


## Appendix: Modeling Problem Archive

**Question 1: When prefill and decode coexist, how is GPU throughput computed? Take the slowest? Pipeline? Or concurrent?**

Conclusion: it depends on the execution mode. In PD Disaggregated mode, the two phases run strictly sequentially on their respective GPU pools, `E2E = TTFT + N_out × TPOT`. In Non-PD (Colocated) mode, the two phases share GPUs, and a probabilistic contention model estimates each phase's expected wait (see §1, Assumption 3); the formula form is unchanged but TTFT and TPOT already include contention overhead. True "mixed concurrent execution" requires a continuous batching system (such as SGLang / vLLM runtime scheduling), which is outside the scope of this project.

**Question 2: Is SGLang's benchmark throughput directly computed?**

Conclusion: SGLang's reported throughput comes from steady-state measurements under continuous batching with many requests mixed and continuously filling the hardware. This is a different premise from this project's single-batch serial model; the numbers are not directly comparable.
