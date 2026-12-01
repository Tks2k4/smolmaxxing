# inkling-metal — 26.4B Looped MoE at 15–17 tok/s on an 8 GB Apple M1

A custom, standalone Objective-C++ / Metal inference engine for **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (`inkling2_loop`, 26.4B total / ~5.4B effective active parameters across 48 logical layer visits) on an **8 GB Apple M1** (68.25 GB/s unified memory, 8-core GPU), streaming MoE experts from SSD.

Stock `llama.cpp` decodes `Inkling-2-Mini-UD-IQ1_S.gguf` (7.2 GiB) on this 8 GB MacBook Pro at **0.17 tok/s**. `inkling-metal` pushes it to **14.9–17.1 tok/s decode** (**88–100x over stock llama.cpp**, **4.1–4.7x over our initial exact Metal engine**) and **34.5 tok/s long prefill**.

## Measured Results (Apple M1, 8 GB RAM)

Model: `unsloth/Inkling-2-Mini-GGUF` (`Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf`, 7.2 GiB). All quality metrics evaluated token-by-token over 414 held-out positions (`golden/heldout.txt`) against the `llama.cpp` reference (`ppl 3.639`).

| Mode / Configuration | 64-tok Decode | 128-tok Prefill | 1280-tok Prefill | 414-pos PPL (golden `3.639`) | Top-1 Agree | Mean KL |
|---|---:|---:|---:|---:|---:|---:|
| Stock `llama.cpp` (8 GB M1) | `0.17 tok/s` | — | — | `3.639` | `100%` | `0.0000` |
| Patched `llama.cpp` (MoE stream) | `2.2–2.45 tok/s` | `~5 tok/s` | `~8 tok/s` | `3.639` | `100%` | `0.0000` |
| `inkling-metal` exact baseline (`2048 MiB`) | `3.66 tok/s` | `10.7 tok/s` | `22.9 tok/s` | `3.637` | `98.1%` | `0.0019` |
| `+ INK_CACHE_PRIOR=0.15` (CPU route, `2048 MiB`) | `4.47 tok/s` | `12.0 tok/s` | — | `3.624` (−0.4%) | `93.7%` | `0.0242` |
| **`+ INK_GPU_ROUTE=1 INK_CACHE_MIB=3072 INK_CACHE_PRIOR=0.05`** (top-8) | **`11.99 tok/s`** | **`13.2 tok/s`** | — | **`3.753` (+3.1%)** | **`88.9%`** | **`0.0651`** |
| **`+ INK_ATTN_Q4=1 INK_LM_Q4=1`** (top-8, `3200 MiB`) | **`14.90 tok/s`** (`16.5` warm) | **`13.5 tok/s`** | **`34.5 tok/s`** | **`3.820` (+5.0%)** | **`85.5%`** | **`0.0831`** |
| **`+ INK_TOPK=7`** (`Q4_0` resident, `3200 MiB`) | **`15.32 tok/s`** | **`13.5 tok/s`** | — | — | — | — |
| **`+ INK_PROB_TAU=0.12`** (dynamic top-K, min 4 experts) | **`17.11 tok/s`** | **`13.3 tok/s`** | — | `~4.10` (at `0.10`) | `82.6%` | `0.1673` |

## How It Works

`inkling-metal` implements the full `inkling2_loop` forward pass natively in Objective-C++ and Metal (`src/engine.mm`, `kernels/inkling.metal`), reusing only `ggml-base` for GGUF metadata and flattened `ggml` Metal mat-vec/mat-mat kernels (`ggml_mv.metal`) for standard quantized projections.

Key optimizations:
1. **1-Command-Buffer/Token GPU-Side Routing (`INK_GPU_ROUTE=1`)**:
   - Replaces 48 CPU↔GPU router syncs per token with a single `ink_gpu_route` kernel reading a lock-free shared residency table (`b_slot_tbl`), cutting command buffers from `49/tok → 1/tok` and GPU wait overhead from `22.8 ms → 1.9 ms/tok`.
   - On a cache miss, substitutes the next-highest-scoring resident expert for the current token and logs the true missed expert for async background `IOPool` prefetching during the next token (`0.00 s` critical-path SSD read).
   - Passes `ink_mix` arena indices inline via `[enc setBytes:]` to avoid cross-layer buffer races inside the single command buffer.
2. **Cache-Prior Routing (`INK_CACHE_PRIOR=lambda`)**:
   - Adds `+lambda` to the sigmoid router selection score for experts already resident in RAM (while keeping routing probabilities `prob[x]` unmodified). On a `2048 MiB` cache alone, `lambda=0.15` lifts hit rate from `87.1% → 96.5%` (3.3x fewer SSD bytes) at `ppl 3.624` vs golden `3.639`.
3. **In-Memory Resident Weight Requantization (`INK_ATTN_Q4=1`, `INK_LM_Q4=1`)**:
   - Converts `Q8_0`/`Q6_K`/`Q5_K` attention projections (`wq, wk, wv, wo, wgate, rel`), `loop_*_ctrl_*`, and optionally `output.weight` to `Q4_0` on load.
   - Frees **300 MiB** of resident RAM (`935 → 635 MiB`, allowing a larger `3200 MiB` expert cache) and brings non-expert compute down to **`25.4 ms/tok`** (~50–52 GB/s, 75% of M1's peak 68.25 GB/s DRAM bus).
4. **Fused `half4` + `uchar4` `gate_up + situ` Decode Kernels**:
   - Custom Metal kernels (`ink_moe_gu_situ_{iq1_s,iq2_xs,iq2_s}`) fuse `gate` and `up` projections with `SITU` activation using FP16 vector math and zero-shift `uchar4` unpacking (`1.1–1.6x` faster microkernels, eliminating intermediate `b_gu` traffic and `ink_situ` dispatches).
5. **Concurrent Compute Encoder (`MTLDispatchTypeConcurrent`)**:
   - Explicit buffer barriers only at true data-dependency boundaries, overlapping independent QKV/gate/rel/sink projections, K/V short convolutions, L2-clips, and norms (cutting prefill GPU wait by 16%).
6. **5 MiB Decode Token-Embedding Cache**:
   - Keeps the `token_embd.weight` (`IQ4_XS`) table on disk with a 4096-row RAM cache + direct `pread` on miss to avoid contending with `IOPool` expert reads.
7. **Batched Speculative Verify & State Rollback (`eval_verify` + `rollback`)**:
   - GPU-routed deduplicated batched MoE (`T <= 4`) + `ink_conv_trace` short-conv history rollback (verified `3/3` bit-exact argmax match after rollback).

### Hardware Ceiling Note (Base M1, 68.25 GB/s)

With non-expert `Q4_0` weights already running at `~50–52 GB/s` (`25.4 ms/tok`) and `830 MB/tok` of top-8 experts (`36.0 ms/tok` at `23 GB/s` on IQ2/Q2_0, or `16.0 ms/tok` at a theoretical `52 GB/s`), the physical single-token DRAM bandwidth floor for `Inkling-2-Mini` (48 logical visits, 3 required loop passes — `INK_PASSES=2` collapses perplexity to `7.19`) on base M1 is **`~41 ms/tok` (~24 tok/s)**.

## Build

Requires macOS with Apple Silicon, Xcode Command Line Tools, CMake, and a built `llama.cpp` checkout (with `inkling2_loop` support) for `libggml-base` and shader flattening:

```bash
cd inkling-metal
cmake -B build -DLLAMA_DIR=/path/to/llama.cpp
cmake --build build -j4
```

## Run

```bash
MODEL=/path/to/Inkling-2-Mini-UD-IQ1_S.gguf

# Best balanced full top-8 (14.9 tok/s decode, 34.5 tok/s long prefill)
INK_ATTN_Q4=1 INK_LM_Q4=1 INK_GPU_ROUTE=1 INK_CACHE_MIB=3200 INK_CACHE_PRIOR=0.05 INK_DECODE=64 \
  ./build/ink-check bench "$MODEL" golden/logits_text128.bin

# Highest quality >10 tok/s (12.0 tok/s decode, +3.1% ppl, 88.9% top-1)
INK_GPU_ROUTE=1 INK_CACHE_MIB=3072 INK_CACHE_PRIOR=0.05 INK_DECODE=64 \
  ./build/ink-check bench "$MODEL" golden/logits_text128.bin

# Peak decode (17.1 tok/s with dynamic probability-threshold top-K)
INK_ATTN_Q4=1 INK_LM_Q4=1 INK_GPU_ROUTE=1 INK_CACHE_MIB=3200 INK_CACHE_PRIOR=0.05 INK_PROB_TAU=0.12 INK_DECODE=64 \
  ./build/ink-check bench "$MODEL" golden/logits_text128.bin

# Exact mode (default, 0% routing approximation)
INK_CACHE_MIB=2048 INK_DECODE=32 \
  ./build/ink-check bench "$MODEL" golden/logits_text128.bin
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `INK_CACHE_MIB` | `1024` | Expert cache RAM budget in MiB (recommended `3072–3200` on 8 GB M1) |
| `INK_GPU_ROUTE` | `0` | `1` enables 1-CB/token GPU-side routing with resident substitution & async prefetch |
| `INK_CACHE_PRIOR` | `0.0` | Router bias added to resident experts (recommended `0.05` with `INK_GPU_ROUTE=1`, `0.15` without) |
| `INK_ATTN_Q4` | `0` | `1` requantizes resident attention + loop control weights to `Q4_0` on load (−300 MiB RAM) |
| `INK_LM_Q4` | `0` | `1` requantizes `output.weight` (LM head) to `Q4_0` on load |
| `INK_TOPK` | `8` | Active experts per layer visit (`1..8`) |
| `INK_PROB_TAU` | `0.0` | Dynamic top-K share threshold (e.g. `0.10–0.12` with `INK_MIN_K=4`) |
| `INK_UB` | `256` | Prefill microbatch size (`1024` for 34.5 tok/s on 1280-tok prompts) |
| `INK_PROF` | unset | Set to `1` for per-stage Metal GPU timestamp attribution |

## Files

- `src/engine.h`, `src/engine.mm` — Objective-C++ / Metal inference engine, SSD `IOPool`, LRU expert cache, GPU routing & batched verify
- `kernels/inkling.metal` — custom Metal shaders (attention, conv, depth-mix, SITU, fused `half4` MoE, GPU router, batched verify)
- `tools/ink_check.mm` — activation verifier, greedy checker, benchmark, quality evaluator, autotuner, and `vbench`
- `tools/golden.cpp`, `golden/run_golden.sh` — `llama.cpp` reference capture scripts and prompts
- `tools/ioprobe.cpp` — raw `F_NOCACHE` SSD queue-depth & read-size probe
- `PLAN.md` — full experiment log (P0–P5)
- `reports/`, `research_notes/` — architecture analysis, roofline study, and literature notes
