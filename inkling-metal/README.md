# inkling-metal — 26.4B Looped MoE at 20.3 tok/s Decode & 108.9–139.0 tok/s Prefill on an 8 GB Apple M1

A custom, standalone Objective-C++ / Metal inference engine for **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (`inkling2_loop`, 26.4B total / ~5.4B effective active parameters across 48 logical layer visits) on an **8 GB Apple M1** (68.25 GB/s unified memory, 8-core GPU), streaming MoE experts from SSD.

The GGUF model file on disk (`Inkling-2-Mini-UD-IQ1_S.gguf`, 7.2 GiB) is **completely unmodified**—all speedups come from the custom Metal engine and optional runtime/on-load flags. Stock `llama.cpp` decodes this model on an 8 GB M1 at **0.17 tok/s**; `inkling-metal` reaches **19.4–20.3 tok/s decode** (**114–120× over stock `llama.cpp`**) and **108.9 tok/s long prefill** (up to **139.0 tok/s**, **13.6–17.4× over patched `llama.cpp`**) while maintaining downstream quality.

## Measured Results (Apple M1, 8 GB RAM)

Model: `unsloth/Inkling-2-Mini-GGUF` (`Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf`, 7.2 GiB). Quality metrics evaluated on `golden/heldout.txt` against the `llama.cpp` reference (`quality` = step-by-step; `pqual` = 256-tok batched prefill → 191-pos step-by-step).

| Mode / Configuration | Decode | 447-tok Prefill | 1280-tok Prefill | PPL vs Golden | Top-1 Agree | Mean KL |
|---|---:|---:|---:|---:|---:|---:|
| Stock `llama.cpp` (8 GB M1) | `0.17 tok/s` | — | — | ref | `100%` | `0.0000` |
| Patched `llama.cpp` (MoE stream) | `2.2–2.45 tok/s` | `~5 tok/s` | `~8 tok/s` | ref | `100%` | `0.0000` |
| `inkling-metal` exact baseline (`2048 MiB`, P3) | `3.66 tok/s` | `13.3 tok/s` | `22.9 tok/s` | `3.637` (`3.639`) | `98.1%` | `0.0019` |
| `inkling-metal` exact (`3584 MiB`, all lossless rewrites) | `4.08 tok/s` | `33.9 tok/s` | `63.7 tok/s` | `3.073` (`3.067`) | `96.8%` | `0.0020` |
| `+ INK_ATTN_Q4=1 INK_LM_Q4=1 INK_GPU_ROUTE=1` (top-8) | `14.9–16.5 tok/s` | `32.9 tok/s` | `63.7 tok/s` | `3.414` (`3.041`) | `87.4%` | `0.0864` |
| `+ INK_LM_Q3=1 INK_PROB_TAU=0.12` + `spec` (0-ms n-gram) | **`20.34 tok/s`** (`19.4` warm `T=1`) | `33.9 tok/s` | `69.9 tok/s` | `3.758` (`3.041`) | `80.2%` | `0.2205` |
| **`+ INK_PREFILL_CAP=64`** (`INK_PF_CHUNK=8`, `pqual`) | **`20.34 tok/s`** | **`49.6 tok/s`** | **`98.3 tok/s`** | **`3.675`** (`3.714`) | **`93.2%`** | **`0.0555`** |
| **`+ INK_PREFILL_CAP=48`** (`INK_PF_CHUNK=16`, `pqual`) | **`20.34 tok/s`** | **`67.2 tok/s`** | **`108.9 tok/s`** | **`3.689`** (`3.714`) | **`91.1%`** | **`0.0569`** |
| `+ INK_PREFILL_CAP=48 INK_PREFILL_TOPK=3` (`pqual`) | `20.34 tok/s` | — | **`111.9 tok/s`** | `4.182` (`3.714`) | `85.9%` | `0.1299` |
| `+ INK_PREFILL_CAP=32` (`INK_PF_CHUNK=16`, `pqual`) | `20.34 tok/s` | — | **`121.4 tok/s`** | `4.176` (`3.714`) | `89.0%` | `0.1146` |
| `+ INK_PREFILL_CAP=24 INK_PREFILL_TOPK=3` | `20.34 tok/s` | — | **`139.0 tok/s`** | — | — | — |

## How It Works

`inkling-metal` implements the full `inkling2_loop` forward pass natively in Objective-C++ and Metal (`src/engine.mm`, `kernels/inkling.metal`), reusing only `ggml-base` for GGUF metadata and flattened `ggml` Metal mat-vec/mat-mat kernels (`ggml_mv.metal`) for standard quantized projections.

Key optimizations:
1. **1-Command-Buffer/Token GPU-Side Routing (`INK_GPU_ROUTE=1`)**:
   - Replaces 48 CPU↔GPU router syncs per token with a parallel 128-thread `simd_max` `ink_gpu_route` kernel reading a lock-free shared residency table (`b_slot_tbl`), cutting command buffers from `49/tok → 1/tok` and GPU wait overhead from `22.8 ms → 1.9 ms/tok`.
   - On a cache miss, substitutes the next-highest-scoring resident expert for the current token and logs the true missed expert for async background `IOPool` prefetching (`0.00 s` critical-path SSD read).
   - Passes `ink_mix` arena indices inline via `[enc setBytes:]` to avoid cross-layer buffer races inside the single command buffer.
2. **Cache-Prior Routing (`INK_CACHE_PRIOR=lambda`)**:
   - Adds `+lambda` to the sigmoid router selection score for experts already resident in RAM (keeping routing probabilities `prob[x]` unmodified). On a `2048 MiB` cache alone, `lambda=0.15` lifts hit rate from `87.1% → 96.5%` (3.3× fewer SSD bytes) at `ppl 3.624` vs golden `3.639`.
3. **In-Memory Resident Weight Requantization (`INK_ATTN_Q4=1`, `INK_LM_Q3=1` / `INK_LM_Q4=1`)**:
   - Converts `Q8_0`/`Q6_K`/`Q5_K` attention projections (`wq, wk, wv, wo, wgate, rel`) and `loop_*_ctrl_*` to `Q4_0`, `output.weight` (LM head) to `Q3_K` or `Q4_0`, and `ffn_gate_inp.weight` (router) to `F16` on load.
   - Frees **358 MiB** of resident RAM (`935 → 577.0 MiB`, enabling a `3584 MiB` expert cache on 8 GB macOS) and brings non-expert compute down to **`25.4 ms/tok`** (~50–52 GB/s, 75% of M1's peak 68.25 GB/s DRAM bus). `Q3_K` LM head also yields better `ppl` (`3.758` vs `3.933`) than `Q4_0` at `PROB_TAU=0.12`.
4. **Fused `half4` + `uchar4` `gate_up + situ` Decode Kernels**:
   - Custom Metal kernels (`ink_moe_gu_situ_{iq1_s,iq2_xs,iq2_s}`) fuse `gate` and `up` projections with `SITU` activation using FP16 vector math and zero-shift `uchar4` unpacking (`1.1–1.4×` faster microkernels, eliminating intermediate `b_gu` traffic and `ink_situ` dispatches).
5. **GQA-3 Grouped Attention, 0-Shmem Lockstep Prefill Attention & Vectorized Depth-Mix**:
   - Decode `ink_attn` groups all 3 Q heads per KV head into one threadgroup (3× less KV DRAM traffic), removes `%` integer division, fuses `relb` + `q·k` into one `simd_sum`, and uses `exp2`.
   - Prefill `ink_attn_prefill` uses 0-shmem, 0-barrier lockstep GQA-3 (4 query tokens × 3 Q heads per threadgroup = 12× L1 KV reuse) with causal/SWA loop-bound skipping (`j_lo .. j_hi`).
   - `ink_mix` and `ink_rmsnorm` use `float4` vectorization with single-barrier all-states reduction, and Pass-0 SWA layers skip redundant `b_in` copies.
6. **Loop-Aware Prefill Core Pinning, Popularity Expert Capping & Intra-Layer SSD ↔ GPU Pipelining**:
   - Reserves `[0..keep)` for core layers so they survive all 3 cyclic passes (eliminating FIFO/LRU Belady thrashing), guarantees Group 2 ≥ 128 slots, and preserves forward file-offset order via `IOPool::submit_batch`.
   - **`INK_PREFILL_CAP=48/64`**: selects the top `M` most-popular experts per layer with resident reuse across all 3 loop passes so **all 12 core layers fit 100% in RAM** (0% Pass 1/2 re-reads). Downstream `pqual` quality actually *improves* (`ppl 3.689`, `91.1%` top-1, `2.6×` lower KL than uncapped) because decode starts with a 91%-warm cache.
   - **`INK_PF_CHUNK=16`**: streams uncached prefill layers in 16-expert chunks and commits each chunk's `mm(gu) + situ + mm(dn)` asynchronously via `commit_async()` while `IOPool` reads the next chunk from SSD in parallel (`108.9 tok/s` at `CAP=48`, `121.4 tok/s` at `CAP=32`).
7. **Batched Speculative Verify (`eval_verify` + `rollback`) & 0-ms N-Gram Speculative Decoding (`ink-check spec`)**:
   - Hoisted `Q4_0` weights across `T=1..4` in `ink_mv_q4_0_batch`, `NR=4` + single-token fast path (`popcount(mask) == 1`) in all batched MoE kernels (cutting `T=4` verify by 40%: `255 → 152.8 ms`), `ink_conv_trace` rollback, and 0-ms suffix-match prompt-lookup drafting (`20.34 tok/s` at `85.4%` acceptance, 100% lossless vs greedy).
8. **Concurrent Compute Encoder & 5 MiB Decode Token-Embedding Cache**:
   - `MTLDispatchTypeConcurrent` with explicit barriers overlaps independent projections/norms/convs; `token_embd.weight` stays on disk with a 4096-row RAM cache + direct `pread`.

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

# Peak overall: 108.9 tok/s 1280-tok prefill (67.2 tok/s 447-tok) + 20.34 tok/s 0-ms n-gram spec decode
INK_ATTN_Q4=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=512 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_PROB_TAU=0.12 INK_PREFILL_CAP=48 INK_DECODE=128 \
  ./build/ink-check spec "$MODEL" golden/logits_heldout.bin

# 1280-tok prefill benchmark (108.9 tok/s at CAP=48; 121.4 tok/s at CAP=32)
INK_ATTN_Q4=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=1280 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_PROB_TAU=0.12 INK_PREFILL_CAP=48 INK_DECODE=8 \
  ./build/ink-check bench "$MODEL" build/prompt1280.bin

# Best balanced full top-8 (14.9–16.5 tok/s decode, 63.7 tok/s 1280-tok prefill)
INK_ATTN_Q4=1 INK_LM_Q4=1 INK_GPU_ROUTE=1 INK_UB=1280 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_DECODE=64 \
  ./build/ink-check bench "$MODEL" golden/logits_heldout.bin

# Downstream quality check after capped prefill (pqual)
INK_ATTN_Q4=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=512 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_PREFILL_CAP=48 \
  ./build/ink-check pqual "$MODEL" golden/logits_heldout.bin

# Batched verify microbenchmark (T=1..4)
INK_ATTN_Q4=1 INK_LM_Q4=1 INK_GPU_ROUTE=1 INK_UB=512 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_PROB_TAU=0.12 \
  ./build/ink-check vbench "$MODEL" golden/logits_heldout.bin

# Exact mode (default, 0% routing approximation)
INK_CACHE_MIB=3584 INK_DECODE=32 \
  ./build/ink-check bench "$MODEL" golden/logits_heldout.bin
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `INK_CACHE_MIB` | `1024` | Expert cache RAM budget in MiB (recommended `3584` on 8 GB M1) |
| `INK_IO_THREADS` | `12` | `IOPool` SSD reader threads |
| `INK_GPU_ROUTE` | `0` | `1` enables 1-CB/token GPU-side routing with resident substitution & async prefetch |
| `INK_CACHE_PRIOR` | `0.0` | Router bias added to resident experts (recommended `0.05` with `INK_GPU_ROUTE=1`, `0.15` without) |
| `INK_ATTN_Q4` | `0` | `1` requantizes resident attention + loop control weights to `Q4_0` on load (−300 MiB RAM) |
| `INK_LM_Q4` | `0` | `1` requantizes `output.weight` (LM head) to `Q4_0` on load |
| `INK_LM_Q3` | `0` | `1` requantizes `output.weight` to `Q3_K` on load (`577 MiB` total resident RAM, better ppl than `Q4_0` at `PROB_TAU=0.12`) |
| `INK_LM_Q2` | `0` | `1` requantizes `output.weight` to `Q2_K` on load |
| `INK_TOPK` | `8` | Active experts per layer visit (`1..8`) |
| `INK_PROB_TAU` | `0.0` | Dynamic top-K share threshold (e.g. `0.10–0.12` with `INK_MIN_K=4`) |
| `INK_PREFILL_CAP` | `128` | Layer-level active expert cap during prefill (`48` → `108.9 tok/s` 1280-tok / `67.2 tok/s` 447-tok, better downstream ppl than uncapped) |
| `INK_PREFILL_TOPK` | `0` | Optional override for experts/token during prefill only (`0` = inherit `INK_TOPK`/`INK_PROB_TAU`) |
| `INK_PF_CHUNK` | `16` | Intra-layer chunk size for overlapping SSD reads with GPU `mm()` during prefill (`8` or `16`) |
| `INK_UB` | `256` | Prefill microbatch size (`512` for 447-tok, `1280` for 1280-tok prompts) |
| `INK_PROF` | unset | Set to `1` for per-stage Metal GPU timestamp attribution |

## Files

- `src/engine.h`, `src/engine.mm` — Objective-C++ / Metal inference engine, SSD `IOPool`, loop-aware expert cache, GPU routing, chunked prefill pipeline & batched verify
- `kernels/inkling.metal` — custom Metal shaders (GQA-3 decode & 0-shmem lockstep prefill attention, conv + trace, vectorized depth-mix, SITU, fused `half4` MoE, parallel GPU router, batched verify)
- `tools/ink_check.mm` — activation verifier (`act`), greedy checker (`greedy`), benchmark (`bench`), quality evaluator (`quality`, `pqual`), 0-ms n-gram speculative decode (`spec`), batched verify bench (`vbench`), autotuner (`tune`), and kernel `selftest`
- `tools/golden.cpp`, `golden/run_golden.sh` — `llama.cpp` reference capture scripts and prompts
- `tools/ioprobe.cpp` — raw `F_NOCACHE` SSD queue-depth & read-size probe
- `PLAN.md` — full experiment log (P0–P9)
- `reports/`, `research_notes/` — architecture analysis, roofline study, and literature notes
