# fast-dlms: Go inference engine for Diffusion LMs on Apple Silicon

## Context

The goal is a Go inference engine for Diffusion Language Models (DLMs — LLaDA-8B and Dream-7B) that runs faster than the existing options on MacBook hardware:

- **diffuse-cpp**: C++/GGML, **CPU-only**. Entropy-based early exit + "inter-step KV cache" for converged positions. Claims 14-28 tok/s, "3.3x faster than llama.cpp."
- **llama.cpp diffusion example**: ggml-based, supports Dream/LLaDA/RND1, multiple remasking algorithms (confidence/entropy/margin/random), block-based scheduling for LLaDA.
- **mlx-lm**: no DLM support at all, but proves Apple's unified-memory Metal execution is the fast path on this hardware — which diffuse-cpp never touches.

The core opportunity: diffuse-cpp leaves the GPU completely idle. Diffusion LM inference recomputes full bidirectional attention over the whole sequence every denoising step (not incremental single-token decode like autoregressive LMs), which is genuinely compute/GEMM-shaped — well suited to Apple Silicon's GPU and unified memory. The user has chosen to write **custom raw Metal (MSL) compute shaders** via a cgo/Objective-C bridge (not reuse ggml or MLX) for full control over fused kernels, and to build a **model-agnostic core** targeting **LLaDA-8B first, then Dream-7B**.

Environment (verified): MacBook Pro, Apple M2 Pro, 16GB unified memory, macOS 26.5.2, Go 1.26.1 darwin/arm64, Python 3.11.8 + torch 2.9.0 installed. Directory is currently empty, not a git repo. **Full Xcode.app is NOT installed** (only Command Line Tools) — `xcrun metal` is unavailable, which blocks any Metal shader compilation. **cmake is NOT installed** — blocks building diffuse-cpp/llama.cpp locally for head-to-head benchmarking. Both are flagged as phase-gated prerequisites below, not assumed away. 16GB is tight but workable for Q4-quantized 8B models (~4.5GB) — quantized weights are required from day one, not an optional optimization.

## Approach

Build in strict phases with correctness gates *before* any performance work — this is the biggest failure risk on a project this size (custom transformer forward pass + custom Metal kernels + a genuinely novel bidirectional-attention KV-caching scheme with no reference implementation to copy).

### Repo layout

```
fast-dlms/
  go.mod                          # github.com/devichand579/fast-dlms, go 1.26
  Makefile                        # shaders, build, test, bench, golden targets
  cmd/
    fastdlms/main.go              # generate --model x.gguf --arch llada --prompt "..."
    bench/main.go                 # benchmark harness
    gguf-inspect/main.go          # dumps GGUF metadata/tensors — build Day 1 for parser sanity checks
  internal/
    gguf/          # pure-Go GGUF binary parser (mmap-backed), quant block-layout constants
    tokenizer/     # pure-Go BPE reader off GGUF KV tokenizer data
    tensor/        # Tensor{Name,Shape,DType,Offset} — a view, not an owner
    backend/
      backend.go   # Backend interface (RMSNorm, MatMul, RoPE, Attention, SiLU, Add)
      cpuref/      # pure-Go fp32 reference implementation — portable, no Xcode needed
      metal/       # cgo/ObjC/Metal backend (darwin/arm64 build tag)
        bridge.h/.m/.go   # thin C shim over MTLDevice/Queue/Buffer/PipelineState
        kernels/*.metal   # MSL sources
        embed.go          # //go:embed compiled kernels.metallib
    model/         # Config + transformer.go shared by LLaDA/Dream, loader.go (GGUF->weights)
    sampler/       # scheduler.go (Block vs FullSequence), remask.go (Confidence/Entropy/Margin),
                    # kvcache.go (approximate step cache), loop.go (Generate orchestration)
    bench/         # prompt set, metrics, report writer
  tools/goldenref/  # Python (NOT part of Go module) — dumps HF reference logits for validation
  testdata/
    golden/         # checked-in binary dumps of HF reference tensors
    gguf_fixtures/  # tiny hand-crafted GGUF files for parser unit tests
```

`internal/backend/metal/*` is gated with `//go:build darwin && arm64`, so Phases 0-2 build and run on the CPU-reference backend without touching Metal or needing Xcode at all.

### Key technical decisions

**GGUF parsing**: pure Go binary reader (magic, version, KV metadata, tensor infos), mmap the file once. No cgo needed for this part.

**Quantization — keep weights packed, dequantize in-kernel, never fully dequantize to fp16/fp32 on load.** Two independent reasons: (1) memory — dequantizing an 8B model to fp16 doubles ~4.5GB to ~9GB, which doesn't leave room for activations/attention buffers in 16GB; (2) these are memory-bandwidth-bound kernels, so streaming packed (smaller) weights and unpacking in-register inside the MSL kernel moves fewer bytes than dequant-then-matmul. Q4_0/Q8_0 layouts are simple and well-documented (32-weight blocks, scale + packed nibbles/int8) — implement first. Q4_K's 256-weight superblock layout is intricate enough to need its own numeric-validation spike (Go dequant validated against a Python/`gguf`-package reference) before porting to MSL — treat as a distinct Phase 4 sub-task, don't assume the bit-packing offsets from memory.

**Kernel design should be GEMM-tiled, not matvec-shaped.** Unlike autoregressive decode (1 new token/step, matvec-shaped), diffusion recomputes the full sequence every step (`seq_len × hidden` matmuls) — weight bytes amortize over `seq_len` rows. Threadgroup-tiled GEMM kernels (cache weight tiles in `threadgroup` memory) are the real lever here, not a naive ported matvec kernel.

**Bidirectional attention KV-caching is an approximation, not a free exact optimization — CONFIRMED, not just best-guess.** Fetched and read GSAI-ML/LLaDA-8B-Instruct's actual `modeling_llada.py` (2026-07-14): every scaled-dot-product-attention call hardcodes `is_causal=False` with the comment "Modify: MDM set causal to False", and `LLaDAModel.forward()` asserts `past_key_values is None and not use_cache` with the message "The kvcache is not suppotred for MDM". So LLaDA's block-based generation schedule genuinely does *not* imply any block-causal attention mask — attention is unconditionally full bidirectional every step, and the reference authors themselves don't support any KV cache. `internal/model/attention_mask.go`'s `FullBidirectional` is therefore confirmed correct, not just a placeholder. Any KV-cache reuse we build (`kvcache.go`, Phase 5) is a genuine approximation beyond what even the reference implementation attempts — design it as an explicit, toggleable, quality-gated approximation (`--kv-cache=off|approx`), never assume logit-parity with it enabled. A fused flash-attention-style online-softmax kernel is also needed regardless of caching, since materializing the full S×S score matrix per layer is untenable at seq_len≈1024 across many layers on 16GB.

**Model-agnostic core**: one `Config` struct (Arch, head/KV-head counts for GQA, RoPE theta, norm eps, MaskTokenID, BlockLength — 0 for Dream, >0 for LLaDA) drives one shared `transformer.go`. The `Backend` interface is also what makes phased kernel validation work: a `HybridBackend` routes all-but-one op to the trusted `cpuref` implementation and one op to `metal`, diffed against known-good output.

### Correctness validation

`tools/goldenref/dump_logits.py` (Python, torch already installed; add `transformers`/`accelerate`/`safetensors`) loads unquantized HF LLaDA/Dream checkpoints (`trust_remote_code=True`) on CPU, dumps not just final logits but per-layer intermediate tensors for a small fixed prompt set — needed to bisect a 32-layer stack if something's wrong, rather than only learning "final output differs."

1. `cpuref` (pure Go fp32) vs. Python golden reference — tight tolerance, layer-by-layer. **Must pass before any Metal code is written.**
2. Metal kernels swapped in one at a time via `HybridBackend`, diffed against `cpuref` (not Python again) — order: RMSNorm → RoPE → elementwise → MatMul(fp32) → MatMul(quantized) → fused attention.
3. End-to-end quantized-GPU vs. cpuref-fp32 — cosine similarity + manual text-quality check, not bit-exactness.
4. KV-cache-approx — quality comparison (cache on vs. off) on a fixed prompt set, its own gate, per the caveat above.

### Benchmarking

`cmd/bench` mirrors diffuse-cpp's methodology: fixed 8-prompt diverse set, tok/s, steps-to-converge, peak RSS. A genuine head-to-head against diffuse-cpp/llama.cpp requires building them locally (`git clone` + cmake) — flagged as a Phase 6 prerequisite, not attempted until then.

### Phased milestones (hard gates)

| Phase | Scope | Done signal |
|---|---|---|
| 0 | Scaffold, GGUF reader + `gguf-inspect`, tokenizer, fixtures | Parses hand-crafted fixture GGUFs correctly; unit tests green. No Xcode needed. |
| 1 | `cpuref` backend, `Config`+loader for LLaDA, `transformer.go` | Layer-by-layer output matches Python HF golden reference within tight tolerance. Still no Metal code. |
| 2 | Diffusion sampling loop on `cpuref` (block scheduler + confidence remasking) | End-to-end CPU generation produces coherent output on a handful of prompts (slow is fine). |
| 3 | **Prereq: install Xcode.app, `xcode-select -s`, accept license.** cgo/Metal bridge, kernel-by-kernel swap via `HybridBackend` | Each swapped kernel passes parity vs. `cpuref`; full Metal fp32 forward pass matches `cpuref` end to end. |
| 4 | Quantized GPU matmul (Q4_0/Q8_0 first, Q4_K after its own validation spike), fused bidirectional attention kernel | Quantized generation quality within expected bounds vs. fp32 reference; peak RSS stays within 16GB. |
| 5 | Step KV-cache approximation, entropy-based early exit | Measurable tok/s improvement; cache-on quality not meaningfully worse than cache-off. |
| 6 | **Prereq: install cmake, build diffuse-cpp + llama.cpp locally.** Benchmark harness, head-to-head, tuning | Documented tok/s table vs. diffuse-cpp's claimed 14-28 tok/s and vs. llama.cpp diffusion. |
| 7 | Add Dream-7B (GQA config, full-sequence scheduler, per-token cache granularity) | Phase 1/5 gates repeated for Dream-7B before dual-model support is considered done. |

Phases 0-2 need nothing beyond what's already installed and start immediately. Phase 3 is blocked on installing Xcode.app (large download — flag to user now). Phase 6 is additionally blocked on installing cmake.

## Critical files

- `internal/gguf/reader.go` — GGUF binary parser; everything downstream depends on this.
- `internal/backend/backend.go` — the `Backend` interface; its shape is what makes the kernel-by-kernel validation strategy work.
- `internal/backend/metal/bridge.m` — cgo/ObjC shim; manual retain/release across the cgo boundary is the highest-risk, hardest-to-debug part of the project.
- `internal/model/transformer.go` — shared LLaDA/Dream forward pass.
- `internal/sampler/kvcache.go` — encodes the central, easy-to-get-wrong bet that bidirectional KV reuse is an approximation, not a free exact cache; verify against LLaDA's real masking behavior before trusting it.

## Benchmark log (real LLaDA-8B-Instruct, seq_len=28 forward pass, M2 Pro 16GB)

One full bidirectional forward pass, "greeting" golden prompt, measured as each Phase 3/4 lever landed:

| Configuration | Per-pass time | Notes |
|---|---|---|
| cpuref (single-threaded Go, F32) | 5m10s | correctness baseline |
| Metal naive kernels, no weight caching | ~3m20s | weights re-uploaded every op |
| + weight buffer caching | 1m55s | |
| + threadgroup-tiled F32 GEMM | 1m33s | also fixed a dispatchThreads/threadgroup-memory bug |
| + Q8_0 in-kernel-dequant matmul (in-memory quantized copy) | 43-60s | high run-to-run variance — a symptom, see below |
| + attention MAX_SEQ 4096→512 | (compile: 4.45s→44ms) | pipeline-compile cost, found by per-op profiling |
| **+ on-disk Q8_0 GGUF (10GB) + zero-copy mmap weight binding** | **1.31s warm (6.0s cold)** | **~40x: the 43-60s was memory pressure from holding weights twice (mmap + copied MTLBuffers) in 16GB; profiled per-op steady-state predicted ~5s and zero-copy beat it** |

Failed experiment, kept for the record: cross-op command-buffer batching (one encoder per pass) produced NaN at 32-layer scale and, once fixed to per-layer scope, measured *slower* (102s vs 93s) than per-op sync — reverted.

Two systemic Metal-bridge bugs found during Phase 5 bring-up (both invisible until sustained multi-pass runs):
1. **Missing @autoreleasepool** around dispatches — `[queue commandBuffer]` objects are autoreleased, and Go threads never drain a pool, so every command buffer leaked. Fixed by wrapping every dispatch in `@autoreleasepool`.
2. **Dispatch-bound buffer memory never reclaims (100% leak)**: any MTLBuffer that had ever been bound to a command buffer leaked its memory on the phys_footprint ledger when released — ~830MB per forward pass, kernel SIGKILL at ~35GB footprint after ~40 passes; **RSS stayed flat**, which is why it went unnoticed (diagnose with `footprint`/`metal.PhysFootprint()`, never RSS). alloc+Close without dispatch is clean; reusing one buffer set across dispatches is clean. Fixed by construction with a size-keyed scratch-buffer pool (`bufPool` in metal.go); leak-regression tests in internal/backend/metal/leak_test.go.

### Kernel-optimization iteration (post-Phase-5, in-situ profiled)

Per-op instrumentation inside real passes (`metal.Metal.Stats()` + `TestOpStatsRealPass`; the standalone profile test proved too noisy) showed Q8 matmuls at 88% of pass time with ~9GB/s effective weight bandwidth on a 200GB/s part. Experiments, in order:

| Change | Warm pass (seq=28) | Verdict |
|---|---|---|
| baseline (tiled Q8_0 + weight cache + zero copy) | 1.31s | |
| register-blocked kernel (4x4/thread) + reduction RMSNorm (256-thread/row, was 1 thread/row: 3.6ms→0.55ms) + fused silu_mul | 0.99s | kept |
| block-transposed weight layout (Q8_0T, coalesced reads) | 0.99s | **null result** — coalescing wasn't the constraint; layout kept (harmless, enables the next step) |
| float4-vectorized inner loop (aTile transposed, 2 tg-loads per 16 FMAs, was 8) | **0.75s** | kept — the actual constraint was threadgroup-load pressure in the FMA loop |
| BM=64/TM=8 row-tile variant for seq 33-64 | slower (gen steps4 6.4s vs 5.0s) | **reverted** — register pressure/occupancy; noted in metal.go |
| in-situ seq=36 decomposition | gen shape costs +0.41s/pass vs seq=28 (row-tile spill); Go sampler overhead only ~40ms/pass | killed the planned GPU logit-stats kernel — measuring first saved the effort |
| rows64 kernel: 64-row CAPACITY tile, TM=4 (same registers as BM32), inactive row-threads idle at barriers | seq=36 pass 1.17s→1.03s; gen steps4 3.30→**3.90 tok/s** | kept — FMA scales with real rows, B-tiles load once |
| simdgroup_matrix kernel (hardware 8x8 MMA, 8 simdgroups/tg, 64-row capacity, 8-row-granular sg idling, C staged through freed A-tile for edge-safe stores) | seq=28 pass 0.75→0.63s; seq=36 1.03→**0.69s**; gen steps4 **5.90 tok/s**, steps16 1.30 tok/s, EB γ=0.5 3.71 tok/s | kept — single biggest kernel win; ffn matmul 4.68→3.08ms |
| simdgroup attention kernel (one simdgroup per (query,head), lanes over keys then over output dims, register-only softmax via simd_max/simd_sum/simd_shuffle, float4 dots; headDim==128 && seq<=64, naive kernel as fallback) | attention op 59-81ms→**12-13ms**/pass; gen steps4 **6.21 tok/s**, steps16 1.47 | kept |
| GPU logit-stats kernel (logit_stats.metal: one 256-thread tg per masked position computes argmax/p1/p2/entropy on-device; sampler fast path via statsBackend/StatsStrategy interfaces, EB + Confidence both implement it; CPU reads 16 bytes/position instead of scanning the 126K-vocab rows — ~2M Go math.Exp calls/step eliminated; argmax tie-break fixed to lowest-index for cross-backend determinism) | gen steps4 **13.21 tok/s**, steps8 6.63 (302ms/pass == bare forward: sampler overhead now ~zero), EB γ=0.5 **8.83**; identical generated ids | kept |
| fp16 simdgroup tiles + HALF accumulation (matmul_q8_0t_simd_h.metal; MSL has no mixed-precision MMA) | warm pass 0.42→**0.31s**; gen steps4 **12.73 tok/s**, steps8 6.21, EB γ=0.5 **8.38**; quality gate: cosine cost ~3e-4, argmax same-or-better (30/30 arithmetic), text coherent | kept |
| BK=64 deeper K-chunks (half the barriers) | ~8% SLOWER (338 vs 311ms) | **reverted** — barriers weren't the bottleneck; also caught+fixed an OOB read for K%64!=0 before it shipped |
| deferred command-buffer batching, second attempt (ops encode; auto-commit WITHOUT wait every 32 dispatches; one Sync at pass end; outputs alias GPU buffers; NOTHING returns to the free pool mid-pass — recycle only at next pass start) | warm pass 0.63→**0.42-0.45s**; gen steps4 **8.89 tok/s**, steps8 4.47, steps16 1.77, EB γ=0.5 **5.90**, γ=0.1 3.91 | kept — bit-identical cosines at the exact 32-layer scale where attempt 1 NaN'd, confirming the NaN was ~32GB of copied-weight residency (now 3 zero-copy region buffers), not encoder scale; leak regression tests still 0MB growth |

Net: 1.31s → 0.75s bare pass (~7% → ~12-15% of fp32 peak; ~800 GFLOPS effective on matmuls); generation steps=4: 2.51 → 13.21 tok/s across the iteration, quality/coherence unchanged (bit-identical cosine vs golden). Model file is now `llada-8b-q8_0t.gguf` (private block-transposed type `gguf.TypeQ8_0T` = 1000, written by cmd/quantize-gguf; cpuref decodes it too). Remaining known headroom: simdgroup_matrix (Apple's 8x8 matrix units), the ~0.5s/pass sampler-side gap in generation passes (logits copy-out + Go softmax scans over 126K vocab -> GPU logit-stats kernel), attention still naive (~1.8ms x32).

End-to-end generation (real weights, 16 new tokens, block=16, post-fix): fixed schedule steps=16/8/4 → 0.51/1.25/2.51 tok/s; EB sampler (entropy-bounded adaptive commits, `sum(H)-max(H) <= gamma`, + EOS early-stop harness, `internal/sampler/entropy.go`) gamma=0.1 → 9 passes, gamma=0.5 → 6 passes of a 16-pass budget — all decoding to coherent text. EB's adaptive win compounds with longer gen_len (EOS stop skips whole remaining blocks). Remaining measured overhead: generation passes ~1.9s vs 1.31s bare forward (Go-side logits copy-out + softmax scans over the 126K vocab).

## Head-to-head result (Phase 6, 2026-07-15)

**fast-dlms beats diffuse-cpp on its own benchmark, on the same machine, with identical
token ids**: 1.54x faster engine-for-engine at fixed 16 steps (2.83 vs 1.84 tok/s avg,
up to 2.9x on hard prompts) while running higher-precision Q8 weights vs their Q4;
best-config vs best-config **6.51 vs 4.81 tok/s avg (1.35x)** after adding EB's low-entropy flush (now the default sampler config: EB γ=0.5 + flush 1.5 + EOS harness), winning 6 of 8 prompts with one tie. Full table
and methodology: docs/benchmark-head-to-head.md.

## Item 1: inter-step KV cache (measured, REJECTED as implemented — 2026-07-15)

Built `model.KVCache`/`ForwardCached` (internal/model/kvcache.go, transformer.go): per-layer
persistent post-RoPE Q/K/V, only currently-masked + just-committed rows recomputed each step,
everywhere else served from cache; attention stays full-seq (cheap, ~12-37ms/pass) so only the
big QKV/O/FFN matmuls get restricted to active rows. Correctness validated exactly (cpuref AND
Metal, `TestForwardCachedAllActiveMatchesForward` — bit-identical to plain `Forward` when every
row is active, by construction) and wired end-to-end into `sampler.Options.UseCache` with a
1-step-post-commit refresh (`prevCommitted`) so a row's cached K/V reflects its real token, not
a stale [MASK] embedding.

**Benchmark result: 2.02 vs 5.14 tok/s on the "poem" prompt (16 steps) — a 2.5x SLOWDOWN, not
a speedup.** Root cause, confirmed via `Metal.Stats()` op breakdown: this design needs 2
`Sync()` calls per layer (scatter Q/K/V into the cache, then gather attention's output back to
active rows) = 64 syncs/pass instead of the 1 the deferred-batching architecture normally pays.
Measured: plain `Forward` (seq=84) — 710ms total, 706ms in ONE sync. Cached, active=84/84 (no
row savings, isolates sync cost) — 950ms total, 828ms across 65 syncs. Cached, active=20/84
(real row savings) — 363ms total, still 305ms (84%) in sync_wait alone. Each small sync pays a
~4-5ms latency tax here (vs the ~250-400µs floor measured for big 32-dispatch batches) — this
directly reverses the "careful second run at batching" win from earlier in the session (0.42s
pass, 8.89 tok/s) and no plausible row-count reduction at our sequence lengths (genLen~64-90)
compensates for 64x more sync events.

**Verdict: rejected.** The fix (avoid all mid-pass CPU reads: persistent GPU-resident cache
buffers + gather/scatter MSL kernels, keeping everything in ONE deferred batch per step like
every other op) was a legitimate path forward, attempted next (see below) — and also fell short.
(2026-07-16: all inter-step-cache code, both this attempt and the retry, has since been fully
REMOVED from the codebase, not just left disabled — see that section's closing note.)

## Item 2: masked-row head gather (measured, ACCEPTED after one fix — 2026-07-15)

`model.ForwardRows` (transformer.go) restricts the final RMSNorm+head projection to a
caller-chosen row subset — mathematically EXACT (RMSNorm/MatMul are row-independent, unlike
the KV cache's approximation), verified bit-identical to `Forward` when all rows are requested,
on both cpuref and Metal (`TestForwardRowsAllRowsMatchesForward`/`...MetalMatchesForward`). Only
currently-masked rows are ever requested (`sampler/loop.go`), skipping the ~87 GFLOP head matmul
for every already-committed row.

**First version gathered the row subset on the CPU (one extra Sync per pass beyond Forward's
usual one) — a controlled same-session A/B measured avg -13.6% (up to -39% on hard/many-step
prompts): the extra sync's latency tax exceeded the skipped matmul's savings, the same failure
mode as item 1 but far smaller.** Fixed by moving the gather ON-DEVICE: a new `gather_rows_f32`
kernel (`kernels/gather_rows.metal`, `Metal.GatherRows`) does the row extraction as one more
deferred dispatch, so the whole pass still costs exactly ONE Sync. Re-measured, same session:
**avg +26.4% (5.79 → 7.32 tok/s), 7 of 8 prompts up 16-38%.** Decoded output unchanged/coherent.
Kept as the new default (`ForwardRows` replaces `Forward` in the sampler's non-cached path).

## Item 3: fused QKV/gate-up weights — SKIPPED, measured no headroom (2026-07-15)

Checked before building (new GGUF tensor format + model re-quantization + a strided-slice
kernel to split fused output back into Q/K/V — nontrivial cost) whether there's actually
overhead to capture: `TestOpStatsRealPass` shows the 128 attn-projection matmul dispatches'
CPU-side ENCODE time totals 256-617µs — under 0.2% of a 292-334ms pass. 99%+ of pass time is
GPU compute (inside `sync_wait`, opaque to this instrumentation but FLOP-bound). Fusing
dispatches reduces dispatch COUNT, not total FLOPs — with encode overhead already negligible,
there's nothing measurable to save. Not attempted.

## Item 5: translate_es anomaly — investigated, inconclusive (2026-07-15)

Fixed a real bug found along the way: `cmd/bench`'s `-only` filter silently ignored requested
order (always ran alphabetically) — fixed to preserve caller order, useful for exactly this
kind of controlled test going forward.

Ran translate_es solo (near-cold): 6.67 tok/s — vs 2.51-4.09 tok/s across several 8-prompt
alphabetical-order suite runs (translate_es at position 7/8 there). Hypothesized thermal/
positional throttling; tested by reordering the full suite so translate_es and capital both
land at different positions, same session. Result contradicts a clean positional story:
translate_es at position 7 in the REORDERED run scored 6.67 (fast, matching its solo run) with
a comparable amount of prior work done (6 preceding generations, same as the alphabetical
ordering's 6-prior-prompts point) — yet earlier alphabetical-order runs at the same position
scored 2.5-4x lower. capital run LAST (position 8, after 7 full generations) showed no
degradation either (10.94 tok/s, in line with its usual first-position numbers).

**Conclusion: real run-to-run variance (observed up to 2.6x on this prompt) exists but doesn't
cleanly attribute to prompt identity or session position in the tests run here — likely general
system noise (background processes, ambient thermal state) rather than a fixable code issue.**
Not actionable without system-level profiling (`powermetrics`, thermal state monitoring) outside
this engine's scope. Not pursued further.

## EB gamma: checked against the source paper, kept at 0.5 (2026-07-15)

Traced our EB sampler to its exact source: Ben-Hamu et al. 2025, "Accelerated Sampling from
Masked Diffusion Models via Entropy Bounded Unmasking" (arXiv:2505.24857, Meta FAIR) — Figure 1's
`cumsum_entropy - cummax_entropy <= gamma` matches our formula exactly. Their Table 1 (Dream-7B,
MBPP) reports gamma=0.1 giving ~4x NFE speedup (25.49 vs 101.71 baseline NFE) at near-identical
accuracy (58% vs 58.8% pass@1) — notably more aggressive than gamma=0.001's ~2x.

Tried gamma=0.1 on our engine at the standard n=64/steps=16 benchmark config: **output quality
was visibly WORSE than gamma=0.5** ("return return return return", "the the the the",
"Mercury,,,,,,,,"), not better. Root cause: the paper's gamma=0.1 NFE number pairs a small
gamma with an UNCAPPED step budget — their own NFE for a ~50-token generation was ~25 (roughly
2 tok/NFE), well above our fixed 16-step cap (4 tok/step needed to finish on time, matching
diffuse-cpp's benchmark protocol). At a tight step cap, gamma=0.1's stricter per-step budget
naturally commits fewer tokens each step, leaving far more still-uncertain tokens for our EB
sampler's last-step commit-all guarantee to force through regardless of confidence — hence the
garbling. **Gamma and the step budget must be tuned jointly, not independently**; kept default
at gamma=0.5, which is what the diffuse-cpp head-to-head win was measured with. A gamma=0.1 +
uncapped/larger step budget config might reproduce the paper's finding but hasn't been tested
(would no longer match diffuse-cpp's fixed-16-step benchmark protocol, so not directly
comparable to the head-to-head numbers either way).

## Item 1, second retry: GPU-resident KV cache + bucket tuning (2026-07-15/16)

Pushed further on the rejected inter-step cache after identifying that item 2's exact fix
pattern (move the sync-costing step on-device) should apply equally here. Built:

- `Metal.NewPersistentTensor`/`ReleasePersistentTensor`: GPU buffers outside the
  pool/`ReleaseActivations` lifecycle, registered in a new `persistent` map `inputRef` checks
  (alongside `activation`) so ops bind them with zero copy, same as same-pass activations.
- `kernels/scatter_rows.metal` (`Metal.ScatterRows`): writes compact rows into a persistent
  buffer at arbitrary indices, entirely deferred (gather_rows_f32's mirror).
- `model.GPUKVCache`/`GPUForwardCached` (gpucache.go): per-layer persistent Q/K/V, scatter-write
  freshly computed active rows, full-seq `Attention` over the persistent buffers, `GatherRows`
  (already built for item 2) reads back just the active rows' output. Every op — including the
  cache read/write — stays in ONE deferred batch, so a cached pass costs the same single Sync as
  an uncached one. Wired into `sampler.Options.UseCache` (prefers this path, falls back to the
  plain `KVCache` only for backends without the required methods).
- Correctness: exact when all rows active (bit-identical to `Forward`, both backends), and
  agrees with the already-validated plain `KVCache` on a genuinely lossy partial-active
  scenario (`TestGPUForwardCachedMatchesPlainKVCache`).

**First real-model test (no bucketing): WORSE than the original CPU-sync rejection** — up to
9.5x slower (capital: 1.08 vs 10.23 tok/s), despite an isolated single-call diagnostic showing
the intended ~2.5x speedup (706ms uncached vs 284ms at active=20/84). Root cause, confirmed via
`phys_footprint`: a real generation's active-row count shrinks by a DIFFERENT amount every step,
so every step's scratch tensors (qA/kA/vA/gathered-output) get a byte size the backend's
exact-size-keyed scratch pool has never seen — nothing is ever reused, and footprint grows
~700MB/step (800MB → 8.4GB over 16 simulated steps) — the same memory-pressure class as the
original "never hold weights twice" lesson.

**Fix: round active-row count up to a small, fixed bucket size before running the layer stack**
(pad with a repeated valid row index; harmless redundant scatter/compute, sliced back off the
final logits after the one Sync). Bucket granularity was itself iterated on and is
counterintuitive — reused-buffer FREQUENCY dominates wasted-padding-compute cost, so coarser
(fewer, wider buckets) wins over finer, the opposite of the naive "minimize waste" instinct:

| Bucket scheme | buckets | 3-prompt avg (poem/capital/planets) | vs no-cache |
|---|---|---|---|
| none (unbounded) | — | catastrophic (8GB+ footprint growth/16 steps) | ~5-9x slower |
| power-of-2, floor 8 | 8,16,32,64,128 | full-suite 3.69 vs 7.39 | ~50% slower |
| multiples of 8 | 8,16,...,128 (11) | full-suite 2.73 vs 7.19 | ~62% slower (WORSE) |
| {8,32,128,512} | 4 | 4.86 vs 7.33 | ~34% slower |
| {32,128,512} | 3 | 4.02 vs 5.82 | ~31% slower |

Coarser bucketing plateaus around 30-35% slower than no-cache regardless of exact bucket count
once past ~4 buckets — the remaining gap is very likely the FIXED per-layer dispatch count (3
ScatterRows + 1 GatherRows = 4 extra kernel launches x 32 layers = 128 extra dispatches every
step, regardless of how few rows are active), not bucketing granularity.

**Never beat the non-cached path on the real benchmark, even with the best bucket scheme found.
Fully REVERTED (2026-07-16), not just disabled**: `model.GPUKVCache`, `GPUForwardCached`,
`gpuBlockCached`, `cachingBackend`, `bucketSize` (gpucache.go), the plain
`KVCache`/`ForwardCached`/`blockCached` (kvcache.go/transformer.go),
`Metal.NewPersistentTensor`/`ReleasePersistentTensor`/`ScatterRows` + the `persistent` buffer
registry (metal.go), `kernels/scatter_rows.metal`, `sampler.Options.UseCache`, and every
test/flag referencing them are all removed. `Metal.GatherRows`/`kernels/gather_rows.metal` and
`model.ForwardRows`/`gatherBackend` survive — those are item 2's *exact*, proven win, unrelated
to the cache's approximation. The concrete next lever, if this is ever revisited, is fusing the
per-layer scatter calls (Q+K+V in one dispatch) to cut the fixed ~128-extra-dispatch/step
overhead, not further bucket tuning.

## Item 4: GEMM tuning — four attempts, all reverted (2026-07-16)

Tried the two "standard next rungs" named for the production kernel (`matmul_q8_0t_simd_h_f32`,
BM=64/BN=32/BK=32, 4 simdgroup_half8x8 accumulators/thread) plus two more, each correctness-
validated (full Q8_0T test suite + golden gate) before benchmarking, each reverted on a clean
same-session regression:

| Attempt | Change | Result |
|---|---|---|
| Wide-N tile | BN 32→64, 8 accumulators/thread instead of 4 | ~11% slower (6.78 vs 7.62 avg) |
| Double-buffered tiles | Same tile size, two physical buffers, one barrier/chunk instead of two | ~15% slower (6.45 vs 7.62 avg) — likely occupancy loss: threadgroup memory doubled (6KB→12KB), probably halving how many threadgroups fit per GPU core, outweighing the barrier savings |

(BK=64 deeper chunks and the ALU-kernel-family BM=64/TM=8 register blocking were tried and
reverted earlier in the session — see the kernel-iteration log above — and are the same
pattern.)

**Four independent GEMM-tuning attempts, all regressions.** This is a strong, consistent signal
that `matmul_q8_0t_simd_h_f32` is a genuine local optimum for this specific hardware (M2 Pro GPU
register file / threadgroup memory budget), not that these techniques are wrong in general —
they're the standard levers and they usually help on other GPU architectures. Further progress
here would need real GPU profiling (Xcode's Metal shader/occupancy profiler — not available in
this environment) to identify the ACTUAL bottleneck rather than guess-and-check tile parameters.
Not pursued further; kernel unchanged from its validated state.

## Item 6: sampler flush-threshold sweep + Q4_0T quantization (2026-07-16)

**Sampler sweep.** Swept `EntropyBounded.FlushThreshold` (the value below which every remaining
masked candidate's entropy triggers a mass commit) over {1.0, 1.5, 2.0, 2.5} at gamma=0.5, n=64,
steps=16, on 3 representative prompts. The existing default (1.5) was already best — no change.

**Q4_0T quantization — implemented, evaluated, REVERTED.** Built a full second quantization
format alongside Q8_0T: `gguf.TypeQ4_0T` (block-transposed ggml-standard Q4_0 — 32-weight blocks,
18 bytes/block vs Q8_0's 34, byte-identical values/packing to real ggml Q4_0), a cpuref decode
path, a Metal kernel cloning `matmul_q8_0t_simd_h_f32`'s exact proven tile geometry (BM=64/BN=32/
BK=32) with only 4-bit nibble-unpacking changed in the B-tile dequant, and `cmd/quantize-gguf`
support. Quantized the real LLaDA-8B model: 6.29GB (vs Q8_0T's 10GB), confirming the expected
~40% size reduction.

Evaluation against the F32 golden reference (3 prompts) and an 8-prompt EB speed benchmark:

| Metric | Q8_0T (established) | Q4_0T (measured) |
|---|---|---|
| Cosine similarity vs F32 golden | ≥0.999 (gate: 0.99) | 0.986–0.995 — **fails the 0.99 gate on 2/3 prompts** |
| Argmax agreement (arithmetic prompt) | 30/30 | 27/30 |
| EB generation speed (gamma=0.5, n=64, steps=16, avg) | 7.51–7.62 tok/s (cooled-machine baseline) | 7.21 tok/s — no clear win, within thermal noise band of Q8_0T |
| On-disk size | 10 GB | 6.29 GB |

Q4 costs real, measurable quality (expected, given 16 quantization levels/block vs Q8_0T's 127)
and does not deliver a clear speed win despite moving half the weight bytes — the kernel is a
direct geometry clone with no Q4-specific tuning, so the bandwidth savings are apparently offset
by extra nibble-unpacking ALU work and less-coalesced 2-byte-per-thread loads. The only real win
is the smaller file size, which doesn't outweigh the quality cost or the added format to
maintain. **Reverted in full** (codec, kernel, dispatch, tests, quantized model file) —
`cmd/quantize-gguf` now only supports Q8_0T. If revisited, the fix would need actual Q4-specific
kernel tuning (not a geometry clone) and/or a less lossy format (Q4_1's zero-point, or Q4_K's
per-superblock scales) before it's worth re-evaluating.

## Phase 7: Dream-7B engine support + ollama-style CLI (2026-07-16)

User requested Dream-7B integration, DiffusionGemma (deferred — 26B MoE, mixed local/global
attention, exotic RoPE, vision encoder; likely infeasible on 16GB unified memory even at Q4, and
an order of magnitude more engineering surface than Dream-7B), and an ollama-style CLI. Facts
below verified against Dream's real `config.json`/`generation_config.json`/
`model.safetensors.index.json`/`generation_utils.py` — not assumed.

**Engine changes (all correctness-gated with unit/fixture tests, zero regression on real LLaDA):**
- **New finding mid-implementation**: Dream's Qwen2-family attention carries `q/k/v_proj.bias`
  tensors — the engine had zero bias support anywhere. Added `Backend.AddBias` (broadcast-add, new
  `internal/backend/cpuref` impl + `kernels/elementwise.metal`'s `add_bias_f32`), optional
  `LayerWeights.Attn{Q,K,V}Bias` (nil for LLaDA, loaded via a new non-erroring `getOptional` in
  `loader.go`), and conditional `AddBias` calls in `transformer.go`'s `block()` — zero behavior
  change for LLaDA (fields stay nil, branch never taken).
- **Fixed a latent bug found during planning**: `loop.go`'s scheduler was keyed on `cfg.BlockLength`
  (dead code, always 0) instead of `opts.BlockLength` (what every caller actually sets) — had this
  shipped as originally sketched, every existing LLaDA caller would have silently flipped to
  `FullSequenceScheduler`. Fixed to key on `opts.BlockLength <= 0`; behavior-preserving since no
  caller ever passes 0 today. `FullSequenceScheduler` itself already existed, fully tested, just
  never wired in.
- **The logit shift**: Dream's real `_sample` loop applies
  `logits = torch.cat([logits[:,:1], logits[:,:-1]], dim=1)` before sampling — position i's usable
  prediction is the model's raw output at row i-1 (row 0 self-referential), since Dream's head,
  inherited from AR Qwen2.5 init, predicts "next token" not "this position" like LLaDA's native
  mask-fill head. Implemented as a sampler-level concern only (`internal/sampler/shift.go`'s
  `shiftedGatherRows`/`predictionRow`, wired into `loop.go`'s step loop for both the stats and
  dense paths) — zero changes to `transformer.go`. `shift=false` (LLaDA) reduces to today's exact
  code path by construction.
- `internal/convert` (new package): pure-Go safetensors reader (8-byte header + JSON, no library
  needed) + bf16→f32 (top-16-bits bit shift, no torch needed) + per-arch HF-tensor-name→GGUF-name
  mapping (`llada.go` ports `tools/goldenref/convert_to_gguf.py`'s known-correct FIELD_MAP; `dream.go`
  is much simpler since Dream's HF tensor names turned out to be standard Qwen2 naming, not a custom
  convention like LLaDA's) + an F32 GGUF writer supporting optional embedded
  `tokenizer.ggml.tokens`/`merges` arrays (so `internal/tokenizer.Load` works on converted models —
  neither existing production GGUF had this before). Round-trip tested through real
  `internal/gguf`/`internal/model` loading for both archs including bias tensors.
- `internal/quantize` (extracted from `cmd/quantize-gguf`, pure refactor — verified **byte-identical**
  output against the real production quantizer on the actual 32GB LLaDA F32 file) and
  `internal/registry` (per-family static data table + local `~/.fastdlms/models/manifest.json`) back
  the new CLI.

**`cmd/fastdlms`** (previously an empty directory): `pull`/`run`/`list`/`show`/`rm` subcommands,
stdlib-only (no CLI framework, matching every other `cmd/*`). `pull` downloads safetensors shards +
config.json + tokenizer files via stdlib `net/http` (resume-skip on matching size), converts, and
quantizes — real `pull dream` run against the actual 7B checkpoint succeeded end to end (339
tensors converted, 197 quantized, 9.69GB Q8_0T output), independently proving the bias/GQA/converter
work on real weights, not just fixtures. `run` mirrors `cmd/bench`'s proven engine-wiring pattern and
adds a streaming `Options.OnStep` hook (new, `internal/sampler/loop.go`) for an interactive REPL —
diffusion fills out of left-to-right order, so the REPL redraws the committed contiguous prefix each
step rather than printing newly-committed tokens individually (which would print scattered,
non-reading-order text). Platform-split (`run_darwin_arm64.go` real path,
`run_other.go` a clear "requires Apple Silicon" stub) since Metal is darwin/arm64-only but
list/show/rm/pull have no such dependency.

**Real-world tokenizer format wrinkle, found and handled**: LLaDA's real `tokenizer.json` parses and
round-trips correctly (126,349 real tokens, verified against the actual downloaded file). Dream's
repo turned out to use the older `vocab.json`/`merges.txt`/`added_tokens.json` trio instead of a
unified `tokenizer.json` (confirmed via the real file listing) — `pull` now tries `tokenizer.json`
first, falling back to the legacy trio (`fetchTokenizerData`/`parseLegacyTokenizerFiles` in
`cmd/fastdlms/pull.go`), synthetic-fixture tested since Dream's actual `vocab.json`/`merges.txt`
hit a persistent HuggingFace CDN 504 during this session (3 consecutive failures, escalated to
even `config.json` HEAD requests timing out — a genuine external HF availability issue, not
something to keep retrying against).

**Consolidation pass (2026-07-16, while blocked on HF connectivity)**: removed an empty leftover
`internal/bench` directory (from the original repo-layout sketch, never actually built — `cmd/bench`
ended up self-contained instead) and `internal/model/kvcache.go`, a 13-line, misleadingly-named
file left over from the fully-reverted KV-cache experiments (its one function, `gatherRows`, is
real and load-bearing — `ForwardRows`' CPU-fallback gather — just merged into `transformer.go`
where it's actually used, and `kvcache_test.go` renamed to `forward_rows_test.go` to match).
`internal/convert` reduced from 6 source files to 3 (`bf16.go`/`shards.go` merged into
`safetensors.go`, `llada.go`/`dream.go` merged into `fields.go`) — same code, fewer files, no
behavior change. Found and fixed two real instances of duplicated logic (not just file-count
noise): `internal/convert` and `internal/quantize` each hand-rolled their own low-level GGUF
binary writer (magic/version/KV/tensor-info-table/alignment) — extracted a shared `gguf.Writer`
(`internal/gguf/writer.go`) both now use; and `cmd/fastdlms/pull.go` had its own copy of
`internal/convert`'s `{weight_map: ...}` safetensors-index-parsing struct — replaced with a new
exported `convert.ShardFilenames`. `go run golang.org/x/tools/cmd/deadcode -test ./...` confirms
zero dead code post-cleanup. The quantizer refactor was re-verified **byte-identical** against the
real production LLaDA GGUF (same check as the original `internal/quantize` extraction), and the
Q8_0T golden gate and full regression suite stayed green throughout.

## Phase 7 completion: Dream-7B golden-reference validation (2026-07-16, HF connectivity recovered)

Once HuggingFace connectivity recovered, fetched Dream's real `vocab.json`/`merges.txt`/
`added_tokens.json` (confirmed `<|mask|>`=151666 and `<|endoftext|>`=151643 resolve correctly from
`added_tokens.json`, matching the previously-confirmed `generation_config.json` facts) and re-ran
`fastdlms pull -force dream` — this time the tokenizer embedded successfully (no fallback warning).
Real end-to-end generation (`fastdlms run dream "What is the capital of France?"`) produced
coherent, correctly-answered text ("Paris"), exercising the entire pipeline together for the first
time: real GQA, the new `AddBias` wiring, the full-sequence scheduler, the logit shift, and real
tokenizer encode/decode.

Running the Python golden-reference dump (`dump_logits.py dream`) surfaced one real bug in the
loader, caught by needing `AutoModel.from_pretrained` instead of `AutoModelForCausalLM` — Dream's
`config.json` `auto_map` only registers `AutoModel` (`modeling_dream.DreamModel`), unlike LLaDA's,
which registers both to the same class (confirmed by fetching both real `config.json`s).
`dump_logits.py`'s `MODELS` table now carries a `model_class` per entry.

The golden test itself (`internal/model/metal_q8_0_dream_golden_test.go`,
`TestForwardMetalQ8_0DreamFileZeroCopy`, mirroring the LLaDA Q8_0T zero-copy test) then caught a
second, more serious bug: `meta.VocabSize` (from the real HF reference, 152064) didn't match
`cfg.VocabSize` as computed by `LoadConfig` (151667). Root cause: `qwen2.vocab_size=152064`
(accurate — matches `config.json` and the real embedding/output tensor row count) but the newly-
embedded `tokenizer.ggml.tokens` array only has 151667 *named* entries — 397 ids past the base BPE
vocab + `added_tokens.json` exist in the weight matrix but were never given string names (a real,
legitimate property of Dream's tokenizer files, not a parsing bug). `LoadConfig` was preferring
`len(tokenizer.ggml.tokens)` over the explicit `vocab_size` KV — harmless for LLaDA (whose real
production file has no `tokenizer.ggml.tokens` key at all, so this branch was never exercised) but
wrong here, and would have silently desynced `cfg.VocabSize` from the real logits tensor width,
corrupting `internal/sampler/loop.go`'s `unflattenLogits` row-stride math past the first position
in any Dream generation. Fixed by flipping the priority in `internal/model/config.go`: prefer the
explicit `<prefix>.vocab_size` KV (authoritative — it's what actually sizes the tensors, both by HF
convention and by construction in `internal/convert`), falling back to the token-array length only
when `vocab_size` is absent. Added `TestLoadConfigPrefersExplicitVocabSizeOverShorterTokenArray` as
a permanent regression guard. Re-verified LLaDA's golden gate and `cmd/bench` numbers unchanged
after the fix (its production file never carries `tokenizer.ggml.tokens`, so the fix is a no-op for
it) — this bug only existed for freshly-converted-with-tokenizer files, i.e. only Dream so far.

With the fix, `TestForwardMetalQ8_0DreamFileZeroCopy` passes cleanly against real ground truth:

| Prompt | Cosine similarity | Argmax agreement |
|---|---|---|
| dream_greeting | 0.995241 | 33/34 |
| dream_capital | 0.994488 | 33/34 |
| dream_arithmetic | 0.997348 | 36/36 |

Matches LLaDA's established quality bar (cosine ~0.99-0.9997, near-perfect argmax) exactly — Phase
7's Dream-7B integration is now fully validated against real reference logits, not just fixtures.
Full regression suite and LLaDA's golden gate confirmed green throughout.

## Item 7: Dream generation quality — missing chat template was the real bug, not sampler tuning (2026-07-16)

Asked "what's the average tok/s of both models" surfaced a real quality gap: at LLaDA-tuned defaults
(EB gamma=0.5/flush=1.5, steps=16), 7 of 8 benchmark prompts produced repetitive garbage or premature
`<|endoftext|>` spam for Dream — fast (raw avg ~9.5 tok/s) but meaningless, since it was measuring how
fast the model failed, not real throughput (same failure signature as the earlier gamma=0.1 experiment:
too few steps forces a mass last-step commit).

Root cause was NOT sampler tuning — it was that `cmd/fastdlms run` never applied either model's real
chat template at all. `cmd/bench` always has (`tools/goldenref/tokenize_bench.py` chat-templates
LLaDA's benchmark prompts via `apply_chat_template`), but the CLI's free-text path fed raw,
un-instructed text straight to an instruct-tuned model. Confirmed both models' real templates by
fetching their actual `tokenizer_config.json`s (not guessed): LLaDA uses a Llama3-style header format
(`<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`, BOS-prefixed, no default system
turn), Dream uses standard ChatML (`<|im_start|>role\ncontent<|im_end|>\n`, always inserting a default
"You are a helpful assistant." system turn) — genuinely different per-family, not interchangeable.

Implemented `internal/registry.ChatTemplate`/`FormatPrompt`: each template is a list of segments,
either a literal special-token string (looked up as one atomic vocab id — BPE would otherwise mangle
a multi-character control sequence like `<|im_start|>` into meaningless byte-level pieces) or plain
text (encoded normally). Wired into `cmd/fastdlms`'s `encodeOrExit`. Also added `truncateAtEOS` so the
CLI shows the real answer instead of dozens of literal `<|endoftext|>` strings once generation
converges early (the EOS harness pads the rest of the region, matching LLaDA's existing behavior —
previously invisible because LLaDA was never tested through the free-text `run` path either).

Effect on Dream, re-running the same 8 prompts at steps=16: 5/8 fully correct immediately ("The
capital of France is Paris.", a correct working `is_prime` function, "15 multiplied by 23 is 345.",
close-to-correct Spanish/French translations) — the template was the dominant bug. The remaining
weaker prompts (planets, poem, sky) are long/open-ended answers that still needed more steps at 16 —
consistent with Dream's fundamentally different full-sequence generation (all masked positions
resolved at once, no block-by-block context buildup like LLaDA) needing more steps than LLaDA's
block-tuned 16, matching Dream's own reference config's much higher default (`steps: 512`). At
steps=32: 7/8 fully correct (planets lists all 8 planets correctly, sky's Rayleigh-scattering
explanation is coherent, translate_fr became fully correct). Only "poem" (open-ended creative
writing, no single correct answer) still degenerates into repetition even at steps=64 — a narrower,
known category of difficulty, not further chased this round (mirrors this project's own earlier
finding that hard-prompt degradation at tight budgets exists for both diffuse-cpp and fast-dlms
equally on LLaDA).

**Real, honest tok/s average for Dream at steps=32 (7/8 prompts genuinely coherent)**: capital 4.77,
code_prime 4.84, math 5.28, planets 1.80, poem 1.50 (broken), sky 1.39, translate_es 2.63,
translate_fr 2.17 — **avg 3.05 tok/s** (3.27 excluding the still-broken poem prompt). Against LLaDA's
established ~7.51-7.62 tok/s at steps=16: Dream is roughly 2.4x slower at a quality-comparable
config, which tracks — it needs double the step budget for its full-sequence generation to converge
well. Not yet re-verified end-to-end via `fastdlms run llada` with the new chat-template path (would
need a fresh LLaDA pull with embedded tokenizer data, ~16GB re-download, not done this round) — the
template logic itself is unit-tested per-family (`internal/registry/chat_template_test.go`) and the
underlying mechanism is architecture-agnostic, so this is a low-risk gap, not an unverified claim
about Dream's fix.

## Item 8: Dream-specific EB gamma — LLaDA's tuned value doesn't transfer, ~22% faster with equal-or-better quality (2026-07-16)

Asked "can we make both models faster." LLaDA: no — 4 GEMM-tuning attempts and 2 KV-cache attempts
already failed and were reverted (this session and prior), and the remaining path (real GPU
occupancy/register-spill profiling via Xcode's Metal tools) isn't available in this environment; not
re-attempted. Dream: real headroom existed, because item 7's `gamma=0.5`/`flush=1.5` were simply
copied from LLaDA's own tuning, never re-validated against Dream's different generation dynamics.

Swept gamma at the fixed `steps=16` budget first (on prompts item 7 flagged as still marginal —
planets, sky): no gamma value fixed them at 16 steps, lower gamma if anything made output worse
(higher gamma introduced word duplication like "Venus Venus Earth"). Confirms the steps=16 failures
are a genuine step-budget floor, not a commit-aggressiveness problem — consistent with item 7's
conclusion. Re-swept gamma at `steps=32` instead, checking actual steps taken (EB's adaptive early
stop) rather than just final quality: `gamma=0.7` converged in equal-or-fewer steps than `0.5` on
*every* one of the 8 benchmark prompts, with equal-or-better quality — "planets" improved from a
terse comma-fragment to a fully correct sentence ("The planets of the solar system are Mercury,
Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune.") while converging in 20 steps instead of
using the full 32. `gamma=0.8` plateaus at the same result (no further gain), `gamma=0.3` is
measurably worse (confirms lower gamma hurts Dream, opposite of what conservative tuning would
predict for a model tuned on LLaDA's block-wise schedule). Makes sense structurally: LLaDA's blocks
build confidence incrementally, so committing conservatively within a block works; Dream resolves
every position at once with zero incremental context, so being conservative just wastes steps
without buying any additional confidence — a higher gamma makes better use of the same step budget.

Full 8-prompt re-run at `gamma=0.7`/`steps=32`: capital 3.74, code_prime 5.60, math 6.28, planets
3.06, poem 1.87 (still broken — creative writing remains the one known weak case), sky 1.77,
translate_es 3.98, translate_fr 3.48 — **avg 3.72 tok/s, a ~22% speedup over item 7's 3.05 tok/s**,
with strictly better quality on the prompts that changed (planets fixed to a complete sentence, sky
slightly cleaner) and only one minor cosmetic regression (`code_prime`'s function name occasionally
renders as `is__prime` with a double underscore — still a correct, working implementation).

Added `Family.DefaultSteps`/`EBGamma`/`EBFlush` to `internal/registry` (LLaDA: 16/0.5/1.5, its
already-validated values; Dream: 32/0.7/1.5) and wired `cmd/fastdlms run`'s `-steps`/`-gamma` flags to
fall back to the resolved family's default via a `-1` sentinel (explicit CLI flags still override).
Full regression suite green; both golden gates unaffected (this change touches only CLI defaults and
registry data, not `internal/model`/`internal/backend`).

## Item 9: block-wise Dream — 2.15x, the single biggest Dream win (2026-07-16)

Nothing about Dream requires full-sequence generation; that's just its reference sampler's
default. Added a `-block` flag to `fastdlms run` and swept: at block=32/steps=16 (same 32-NFE
budget as the full-sequence config), every prompt converged in far fewer steps — capital 3 vs 14,
planets 8 vs 20 — because fewer masked positions per pass give sharper distributions, which EB's
adaptive commits exploit directly. Full 8-prompt suite: **8.00 tok/s avg vs 3.72 full-sequence
(2.15x)** with equal-or-better quality everywhere (poem produced real poetry for the first time;
the `is__prime` name glitch also disappeared). block=16 is worse (poem regressed to "and and
and..."); gamma re-checked in the new regime, 0.7 still beats 0.5. New Dream family defaults:
`BlockLength=32, DefaultSteps=16, EBGamma=0.7`.

## Item 10: EB sampler variants — dynamic gamma kept (per-family), margin metric rejected (2026-07-16)

Two sampler-level NFE experiments in the existing `StatsStrategy` framework, quality-gated by
decoding every generated sequence (thermal noise makes same-session tok/s unreliable; steps taken
+ decoded text are the honest metrics):

- **Margin metric** (`p1-p2` ranking instead of `p1` — the `Metric` field existed from the
  reference port but had never been benchmarked): ~5% fewer steps on LLaDA but REJECTED — planets
  degenerated ("Mercury,,,, Uran Uran"), code grew a stray duplicated token. Speed from broken
  output doesn't count.
- **Dynamic gamma** (new `EntropyBounded.DynamicGamma`: `gamma_eff = Gamma * (0.5 +
  1.5*fracStillMasked)` — commit aggressively while the block is mostly masked and easy positions
  abound, tighten as the uncertain stragglers remain): on LLaDA, ~5% fewer NFE with equal-or-BETTER
  quality on every prompt (planets' garbage tail actually fixed; code identical in 9 vs 11 steps).
  Fresh-run LLaDA average: **8.08 tok/s (vs the 7.51-7.62 static baseline)** — now the default.
  On Dream: MIXED — math halved (6→3 steps) and sky improved, but code_prime regressed to subtly
  WRONG code (`int(n**0)` for the trial-division bound instead of `int(n**0.5)` — silently
  incorrect, the worst failure kind, only caught because the full-suite decode gate is mandatory).
  Kept OFF for Dream by default. Added `Family.EBDynamic` (LLaDA on, Dream off) with the
  `-dynamic` flag as an explicit per-run override (detected via flag.Visit).

Current honest averages after items 9-10: **LLaDA 8.08 tok/s, Dream 8.00 tok/s** — both models
now effectively at parity, up from 7.5/3.05 at the start of this push.

## Item 11: inter-step KV cache, THIRD attempt (fused scatter) — REJECTED, line of inquiry closed (2026-07-16)

Rebuilt the inter-step converged-position cache from scratch with every fix the two prior
post-mortems identified: qSeq/kvSeq-generalized attention (active-row queries over full-sequence
cached K/V — correctness-tested on both backends), persistent cross-pass GPU tensors, a FUSED
single-dispatch K+V scatter (`scatter_kv_rows.metal` — the prior attempt's residual gap was
attributed to its fixed per-layer dispatch count), coarse {32,128,512} bucket padding (the prior
attempt's best scheme), and exactly one Sync per pass. Correctness gates all passed before
benchmarking: bit-identical to ForwardRows when all rows active every step (cpuref), Metal path
matching cpuref across populate + partial-active steps, single-stale-step drift measured at
cosine 0.99999 on the synthetic model.

Benchmark verdict (LLaDA, n=64/steps=16, same-session A/B): **cache 4.28 tok/s vs 8.08 no-cache —
~47% slower — REJECTED and fully reverted.** The decisive new finding vs the two prior attempts
(which lost on measurable engineering overheads): this time the loss is structural, in two parts.
(1) The approximation itself degrades EB's convergence — stale K/V lowers commit confidence, so
steps INCREASE (capital 8→13, code_prime 9→16), eating any per-step savings; one output
(code_prime) also degraded to syntactically invalid code. (2) At the benchmark shape (seq≈92,
n=64), early steps have most of the sequence active (masked ∪ committed ∪ output rows), so
per-step compute barely shrinks — and attention's full-kvSeq cost never shrinks at all. Savings
would only materialize at much longer generations, where quality drift compounds further.

Three attempts, three distinct failure modes (sync tax; buffer-pool fragmentation + dispatch
overhead; approximation-induced step inflation at the target scale) — **this line of inquiry is
closed on this engine.** diffuse-cpp's 1.6-1.8x from the same idea evidently doesn't transfer to
a GPU engine whose no-cache pass is already fast (their per-step cost was CPU-bound and far
higher, so overheads amortized differently, and their per-position entropy-exit sampler interacts
with staleness differently than EB). Full revert verified: `deadcode -test ./...` clean, zero
grep hits for the cache symbols, both golden gates and full regression green, bench behavior
byte-identical to the validated item-10 config.

## Item 12: CLI completion — `pull llada` end-to-end, REPL, `rm` (2026-07-16)

Closed the three remaining CLI gaps for full functionality:

- **`pull llada` end-to-end** (avoiding a 16GB re-download by APFS-cloning the bf16 safetensors
  already in the Python HF cache into `~/.fastdlms/models/llada/` — `pull`'s size-match skip then
  treats them as downloaded). This immediately surfaced a REAL bug: `readHFConfig` assumed
  standard HF config.json field names, but LLaDA's custom trust_remote_code config uses
  OLMo-style names (`d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `mlp_hidden_size`,
  `max_sequence_length` — verified against the actual file) — `pull llada` would have silently
  written zeroed GGUF metadata. Dream's standard Qwen2 naming had masked this. Fixed with
  per-field alias fallbacks + a hard error if any required field parses as zero. The pull then
  produced 291 tensors / 225 quantized / 10.04GB — exactly matching the known-good production
  conversion — and `run llada` worked end to end on its first try ("The capital of France is
  Paris.", 3 steps), validating the LLaDA chat-template path against real weights.
- **Stop-token cleanup**: LLaDA's template ends assistant turns with `<|eot_id|>` (126348), which
  the EOS-only truncation didn't strip. Added `Family.StopIDs` (LLaDA: EOS+eot_id; Dream:
  EOS+`<|im_end|>`=151645, both ids confirmed from the real tokenizer files) used by the CLI's
  output truncation and the REPL's streaming prefix scan.
- **REPL driven end-to-end** for both models via piped stdin: multi-prompt sessions produce
  coherent streamed answers ("2 plus 2 equals 4.", "Hello!", "The capital of Japan is Tokyo.")
  with clean EOF exit.
- **`rm` exercised** against a throwaway HOME (real models untouched): removes the model dir,
  updates the manifest, and handles the not-pulled case gracefully.

Both models are now fully operable through the CLI alone: pull → list/show → run (one-shot or
REPL) → rm.

## Verification

- Phase 0: `go test ./internal/gguf/...` against checked-in fixture files; `gguf-inspect` manually run against a real downloaded GGUF once available.
- Phase 1: automated diff script comparing `cpuref` layer dumps to `tools/goldenref` Python dumps, tolerance-checked.
- Phase 2: manual read of generated text for coherence on a fixed prompt set (no automated quality metric yet).
- Phase 3-4: automated parity tests (`HybridBackend` one-op-swapped diffs) plus `go build` succeeding only after Xcode/metallib prerequisites are met.
- Phase 5-7: `cmd/bench` output tables, committed to `docs/` for tracking progress against diffuse-cpp/llama.cpp over time.
