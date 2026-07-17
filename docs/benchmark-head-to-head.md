# Head-to-head: fast-dlms vs diffuse-cpp (2026-07-15)

**Same machine** (MacBook Pro M2 Pro, 16GB), **same prompts** (diffuse-cpp's 8-prompt
benchmark set), **identical token ids** into both engines, same n=64 generated tokens,
same 16-step budget, tok/s = n / wall-clock (both engines' own definition), warmup
excluded, diffuse-cpp at its best thread count on this machine (-t 8, P-cores only;
-t 12 measured ~4x slower from E-core drag).

Configurations: diffuse-cpp @ Q4_K_M (their published headline quantization — also the
lighter/faster one) with inter-step cache on; fast-dlms @ Q8_0T (higher-precision).
fast-dlms runs the GPU via hand-written Metal kernels; diffuse-cpp is CPU-only by design.

| prompt | theirs entropy_exit (steps) | theirs low_confidence | ours EB+EOS (steps) | ours fixed-16 |
|---|---|---|---|---|
| capital | 6.09 (3) | 1.69 | **7.38** (12) | 2.19 |
| code_prime | 4.21 (6) | 1.77 | **5.74** (13) | 2.84 |
| math | **6.99** (3) | 1.76 | 6.16 (12) | 2.45 |
| planets | 2.69 (12) | 1.98 | **5.07** (16) | 2.67 |
| poem | 1.98 (16) | 1.85 | **4.70** (16) | 3.72 |
| sky | 1.45 (16) | 1.98 | **4.26** (16) | 2.98 |
| translate_es | **7.71** (6) | 1.83 | 3.49 (14) | 2.59 |
| translate_fr | 7.39 (4) | 1.89 | 5.81 (14) | 3.20 |
| **average** | **4.81** | **1.84** | **5.32** | **2.83** |

## Findings

1. **Pure engine speed (fixed 16 steps both sides — the cleanest engine-vs-engine
   number): fast-dlms 2.83 vs diffuse-cpp 1.84 tok/s avg = 1.54x faster**, while
   running Q8 weights against their Q4 (half the weight bytes in their favor).
2. **Best-config vs best-config: 5.32 vs 4.81 tok/s avg (1.11x; per-prompt best-vs-best
   geomean 1.22x); fast-dlms wins 6 of 8 prompts.**
3. On hard prompts where both samplers run the full budget (poem, sky), the raw engine
   advantage shows directly: **2.4-2.9x faster**.
4. Where diffuse-cpp wins (translate_es, math), it is their SAMPLER exiting earlier
   (per-position entropy_exit finishing in 3-6 steps vs our EB's 12-14), not engine
   speed — closing that is sampler tuning (gamma / exit criteria), not kernels.
5. diffuse-cpp's published 14-28 tok/s figures come from a 12-core AMD EPYC server at
   B=256; on this MacBook their engine averages 4.81 tok/s with its best scheduler.
   Their README's llama.cpp reference (8.51 tok/s) was also that server.

## Reproduce

- Ours: `go run ./cmd/bench -n 64 -s 16`
- Theirs: `third_party/diffuse-cpp/build/diffuse-bench -m <q4km.gguf> --tokens <ids>
  -n 64 -s 16 -t 8 -r 2 --warmup 1 --schedulers low_confidence,entropy_exit --json`
  (--schedulers is a small local patch to their bench tool; engine untouched)
- Prompts/ids: `testdata/bench/*.json` (tools/goldenref/tokenize_bench.py);
  raw results: `testdata/bench/results-fastdlms.json`, `testdata/bench/diffusecpp/`.

## Update (same day): low-entropy flush closes the sampler gap

Adding EB's low-entropy flush (`FlushThreshold: 1.5` — when every remaining masked
position's entropy is under threshold, commit all at once; the analogue of their
entropy_exit's termination) and making **EB + EOS + flush the default config**:

| prompt | theirs best | ours EB+flush (steps) |
|---|---|---|
| capital | 6.09 | **7.55** (9) |
| code_prime | 4.21 | **7.80** (11) |
| math | 6.99 | **8.96** (10) |
| planets | 2.69 | **5.67** (16) |
| poem | 1.98 | **5.83** (16) |
| sky | 1.45 | **5.72** (16) |
| translate_es | **7.71** | 3.18 (14) |
| translate_fr | 7.39 | 7.33 (11) |
| **average** | **4.81** | **6.51** |

**6.51 vs 4.81 avg = 1.35x; 6 of 8 prompts won, one effectively tied (translate_fr,
0.99x).** Flush-fired outputs verified coherent by decode (including a fully correct
`is_prime` implementation); poem/sky degradation at the full 16-step budget matches
their own README's "both models struggle with creative writing" caveat and occurs
with or without the flush.
