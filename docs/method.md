# Proxy-guided search and fast continuation

One distinct input is processed at a time. EB, Top-k-C, BD and DUS each receive
two proposal seeds (42/43). Proxy selection ranks partial candidates by
normalized M+J and resumes the selected live state. Reference answers and task
tests never enter the selector. Every discarded candidate/speculative body is
included in generation latency. Proxy confidence does not verify correctness.

Exact settings are in [`profiles.json`](../src/fastdlms/method/profiles.json).
Q4/Q6/Q8 use group size 32 and the declared per-family execution precision.
The CLI changes weight bits and output budget while retaining the search knobs.

## Dream

Dream-Coder-v0-Instruct-7B uses temperature 0.1 exploration, pruning 8→2 after 4
logical steps and 2→1 after 17. The selected continuation is greedy, using the
scheduler router: confidence floor .85, mean proxy cap .25, Top-k maximum 8.
The scheduled step budget stays 1024 independently of the output-token cap.

Anchored dense regions are 32 tokens, recent context 64 and lookahead 512; prefix
refresh occurs every two regions. Shared prefill, paired internal body states,
exact duplicate reuse, deferred head evaluation and verified two-state greedy
body reuse retain the evaluated configuration. Predictions use the preceding
position. Residuals and projections follow the evaluated FP16 profile.

## LLaDA

LLaDA-8B-Instruct ports Dream's search/router/cache settings to native LLaDA
math: same-position predictions, native special-token IDs, FP32 RoPE,
round-before-gain RMSNorm and FP16 SiLU before multiplying by the up projection.
Family-specific modules preserve these numerical differences. Independent
tiny-model math tests and a saved real-checkpoint answer check this port.

## Nemotron

Nemotron-Labs-Diffusion-8B evaluates eight serial 32-visible-token prefixes.
Each is causally verified. Proposal temperature is .7; target temperature is .2,
with target seeds 42+1000×policy_index+sample_index. Candidates use two initial
stochastic proposal passes and one refinement plus paid closure.

The normalized proxy selects a verified prefix; native diffusion drafting with
autoregressive verification continues from its retained state. This is a hybrid
self-speculative decoder. FP32 residual/norm computation and FP16 projections
and attention preserve the archived profile. Q8 extends the precision allowlist
using the same quantizer.

## Timing, stops and resources

Loading and warmup are excluded. Tokenization, all candidate generation,
selection, speculative discard work, synchronization, stop checks and final
decoding are timed. Final visible text is re-encoded by its native tokenizer,
without special tokens, to count returned tokens.

Stops apply only to the selected continuation. Dream/LLaDA require a fully
resolved leading prefix; an unfilled mask hole cannot trigger a stop. Nemotron
checks its selected verified prefix before the next continuation block.
Exploration budgets and selection scores stay unchanged.

The CLI runs one model child under a 16 GiB sampled physical-footprint guard and
a 128 MiB MLX free-allocation cache. Internal pairs are states of the same prompt;
there is no batching of independent inputs.

## Streaming

Text output streams after candidate selection. Dream/LLaDA expose only the
chosen trajectory's contiguous resolved prefix; Nemotron exposes only its
selected causally verified prefix and continuation. Drafts and discarded
candidates stay hidden. Chunks follow model progress, without artificial
typing delays. Tokenizer fragments and possible stop-string suffixes are held
until safe; the final stream matches the returned answer exactly.

The terminal shows loading, warmup and exploration status, then the answer as
it becomes available. The final summary includes time to first text measured
from the start of generation, excluding model loading/warmup. Output callbacks
and flushing count in generation latency. `--no-stream` buffers text, and
`--json` always returns one final document. Pipes receive plain answer text;
decorations stay on stderr. `--verbose` exposes model diagnostics.
