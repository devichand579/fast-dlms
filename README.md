# fast-dlms

A from-scratch Go inference engine for Diffusion Language Models on Apple Silicon —
hand-written Metal compute shaders (no ggml, no MLX), zero external Go dependencies,
and an ollama-style CLI.

Diffusion LMs generate by iteratively denoising masked positions with full bidirectional
attention over the whole sequence — a compute shape that fits Apple Silicon's GPU and
unified memory far better than CPU inference. fast-dlms beat diffuse-cpp (CPU-only,
the prior fastest local DLM engine) head-to-head on the same machine and prompt set —
see `docs/benchmark-head-to-head.md`.

## Supported models

| Model | Architecture | Schedule | tok/s (M2 Pro 16GB, n=64) |
|---|---|---|---|
| [LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) | Llama backbone, MHA | block-wise (32) | ~8.1 avg |
| [Dream-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) | Qwen2.5 backbone, GQA | block-wise (32) | ~8.0 avg |

Both validated against their real HuggingFace reference implementations (logit cosine
similarity ≥0.99, near-perfect argmax agreement — see `docs/architecture.md`).

## Install

Requires Apple Silicon (M-series) and macOS. With Go installed:

```
go install github.com/devichand579/fast-dlms/cmd/fastdlms@latest
```

The compiled Metal kernel library is checked into the repo, so no Xcode is
needed to install — only to modify the shaders (`make shaders` regenerates it).
Prebuilt binaries and a Homebrew tap ship via tagged GitHub releases.

## Quick start

```
fastdlms pull dream          # download + convert + quantize (~15GB download, ~10GB on disk)
fastdlms run dream "What is the capital of France?"
fastdlms run dream           # interactive REPL with streaming output
fastdlms list
fastdlms show dream
fastdlms rm dream
```

`pull` fetches safetensors from HuggingFace, converts to GGUF (pure Go, no Python/torch
needed), quantizes to Q8_0T (a private block-transposed Q8_0 layout for coalesced GPU
loads), and embeds the tokenizer — models live under `~/.fastdlms/models/`.

Each model runs with its own validated sampler defaults (entropy-bounded adaptive
commits, per-family gamma/step budgets, real chat templates); override per run with
`-n`, `-steps`, `-block`, `-gamma`, `-flush`, `-dynamic`.

## How it works

- **`internal/gguf`** — pure-Go GGUF reader (mmap-backed, zero-copy) and writer.
- **`internal/backend`** — the op interface; `cpuref` (pure Go, the correctness
  reference) and `metal` (cgo/ObjC bridge, deferred command-buffer batching, one sync
  per forward pass, zero-copy mmap'd weight binding).
- **`internal/backend/metal/kernels`** — MSL compute shaders: `simdgroup_matrix` (8x8
  MMA) fp16-tile quantized GEMM, register-only-softmax attention, fused SiLU·mul,
  on-device gather and logit-stats (argmax/p1/p2/entropy) so the sampler never scans
  the vocab on CPU.
- **`internal/model`** — config/loader/forward pass shared by both architectures
  (GQA, optional attention bias, masked-row head projection).
- **`internal/sampler`** — block & full-sequence schedulers, entropy-bounded (EB)
  remasking with EOS early-stop, Dream's one-position logit shift.
- **`internal/convert` / `internal/quantize` / `internal/registry`** — safetensors→GGUF
  conversion, Q8_0T quantization, and the CLI's model registry.

## Build & test

```
go build ./...
go test ./...          # unit + fixture tests; real-model golden tests skip if weights absent
go run ./cmd/bench     # 8-prompt benchmark suite (needs a pulled/converted model)
```

The Metal backend requires full Xcode.app (not just Command Line Tools) for
`xcrun metal`, and is gated behind `//go:build darwin && arm64`; everything else —
including `pull` — is portable pure Go.

`docs/architecture.md` is the full engineering log: every optimization attempted,
kept, or rejected, with measurements — including the negative results (three KV-cache
attempts, four GEMM-tuning attempts, Q4 quantization) and why.
