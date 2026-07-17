// Package backend defines the tensor-operation interface a transformer
// forward pass runs against. internal/backend/cpuref implements it in pure
// Go; internal/backend/metal (Phase 3+) implements it via cgo/Metal.
package backend

import "github.com/devichand579/fast-dlms/internal/tensor"

// AttentionMask selects which key/value positions each query position may
// attend to: mask[i][j] is true if query position i may attend to key/value
// position j. A nil mask means unrestricted (every position attends to
// every position).
type AttentionMask [][]bool

// Backend performs the tensor operations a transformer forward pass needs.
// Every method is pure (no shared mutable state) — that's what lets a
// future HybridBackend route individual ops to different implementations
// and diff the results against a trusted reference, the kernel-by-kernel
// validation strategy the Metal port depends on (docs/architecture.md
// Phase 3).
type Backend interface {
	RMSNorm(x, weight tensor.Tensor, eps float32) tensor.Tensor
	MatMul(x, w tensor.Tensor) tensor.Tensor
	RoPE(x tensor.Tensor, positions []int, theta float32) tensor.Tensor
	Attention(q, k, v tensor.Tensor, mask AttentionMask) tensor.Tensor
	SiLU(x tensor.Tensor) tensor.Tensor
	Add(a, b tensor.Tensor) tensor.Tensor
	Mul(a, b tensor.Tensor) tensor.Tensor
	// AddBias broadcasts bias (shape [outFeatures]) across every row of x
	// (shape [seq, outFeatures]) — Qwen2-family attention projections
	// (Dream-7B) carry a per-projection bias term that LLaDA's Llama-style
	// attention doesn't; kept distinct from Add (strictly elementwise,
	// same-shape, used for residual connections) so a shape mismatch in
	// either call site fails loudly instead of silently broadcasting.
	AddBias(x, bias tensor.Tensor) tensor.Tensor
}

// LogitStat is one row's softmax statistics, computed backend-side (e.g.
// metal's logit_stats kernel) so samplers don't scan full vocab rows on
// the CPU: Argmax plus p(top1), p(top2), and entropy of softmax(logits).
type LogitStat struct {
	Argmax  int
	P1      float32
	P2      float32
	Entropy float32
}
