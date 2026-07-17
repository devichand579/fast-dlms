package model

import (
	"math"
	"testing"

	"github.com/devichand579/fast-dlms/internal/backend/cpuref"
	"github.com/devichand579/fast-dlms/internal/gguf"
)

// tinyModelDims are shared by every test that builds the synthetic
// "mini transformer" fixture, including tools/goldenref/toy_reference.py,
// which reimplements this exact config independently in pure PyTorch. Keep
// the two in sync if either changes.
const (
	tinyHidden  = 4
	tinyHeads   = 2
	tinyHeadDim = 2
	tinyKVHeads = 2
	tinyFFN     = 6
	tinyVocab   = 5
)

// buildTinyModel constructs the synthetic mini-transformer fixture (a GGUF
// file plus its parsed Config/Weights) shared by the tests below.
// output.weight is deliberately omitted to exercise the tied-embeddings
// fallback.
func buildTinyModel(t *testing.T) (*gguf.File, Config, *Weights) {
	t.Helper()
	gen := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = scale * float32(i+1)
		}
		return out
	}

	kv := map[string]any{
		"llama.embedding_length":        uint32(tinyHidden),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(tinyHeads),
		"llama.attention.head_count_kv": uint32(tinyKVHeads),
		"llama.feed_forward_length":     uint32(tinyFFN),
		"llama.context_length":          uint32(16),
		"tokenizer.ggml.tokens":         []string{"a", "b", "c", "d", "e"},
	}

	tensors := []tensorSpec{
		{"token_embd.weight", []uint64{tinyVocab, tinyHidden}, gen(tinyVocab*tinyHidden, 0.01)},
		{"output_norm.weight", []uint64{tinyHidden}, gen(tinyHidden, 0.1)},
		{"blk.0.attn_norm.weight", []uint64{tinyHidden}, gen(tinyHidden, 0.1)},
		{"blk.0.attn_q.weight", []uint64{tinyHeads * tinyHeadDim, tinyHidden}, gen(tinyHeads*tinyHeadDim*tinyHidden, 0.02)},
		{"blk.0.attn_k.weight", []uint64{tinyKVHeads * tinyHeadDim, tinyHidden}, gen(tinyKVHeads*tinyHeadDim*tinyHidden, 0.02)},
		{"blk.0.attn_v.weight", []uint64{tinyKVHeads * tinyHeadDim, tinyHidden}, gen(tinyKVHeads*tinyHeadDim*tinyHidden, 0.02)},
		{"blk.0.attn_output.weight", []uint64{tinyHidden, tinyHeads * tinyHeadDim}, gen(tinyHidden*tinyHeads*tinyHeadDim, 0.02)},
		{"blk.0.ffn_norm.weight", []uint64{tinyHidden}, gen(tinyHidden, 0.1)},
		{"blk.0.ffn_gate.weight", []uint64{tinyFFN, tinyHidden}, gen(tinyFFN*tinyHidden, 0.02)},
		{"blk.0.ffn_up.weight", []uint64{tinyFFN, tinyHidden}, gen(tinyFFN*tinyHidden, 0.02)},
		{"blk.0.ffn_down.weight", []uint64{tinyHidden, tinyFFN}, gen(tinyHidden*tinyFFN, 0.02)},
	}

	path := buildMiniGGUF(t, kv, tensors)
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	t.Cleanup(func() { f.Close() })

	cfg, err := LoadConfig(f, ArchLLaDA, "llama")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.HiddenSize != tinyHidden || cfg.NumLayers != 1 || cfg.NumAttnHeads != tinyHeads ||
		cfg.NumKVHeads != tinyKVHeads || cfg.VocabSize != tinyVocab || cfg.HeadDim != tinyHeadDim {
		t.Fatalf("cfg = %+v", cfg)
	}

	w, err := LoadWeights(f, cfg)
	if err != nil {
		t.Fatalf("LoadWeights: %v", err)
	}
	return f, cfg, w
}

// TestForwardEndToEndSmoke wires LoadConfig + LoadWeights + Forward together
// against the synthetic tiny "mini transformer" GGUF. It only checks shapes
// and finiteness — TestForwardMatchesToyPythonReference below checks actual
// values.
func TestForwardEndToEndSmoke(t *testing.T) {
	_, cfg, w := buildTinyModel(t)
	if len(w.Output.Data) != len(w.TokenEmbedding.Data) {
		t.Errorf("expected tied-embeddings fallback: Output len=%d TokenEmbedding len=%d",
			len(w.Output.Data), len(w.TokenEmbedding.Data))
	}

	tokenIDs := []int{0, 2, 4}
	positions := []int{0, 1, 2}
	mask := FullBidirectional(len(tokenIDs))

	logits := Forward(cpuref.CPURef{}, w, cfg, tokenIDs, positions, mask)

	if logits.Shape[0] != len(tokenIDs) || logits.Shape[1] != tinyVocab {
		t.Fatalf("logits.Shape = %v, want [%d %d]", logits.Shape, len(tokenIDs), tinyVocab)
	}
	for i, v := range logits.F32() {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("logits[%d] = %v, not finite", i, v)
		}
	}
}

// TestForwardMatchesToyPythonReference checks cpuref's Forward output
// against tools/goldenref/toy_reference.py's independently-computed values
// for the identical tiny config, weights, and inputs (`python3
// tools/goldenref/toy_reference.py` to regenerate).
//
// This is NOT the Phase 1 golden-reference gate from docs/architecture.md —
// that requires the real LLaDA-8B checkpoint, which doesn't comfortably fit
// this machine's 16GB unified memory (see the architecture doc's Phase 1
// notes). What this test does verify: RMSNorm, the HF rotate_half RoPE
// convention, GQA head-grouping, SwiGLU wiring, and the x@W^T matmul
// convention are all implemented the way both sides believe HF's modeling
// code works — a real independent Python implementation, not the Go code
// translated line-by-line, so it does catch arithmetic/layout bugs even
// though it can't independently confirm the convention choices themselves
// match LLaDA's true reference code.
func TestForwardMatchesToyPythonReference(t *testing.T) {
	_, cfg, w := buildTinyModel(t)

	tokenIDs := []int{0, 2, 4}
	positions := []int{0, 1, 2}
	mask := FullBidirectional(len(tokenIDs))

	logits := Forward(cpuref.CPURef{}, w, cfg, tokenIDs, positions, mask)

	want := []float32{
		0.03674804, 0.08054248, 0.12433692, 0.16813135, 0.21192580,
		0.03593265, 0.07966344, 0.12339423, 0.16712502, 0.21085581,
		0.03519732, 0.07866620, 0.12213506, 0.16560394, 0.20907281,
	}
	got := logits.F32()
	if len(got) != len(want) {
		t.Fatalf("len(logits) = %d, want %d", len(got), len(want))
	}
	const tol = 1e-4
	for i := range want {
		d := got[i] - want[i]
		if d < 0 {
			d = -d
		}
		if d > tol {
			t.Errorf("logits[%d] = %.8f, want %.8f (diff %.8f > tol %.8f)", i, got[i], want[i], d, tol)
		}
	}
}

func TestLoadWeightsMissingTensorErrors(t *testing.T) {
	kv := map[string]any{
		"llama.embedding_length":        uint32(4),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(2),
		"llama.attention.head_count_kv": uint32(2),
		"llama.feed_forward_length":     uint32(6),
		"tokenizer.ggml.tokens":         []string{"a", "b", "c", "d", "e"},
	}
	// No tensors at all — token_embd.weight is missing.
	path := buildMiniGGUF(t, kv, nil)
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer f.Close()

	cfg, err := LoadConfig(f, ArchLLaDA, "llama")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if _, err := LoadWeights(f, cfg); err == nil {
		t.Error("LoadWeights(missing tensors) = nil error, want error")
	}
}
