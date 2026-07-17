package model

import (
	"testing"

	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// TestLoadWeightsNoBiasTensorsLeavesFieldsNil confirms LLaDA-style GGUF
// files (no *.bias tensors, like buildTinyModel's fixture) load with the
// zero Tensor (Data == nil) in the new bias fields, not an error — absence
// must be treated as "this architecture has no bias," not a missing-tensor
// failure.
func TestLoadWeightsNoBiasTensorsLeavesFieldsNil(t *testing.T) {
	_, _, w := buildTinyModel(t)
	l := w.Layers[0]
	if l.AttnQBias.Data != nil || l.AttnKBias.Data != nil || l.AttnVBias.Data != nil {
		t.Fatalf("expected nil bias fields for a no-bias GGUF, got Q=%v K=%v V=%v",
			l.AttnQBias.Data, l.AttnKBias.Data, l.AttnVBias.Data)
	}
}

// TestLoadWeightsReadsBiasTensorsWhenPresent confirms a Qwen2-style GGUF
// (attn_{q,k,v}.bias present, matching Dream-7B's real tensor names) loads
// those tensors into the corresponding LayerWeights fields with correct
// values.
func TestLoadWeightsReadsBiasTensorsWhenPresent(t *testing.T) {
	gen := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = scale * float32(i+1)
		}
		return out
	}

	kv := map[string]any{
		"qwen2.embedding_length":        uint32(tinyHidden),
		"qwen2.block_count":             uint32(1),
		"qwen2.attention.head_count":    uint32(tinyHeads),
		"qwen2.attention.head_count_kv": uint32(tinyKVHeads),
		"qwen2.feed_forward_length":     uint32(tinyFFN),
		"qwen2.context_length":          uint32(16),
		"tokenizer.ggml.tokens":         []string{"a", "b", "c", "d", "e"},
	}
	qBiasWant := gen(tinyHeads*tinyHeadDim, 1.0)
	kBiasWant := gen(tinyKVHeads*tinyHeadDim, 2.0)
	vBiasWant := gen(tinyKVHeads*tinyHeadDim, 3.0)
	tensors := []tensorSpec{
		{"token_embd.weight", []uint64{tinyVocab, tinyHidden}, gen(tinyVocab*tinyHidden, 0.01)},
		{"output_norm.weight", []uint64{tinyHidden}, gen(tinyHidden, 0.1)},
		{"blk.0.attn_norm.weight", []uint64{tinyHidden}, gen(tinyHidden, 0.1)},
		{"blk.0.attn_q.weight", []uint64{tinyHeads * tinyHeadDim, tinyHidden}, gen(tinyHeads*tinyHeadDim*tinyHidden, 0.02)},
		{"blk.0.attn_q.bias", []uint64{tinyHeads * tinyHeadDim}, qBiasWant},
		{"blk.0.attn_k.weight", []uint64{tinyKVHeads * tinyHeadDim, tinyHidden}, gen(tinyKVHeads*tinyHeadDim*tinyHidden, 0.02)},
		{"blk.0.attn_k.bias", []uint64{tinyKVHeads * tinyHeadDim}, kBiasWant},
		{"blk.0.attn_v.weight", []uint64{tinyKVHeads * tinyHeadDim, tinyHidden}, gen(tinyKVHeads*tinyHeadDim*tinyHidden, 0.02)},
		{"blk.0.attn_v.bias", []uint64{tinyKVHeads * tinyHeadDim}, vBiasWant},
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

	cfg, err := LoadConfig(f, ArchDream, "qwen2")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	w, err := LoadWeights(f, cfg)
	if err != nil {
		t.Fatalf("LoadWeights: %v", err)
	}

	l := w.Layers[0]
	check := func(name string, got tensor.Tensor, want []float32) {
		t.Helper()
		if got.Data == nil {
			t.Fatalf("%s: expected non-nil bias tensor", name)
		}
		gotF := got.F32()
		if len(gotF) != len(want) {
			t.Fatalf("%s: len = %d, want %d", name, len(gotF), len(want))
		}
		for i := range want {
			if gotF[i] != want[i] {
				t.Errorf("%s[%d] = %v, want %v", name, i, gotF[i], want[i])
			}
		}
	}
	check("AttnQBias", l.AttnQBias, qBiasWant)
	check("AttnKBias", l.AttnKBias, kBiasWant)
	check("AttnVBias", l.AttnVBias, vBiasWant)
}
