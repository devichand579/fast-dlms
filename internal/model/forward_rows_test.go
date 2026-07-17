package model

import (
	"testing"

	"github.com/devichand579/fast-dlms/internal/backend/cpuref"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// buildTinyCacheModel builds a 3-layer synthetic model (more layers than
// buildTinyModel's 1, so multi-layer plumbing is actually exercised)
// directly as Weights, no GGUF round-trip needed for this test.
func buildTinyCacheModel() (Config, *Weights) {
	const (
		hidden  = 4
		heads   = 2
		headDim = 2
		kvHeads = 2
		ffn     = 6
		vocab   = 7
		layers  = 3
	)
	gen := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = scale * float32((i%7)-3)
		}
		return out
	}

	cfg := Config{
		Arch: ArchLLaDA, VocabSize: vocab, HiddenSize: hidden, IntermediateSize: ffn,
		NumLayers: layers, NumAttnHeads: heads, NumKVHeads: kvHeads, HeadDim: headDim,
		RopeTheta: 10000, RMSNormEps: 1e-5, MaskTokenID: vocab - 1, MaxSeqLen: 64,
	}

	w := &Weights{
		TokenEmbedding: tensor.NewF32("token_embd", []int{vocab, hidden}, gen(vocab*hidden, 0.05)),
		OutputNorm:     tensor.NewF32("output_norm", []int{hidden}, gen(hidden, 0.1)),
		Output:         tensor.NewF32("output", []int{vocab, hidden}, gen(vocab*hidden, 0.05)),
	}
	for l := 0; l < layers; l++ {
		s := float32(l+1) * 0.01
		w.Layers = append(w.Layers, LayerWeights{
			AttnNorm:   tensor.NewF32("attn_norm", []int{hidden}, gen(hidden, 0.1+s)),
			AttnQ:      tensor.NewF32("attn_q", []int{heads * headDim, hidden}, gen(heads*headDim*hidden, 0.05+s)),
			AttnK:      tensor.NewF32("attn_k", []int{kvHeads * headDim, hidden}, gen(kvHeads*headDim*hidden, 0.05+s)),
			AttnV:      tensor.NewF32("attn_v", []int{kvHeads * headDim, hidden}, gen(kvHeads*headDim*hidden, 0.05+s)),
			AttnOutput: tensor.NewF32("attn_output", []int{hidden, heads * headDim}, gen(hidden*heads*headDim, 0.05+s)),
			FFNNorm:    tensor.NewF32("ffn_norm", []int{hidden}, gen(hidden, 0.1+s)),
			FFNGate:    tensor.NewF32("ffn_gate", []int{ffn, hidden}, gen(ffn*hidden, 0.05+s)),
			FFNUp:      tensor.NewF32("ffn_up", []int{ffn, hidden}, gen(ffn*hidden, 0.05+s)),
			FFNDown:    tensor.NewF32("ffn_down", []int{hidden, ffn}, gen(hidden*ffn, 0.05+s)),
		})
	}
	return cfg, w
}

// TestForwardRowsAllRowsMatchesForward validates the mathematically-exact
// claim ForwardRows' doc comment makes: gathering rows before the head
// projection versus after must produce bit-identical values (RMSNorm and
// MatMul are both row-independent), not merely close ones.
func TestForwardRowsAllRowsMatchesForward(t *testing.T) {
	cfg, w := buildTinyCacheModel()
	b := cpuref.CPURef{}

	tokenIDs := []int{0, 3, 5, 1, 6, 2}
	seq := len(tokenIDs)
	positions := make([]int, seq)
	for i := range positions {
		positions[i] = i
	}
	mask := FullBidirectional(seq)

	want := Forward(b, w, cfg, tokenIDs, positions, mask).F32()

	all := make([]int, seq)
	for i := range all {
		all[i] = i
	}
	got := ForwardRows(b, w, cfg, tokenIDs, positions, mask, all).F32()

	if len(got) != len(want) {
		t.Fatalf("len(got)=%d, len(want)=%d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("logits[%d] = %v, want %v (row-gather must be exact)", i, got[i], want[i])
		}
	}
}

// TestForwardRowsSubsetMatchesForwardSlice checks the actual point of
// ForwardRows: a SUBSET of rows must equal the corresponding rows of a
// full Forward call, exactly (not approximately).
func TestForwardRowsSubsetMatchesForwardSlice(t *testing.T) {
	cfg, w := buildTinyCacheModel()
	b := cpuref.CPURef{}

	tokenIDs := []int{0, 3, 5, 1, 6, 2}
	seq := len(tokenIDs)
	positions := make([]int, seq)
	for i := range positions {
		positions[i] = i
	}
	mask := FullBidirectional(seq)

	full := Forward(b, w, cfg, tokenIDs, positions, mask).F32()
	vocab := cfg.VocabSize

	subset := []int{1, 4}
	got := ForwardRows(b, w, cfg, tokenIDs, positions, mask, subset).F32()
	if len(got) != len(subset)*vocab {
		t.Fatalf("len(got) = %d, want %d", len(got), len(subset)*vocab)
	}
	for i, pos := range subset {
		want := full[pos*vocab : (pos+1)*vocab]
		gotRow := got[i*vocab : (i+1)*vocab]
		for j := range want {
			if gotRow[j] != want[j] {
				t.Errorf("row %d (pos %d) elem %d = %v, want %v", i, pos, j, gotRow[j], want[j])
			}
		}
	}
}
