package model

import (
	"testing"

	"github.com/devichand579/fast-dlms/internal/backend/cpuref"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// buildTinyBiasModel is buildTinyCacheModel's 1-layer cousin, with the
// AttnQ/K/V bias fields left for the caller to set (or leave as the zero
// Tensor) so tests can compare a biased vs. unbiased forward pass.
func buildTinyBiasModel(qBias, kBias, vBias tensor.Tensor) (Config, *Weights) {
	const (
		hidden  = 4
		heads   = 2
		headDim = 2
		kvHeads = 2
		ffn     = 6
		vocab   = 7
	)
	gen := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = scale * float32((i%7)-3)
		}
		return out
	}

	cfg := Config{
		Arch: ArchDream, VocabSize: vocab, HiddenSize: hidden, IntermediateSize: ffn,
		NumLayers: 1, NumAttnHeads: heads, NumKVHeads: kvHeads, HeadDim: headDim,
		RopeTheta: 10000, RMSNormEps: 1e-5, MaskTokenID: vocab - 1, MaxSeqLen: 64,
	}

	w := &Weights{
		TokenEmbedding: tensor.NewF32("token_embd", []int{vocab, hidden}, gen(vocab*hidden, 0.05)),
		OutputNorm:     tensor.NewF32("output_norm", []int{hidden}, gen(hidden, 0.1)),
		Output:         tensor.NewF32("output", []int{vocab, hidden}, gen(vocab*hidden, 0.05)),
		Layers: []LayerWeights{{
			AttnNorm:   tensor.NewF32("attn_norm", []int{hidden}, gen(hidden, 0.1)),
			AttnQ:      tensor.NewF32("attn_q", []int{heads * headDim, hidden}, gen(heads*headDim*hidden, 0.05)),
			AttnK:      tensor.NewF32("attn_k", []int{kvHeads * headDim, hidden}, gen(kvHeads*headDim*hidden, 0.05)),
			AttnV:      tensor.NewF32("attn_v", []int{kvHeads * headDim, hidden}, gen(kvHeads*headDim*hidden, 0.05)),
			AttnOutput: tensor.NewF32("attn_output", []int{hidden, heads * headDim}, gen(hidden*heads*headDim, 0.05)),
			FFNNorm:    tensor.NewF32("ffn_norm", []int{hidden}, gen(hidden, 0.1)),
			FFNGate:    tensor.NewF32("ffn_gate", []int{ffn, hidden}, gen(ffn*hidden, 0.05)),
			FFNUp:      tensor.NewF32("ffn_up", []int{ffn, hidden}, gen(ffn*hidden, 0.05)),
			FFNDown:    tensor.NewF32("ffn_down", []int{hidden, ffn}, gen(hidden*ffn, 0.05)),
			AttnQBias:  qBias,
			AttnKBias:  kBias,
			AttnVBias:  vBias,
		}},
	}
	return cfg, w
}

func runTinyBias(t *testing.T, qBias, kBias, vBias tensor.Tensor) []float32 {
	t.Helper()
	cfg, w := buildTinyBiasModel(qBias, kBias, vBias)
	b := cpuref.CPURef{}
	tokenIDs := []int{0, 3, 5, 1}
	positions := []int{0, 1, 2, 3}
	mask := FullBidirectional(len(tokenIDs))
	return Forward(b, w, cfg, tokenIDs, positions, mask).F32()
}

// TestBlockNoBiasFieldsUnaffected is the LLaDA-path regression guard: with
// all three bias fields left as the zero Tensor (Data == nil, exactly what
// LLaDA's GGUF loading produces since it has no *.bias tensors), block()
// must take the "no bias" branch and never call AddBias.
func TestBlockNoBiasFieldsUnaffected(t *testing.T) {
	// Two identical no-bias runs must be bit-identical (sanity: the model
	// is deterministic) — establishes the baseline the other tests diff
	// against.
	a := runTinyBias(t, tensor.Tensor{}, tensor.Tensor{}, tensor.Tensor{})
	b := runTinyBias(t, tensor.Tensor{}, tensor.Tensor{}, tensor.Tensor{})
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("no-bias run not deterministic at [%d]: %v vs %v", i, a[i], b[i])
		}
	}
}

// TestBlockZeroBiasMatchesNoBias proves AddBias's wiring is a true no-op
// when the bias values are all zero (Data present, but zero-valued) versus
// the field being entirely absent (Data == nil) — i.e. adding zero bias
// must be bit-identical to skipping the AddBias call, not merely close.
func TestBlockZeroBiasMatchesNoBias(t *testing.T) {
	const heads, headDim, kvHeads = 2, 2, 2
	zeroQ := tensor.NewF32("qb", []int{heads * headDim}, make([]float32, heads*headDim))
	zeroK := tensor.NewF32("kb", []int{kvHeads * headDim}, make([]float32, kvHeads*headDim))
	zeroV := tensor.NewF32("vb", []int{kvHeads * headDim}, make([]float32, kvHeads*headDim))

	withZeroBias := runTinyBias(t, zeroQ, zeroK, zeroV)
	withNoBias := runTinyBias(t, tensor.Tensor{}, tensor.Tensor{}, tensor.Tensor{})

	if len(withZeroBias) != len(withNoBias) {
		t.Fatalf("len mismatch: %d vs %d", len(withZeroBias), len(withNoBias))
	}
	for i := range withZeroBias {
		if withZeroBias[i] != withNoBias[i] {
			t.Errorf("[%d] = %v (zero bias), want %v (no bias) — zero bias must be a true no-op", i, withZeroBias[i], withNoBias[i])
		}
	}
}

// TestBlockNonZeroBiasChangesOutput proves the bias branch actually
// executes and has an effect: a non-zero bias must change the forward
// pass's output relative to the no-bias baseline.
func TestBlockNonZeroBiasChangesOutput(t *testing.T) {
	const heads, headDim, kvHeads = 2, 2, 2
	qBias := tensor.NewF32("qb", []int{heads * headDim}, []float32{10, -10, 5, -5})
	kBias := tensor.NewF32("kb", []int{kvHeads * headDim}, []float32{1, 2, 3, 4})
	vBias := tensor.NewF32("vb", []int{kvHeads * headDim}, []float32{-1, -2, -3, -4})

	withBias := runTinyBias(t, qBias, kBias, vBias)
	withNoBias := runTinyBias(t, tensor.Tensor{}, tensor.Tensor{}, tensor.Tensor{})

	diff := false
	for i := range withBias {
		if withBias[i] != withNoBias[i] {
			diff = true
			break
		}
	}
	if !diff {
		t.Error("non-zero attention bias produced identical output to no bias — AddBias branch may not be wired in")
	}
}
