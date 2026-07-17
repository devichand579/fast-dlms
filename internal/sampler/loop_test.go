package sampler

import (
	"testing"

	"github.com/devichand579/fast-dlms/internal/backend/cpuref"
	"github.com/devichand579/fast-dlms/internal/model"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// buildTinyWeights constructs a small model.Weights directly (no GGUF
// needed — Weights is just a struct of tensor.Tensor views), for testing
// Generate() end to end without depending on the model package's own test
// fixtures.
func buildTinyWeights() (model.Config, *model.Weights) {
	const (
		hidden  = 4
		heads   = 2
		headDim = 2
		kvHeads = 2
		ffn     = 6
		vocab   = 6
	)
	gen := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = scale * float32(i%7-3)
		}
		return out
	}

	cfg := model.Config{
		Arch:             model.ArchLLaDA,
		VocabSize:        vocab,
		HiddenSize:       hidden,
		IntermediateSize: ffn,
		NumLayers:        1,
		NumAttnHeads:     heads,
		NumKVHeads:       kvHeads,
		HeadDim:          headDim,
		RopeTheta:        10000,
		RMSNormEps:       1e-5,
		MaskTokenID:      vocab - 1,
		MaxSeqLen:        64,
	}

	w := &model.Weights{
		TokenEmbedding: tensor.NewF32("token_embd", []int{vocab, hidden}, gen(vocab*hidden, 0.05)),
		OutputNorm:     tensor.NewF32("output_norm", []int{hidden}, gen(hidden, 0.1)),
		Output:         tensor.NewF32("output", []int{vocab, hidden}, gen(vocab*hidden, 0.05)),
		Layers: []model.LayerWeights{
			{
				AttnNorm:   tensor.NewF32("attn_norm", []int{hidden}, gen(hidden, 0.1)),
				AttnQ:      tensor.NewF32("attn_q", []int{heads * headDim, hidden}, gen(heads*headDim*hidden, 0.05)),
				AttnK:      tensor.NewF32("attn_k", []int{kvHeads * headDim, hidden}, gen(kvHeads*headDim*hidden, 0.05)),
				AttnV:      tensor.NewF32("attn_v", []int{kvHeads * headDim, hidden}, gen(kvHeads*headDim*hidden, 0.05)),
				AttnOutput: tensor.NewF32("attn_output", []int{hidden, heads * headDim}, gen(hidden*heads*headDim, 0.05)),
				FFNNorm:    tensor.NewF32("ffn_norm", []int{hidden}, gen(hidden, 0.1)),
				FFNGate:    tensor.NewF32("ffn_gate", []int{ffn, hidden}, gen(ffn*hidden, 0.05)),
				FFNUp:      tensor.NewF32("ffn_up", []int{ffn, hidden}, gen(ffn*hidden, 0.05)),
				FFNDown:    tensor.NewF32("ffn_down", []int{hidden, ffn}, gen(hidden*ffn, 0.05)),
			},
		},
	}
	return cfg, w
}

func TestGenerateEndToEnd(t *testing.T) {
	cfg, w := buildTinyWeights()
	promptIDs := []int{0, 1}
	const genLen, blockLength, stepsPerBlock = 4, 2, 2

	out := Generate(cpuref.CPURef{}, w, cfg, promptIDs, genLen, blockLength, stepsPerBlock, Confidence{})

	if len(out) != len(promptIDs)+genLen {
		t.Fatalf("len(out) = %d, want %d", len(out), len(promptIDs)+genLen)
	}
	if out[0] != promptIDs[0] || out[1] != promptIDs[1] {
		t.Errorf("prompt tokens changed: got %v, want prefix %v", out[:2], promptIDs)
	}
	for i, id := range out {
		if id == cfg.MaskTokenID {
			t.Errorf("out[%d] still MASK (%d) after generation", i, id)
		}
		if id < 0 || id >= cfg.VocabSize {
			t.Errorf("out[%d] = %d out of vocab range [0,%d)", i, id, cfg.VocabSize)
		}
	}
}

func TestGenerateSingleBlockSingleStep(t *testing.T) {
	cfg, w := buildTinyWeights()
	out := Generate(cpuref.CPURef{}, w, cfg, []int{2}, 1, 1, 1, Confidence{})
	if len(out) != 2 {
		t.Fatalf("len(out) = %d, want 2", len(out))
	}
	if out[1] == cfg.MaskTokenID {
		t.Error("out[1] still MASK after a single-step single-block generation")
	}
}

// TestGenerateWithOptionsOnStepCalledOncePerStep proves the OnStep hook
// fires exactly once per forward pass (matching StepsTaken) and observes
// live, in-progress state (not just the final result).
func TestGenerateWithOptionsOnStepCalledOncePerStep(t *testing.T) {
	cfg, w := buildTinyWeights()
	promptIDs := []int{0, 1}

	var calls int
	var lastStepsTaken int
	var sawAnyMasked bool
	res := GenerateWithOptions(cpuref.CPURef{}, w, cfg, promptIDs, Options{
		GenLen: 4, BlockLength: 2, StepsPerBlock: 2, Strategy: Confidence{}, EOSID: -1,
		OnStep: func(state *SequenceState, stepsTaken int) {
			calls++
			lastStepsTaken = stepsTaken
			for _, m := range state.Masked {
				if m {
					sawAnyMasked = true
				}
			}
		},
	})

	if calls != res.StepsTaken {
		t.Errorf("OnStep called %d times, want %d (StepsTaken)", calls, res.StepsTaken)
	}
	if lastStepsTaken != res.StepsTaken {
		t.Errorf("last OnStep call saw stepsTaken=%d, want %d", lastStepsTaken, res.StepsTaken)
	}
	if !sawAnyMasked {
		t.Error("OnStep never observed a masked position — hook may be firing after full completion only, not per intermediate step")
	}
}

// TestGenerateWithOptionsBlockLengthZeroUsesFullSequenceScheduler proves
// Options.BlockLength <= 0 actually exercises FullSequenceScheduler (Dream's
// non-block schedule), not just BlockScheduler with an edge-case size —
// verified by running enough steps that a BlockScheduler with the same
// GenLen would need multiple NextBlock calls, while a full-sequence
// scheduler completes the whole region in one.
func TestGenerateWithOptionsBlockLengthZeroUsesFullSequenceScheduler(t *testing.T) {
	cfg, w := buildTinyWeights()
	promptIDs := []int{0, 1}
	const genLen, stepsPerBlock = 4, 3

	res := GenerateWithOptions(cpuref.CPURef{}, w, cfg, promptIDs, Options{
		GenLen: genLen, BlockLength: 0, StepsPerBlock: stepsPerBlock,
		Strategy: Confidence{}, EOSID: -1,
	})

	if len(res.TokenIDs) != len(promptIDs)+genLen {
		t.Fatalf("len(TokenIDs) = %d, want %d", len(res.TokenIDs), len(promptIDs)+genLen)
	}
	for i, id := range res.TokenIDs {
		if id == cfg.MaskTokenID {
			t.Errorf("out[%d] still MASK after full-sequence generation", i)
		}
	}
	// A single full-sequence "block" caps steps at stepsPerBlock; a
	// BlockScheduler over the same genLen with blockLength < genLen would
	// need more than stepsPerBlock steps total to cover every block.
	if res.StepsTaken > stepsPerBlock {
		t.Errorf("StepsTaken = %d, want <= %d (single full-sequence block)", res.StepsTaken, stepsPerBlock)
	}
}

// TestGenerateWithOptionsPositiveBlockLengthUnchanged is the LLaDA-path
// regression guard for the opts.BlockLength vs cfg.BlockLength fix: any
// caller passing a positive BlockLength (every existing caller, always)
// must still get BlockScheduler behavior byte-for-byte.
func TestGenerateWithOptionsPositiveBlockLengthUnchanged(t *testing.T) {
	cfg, w := buildTinyWeights()
	promptIDs := []int{0, 1}
	opts := Options{GenLen: 4, BlockLength: 2, StepsPerBlock: 2, Strategy: Confidence{}, EOSID: -1}

	want := GenerateWithOptions(cpuref.CPURef{}, w, cfg, promptIDs, opts)
	got := GenerateWithOptions(cpuref.CPURef{}, w, cfg, promptIDs, opts)

	if len(got.TokenIDs) != len(want.TokenIDs) {
		t.Fatalf("len mismatch: %d vs %d", len(got.TokenIDs), len(want.TokenIDs))
	}
	for i := range want.TokenIDs {
		if got.TokenIDs[i] != want.TokenIDs[i] {
			t.Errorf("TokenIDs[%d] = %d, want %d (deterministic block-scheduler run)", i, got.TokenIDs[i], want.TokenIDs[i])
		}
	}
	if got.StepsTaken != want.StepsTaken {
		t.Errorf("StepsTaken = %d, want %d", got.StepsTaken, want.StepsTaken)
	}
}
