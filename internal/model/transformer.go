package model

import (
	"github.com/devichand579/fast-dlms/internal/backend"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// batchSyncer is implemented by backends (currently metal.Metal) whose ops
// only ENCODE GPU work: output tensor values aren't readable until Sync,
// and each pass's transient buffers recycle at ReleaseActivations. Forward
// uses it via type assertion (this package never imports metal): recycle
// at pass start — by which point the caller must be done reading the
// previous pass's outputs — and Sync before returning, exactly where the
// caller gains the right to read values. cpuref doesn't implement this and
// is unaffected.
type batchSyncer interface {
	Sync()
	ReleaseActivations()
}

// Forward runs one full transformer forward pass over tokenIDs, returning
// logits of shape [seq, VocabSize]. positions gives each token's RoPE
// position (usually 0..seq-1); mask controls which positions may attend to
// which (see attention_mask.go). This same function drives both LLaDA and
// Dream — cfg is the only thing that varies.
//
// With a batchSyncer backend, the returned logits (and any other tensor
// from this pass) remain valid only until the NEXT Forward call on the
// same backend.
func Forward(b backend.Backend, w *Weights, cfg Config, tokenIDs []int, positions []int, mask backend.AttentionMask) tensor.Tensor {
	bs, batched := b.(batchSyncer)
	if batched {
		bs.ReleaseActivations()
	}

	seq := len(tokenIDs)
	hidden := cfg.HiddenSize

	embed := w.TokenEmbedding.F32()
	xs := make([]float32, seq*hidden)
	for s, id := range tokenIDs {
		copy(xs[s*hidden:(s+1)*hidden], embed[id*hidden:(id+1)*hidden])
	}
	x := tensor.NewF32("embed", []int{seq, hidden}, xs)

	for i := range w.Layers {
		x = block(b, &w.Layers[i], cfg, x, positions, mask)
	}

	x = b.RMSNorm(x, w.OutputNorm, cfg.RMSNormEps)
	logits := b.MatMul(x, w.Output)

	if batched {
		bs.Sync()
	}
	return logits
}

// ForwardRows is Forward with the final RMSNorm+head projection restricted
// to outputRows — mathematically EXACT, not an approximation: RMSNorm and
// MatMul both act row-independently, so gathering rows before or after
// the head produces identical values. All 32 layers still run over the
// FULL sequence (bidirectional attention has no row-independent shortcut
// there); only the huge vocab-sized head matmul (~87 GFLOP at
// seq~90, VocabSize=126464) is skipped for rows nobody will read — in
// diffusion generation that's every row except the currently-masked ones,
// since remask strategies only ever read rows[pos] where
// state.Masked[pos] (see internal/sampler/{remask,entropy}.go).
//
// With a gatherBackend (metal.Metal), the row-gather itself runs on-device
// as one more deferred dispatch, so the whole pass still costs exactly
// ONE Sync, same as Forward — the fix for a first version that gathered on
// the CPU (one extra Sync) and measured as a NET LOSS on real generation
// (avg -13.6%, up to -39% on hard/many-step prompts: the extra sync's
// latency tax exceeded the skipped head matmul's savings — see
// docs/architecture.md). Backends without GatherRows (cpuref) fall back to
// a CPU gather, which is free there (no deferred batching to break).
//
// Returns compact [len(outputRows), VocabSize] logits; row i corresponds
// to sequence position outputRows[i].
func ForwardRows(b backend.Backend, w *Weights, cfg Config, tokenIDs []int, positions []int, mask backend.AttentionMask, outputRows []int) tensor.Tensor {
	bs, batched := b.(batchSyncer)
	if batched {
		bs.ReleaseActivations()
	}

	seq := len(tokenIDs)
	hidden := cfg.HiddenSize

	embed := w.TokenEmbedding.F32()
	xs := make([]float32, seq*hidden)
	for s, id := range tokenIDs {
		copy(xs[s*hidden:(s+1)*hidden], embed[id*hidden:(id+1)*hidden])
	}
	x := tensor.NewF32("embed", []int{seq, hidden}, xs)

	for i := range w.Layers {
		x = block(b, &w.Layers[i], cfg, x, positions, mask)
	}

	var xGathered tensor.Tensor
	if gb, ok := b.(gatherBackend); ok {
		xGathered = gb.GatherRows(x, outputRows, hidden)
	} else {
		if batched {
			bs.Sync()
		}
		xGathered = tensor.NewF32("x.gathered", []int{len(outputRows), hidden}, gatherRows(x.F32(), hidden, outputRows))
	}

	xGathered = b.RMSNorm(xGathered, w.OutputNorm, cfg.RMSNormEps)
	logits := b.MatMul(xGathered, w.Output)

	if batched {
		bs.Sync()
	}
	return logits
}

// gatherBackend is an optional backend fast path: extract arbitrary rows
// entirely on-device (metal.Metal implements it; cpuref falls back to a
// plain Go-slice gather in ForwardRows).
type gatherBackend interface {
	GatherRows(src tensor.Tensor, indices []int, rowFloats int) tensor.Tensor
}

// fusedSiLUMul is an optional backend fast path: silu(gate)*up in one
// dispatch (metal implements it; cpuref composes SiLU+Mul instead).
type fusedSiLUMul interface {
	SiLUMul(gate, up tensor.Tensor) tensor.Tensor
}

func block(b backend.Backend, l *LayerWeights, cfg Config, x tensor.Tensor, positions []int, mask backend.AttentionMask) tensor.Tensor {
	seq := x.Shape[0]

	normed := b.RMSNorm(x, l.AttnNorm, cfg.RMSNormEps)

	qProj := b.MatMul(normed, l.AttnQ)
	kProj := b.MatMul(normed, l.AttnK)
	vProj := b.MatMul(normed, l.AttnV)
	// Qwen2-family models (Dream-7B) carry a per-projection attention bias;
	// LLaDA's Llama-style attention has none (fields stay the zero Tensor,
	// see LayerWeights' doc comment) and this is a no-op for it.
	if l.AttnQBias.Data != nil {
		qProj = b.AddBias(qProj, l.AttnQBias)
	}
	if l.AttnKBias.Data != nil {
		kProj = b.AddBias(kProj, l.AttnKBias)
	}
	if l.AttnVBias.Data != nil {
		vProj = b.AddBias(vProj, l.AttnVBias)
	}
	q := reshape(qProj, seq, cfg.NumAttnHeads, cfg.HeadDim)
	k := reshape(kProj, seq, cfg.NumKVHeads, cfg.HeadDim)
	v := reshape(vProj, seq, cfg.NumKVHeads, cfg.HeadDim)

	q = b.RoPE(q, positions, cfg.RopeTheta)
	k = b.RoPE(k, positions, cfg.RopeTheta)

	attnOut := b.Attention(q, k, v, mask)
	flatAttnOut := tensor.NewF32(attnOut.Name+".flat", []int{seq, cfg.NumAttnHeads * cfg.HeadDim}, attnOut.F32())
	attnOut = b.MatMul(flatAttnOut, l.AttnOutput)
	x = b.Add(x, attnOut)

	normed2 := b.RMSNorm(x, l.FFNNorm, cfg.RMSNormEps)
	gateLogits := b.MatMul(normed2, l.FFNGate)
	up := b.MatMul(normed2, l.FFNUp)
	var gated tensor.Tensor
	if fb, ok := b.(fusedSiLUMul); ok {
		gated = fb.SiLUMul(gateLogits, up)
	} else {
		gated = b.Mul(b.SiLU(gateLogits), up)
	}
	down := b.MatMul(gated, l.FFNDown)
	x = b.Add(x, down)

	return x
}

// reshape reinterprets t's flat data under a new shape without copying —
// MatMul output ([seq, heads*headDim]) and the attention ops ([seq, heads,
// headDim]) agree on this being the same underlying row-major layout.
func reshape(t tensor.Tensor, seq, heads, headDim int) tensor.Tensor {
	return tensor.NewF32(t.Name+".reshaped", []int{seq, heads, headDim}, t.F32())
}

// gatherRows builds a compact [len(rows), rowFloats] slice by reading
// arbitrary rows out of a full-seq source — ForwardRows' CPU fallback for
// backends without a GatherRows fast path (metal.Metal implements the
// on-device version instead, see gatherBackend above).
func gatherRows(src []float32, rowFloats int, rows []int) []float32 {
	out := make([]float32, len(rows)*rowFloats)
	for i, row := range rows {
		copy(out[i*rowFloats:(i+1)*rowFloats], src[row*rowFloats:(row+1)*rowFloats])
	}
	return out
}
