package model

import (
	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// QuantizeQ8_0 returns a copy of w with every matmul-fed weight tensor
// (attention Q/K/V/output projections, FFN gate/up/down, and the final LM
// head) converted to Q8_0 (internal/gguf/quant_codec.go), leaving RMSNorm
// weights and the token embedding table as F32 — ggml/llama.cpp convention
// keeps norm vectors full-precision even in quantized models, and
// backend.Backend.MatMul's quantized path doesn't extend to RMSNorm or
// Forward()'s raw embedding-lookup copy.
//
// This exists to test/benchmark the Metal Q8_0 kernel
// (kernels/matmul_q8_0.metal) against a real model without a second
// multi-GB download: it re-quantizes the F32 GGUF already on disk, in
// memory. A real quantized-from-the-start GGUF doesn't need this at all —
// LoadWeights already preserves whatever DType the file declares, and
// MatMul already dispatches on it.
func QuantizeQ8_0(w *Weights) *Weights {
	q := &Weights{
		TokenEmbedding: w.TokenEmbedding,
		OutputNorm:     w.OutputNorm,
		Output:         quantizeTensorQ8_0(w.Output),
		Layers:         make([]LayerWeights, len(w.Layers)),
	}
	for i, l := range w.Layers {
		q.Layers[i] = LayerWeights{
			AttnNorm:   l.AttnNorm,
			AttnQ:      quantizeTensorQ8_0(l.AttnQ),
			AttnK:      quantizeTensorQ8_0(l.AttnK),
			AttnV:      quantizeTensorQ8_0(l.AttnV),
			AttnOutput: quantizeTensorQ8_0(l.AttnOutput),
			FFNNorm:    l.FFNNorm,
			FFNGate:    quantizeTensorQ8_0(l.FFNGate),
			FFNUp:      quantizeTensorQ8_0(l.FFNUp),
			FFNDown:    quantizeTensorQ8_0(l.FFNDown),
		}
	}
	return q
}

func quantizeTensorQ8_0(t tensor.Tensor) tensor.Tensor {
	packed := gguf.EncodeQ8_0(t.F32())
	return tensor.New(t.Name+".q8_0", t.Shape, gguf.TypeQ8_0, packed)
}
