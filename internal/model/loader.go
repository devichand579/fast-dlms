package model

import (
	"fmt"

	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// LayerWeights holds one transformer block's tensors, named per llama.cpp's
// GGUF tensor-naming convention ("blk.<i>.*"). That convention is
// architecture-agnostic across the models llama.cpp supports (including
// Qwen2), and is independently more certain than the per-architecture
// metadata key prefixes in config.go — confirm with `gguf-inspect` on a real
// file regardless before trusting either.
type LayerWeights struct {
	AttnNorm   tensor.Tensor
	AttnQ      tensor.Tensor
	AttnK      tensor.Tensor
	AttnV      tensor.Tensor
	AttnOutput tensor.Tensor
	FFNNorm    tensor.Tensor
	FFNGate    tensor.Tensor
	FFNUp      tensor.Tensor
	FFNDown    tensor.Tensor

	// AttnQBias/AttnKBias/AttnVBias are the zero Tensor (Data == nil) for
	// architectures without attention bias (LLaDA/Llama-style). Qwen2-family
	// models (Dream-7B) carry a per-projection bias term GGUF stores as
	// "blk.<i>.attn_{q,k,v}.bias" — present only when the checkpoint has it.
	AttnQBias tensor.Tensor
	AttnKBias tensor.Tensor
	AttnVBias tensor.Tensor
}

// Weights holds every tensor a forward pass needs.
type Weights struct {
	TokenEmbedding tensor.Tensor
	OutputNorm     tensor.Tensor
	Output         tensor.Tensor // tied to TokenEmbedding if the checkpoint has no separate output.weight
	Layers         []LayerWeights
}

// LoadWeights reads cfg.NumLayers worth of transformer-block tensors from f,
// wrapping each in a tensor.Tensor view with no copy — the returned Weights
// borrows f's mmap, so f must outlive it.
func LoadWeights(f *gguf.File, cfg Config) (*Weights, error) {
	get := func(name string) (tensor.Tensor, error) {
		info, ok := f.TensorByName(name)
		if !ok {
			return tensor.Tensor{}, fmt.Errorf("model: missing tensor %q", name)
		}
		data, err := f.TensorData(name)
		if err != nil {
			return tensor.Tensor{}, err
		}
		shape := make([]int, len(info.Shape))
		for i, d := range info.Shape {
			shape[i] = int(d)
		}
		return tensor.New(name, shape, info.Type, data), nil
	}
	// getOptional returns the zero Tensor (Data == nil), not an error, when
	// name isn't present — for tensors only some architectures have (e.g.
	// Qwen2-family attention bias), where absence is expected, not a bug.
	getOptional := func(name string) (tensor.Tensor, error) {
		if _, ok := f.TensorByName(name); !ok {
			return tensor.Tensor{}, nil
		}
		return get(name)
	}

	w := &Weights{Layers: make([]LayerWeights, cfg.NumLayers)}

	var err error
	if w.TokenEmbedding, err = get("token_embd.weight"); err != nil {
		return nil, err
	}
	if w.OutputNorm, err = get("output_norm.weight"); err != nil {
		return nil, err
	}
	if w.Output, err = get("output.weight"); err != nil {
		w.Output = w.TokenEmbedding // tied-embeddings fallback
	}

	for i := 0; i < cfg.NumLayers; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		l := &w.Layers[i]
		fields := []struct {
			name string
			dst  *tensor.Tensor
		}{
			{p + "attn_norm.weight", &l.AttnNorm},
			{p + "attn_q.weight", &l.AttnQ},
			{p + "attn_k.weight", &l.AttnK},
			{p + "attn_v.weight", &l.AttnV},
			{p + "attn_output.weight", &l.AttnOutput},
			{p + "ffn_norm.weight", &l.FFNNorm},
			{p + "ffn_gate.weight", &l.FFNGate},
			{p + "ffn_up.weight", &l.FFNUp},
			{p + "ffn_down.weight", &l.FFNDown},
		}
		for _, fld := range fields {
			t, err := get(fld.name)
			if err != nil {
				return nil, err
			}
			*fld.dst = t
		}

		for _, fld := range []struct {
			name string
			dst  *tensor.Tensor
		}{
			{p + "attn_q.bias", &l.AttnQBias},
			{p + "attn_k.bias", &l.AttnKBias},
			{p + "attn_v.bias", &l.AttnVBias},
		} {
			t, err := getOptional(fld.name)
			if err != nil {
				return nil, err
			}
			*fld.dst = t
		}
	}

	return w, nil
}
