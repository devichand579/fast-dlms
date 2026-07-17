// Package model implements the shared LLaDA/Dream transformer forward pass:
// a config-driven core (this file), GGUF weight loading (loader.go),
// attention masking (attention_mask.go), and the forward pass itself
// (transformer.go).
package model

import (
	"fmt"

	"github.com/devichand579/fast-dlms/internal/gguf"
)

// Arch identifies which diffusion LM architecture a Config describes.
type Arch string

const (
	ArchLLaDA Arch = "llada" // Llama backbone, block-based generation
	ArchDream Arch = "dream" // Qwen2.5 backbone, GQA, fully bidirectional
)

// KeyPrefix gives the best-known GGUF metadata key prefix for each
// architecture, following llama.cpp's established convention of
// "<prefix>.embedding_length" style keys. This is UNVERIFIED against a real
// downloaded LLaDA/Dream GGUF file — confirm with `gguf-inspect` once
// weights are available (docs/architecture.md Phase 1), before trusting it
// for anything beyond local testing with synthetic fixtures.
var KeyPrefix = map[Arch]string{
	ArchLLaDA: "llama", // LLaDA-8B uses a Llama backbone
	ArchDream: "qwen2", // Dream-7B uses a Qwen2.5 backbone
}

// Config holds the architectural hyperparameters needed to run a forward
// pass. It is shared by LLaDA and Dream — they differ only in field values,
// not in code path (transformer.go has no arch-specific branches).
type Config struct {
	Arch             Arch
	VocabSize        int
	HiddenSize       int
	IntermediateSize int
	NumLayers        int
	NumAttnHeads     int
	NumKVHeads       int // == NumAttnHeads for plain MHA; < for GQA
	HeadDim          int
	RopeTheta        float32
	RMSNormEps       float32
	MaskTokenID      int // diffusion mask-token id; not derivable from standard GGUF keys, caller must set
	// BlockLength is a declarative per-model-family default (>0 for
	// LLaDA-style block scheduling, 0 for Dream's fully-bidirectional
	// generation) — a hint for callers to copy into
	// sampler.Options.BlockLength, which is what actually drives scheduler
	// selection. Nothing in internal/model or internal/sampler reads this
	// field directly.
	BlockLength int
	MaxSeqLen   int
}

// LoadConfig reads architectural hyperparameters from f's metadata, using
// prefix (see KeyPrefix) to build key names like "<prefix>.embedding_length".
// MaskTokenID and BlockLength are generation-time parameters that may not
// live in the checkpoint's own metadata at all (llama.cpp's diffusion
// example takes them as CLI flags) — LoadConfig leaves them unset (-1 and 0
// respectively); callers must set them explicitly before generation.
func LoadConfig(f *gguf.File, arch Arch, prefix string) (Config, error) {
	get := func(suffix string) (uint64, bool) { return f.Uint64(prefix + "." + suffix) }

	hidden, ok := get("embedding_length")
	if !ok {
		return Config{}, fmt.Errorf("model: missing %s.embedding_length", prefix)
	}
	layers, ok := get("block_count")
	if !ok {
		return Config{}, fmt.Errorf("model: missing %s.block_count", prefix)
	}
	heads, ok := get("attention.head_count")
	if !ok {
		return Config{}, fmt.Errorf("model: missing %s.attention.head_count", prefix)
	}
	if heads == 0 {
		return Config{}, fmt.Errorf("model: %s.attention.head_count is 0", prefix)
	}
	kvHeads, ok := get("attention.head_count_kv")
	if !ok {
		kvHeads = heads // MHA fallback when the checkpoint doesn't distinguish
	}
	ffn, ok := get("feed_forward_length")
	if !ok {
		return Config{}, fmt.Errorf("model: missing %s.feed_forward_length", prefix)
	}
	ctxLen, _ := get("context_length")

	ropeTheta, ok := f.Float32(prefix + ".rope.freq_base")
	if !ok {
		ropeTheta = 10000
	}
	eps, ok := f.Float32(prefix + ".attention.layer_norm_rms_epsilon")
	if !ok {
		eps = 1e-5
	}

	// <prefix>.vocab_size is authoritative: it's what determines the
	// embedding/output weight tensors' actual row count, both by HF
	// convention (config.json's vocab_size IS the embedding matrix's row
	// dimension) and by construction in our own internal/convert (the
	// written tensor shape comes straight from the source safetensors,
	// which always agrees with the same config.json value copied into this
	// KV). tokenizer.ggml.tokens' length is merely "how many token STRINGS
	// we have names for" — real checkpoints can have fewer named tokens
	// than vocab_size (reserved/unused ids past the end of the base BPE
	// vocab + added_tokens; confirmed on a real Dream-7B conversion:
	// qwen2.vocab_size=152064 but only 151667 tokens.ggml.tokens entries).
	// Trusting the token-array length there would desync cfg.VocabSize
	// from the real logits tensor width and corrupt every row-stride
	// computation downstream (internal/sampler/loop.go's unflattenLogits).
	vocabSize := 0
	if v, ok := get("vocab_size"); ok {
		vocabSize = int(v)
	} else if toks, ok := f.Array("tokenizer.ggml.tokens"); ok {
		vocabSize = len(toks)
	} else {
		return Config{}, fmt.Errorf("model: could not determine vocab size (no tokenizer.ggml.tokens or %s.vocab_size)", prefix)
	}

	return Config{
		Arch:             arch,
		VocabSize:        vocabSize,
		HiddenSize:       int(hidden),
		IntermediateSize: int(ffn),
		NumLayers:        int(layers),
		NumAttnHeads:     int(heads),
		NumKVHeads:       int(kvHeads),
		HeadDim:          int(hidden) / int(heads),
		RopeTheta:        ropeTheta,
		RMSNormEps:       eps,
		MaxSeqLen:        int(ctxLen),
		MaskTokenID:      -1,
		BlockLength:      0,
	}, nil
}
