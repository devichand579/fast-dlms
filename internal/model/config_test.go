package model

import (
	"testing"

	"github.com/devichand579/fast-dlms/internal/gguf"
)

func TestLoadConfigBasicsAndFallbacks(t *testing.T) {
	f := &gguf.File{KV: map[string]any{
		"llama.embedding_length":     uint32(4096),
		"llama.block_count":          uint32(32),
		"llama.attention.head_count": uint32(32),
		"llama.feed_forward_length":  uint32(11008),
		"llama.context_length":       uint32(4096),
		"tokenizer.ggml.tokens":      make([]any, 32000),
	}}

	cfg, err := LoadConfig(f, ArchLLaDA, "llama")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.NumKVHeads != cfg.NumAttnHeads {
		t.Errorf("NumKVHeads = %d, want fallback to NumAttnHeads = %d", cfg.NumKVHeads, cfg.NumAttnHeads)
	}
	if cfg.RopeTheta != 10000 {
		t.Errorf("RopeTheta default = %v, want 10000", cfg.RopeTheta)
	}
	if cfg.RMSNormEps != 1e-5 {
		t.Errorf("RMSNormEps default = %v, want 1e-5", cfg.RMSNormEps)
	}
	if cfg.VocabSize != 32000 {
		t.Errorf("VocabSize = %d, want 32000", cfg.VocabSize)
	}
	if cfg.HeadDim != 128 {
		t.Errorf("HeadDim = %d, want 128", cfg.HeadDim)
	}
	if cfg.MaskTokenID != -1 || cfg.BlockLength != 0 {
		t.Errorf("MaskTokenID/BlockLength = %d/%d, want -1/0 (not derivable from GGUF)", cfg.MaskTokenID, cfg.BlockLength)
	}
}

func TestLoadConfigExplicitKVHeadsAndRope(t *testing.T) {
	f := &gguf.File{KV: map[string]any{
		"qwen2.embedding_length":                 uint32(3584),
		"qwen2.block_count":                      uint32(28),
		"qwen2.attention.head_count":             uint32(28),
		"qwen2.attention.head_count_kv":          uint32(4),
		"qwen2.feed_forward_length":              uint32(18944),
		"qwen2.rope.freq_base":                   float32(1000000),
		"qwen2.attention.layer_norm_rms_epsilon": float32(1e-6),
		"tokenizer.ggml.tokens":                  make([]any, 152064),
	}}

	cfg, err := LoadConfig(f, ArchDream, "qwen2")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.NumKVHeads != 4 {
		t.Errorf("NumKVHeads = %d, want 4 (GQA)", cfg.NumKVHeads)
	}
	if cfg.RopeTheta != 1000000 {
		t.Errorf("RopeTheta = %v, want 1000000", cfg.RopeTheta)
	}
	if cfg.RMSNormEps != 1e-6 {
		t.Errorf("RMSNormEps = %v, want 1e-6", cfg.RMSNormEps)
	}
}

// TestLoadConfigPrefersExplicitVocabSizeOverShorterTokenArray guards
// against a real bug found on a real Dream-7B conversion: qwen2.vocab_size
// (152064, matching the actual embedding/output tensor row count) can
// legitimately exceed tokenizer.ggml.tokens' length (151667 — some ids are
// reserved/unnamed past the base BPE vocab + added_tokens). cfg.VocabSize
// must track the real tensor width, not the token-name-array length, or
// every downstream row-stride computation (e.g. internal/sampler/loop.go's
// unflattenLogits) silently misaligns past the first row.
func TestLoadConfigPrefersExplicitVocabSizeOverShorterTokenArray(t *testing.T) {
	f := &gguf.File{KV: map[string]any{
		"qwen2.embedding_length":        uint32(3584),
		"qwen2.block_count":             uint32(28),
		"qwen2.attention.head_count":    uint32(28),
		"qwen2.attention.head_count_kv": uint32(4),
		"qwen2.feed_forward_length":     uint32(18944),
		"qwen2.vocab_size":              uint32(152064),
		"tokenizer.ggml.tokens":         make([]any, 151667), // fewer named tokens than vocab_size
	}}

	cfg, err := LoadConfig(f, ArchDream, "qwen2")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.VocabSize != 152064 {
		t.Errorf("VocabSize = %d, want 152064 (explicit vocab_size KV, not the shorter tokens array)", cfg.VocabSize)
	}
}

func TestLoadConfigMissingRequiredKeyErrors(t *testing.T) {
	f := &gguf.File{KV: map[string]any{}}
	if _, err := LoadConfig(f, ArchLLaDA, "llama"); err == nil {
		t.Error("LoadConfig(empty) = nil error, want error")
	}
}

func TestLoadConfigMissingVocabErrors(t *testing.T) {
	f := &gguf.File{KV: map[string]any{
		"llama.embedding_length":     uint32(4),
		"llama.block_count":          uint32(1),
		"llama.attention.head_count": uint32(2),
		"llama.feed_forward_length":  uint32(6),
	}}
	if _, err := LoadConfig(f, ArchLLaDA, "llama"); err == nil {
		t.Error("LoadConfig(no vocab source) = nil error, want error")
	}
}
