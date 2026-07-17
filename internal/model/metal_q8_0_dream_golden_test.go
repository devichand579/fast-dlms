//go:build darwin && arm64

package model

import (
	"os"
	"testing"
	"time"

	"github.com/devichand579/fast-dlms/internal/backend/metal"
	"github.com/devichand579/fast-dlms/internal/gguf"
)

// TestForwardMetalQ8_0DreamFileZeroCopy is Dream-7B's counterpart to
// TestForwardMetalQ8_0FileZeroCopy: the actual production configuration
// (on-disk Q8_0T GGUF from cmd/fastdlms pull, zero-copy mmap'd GPU weight
// region, in-kernel dequant matmuls) compared against real
// Dream-org/Dream-v0-Instruct-7B logits dumped by
// tools/goldenref/dump_logits.py dream. This is the Phase 7 completion
// gate: it validates real GQA (28 attn heads / 4 KV heads), the new
// AddBias wiring (A1-A3), and the full-sequence scheduler's Forward() path
// all together against ground truth — the logit shift (A5) is
// deliberately NOT exercised here (dump_logits.py dumps raw, unshifted
// logits by design; the shift is validated separately, see
// internal/sampler/shift_test.go).
//
// Generate the file with:
//
//	go run ./cmd/fastdlms pull dream
//	cp ~/.fastdlms/models/dream/model-q8_0t.gguf testdata/models/dream-7b-q8_0t.gguf
//
// and the golden dump with:
//
//	.venv/bin/python tools/goldenref/dump_logits.py dream
func TestForwardMetalQ8_0DreamFileZeroCopy(t *testing.T) {
	const ggufPath = "../../testdata/models/dream-7b-q8_0t.gguf"
	if _, err := os.Stat(ggufPath); err != nil {
		t.Skipf("Dream-7B Q8_0T GGUF not present at %s (generate with cmd/fastdlms pull dream): %v", ggufPath, err)
	}

	f, err := gguf.Open(ggufPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer f.Close()

	cfg, err := LoadConfig(f, ArchDream, "qwen2")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	// mask_token_id isn't a standard GGUF key (see config.go) — the real
	// value, confirmed from Dream-org/Dream-v0-Instruct-7B's real
	// generation_config.json/added_tokens.json.
	cfg.MaskTokenID = 151666

	w, err := LoadWeights(f, cfg)
	if err != nil {
		t.Fatalf("LoadWeights: %v", err)
	}
	if w.Layers[0].AttnQBias.Data == nil {
		t.Fatal("expected non-nil AttnQBias for a real Dream checkpoint (Qwen2-family attention bias)")
	}

	m, err := metal.New()
	if err != nil {
		t.Fatalf("metal.New: %v", err)
	}
	defer m.Close()

	if err := m.RegisterWeightRegion(f.Raw()); err != nil {
		t.Fatalf("RegisterWeightRegion: %v", err)
	}

	for _, id := range []string{"dream_greeting", "dream_capital", "dream_arithmetic"} {
		t.Run(id, func(t *testing.T) {
			meta, wantLogits := loadGolden(t, id)
			if meta.VocabSize != cfg.VocabSize {
				t.Fatalf("golden vocab_size=%d, cfg.VocabSize=%d", meta.VocabSize, cfg.VocabSize)
			}
			positions := make([]int, len(meta.InputIDs))
			for i := range positions {
				positions[i] = i
			}
			mask := FullBidirectional(len(meta.InputIDs))

			t0 := time.Now()
			logits := Forward(m, w, cfg, meta.InputIDs, positions, mask)
			t.Logf("Forward() [Metal/GPU, Dream Q8_0T file, zero-copy] took %s for seq_len=%d", time.Since(t0), len(meta.InputIDs))

			got := logits.F32()
			cos := cosineSimilarity(got, wantLogits)
			t.Logf("cosine similarity vs golden (F32 reference) = %.6f", cos)

			vocab := cfg.VocabSize
			agree := 0
			for s := 0; s < len(meta.InputIDs); s++ {
				if argmax(got[s*vocab:(s+1)*vocab]) == argmax(wantLogits[s*vocab:(s+1)*vocab]) {
					agree++
				}
			}
			t.Logf("argmax agreement: %d/%d positions", agree, len(meta.InputIDs))
			if cos < 0.99 {
				t.Errorf("cosine similarity %.6f below 0.99", cos)
			}
		})
	}
}
