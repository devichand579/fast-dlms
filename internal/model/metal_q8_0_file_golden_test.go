//go:build darwin && arm64

package model

import (
	"os"
	"testing"
	"time"

	"github.com/devichand579/fast-dlms/internal/backend/metal"
	"github.com/devichand579/fast-dlms/internal/gguf"
)

// TestForwardMetalQ8_0FileZeroCopy is the intended production
// configuration from docs/architecture.md Phase 4, all three pieces
// together for the first time: (1) an on-disk Q8_0 GGUF
// (cmd/quantize-gguf, ~8.5GB vs 32GB F32 — actually fits this machine's
// 16GB unified memory), (2) mmap'd and registered as ONE zero-copy GPU
// buffer (RegisterWeightRegion — the GPU reads mmap pages directly, no
// duplicate weight copy anywhere), (3) in-kernel Q8_0 dequant matmuls.
// Compares against the same F32 golden-reference dumps as every other
// golden test. Generate the file with:
//
//	go run ./cmd/quantize-gguf testdata/models/llada-8b-f32.gguf testdata/models/llada-8b-q8_0t.gguf
func TestForwardMetalQ8_0FileZeroCopy(t *testing.T) {
	const ggufPath = "../../testdata/models/llada-8b-q8_0t.gguf"
	if _, err := os.Stat(ggufPath); err != nil {
		t.Skipf("Q8_0 GGUF not present at %s (generate with cmd/quantize-gguf): %v", ggufPath, err)
	}

	f, err := gguf.Open(ggufPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer f.Close()

	cfg, err := LoadConfig(f, ArchLLaDA, "llama")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	cfg.MaskTokenID = 126336

	w, err := LoadWeights(f, cfg)
	if err != nil {
		t.Fatalf("LoadWeights: %v", err)
	}

	m, err := metal.New()
	if err != nil {
		t.Fatalf("metal.New: %v", err)
	}
	defer m.Close()

	if err := m.RegisterWeightRegion(f.Raw()); err != nil {
		t.Fatalf("RegisterWeightRegion: %v", err)
	}

	for _, id := range []string{"greeting", "capital", "arithmetic"} {
		t.Run(id, func(t *testing.T) {
			meta, wantLogits := loadGolden(t, id)
			positions := make([]int, len(meta.InputIDs))
			for i := range positions {
				positions[i] = i
			}
			mask := FullBidirectional(len(meta.InputIDs))

			t0 := time.Now()
			logits := Forward(m, w, cfg, meta.InputIDs, positions, mask)
			t.Logf("Forward() [Metal/GPU, Q8_0 file, zero-copy] took %s for seq_len=%d", time.Since(t0), len(meta.InputIDs))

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
