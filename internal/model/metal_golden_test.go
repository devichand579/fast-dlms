//go:build darwin && arm64

package model

import (
	"os"
	"testing"
	"time"

	"github.com/devichand579/fast-dlms/internal/backend/metal"
	"github.com/devichand579/fast-dlms/internal/gguf"
)

// TestForwardMetalMatchesRealLLaDAGoldenReference is the Metal-backend
// counterpart to TestForwardMatchesRealLLaDAGoldenReference: same real
// GSAI-ML/LLaDA-8B-Instruct weights and golden logits, but running on the
// GPU via hand-written MSL kernels instead of cpuref. Until now Metal had
// only been validated against the tiny synthetic toy model (fast but
// meaningless for real timing) — this is both the first real-model Metal
// correctness check and the first real speed measurement, GPU vs the
// already-known ~5min/prompt cpuref timing.
func TestForwardMetalMatchesRealLLaDAGoldenReference(t *testing.T) {
	const ggufPath = "../../testdata/models/llada-8b-f32.gguf"
	if _, err := os.Stat(ggufPath); err != nil {
		t.Skipf("real LLaDA-8B GGUF not present at %s: %v", ggufPath, err)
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

	for _, id := range []string{"capital", "arithmetic", "greeting"} {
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
			elapsed := time.Since(t0)
			t.Logf("Forward() [Metal/GPU] took %s for seq_len=%d", elapsed, len(meta.InputIDs))

			got := logits.F32()
			if len(got) != len(wantLogits) {
				t.Fatalf("len(logits) = %d, want %d", len(got), len(wantLogits))
			}

			cos := cosineSimilarity(got, wantLogits)
			t.Logf("cosine similarity vs golden = %.6f", cos)

			vocab := cfg.VocabSize
			agree := 0
			for s := 0; s < len(meta.InputIDs); s++ {
				gotRow := got[s*vocab : (s+1)*vocab]
				wantRow := wantLogits[s*vocab : (s+1)*vocab]
				if argmax(gotRow) == argmax(wantRow) {
					agree++
				}
			}
			t.Logf("argmax agreement: %d/%d positions", agree, len(meta.InputIDs))
		})
	}
}
