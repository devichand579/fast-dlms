//go:build darwin && arm64

package model

import (
	"os"
	"testing"
	"time"

	"github.com/devichand579/fast-dlms/internal/backend/metal"
	"github.com/devichand579/fast-dlms/internal/gguf"
)

// TestForwardMetalQ8_0OnRealModel quantizes the real LLaDA-8B weights to
// Q8_0 in memory (QuantizeQ8_0 — no second download needed, re-quantizes
// the F32 GGUF already on disk) and runs one forward pass through Metal's
// Q8_0 kernel path, reporting both the one-time quantization cost and the
// actual inference time+accuracy separately. This is the real-model,
// real-scale proof for kernels/matmul_q8_0.metal, beyond the small
// synthetic correctness tests in internal/backend/metal.
func TestForwardMetalQ8_0OnRealModel(t *testing.T) {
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

	wF32, err := LoadWeights(f, cfg)
	if err != nil {
		t.Fatalf("LoadWeights: %v", err)
	}

	t0 := time.Now()
	wQ8 := QuantizeQ8_0(wF32)
	t.Logf("Q8_0 quantization (one-time, in-memory, not part of steady-state inference) took %s", time.Since(t0))

	m, err := metal.New()
	if err != nil {
		t.Fatalf("metal.New: %v", err)
	}
	defer m.Close()

	meta, wantLogits := loadGolden(t, "greeting")
	positions := make([]int, len(meta.InputIDs))
	for i := range positions {
		positions[i] = i
	}
	mask := FullBidirectional(len(meta.InputIDs))

	t1 := time.Now()
	logits := Forward(m, wQ8, cfg, meta.InputIDs, positions, mask)
	t.Logf("Forward() [Metal/GPU, Q8_0 weights] took %s for seq_len=%d", time.Since(t1), len(meta.InputIDs))

	got := logits.F32()
	if len(got) != len(wantLogits) {
		t.Fatalf("len(logits) = %d, want %d", len(got), len(wantLogits))
	}

	cos := cosineSimilarity(got, wantLogits)
	t.Logf("cosine similarity vs golden (F32 reference) = %.6f", cos)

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
}
