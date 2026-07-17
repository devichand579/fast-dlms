package model

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"testing"
	"time"

	"github.com/devichand579/fast-dlms/internal/backend/cpuref"
	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

type goldenTensorMeta struct {
	Name       string `json:"name"`
	ByteOffset int    `json:"byte_offset"`
	ByteLen    int    `json:"byte_len"`
}

type goldenMeta struct {
	InputIDs  []int              `json:"input_ids"`
	VocabSize int                `json:"vocab_size"`
	Tensors   []goldenTensorMeta `json:"tensors"`
}

func loadGolden(t *testing.T, id string) (*goldenMeta, []float32) {
	t.Helper()
	metaBytes, err := os.ReadFile("../../testdata/golden/" + id + ".json")
	if err != nil {
		t.Fatalf("read golden meta: %v", err)
	}
	var meta goldenMeta
	if err := json.Unmarshal(metaBytes, &meta); err != nil {
		t.Fatalf("parse golden meta: %v", err)
	}

	binData, err := os.ReadFile("../../testdata/golden/" + id + ".bin")
	if err != nil {
		t.Fatalf("read golden bin: %v", err)
	}

	var logitsMeta *goldenTensorMeta
	for i := range meta.Tensors {
		if meta.Tensors[i].Name == "logits" {
			logitsMeta = &meta.Tensors[i]
		}
	}
	if logitsMeta == nil {
		t.Fatalf("no logits tensor in golden meta for %s", id)
	}

	raw := binData[logitsMeta.ByteOffset : logitsMeta.ByteOffset+logitsMeta.ByteLen]
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return &meta, out
}

// loadGoldenTensor extracts one named tensor's raw float32 values from a
// dump's .bin file, using the byte offsets recorded in its .json sidecar.
func loadGoldenTensor(t *testing.T, id, tensorName string) []float32 {
	t.Helper()
	metaBytes, err := os.ReadFile("../../testdata/golden/" + id + ".json")
	if err != nil {
		t.Fatalf("read golden meta: %v", err)
	}
	var meta goldenMeta
	if err := json.Unmarshal(metaBytes, &meta); err != nil {
		t.Fatalf("parse golden meta: %v", err)
	}
	binData, err := os.ReadFile("../../testdata/golden/" + id + ".bin")
	if err != nil {
		t.Fatalf("read golden bin: %v", err)
	}
	for _, tm := range meta.Tensors {
		if tm.Name != tensorName {
			continue
		}
		raw := binData[tm.ByteOffset : tm.ByteOffset+tm.ByteLen]
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
		return out
	}
	t.Fatalf("no tensor %q in golden meta for %s", tensorName, id)
	return nil
}

func cosineSimilarity(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func argmax(row []float32) int {
	best := 0
	for i, v := range row {
		if v > row[best] {
			best = i
		}
	}
	return best
}

// TestForwardMatchesRealLLaDAGoldenReference is the actual Phase 1 gate
// from docs/architecture.md: cpuref's Forward() output compared against
// real GSAI-ML/LLaDA-8B-Instruct logits. Skips automatically if the ~32GB
// converted GGUF isn't present locally (it's gitignored, not checked in —
// generate it with `.venv/bin/python tools/goldenref/convert_to_gguf.py
// testdata/models/llada-8b-f32.gguf` after
// `.venv/bin/python tools/goldenref/dump_logits.py`).
//
// This runs cpuref — pure, unoptimized Go fp32 — over an 8B-parameter
// model, which is slow (expect single-digit minutes per prompt). Run with
// `go test -timeout 30m ./internal/model/... -run RealLLaDA -v`.
func TestForwardMatchesRealLLaDAGoldenReference(t *testing.T) {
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
	// mask_token_id isn't a standard GGUF key (see config.go) — the real
	// value, confirmed from GSAI-ML/LLaDA-8B-Instruct's config.json.
	cfg.MaskTokenID = 126336

	w, err := LoadWeights(f, cfg)
	if err != nil {
		t.Fatalf("LoadWeights: %v", err)
	}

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
			logits := Forward(cpuref.CPURef{}, w, cfg, meta.InputIDs, positions, mask)
			t.Logf("Forward() took %s for seq_len=%d", time.Since(t0), len(meta.InputIDs))

			got := logits.F32()
			if len(got) != len(wantLogits) {
				t.Fatalf("len(logits) = %d, want %d", len(got), len(wantLogits))
			}

			cos := cosineSimilarity(got, wantLogits)
			t.Logf("cosine similarity = %.6f", cos)
			if cos < 0.999 {
				t.Errorf("cosine similarity %.6f below 0.999 threshold", cos)
			}

			// Per-position top-token agreement is a more interpretable
			// signal than raw logit distance.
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

// TestBisectRealLLaDALayerByLayer replays transformer.go's Forward() logic
// manually, one block() call at a time, comparing cpuref's hidden state
// after each layer against the golden dump's hidden_states.N (embeddings +
// each block's output — captured by tools/goldenref/dump_logits.py's
// output_hidden_states=True). This is the layer-by-layer bisection
// docs/architecture.md's Phase 1 validation plan calls for: it exists to
// tell a real implementation bug apart from generic bf16-reference-vs-fp32
// rounding drift by showing WHERE divergence starts, rather than only
// knowing the final logits differ. Same skip/runtime caveats as
// TestForwardMatchesRealLLaDAGoldenReference.
func TestBisectRealLLaDALayerByLayer(t *testing.T) {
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

	const id = "capital" // the prompt that failed TestForwardMatchesRealLLaDAGoldenReference
	meta, _ := loadGolden(t, id)
	seq := len(meta.InputIDs)
	hidden := cfg.HiddenSize

	embed := w.TokenEmbedding.F32()
	xs := make([]float32, seq*hidden)
	for s, tok := range meta.InputIDs {
		copy(xs[s*hidden:(s+1)*hidden], embed[tok*hidden:(tok+1)*hidden])
	}
	x := tensor.NewF32("embed", []int{seq, hidden}, xs)

	positions := make([]int, seq)
	for i := range positions {
		positions[i] = i
	}
	mask := FullBidirectional(seq)
	b := cpuref.CPURef{}

	check := func(layer int, x tensor.Tensor) {
		want := loadGoldenTensor(t, id, fmt.Sprintf("hidden_states.%d", layer))
		cos := cosineSimilarity(x.F32(), want)
		t.Logf("layer %2d: cosine similarity = %.6f", layer, cos)
	}

	check(0, x) // embeddings, before any transformer block runs
	for i := range w.Layers {
		t0 := time.Now()
		x = block(b, &w.Layers[i], cfg, x, positions, mask)
		t.Logf("  (block %d took %s)", i, time.Since(t0))
		check(i+1, x)
	}
}
