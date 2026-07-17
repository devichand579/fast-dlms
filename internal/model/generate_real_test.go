//go:build darwin && arm64

package model_test

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/devichand579/fast-dlms/internal/backend/metal"
	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/model"
	"github.com/devichand579/fast-dlms/internal/sampler"
)

// TestGenerateRealLLaDAQ8_0 runs the ACTUAL diffusion generation loop
// (sampler.Generate: block scheduling + confidence remasking, one full
// bidirectional forward pass per denoising step) on the real LLaDA-8B
// Q8_0 file with zero-copy weights — the first end-to-end text generation
// on real weights in this project, and the first tok/s number comparable
// to diffuse-cpp's benchmark methodology (tokens generated / wall time).
//
// Prompt token ids come from testdata/golden/greeting.json (already
// chat-templated by the HF tokenizer when the goldens were dumped) — the
// on-disk GGUF has no tokenizer metadata yet. Generated ids are written to
// testdata/golden/generated_greeting.json for offline decoding/coherence
// review with the cached HF tokenizer (tools/goldenref/decode_ids.py).
func TestGenerateRealLLaDAQ8_0(t *testing.T) {
	const ggufPath = "../../testdata/models/llada-8b-q8_0t.gguf"
	if _, err := os.Stat(ggufPath); err != nil {
		t.Skipf("Q8_0 GGUF not present at %s: %v", ggufPath, err)
	}

	f, err := gguf.Open(ggufPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer f.Close()

	cfg, err := model.LoadConfig(f, model.ArchLLaDA, "llama")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	cfg.MaskTokenID = 126336

	w, err := model.LoadWeights(f, cfg)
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

	metaBytes, err := os.ReadFile("../../testdata/golden/greeting.json")
	if err != nil {
		t.Fatalf("read golden meta: %v", err)
	}
	var meta struct {
		InputIDs        []int `json:"input_ids"`
		NumPromptTokens int   `json:"num_prompt_tokens"`
	}
	if err := json.Unmarshal(metaBytes, &meta); err != nil {
		t.Fatalf("parse golden meta: %v", err)
	}
	promptIDs := meta.InputIDs[:meta.NumPromptTokens]

	// llaDAEOSID is <|endoftext|> (config.json eos_token_id), the id the
	// EB sampler's early-stop harness watches for.
	const llaDAEOSID = 126081

	// Fixed-schedule baselines (Phase 2 Confidence strategy) at three step
	// counts, then the EB sampler (Phase 5): entropy-bounded adaptive
	// commits + EOS early stop, with the same 32-step budget the harness
	// should barely dip into on an easy prompt. Decoded text
	// (tools/goldenref/decode_ids.py) is the quality check for each.
	const genLen, blockLength = 16, 16
	type run struct {
		name     string
		generate func() sampler.Result
	}
	runs := []run{}
	for _, steps := range []int{16, 8, 4} {
		steps := steps
		runs = append(runs, run{
			name: fmt.Sprintf("confidence_steps%d", steps),
			generate: func() sampler.Result {
				return sampler.GenerateWithOptions(m, w, cfg, promptIDs, sampler.Options{
					GenLen: genLen, BlockLength: blockLength, StepsPerBlock: steps,
					Strategy: sampler.Confidence{}, EOSID: -1,
				})
			},
		})
	}
	for _, gamma := range []float64{0.1, 0.5} {
		gamma := gamma
		runs = append(runs, run{
			name: fmt.Sprintf("eb_gamma%.1f", gamma),
			generate: func() sampler.Result {
				return sampler.GenerateWithOptions(m, w, cfg, promptIDs, sampler.Options{
					GenLen: genLen, BlockLength: blockLength, StepsPerBlock: genLen,
					Strategy: sampler.EntropyBounded{Gamma: gamma}, EOSID: llaDAEOSID,
				})
			},
		})
	}

	for _, r := range runs {
		t0 := time.Now()
		res := r.generate()
		elapsed := time.Since(t0)

		genIDs := res.TokenIDs[len(promptIDs):]
		tokPerSec := float64(genLen) / elapsed.Seconds()
		t.Logf("%-20s %d passes, %s -> %.2f tok/s", r.name, res.StepsTaken, elapsed.Round(time.Millisecond), tokPerSec)

		for i, id := range genIDs {
			if id == cfg.MaskTokenID {
				t.Errorf("%s: genIDs[%d] still MASK after generation", r.name, i)
			}
		}

		record := map[string]any{
			"prompt_ids":    promptIDs,
			"generated_ids": genIDs,
			"steps_taken":   res.StepsTaken,
			"tok_per_sec":   fmt.Sprintf("%.2f", tokPerSec),
			"elapsed":       elapsed.String(),
		}
		buf, _ := json.MarshalIndent(record, "", "  ")
		outPath := fmt.Sprintf("../../testdata/golden/generated_greeting_%s.json", r.name)
		if err := os.WriteFile(outPath, buf, 0o644); err != nil {
			t.Fatalf("write generated ids: %v", err)
		}
	}
}
