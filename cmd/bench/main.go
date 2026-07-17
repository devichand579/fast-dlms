//go:build darwin && arm64

// Command bench runs the fast-dlms engine over the diffuse-cpp benchmark
// prompt set (testdata/bench/*.json, tokenized by
// tools/goldenref/tokenize_bench.py — the SAME token ids feed diffuse-cpp
// via its --tokens flag, so prompt parity is exact) and reports tok/s and
// steps per prompt, plus a machine-readable JSON for the comparison table.
//
// tok/s = gen_length / wall time, matching diffuse-cpp's methodology.
// Generated ids are saved for offline decode/quality review
// (tools/goldenref/decode_ids.py).
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/devichand579/fast-dlms/internal/backend/metal"
	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/model"
	"github.com/devichand579/fast-dlms/internal/sampler"
)

const llaDAEOSID = 126081
const llaDAMaskID = 126336

type promptSpec struct {
	Name      string `json:"name"`
	Prompt    string `json:"prompt"`
	PromptIDs []int  `json:"prompt_ids"`
}

type result struct {
	Prompt     string  `json:"prompt"`
	Config     string  `json:"config"`
	GenLen     int     `json:"gen_len"`
	Steps      int     `json:"steps_taken"`
	Seconds    float64 `json:"seconds"`
	TokPerSec  float64 `json:"tok_per_sec"`
	GenIDs     []int   `json:"generated_ids"`
	PromptIDs  []int   `json:"prompt_ids"`
	PromptText string  `json:"prompt_text"`
}

func main() {
	modelPath := flag.String("model", "testdata/models/llada-8b-q8_0t.gguf", "Q8_0T GGUF path")
	promptDir := flag.String("prompts", "testdata/bench", "directory of tokenized prompt JSONs")
	genLen := flag.Int("n", 64, "tokens to generate")
	steps := flag.Int("s", 16, "denoising step budget")
	gamma := flag.Float64("gamma", 0.5, "EB entropy budget. The source paper (Ben-Hamu et al. 2025, "+
		"arXiv:2505.24857) reports gamma=0.1 giving ~4x NFE speedup with no quality loss vs a "+
		"sequential Top-1 baseline, but that number pairs a small gamma with an UNCAPPED step "+
		"budget (~25 NFE for a ~50-token generation there, vs our fixed 16-step cap here to match "+
		"diffuse-cpp's benchmark protocol). At our fixed cap, gamma=0.1 forces most tokens into a "+
		"mass last-step commit and produces visibly garbled output (\"the the the the\", \"return "+
		"return return\") -- gamma must be tuned jointly with the step budget, not independently. "+
		"0.5 is what we validated coherent output and the diffuse-cpp head-to-head win with.")
	flush := flag.Float64("flush", 1.5, "EB low-entropy flush threshold (0 disables)")
	metric := flag.String("metric", "confidence", "EB candidate ranking metric: confidence|margin|entropy")
	dynamic := flag.Bool("dynamic", true, "EB dynamic gamma schedule (scale by fraction still masked; validated ~5% fewer NFE with equal-or-better quality on BOTH models)")
	only := flag.String("only", "", "comma-separated prompt names to run (empty = all)")
	outPath := flag.String("o", "testdata/bench/results-fastdlms.json", "results JSON path")
	flag.Parse()

	f, err := gguf.Open(*modelPath)
	must(err)
	defer f.Close()

	cfg, err := model.LoadConfig(f, model.ArchLLaDA, "llama")
	must(err)
	cfg.MaskTokenID = llaDAMaskID

	w, err := model.LoadWeights(f, cfg)
	must(err)

	m, err := metal.New()
	must(err)
	defer m.Close()
	must(m.RegisterWeightRegion(f.Raw()))

	files, err := filepath.Glob(filepath.Join(*promptDir, "*.json"))
	must(err)
	sort.Strings(files)

	var prompts []promptSpec
	for _, path := range files {
		if filepath.Base(path) == filepath.Base(*outPath) ||
			len(filepath.Base(path)) > 8 && filepath.Base(path)[:8] == "results-" {
			continue
		}
		raw, err := os.ReadFile(path)
		must(err)
		var p promptSpec
		must(json.Unmarshal(raw, &p))
		if len(p.PromptIDs) > 0 {
			prompts = append(prompts, p)
		}
	}
	if *only != "" {
		byName := map[string]promptSpec{}
		for _, p := range prompts {
			byName[p.Name] = p
		}
		var filtered []promptSpec
		for _, n := range strings.Split(*only, ",") {
			if p, ok := byName[n]; ok {
				filtered = append(filtered, p)
			}
		}
		prompts = filtered // preserves the order -only was given in, not alphabetical
	}
	if len(prompts) == 0 {
		must(fmt.Errorf("no prompts in %s (after --only filter %q)", *promptDir, *only))
	}

	// Warm-up: one pass pages the mmap'd weights in and compiles pipelines
	// so the first prompt isn't billed for one-time costs (diffuse-cpp's
	// bench likewise separates warmup).
	{
		p := prompts[0]
		sampler.GenerateWithOptions(m, w, cfg, p.PromptIDs, sampler.Options{
			GenLen: 8, BlockLength: 8, StepsPerBlock: 1,
			Strategy: sampler.Confidence{}, EOSID: -1,
		})
	}

	type config struct {
		name     string
		strategy sampler.RemaskStrategy
		eos      int
	}
	configs := []config{
		// EB + EOS harness + low-entropy flush: the DEFAULT engine config.
		{fmt.Sprintf("eb_gamma%.1f_flush%.1f_%s_dyn%v+eos", *gamma, *flush, *metric, *dynamic),
			sampler.EntropyBounded{Gamma: *gamma, FlushThreshold: *flush, Metric: sampler.EBMetric(*metric), DynamicGamma: *dynamic}, llaDAEOSID},
		{fmt.Sprintf("confidence_steps%d", *steps), sampler.Confidence{}, -1},
	}

	var results []result
	for _, cfgRun := range configs {
		fmt.Printf("== config %s (n=%d, budget %d steps) ==\n", cfgRun.name, *genLen, *steps)
		for _, p := range prompts {
			t0 := time.Now()
			res := sampler.GenerateWithOptions(m, w, cfg, p.PromptIDs, sampler.Options{
				GenLen: *genLen, BlockLength: *genLen, StepsPerBlock: *steps,
				Strategy: cfgRun.strategy, EOSID: cfgRun.eos,
			})
			secs := time.Since(t0).Seconds()
			tps := float64(*genLen) / secs

			fmt.Printf("  %-14s %5.2f tok/s  (%2d steps, %5.2fs)\n", p.Name, tps, res.StepsTaken, secs)
			results = append(results, result{
				Prompt: p.Name, Config: cfgRun.name, GenLen: *genLen,
				Steps: res.StepsTaken, Seconds: secs, TokPerSec: tps,
				GenIDs: res.TokenIDs[len(p.PromptIDs):], PromptIDs: p.PromptIDs, PromptText: p.Prompt,
			})
		}
	}

	buf, _ := json.MarshalIndent(results, "", "  ")
	must(os.WriteFile(*outPath, buf, 0o644))
	fmt.Printf("wrote %s\n", *outPath)
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "bench:", err)
		os.Exit(1)
	}
}
