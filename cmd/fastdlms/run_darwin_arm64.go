//go:build darwin && arm64

package main

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/devichand579/fast-dlms/internal/backend/metal"
	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/model"
	"github.com/devichand579/fast-dlms/internal/registry"
	"github.com/devichand579/fast-dlms/internal/sampler"
	"github.com/devichand579/fast-dlms/internal/tokenizer"
)

// loadedModel bundles everything one `run` invocation needs, built once and
// reused across every prompt in an interactive session.
type loadedModel struct {
	fam registry.Family
	cfg model.Config
	w   *model.Weights
	m   *metal.Metal
	tok *tokenizer.Tokenizer // nil if the pulled GGUF has no embedded tokenizer data
	f   *gguf.File
}

func cmdRun(args []string) {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	genLen := fs.Int("n", 64, "tokens to generate")
	steps := fs.Int("steps", -1, "denoising step budget per block (default: the model family's validated setting)")
	block := fs.Int("block", -1, "block length; 0 = full-sequence (default: the model family's validated setting)")
	gamma := fs.Float64("gamma", -1, "EB entropy budget (default: the model family's validated setting)")
	flush := fs.Float64("flush", 1.5, "EB low-entropy flush threshold (0 disables)")
	metric := fs.String("metric", "confidence", "EB candidate ranking metric: confidence|margin|entropy")
	dynamic := fs.Bool("dynamic", false, "EB dynamic gamma schedule (default: the model family's validated setting — on for llada, off for dream)")
	verbose := fs.Bool("verbose", false, "print tok/s and step count after each generation")
	fs.Parse(args)
	if fs.NArg() < 1 {
		fmt.Fprintln(os.Stderr, "usage: fastdlms run <model> [prompt]")
		os.Exit(2)
	}
	name := fs.Arg(0)
	prompt := strings.Join(fs.Args()[1:], " ")

	lm := loadModel(name)
	defer lm.m.Close()
	defer lm.f.Close()

	// -1 sentinels mean "not explicitly passed" -> use the family's
	// validated default (internal/registry.Family: LLaDA's block-wise
	// schedule and Dream's full-sequence schedule converge best under
	// genuinely different settings, confirmed by measurement — see
	// docs/architecture.md's Phase 7/Item 7-8 tuning history).
	stepsVal := *steps
	if stepsVal < 0 {
		stepsVal = lm.fam.DefaultSteps
	}
	gammaVal := *gamma
	if gammaVal < 0 {
		gammaVal = lm.fam.EBGamma
	}
	blockVal := *block
	if blockVal < 0 {
		blockVal = lm.fam.BlockLength
	}
	// Bool flags have no -1 sentinel, so detect an explicit -dynamic via
	// flag.Visit; otherwise use the family's validated default (on for
	// LLaDA, off for Dream — see registry.Family.EBDynamic's doc comment).
	dynamicVal := lm.fam.EBDynamic
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "dynamic" {
			dynamicVal = *dynamic
		}
	})

	opts := sampler.Options{
		GenLen: *genLen, BlockLength: blockVal, StepsPerBlock: stepsVal,
		Strategy: sampler.EntropyBounded{
			Gamma: gammaVal, FlushThreshold: *flush,
			Metric: sampler.EBMetric(*metric), DynamicGamma: dynamicVal,
		},
		EOSID: lm.fam.EOSID,
	}

	if prompt != "" {
		runOnce(lm, prompt, opts, *verbose)
		return
	}
	runREPL(lm, opts, *verbose)
}

func loadModel(name string) *loadedModel {
	fam, ok := registry.Resolve(name)
	if !ok {
		fmt.Fprintf(os.Stderr, "fastdlms: unknown model %q (known: llada, dream)\n", name)
		os.Exit(1)
	}
	dir, err := registry.DefaultDir()
	fatalIf(err)
	manifest, err := registry.LoadManifest(dir)
	fatalIf(err)
	entry, pulled := manifest.Entries[fam.Name]
	if !pulled {
		fmt.Fprintf(os.Stderr, "fastdlms: %s is not pulled yet — run `fastdlms pull %s` first\n", fam.Name, fam.Name)
		os.Exit(1)
	}

	f, err := gguf.Open(entry.GGUFPath)
	fatalIf(err)

	cfg, err := model.LoadConfig(f, fam.Arch, fam.KeyPrefix)
	fatalIf(err)
	cfg.MaskTokenID = fam.MaskTokenID

	w, err := model.LoadWeights(f, cfg)
	fatalIf(err)

	m, err := metal.New()
	fatalIf(err)
	fatalIf(m.RegisterWeightRegion(f.Raw()))

	tok, err := tokenizer.Load(f)
	if err != nil {
		tok = nil // surfaced to the caller at prompt-encoding time, not fatal here (list/show don't need it)
	}

	return &loadedModel{fam: fam, cfg: cfg, w: w, m: m, tok: tok, f: f}
}

func runOnce(lm *loadedModel, prompt string, opts sampler.Options, verbose bool) {
	promptIDs := encodeOrExit(lm, prompt)

	t0 := time.Now()
	res := sampler.GenerateWithOptions(lm.m, lm.w, lm.cfg, promptIDs, opts)
	secs := time.Since(t0).Seconds()

	genIDs := truncateAtStop(res.TokenIDs[len(promptIDs):], lm.fam.StopIDs)
	fmt.Println(decodeOrIDs(lm, genIDs))
	if verbose {
		fmt.Fprintf(os.Stderr, "[%d steps, %.2fs, %.2f tok/s]\n", res.StepsTaken, secs, float64(opts.GenLen)/secs)
	}
}

// truncateAtStop drops everything from the first stop token onward — the
// generation region is padded out to GenLen with EOSID once the model's
// real answer converges early (see loop.go's EOS early-stop harness), and
// LLaDA's chat template additionally ends assistant turns with <|eot_id|>
// (Dream's with <|im_end|>); a chat CLI should show the answer, not the
// framing tokens. An empty stop list is a no-op.
func truncateAtStop(ids []int, stopIDs []int) []int {
	for i, id := range ids {
		for _, stop := range stopIDs {
			if id == stop {
				return ids[:i]
			}
		}
	}
	return ids
}

func isStop(id int, stopIDs []int) bool {
	for _, stop := range stopIDs {
		if id == stop {
			return true
		}
	}
	return false
}

// runREPL is an interactive loop: reads a prompt per line, generates with
// live streaming (redrawing the committed contiguous prefix as it grows —
// diffusion fills out of left-to-right order, so naively printing each
// newly-committed token would print scattered, non-reading-order text),
// and prints stats after each turn like ollama's --verbose.
func runREPL(lm *loadedModel, opts sampler.Options, verbose bool) {
	fmt.Printf(">>> fastdlms %s (Ctrl+D to exit)\n", lm.fam.Name)
	scanner := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print(">>> ")
		if !scanner.Scan() {
			fmt.Println()
			return
		}
		prompt := strings.TrimSpace(scanner.Text())
		if prompt == "" {
			continue
		}
		promptIDs := encodeOrExit(lm, prompt)

		printed := 0
		streamOpts := opts
		streamOpts.OnStep = func(state *sampler.SequenceState, stepsTaken int) {
			contiguous := len(promptIDs)
			for contiguous < len(state.TokenIDs) && !state.Masked[contiguous] && !isStop(state.TokenIDs[contiguous], lm.fam.StopIDs) {
				contiguous++
			}
			if contiguous <= len(promptIDs) {
				return
			}
			text := decodeOrIDs(lm, state.TokenIDs[len(promptIDs):contiguous])
			if len(text) > printed {
				fmt.Print(text[printed:])
				printed = len(text)
			}
		}

		t0 := time.Now()
		res := sampler.GenerateWithOptions(lm.m, lm.w, lm.cfg, promptIDs, streamOpts)
		secs := time.Since(t0).Seconds()

		// Print whatever the streaming callback hasn't already shown (e.g.
		// tokens that only became part of the contiguous prefix on the very
		// last step, or if OnStep's decode-diffing missed a boundary) —
		// truncated at EOS, same as the one-shot path (see truncateAtEOS).
		genIDs := truncateAtStop(res.TokenIDs[len(promptIDs):], lm.fam.StopIDs)
		full := decodeOrIDs(lm, genIDs)
		if len(full) > printed {
			fmt.Print(full[printed:])
		}
		fmt.Println()
		if verbose {
			fmt.Printf("[%d steps, %.2fs, %.2f tok/s]\n", res.StepsTaken, secs, float64(opts.GenLen)/secs)
		}
	}
}

// encodeOrExit wraps prompt in lm.fam's real instruct-chat template
// (registry.FormatPrompt) before encoding — feeding raw, un-templated text
// to an instruct-tuned model measurably degrades generation quality
// (repetition, premature EOS collapse; see docs/architecture.md's Phase 7
// completion notes).
func encodeOrExit(lm *loadedModel, prompt string) []int {
	if lm.tok == nil {
		fmt.Fprintf(os.Stderr, "fastdlms: %s has no embedded tokenizer data (pulled before tokenizer support, or tokenizer.json wasn't available) — re-run `fastdlms pull -force %s`\n", lm.fam.Name, lm.fam.Name)
		os.Exit(1)
	}
	ids, err := registry.FormatPrompt(lm.tok, lm.fam.ChatTemplate, prompt)
	if err != nil {
		fatalIf(err)
	}
	return ids
}

func decodeOrIDs(lm *loadedModel, ids []int) string {
	if lm.tok == nil {
		return fmt.Sprint(ids)
	}
	ids32 := make([]int32, len(ids))
	for i, v := range ids {
		ids32[i] = int32(v)
	}
	return lm.tok.Decode(ids32)
}
