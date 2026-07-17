//go:build darwin && arm64

package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/chzyer/readline"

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

	sp := startSpinner(fmt.Sprintf("loading %s ...", name))
	lm := loadModel(name)
	sp.Stop()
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

	sp := startSpinner("generating ...")
	t0 := time.Now()
	res := sampler.GenerateWithOptions(lm.m, lm.w, lm.cfg, promptIDs, opts)
	secs := time.Since(t0).Seconds()
	sp.Stop()

	genIDs := truncateAtStop(res.TokenIDs[len(promptIDs):], lm.fam.StopIDs)
	fmt.Println(decodeOrIDs(lm, genIDs))
	if verbose {
		fmt.Fprintln(os.Stderr, dim.Render(fmt.Sprintf("%d steps · %.2fs · %.2f tok/s", res.StepsTaken, secs, float64(opts.GenLen)/secs)))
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

// runREPL is the interactive loop: a readline-driven prompt (up-arrow
// history persisted to ~/.fastdlms/history, line editing) with live
// streaming output. Streaming redraws the committed contiguous prefix as
// it grows — diffusion fills out of left-to-right order, so naively
// printing each newly-committed token would print scattered,
// non-reading-order text. Slash commands adjust sampler settings live.
func runREPL(lm *loadedModel, opts sampler.Options, verbose bool) {
	histPath := ""
	if dir, err := registry.DefaultDir(); err == nil {
		histPath = filepath.Join(filepath.Dir(dir), "history")
	}
	rl, err := readline.NewEx(&readline.Config{
		Prompt:          accent.Render("❯ "),
		HistoryFile:     histPath,
		InterruptPrompt: "^C",
	})
	fatalIf(err)
	defer rl.Close()

	fmt.Println(boldStyle.Render("fastdlms") + dim.Render(" · "+lm.fam.Name+" · /help for commands · Ctrl+D to exit"))
	for {
		line, err := rl.Readline()
		if err != nil { // io.EOF on Ctrl+D, readline.ErrInterrupt on Ctrl+C
			fmt.Println()
			return
		}
		prompt := strings.TrimSpace(line)
		if prompt == "" {
			continue
		}
		if strings.HasPrefix(prompt, "/") {
			if quit := replCommand(prompt, lm, &opts, &verbose); quit {
				return
			}
			continue
		}

		promptIDs := encodeOrExit(lm, prompt)

		printed := 0
		sp := startSpinner("thinking ...")
		spinning := true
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
				if spinning {
					sp.Stop()
					spinning = false
				}
				fmt.Print(text[printed:])
				printed = len(text)
			}
		}

		t0 := time.Now()
		res := sampler.GenerateWithOptions(lm.m, lm.w, lm.cfg, promptIDs, streamOpts)
		secs := time.Since(t0).Seconds()
		if spinning {
			sp.Stop()
		}

		// Print whatever the streaming callback hasn't already shown (e.g.
		// tokens that only became part of the contiguous prefix on the very
		// last step) — truncated at the stop tokens, same as one-shot.
		genIDs := truncateAtStop(res.TokenIDs[len(promptIDs):], lm.fam.StopIDs)
		full := decodeOrIDs(lm, genIDs)
		if len(full) > printed {
			fmt.Print(full[printed:])
		}
		fmt.Println()
		if verbose {
			fmt.Println(dim.Render(fmt.Sprintf("%d steps · %.2fs · %.2f tok/s", res.StepsTaken, secs, float64(opts.GenLen)/secs)))
		}
	}
}

// replCommand handles /slash commands; returns true to exit the REPL.
func replCommand(cmd string, lm *loadedModel, opts *sampler.Options, verbose *bool) bool {
	fields := strings.Fields(cmd)
	switch fields[0] {
	case "/exit", "/quit", "/q":
		return true
	case "/help":
		fmt.Println(dim.Render(`  /set <n|steps|block|gamma|flush> <value>   adjust generation settings
  /stats                                     toggle per-answer stats
  /show                                      current settings
  /exit                                      quit`))
	case "/stats":
		*verbose = !*verbose
		fmt.Println(dim.Render(fmt.Sprintf("stats %v", *verbose)))
	case "/show":
		eb := opts.Strategy.(sampler.EntropyBounded)
		fmt.Println(dim.Render(fmt.Sprintf("model=%s n=%d steps=%d block=%d gamma=%.2f flush=%.2f dynamic=%v",
			lm.fam.Name, opts.GenLen, opts.StepsPerBlock, opts.BlockLength, eb.Gamma, eb.FlushThreshold, eb.DynamicGamma)))
	case "/set":
		if len(fields) != 3 {
			fmt.Println(errStyle.Render("usage: /set <n|steps|block|gamma|flush> <value>"))
			return false
		}
		eb := opts.Strategy.(sampler.EntropyBounded)
		switch fields[1] {
		case "n":
			fmt.Sscanf(fields[2], "%d", &opts.GenLen)
		case "steps":
			fmt.Sscanf(fields[2], "%d", &opts.StepsPerBlock)
		case "block":
			fmt.Sscanf(fields[2], "%d", &opts.BlockLength)
		case "gamma":
			fmt.Sscanf(fields[2], "%f", &eb.Gamma)
			opts.Strategy = eb
		case "flush":
			fmt.Sscanf(fields[2], "%f", &eb.FlushThreshold)
			opts.Strategy = eb
		default:
			fmt.Println(errStyle.Render("unknown setting " + fields[1]))
			return false
		}
		fmt.Println(okStyle.Render("ok"))
	default:
		fmt.Println(errStyle.Render("unknown command " + fields[0] + " — try /help"))
	}
	return false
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
