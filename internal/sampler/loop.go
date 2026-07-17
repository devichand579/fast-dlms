package sampler

import (
	"github.com/devichand579/fast-dlms/internal/backend"
	"github.com/devichand579/fast-dlms/internal/model"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// Options configures GenerateWithOptions.
type Options struct {
	GenLen int
	// BlockLength selects the scheduler: <= 0 uses FullSequenceScheduler
	// (Dream-7B's non-block, whole-region diffusion), > 0 uses
	// BlockScheduler with that block size (LLaDA's semi-autoregressive
	// schedule). This is the actual driver of scheduling — Config.BlockLength
	// is only a per-model-family default callers should copy in here, never
	// read directly by this loop.
	BlockLength   int
	StepsPerBlock int // per-block forward-pass budget; adaptive strategies may use far fewer
	Strategy      RemaskStrategy

	// EOSID enables the reference EB sampler's early-stop harness when
	// >= 0 (LLaDA-8B: 126081, <|endoftext|>): generation ends the moment
	// the generated region contains an EOS with every position before it
	// committed, skipping all remaining steps AND blocks. -1 disables.
	EOSID int

	// OnStep, if non-nil, is called once per forward pass after that step's
	// commits are applied (including the final step before any early
	// return) — the natural granularity for streaming a diffusion
	// generation, since a single step can commit many tokens out of
	// left-to-right order; a per-token callback would surface confusing
	// mid-sequence gaps to a caller expecting reading-order output. nil
	// disables (default; zero overhead for existing callers).
	OnStep func(state *SequenceState, stepsTaken int)
}

// Result is a generation plus its efficiency accounting — StepsTaken (the
// number of full forward passes actually run) is the honest cost metric
// for adaptive samplers, where the per-block budget is only a ceiling.
type Result struct {
	TokenIDs   []int
	StepsTaken int
}

// Generate runs the diffusion denoising loop with a fixed per-step commit
// schedule and no early exit — the Phase 2 behavior, kept as a thin
// wrapper over GenerateWithOptions.
func Generate(b backend.Backend, w *model.Weights, cfg model.Config, promptIDs []int, genLen, blockLength, stepsPerBlock int, strategy RemaskStrategy) []int {
	return GenerateWithOptions(b, w, cfg, promptIDs, Options{
		GenLen:        genLen,
		BlockLength:   blockLength,
		StepsPerBlock: stepsPerBlock,
		Strategy:      strategy,
		EOSID:         -1,
	}).TokenIDs
}

// GenerateWithOptions runs the diffusion denoising loop: promptIDs are
// fixed context, opts.GenLen positions after it start as [MASK]
// (cfg.MaskTokenID) and are filled in block by block, up to
// opts.StepsPerBlock denoising steps per block. Every step recomputes a
// full forward pass, but restricted to currently-masked rows
// (model.ForwardRows) — mathematically EXACT, not an approximation (see
// its doc comment): LLaDA's own reference implementation supports no
// inter-step KV-cache-style approximation at all (docs/architecture.md),
// and two attempts at building one here were both measured as net
// regressions and reverted.
//
// On an EOS early stop (see Options.EOSID), positions still masked are
// filled with EOSID before returning — a deliberate deviation from the
// reference (which returns them masked and relies on the caller truncating
// at EOS): full-budget LLaDA runs pad exactly this way themselves, and it
// keeps the returned sequence decodable end to end.
func GenerateWithOptions(b backend.Backend, w *model.Weights, cfg model.Config, promptIDs []int, opts Options) Result {
	promptLen := len(promptIDs)
	seqLen := promptLen + opts.GenLen
	state := &SequenceState{
		TokenIDs: make([]int, seqLen),
		Masked:   make([]bool, seqLen),
	}
	copy(state.TokenIDs, promptIDs)
	for i := promptLen; i < seqLen; i++ {
		state.TokenIDs[i] = cfg.MaskTokenID
		state.Masked[i] = true
	}

	positions := make([]int, seqLen)
	for i := range positions {
		positions[i] = i
	}
	mask := model.FullBidirectional(seqLen)

	// GPU fast path: when the backend can compute per-row softmax stats
	// on-device AND the strategy can select from them, skip Go-side
	// full-vocab scans entirely (the CPU then never touches raw logits).
	sb, haveStats := b.(statsBackend)
	ss, statsStrategy := opts.Strategy.(StatsStrategy)
	useStats := haveStats && statsStrategy

	stepsTaken := 0
	var scheduler Scheduler
	if opts.BlockLength <= 0 {
		scheduler = NewFullSequenceScheduler(promptLen, opts.GenLen)
	} else {
		scheduler = NewBlockScheduler(promptLen, opts.GenLen, opts.BlockLength)
	}

	for {
		start, end, done := scheduler.NextBlock(state)
		if done {
			break
		}
		if !anyMasked(state.Masked, start, end) {
			continue // block already complete (e.g. via a wide earlier commit)
		}
		for step := opts.StepsPerBlock; step > 0; step-- {
			stepsTaken++
			maskedRows := maskedPositions(state, start, end)
			// Dream-7B's raw output head predicts "next token" per its AR
			// Qwen2.5 initialization, not "this position" like LLaDA's
			// mask-fill-native head — shiftedGatherRows/predictionRow apply
			// the one-position shift the reference _sample loop does (see
			// shift.go). shift is always false for LLaDA, making this
			// section byte-for-byte its pre-shift behavior.
			shift := cfg.Arch == model.ArchDream
			gatherRows, rawIndex := shiftedGatherRows(maskedRows, shift)
			logits := model.ForwardRows(b, w, cfg, state.TokenIDs, positions, mask, gatherRows)

			var commits []Commit
			if useStats {
				// logits is compact over gatherRows itself, so the row
				// index into it for gatherRows[i] is just i.
				allRows := make([]int, len(gatherRows))
				for i := range allRows {
					allRows[i] = i
				}
				raw := sb.LogitStats(logits, allRows)
				stats := make([]PosStat, len(maskedRows))
				for i, pos := range maskedRows {
					st := raw[rawIndex[predictionRow(pos, shift)]]
					stats[i] = PosStat{
						Pos: pos, Token: st.Argmax,
						P1: float64(st.P1), P2: float64(st.P2), Entropy: float64(st.Entropy),
					}
				}
				commits = ss.SelectFromStats(stats, state, start, end, step)
			} else {
				compact := unflattenLogits(logits, cfg.VocabSize)
				dense := make([][]float32, seqLen) // nil outside maskedRows; SelectAndCommit only reads masked positions
				for _, pos := range maskedRows {
					dense[pos] = compact[rawIndex[predictionRow(pos, shift)]]
				}
				commits = opts.Strategy.SelectAndCommit(dense, state, start, end, step)
			}

			for _, c := range commits {
				state.TokenIDs[c.Pos] = c.TokenID
				state.Masked[c.Pos] = false
			}

			if opts.OnStep != nil {
				opts.OnStep(state, stepsTaken)
			}

			if opts.EOSID >= 0 && eosStop(state, promptLen, opts.EOSID) {
				fillMasked(state, opts.EOSID)
				return Result{TokenIDs: state.TokenIDs, StepsTaken: stepsTaken}
			}
			if !anyMasked(state.Masked, promptLen, seqLen) {
				return Result{TokenIDs: state.TokenIDs, StepsTaken: stepsTaken}
			}
			if !anyMasked(state.Masked, start, end) {
				break
			}
		}
	}
	return Result{TokenIDs: state.TokenIDs, StepsTaken: stepsTaken}
}

// eosStop reports whether the generated region contains an EOS token with
// every position before it already committed — the reference EB sampler's
// check_eos_stop_condition for batch size 1.
func eosStop(state *SequenceState, promptLen, eosID int) bool {
	for i := promptLen; i < len(state.TokenIDs); i++ {
		if state.Masked[i] {
			return false // a mask before any EOS
		}
		if state.TokenIDs[i] == eosID {
			return true
		}
	}
	return false
}

func fillMasked(state *SequenceState, tokenID int) {
	for i := range state.TokenIDs {
		if state.Masked[i] {
			state.TokenIDs[i] = tokenID
			state.Masked[i] = false
		}
	}
}

func unflattenLogits(t tensor.Tensor, vocab int) [][]float32 {
	flat := t.F32()
	seq := len(flat) / vocab
	rows := make([][]float32, seq)
	for i := range rows {
		rows[i] = flat[i*vocab : (i+1)*vocab]
	}
	return rows
}

func anyMasked(masked []bool, start, end int) bool {
	for i := start; i < end; i++ {
		if masked[i] {
			return true
		}
	}
	return false
}

// PosStat is one masked position's backend-computed softmax statistics.
type PosStat struct {
	Pos     int
	Token   int // argmax token id
	P1      float64
	P2      float64
	Entropy float64
}

// statsBackend is the backend half of the GPU stats fast path
// (metal.Metal implements it; cpuref does not).
type statsBackend interface {
	LogitStats(logits tensor.Tensor, rows []int) []backend.LogitStat
}

// StatsStrategy is the strategy half: selection from backend-computed
// stats instead of raw logit rows.
type StatsStrategy interface {
	SelectFromStats(stats []PosStat, state *SequenceState, start, end, stepsRemaining int) []Commit
}

func maskedPositions(state *SequenceState, start, end int) []int {
	var rows []int
	for pos := start; pos < end; pos++ {
		if state.Masked[pos] {
			rows = append(rows, pos)
		}
	}
	return rows
}
