package sampler

import (
	"math"
	"sort"
)

// RemaskStrategy picks which still-masked positions within [start,end) to
// commit this step, and what token to commit each to.
type RemaskStrategy interface {
	// SelectAndCommit returns the positions to unmask this step, given the
	// model's per-position logits for the whole sequence (rows[pos] is
	// that position's [vocab]-length logit row) and how many denoising
	// steps remain for the active block (including this one).
	SelectAndCommit(rows [][]float32, state *SequenceState, start, end, stepsRemaining int) []Commit
}

// Confidence implements confidence-based remasking (llama.cpp's default
// --diffusion-algorithm and diffuse-cpp's approach): commit the
// highest-confidence (max softmax probability) masked positions first.
// Each call commits ceil(stillMasked/stepsRemaining) positions, so the
// active block empties out after exactly stepsRemaining calls regardless
// of how many positions it contains.
type Confidence struct{}

func (Confidence) SelectAndCommit(rows [][]float32, state *SequenceState, start, end, stepsRemaining int) []Commit {
	type scored struct {
		pos   int
		token int
		conf  float32
	}
	var candidates []scored
	for pos := start; pos < end; pos++ {
		if !state.Masked[pos] {
			continue
		}
		token, conf := argmaxConfidence(rows[pos])
		candidates = append(candidates, scored{pos, token, conf})
	}
	if len(candidates) == 0 {
		return nil
	}

	numToCommit := (len(candidates) + stepsRemaining - 1) / stepsRemaining
	if numToCommit > len(candidates) {
		numToCommit = len(candidates)
	}
	if numToCommit < 1 {
		numToCommit = 1
	}

	sort.Slice(candidates, func(i, j int) bool { return candidates[i].conf > candidates[j].conf })

	commits := make([]Commit, numToCommit)
	for i := 0; i < numToCommit; i++ {
		commits[i] = Commit{Pos: candidates[i].pos, TokenID: candidates[i].token}
	}
	return commits
}

// argmaxConfidence returns the highest-logit token id and its softmax
// probability, computed without materializing the full softmax (only the
// max-probability value is needed).
func argmaxConfidence(logits []float32) (token int, confidence float32) {
	maxLogit := logits[0]
	argmax := 0
	for i, v := range logits {
		if v > maxLogit {
			maxLogit = v
			argmax = i
		}
	}
	var sum float32
	for _, v := range logits {
		sum += float32(math.Exp(float64(v - maxLogit)))
	}
	return argmax, 1 / sum
}

// SelectFromStats is Confidence's GPU-stats fast path: same ceil-scheduled
// highest-confidence-first selection, from backend-computed statistics.
func (Confidence) SelectFromStats(stats []PosStat, state *SequenceState, start, end, stepsRemaining int) []Commit {
	if len(stats) == 0 {
		return nil
	}
	numToCommit := (len(stats) + stepsRemaining - 1) / stepsRemaining
	if numToCommit > len(stats) {
		numToCommit = len(stats)
	}
	if numToCommit < 1 {
		numToCommit = 1
	}
	sorted := append([]PosStat(nil), stats...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].P1 > sorted[j].P1 })

	commits := make([]Commit, numToCommit)
	for i := 0; i < numToCommit; i++ {
		commits[i] = Commit{Pos: sorted[i].Pos, TokenID: sorted[i].Token}
	}
	return commits
}
