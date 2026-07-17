package sampler

import (
	"math"
	"sort"
)

// EBMetric selects the ranking score EntropyBounded uses to order candidate
// positions before applying its entropy budget — the same three options as
// the reference EB sampler's `E` parameter.
type EBMetric string

const (
	EBConfidence EBMetric = "confidence" // p(argmax); the reference default
	EBMargin     EBMetric = "margin"     // p(top1) - p(top2)
	EBEntropy    EBMetric = "entropy"    // -H (low entropy ranks first)
)

// EntropyBounded implements the EB (entropy-bounded) remasking strategy,
// ported from the reference PyTorch generate_EB: candidate positions are
// ranked most-certain-first, then greedily selected while the cumulative
// entropy of the selected set, excluding its single highest-entropy member,
// stays within Gamma (`sum(H) - max(H) <= gamma`). Exempting the max means
// one uncertain token is always affordable; each additional token must be
// collectively cheap. The effect is adaptive parallelism: easy content
// commits many tokens per forward pass, hard content commits few — the
// mechanism behind diffuse-cpp-style "2-4 steps on easy prompts" claims.
//
// Greedy decoding only (the reference's temperature=0 path — its Gumbel
// noise is an explicit passthrough at temperature 0); the optional EOS/EoT
// logit-masking knobs from LLaDA Appendix B.4 (reference defaults: off)
// are not ported.
type EntropyBounded struct {
	Gamma  float64
	Metric EBMetric

	// FlushThreshold > 0 enables low-entropy termination, the mechanism
	// behind diffuse-cpp's "2-6 steps on easy prompts": when EVERY
	// remaining masked candidate's entropy is below the threshold, all of
	// them commit in one step instead of trickling through the per-step
	// Gamma budget. Head-to-head profiling showed this exact gap — their
	// entropy_exit finished easy prompts in 3-6 steps where EB took 12-14
	// despite a faster engine. 0 disables. Their default threshold: 1.5.
	FlushThreshold float64

	// DynamicGamma scales the effective gamma by generation progress:
	// gamma_eff = Gamma * (0.5 + 1.5 * fracStillMasked), i.e. 2x Gamma
	// when the block is fully masked (commit aggressively while there are
	// many easy positions) decaying toward 0.5x as it fills in (the last
	// stragglers are the genuinely uncertain ones — over-committing them
	// is where repetition/garbling failures come from). An experiment in
	// NFE reduction; off by default.
	DynamicGamma bool
}

type ebCandidate struct {
	pos     int
	token   int
	score   float64
	entropy float64
}

// SelectAndCommit ignores stepsRemaining — EB's commit count is driven by
// the entropy budget, not a fixed per-step schedule.
func (s EntropyBounded) SelectAndCommit(rows [][]float32, state *SequenceState, start, end, stepsRemaining int) []Commit {
	var cands []ebCandidate
	for pos := start; pos < end; pos++ {
		if !state.Masked[pos] {
			continue
		}
		st := logitStats(rows[pos])
		var score float64
		switch s.Metric {
		case EBMargin:
			score = st.p1 - st.p2
		case EBEntropy:
			score = -st.entropy
		default:
			score = st.p1
		}
		cands = append(cands, ebCandidate{pos: pos, token: st.argmax, score: score, entropy: st.entropy})
	}
	if len(cands) == 0 {
		return nil
	}
	return s.selectCandidates(cands, end-start, stepsRemaining <= 1)
}

// selectCandidates applies EB's ranked entropy-budget selection — shared
// by the raw-logits and GPU-stats paths. commitAll (the budget's final
// step) bypasses the entropy budget and commits every candidate: without
// it, a finite step budget can end with [MASK] tokens leaking into the
// output (observed on hard prompts at steps=16, gen=64 — the reference
// avoids this only by defaulting its budget to gen_length). Same
// completion guarantee Confidence's ceil schedule provides.
func (s EntropyBounded) selectCandidates(cands []ebCandidate, blockLen int, commitAll bool) []Commit {
	sort.Slice(cands, func(i, j int) bool { return cands[i].score > cands[j].score })

	if !commitAll && s.FlushThreshold > 0 {
		allConfident := true
		for _, c := range cands {
			if c.entropy >= s.FlushThreshold {
				allConfident = false
				break
			}
		}
		commitAll = allConfident
	}

	if commitAll {
		commits := make([]Commit, len(cands))
		for i, c := range cands {
			commits[i] = Commit{Pos: c.pos, TokenID: c.token}
		}
		return commits
	}

	gamma := s.Gamma
	if s.DynamicGamma && blockLen > 0 {
		fracMasked := float64(len(cands)) / float64(blockLen)
		gamma = s.Gamma * (0.5 + 1.5*fracMasked)
	}

	var commits []Commit
	var sumH, maxH float64
	for _, c := range cands {
		sumH += c.entropy
		if c.entropy > maxH {
			maxH = c.entropy
		}
		if sumH-maxH <= gamma {
			commits = append(commits, Commit{Pos: c.pos, TokenID: c.token})
		} else {
			break
		}
	}
	// Reference fallback: if the budget admitted nothing, commit the single
	// most certain position so progress is always made. With Gamma >= 0
	// the first candidate always passes (sum==max => lhs 0), so this only
	// fires for negative Gamma — kept for parity and safety.
	if len(commits) == 0 {
		commits = append(commits, Commit{Pos: cands[0].pos, TokenID: cands[0].token})
	}
	return commits
}

type stats struct {
	argmax  int
	p1, p2  float64
	entropy float64
}

// logitStats computes softmax-derived per-position statistics in two passes
// with the standard max-subtraction stabilization: p1 = p(argmax),
// p2 = p(runner-up), and entropy H = log(S) - T/S where S = sum(exp(l-m))
// and T = sum(exp(l-m)*(l-m)) — algebraically -sum(p*log p).
func logitStats(logits []float32) stats {
	m, m2 := math.Inf(-1), math.Inf(-1)
	arg := 0
	for i, v := range logits {
		f := float64(v)
		if f > m {
			m2 = m
			m = f
			arg = i
		} else if f > m2 {
			m2 = f
		}
	}
	var sumExp, tilt float64
	for _, v := range logits {
		d := float64(v) - m
		e := math.Exp(d)
		sumExp += e
		tilt += e * d
	}
	return stats{
		argmax:  arg,
		p1:      1 / sumExp,
		p2:      math.Exp(m2-m) / sumExp,
		entropy: math.Log(sumExp) - tilt/sumExp,
	}
}

// SelectFromStats is the GPU-stats fast path: identical selection logic to
// SelectAndCommit, fed by backend-computed statistics instead of raw rows.
func (s EntropyBounded) SelectFromStats(stats []PosStat, state *SequenceState, start, end, stepsRemaining int) []Commit {
	if len(stats) == 0 {
		return nil
	}
	cands := make([]ebCandidate, len(stats))
	for i, st := range stats {
		var score float64
		switch s.Metric {
		case EBMargin:
			score = st.P1 - st.P2
		case EBEntropy:
			score = -st.Entropy
		default:
			score = st.P1
		}
		cands[i] = ebCandidate{pos: st.Pos, token: st.Token, score: score, entropy: st.Entropy}
	}
	return s.selectCandidates(cands, end-start, stepsRemaining <= 1)
}
