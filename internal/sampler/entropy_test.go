package sampler

import (
	"math"
	"testing"
)

func TestLogitStatsUniform(t *testing.T) {
	// Uniform logits over V tokens: p1 = 1/V, entropy = ln(V).
	const V = 8
	logits := make([]float32, V)
	st := logitStats(logits)
	if !approx(st.p1, 1.0/V, 1e-9) {
		t.Errorf("p1 = %v, want %v", st.p1, 1.0/V)
	}
	if !approx(st.entropy, math.Log(V), 1e-9) {
		t.Errorf("entropy = %v, want ln(%d)=%v", st.entropy, V, math.Log(V))
	}
}

func TestLogitStatsPeaked(t *testing.T) {
	// One dominant logit: p1 ~ 1, entropy ~ 0, argmax right, p2 tiny.
	logits := []float32{0, 30, 0, 0}
	st := logitStats(logits)
	if st.argmax != 1 {
		t.Errorf("argmax = %d, want 1", st.argmax)
	}
	if st.p1 < 0.999 {
		t.Errorf("p1 = %v, want ~1", st.p1)
	}
	if st.entropy > 1e-3 {
		t.Errorf("entropy = %v, want ~0", st.entropy)
	}
	if st.p2 > 1e-9 {
		t.Errorf("p2 = %v, want ~0", st.p2)
	}
}

// peakedRow returns a vocab-3 logit row whose softmax entropy grows with
// `spread` (spread=0 -> near-zero entropy; larger -> flatter/higher).
func peakedRow(sharpness float32) []float32 {
	return []float32{sharpness, 0, 0}
}

func TestEntropyBoundedCommitsManyWhenAllSharp(t *testing.T) {
	// Every masked position is near-deterministic (entropy ~0), so the
	// budget admits all of them in one step — the adaptive-parallelism
	// behavior EB exists for.
	rows := [][]float32{
		peakedRow(30), peakedRow(30), peakedRow(30), peakedRow(30),
	}
	state := &SequenceState{TokenIDs: make([]int, 4), Masked: []bool{true, true, true, true}}

	commits := EntropyBounded{Gamma: 0.1}.SelectAndCommit(rows, state, 0, 4, 99)
	if len(commits) != 4 {
		t.Fatalf("len(commits) = %d, want 4 (all sharp positions in one step)", len(commits))
	}
	for _, c := range commits {
		if c.TokenID != 0 {
			t.Errorf("commit %+v: TokenID = %d, want 0 (argmax)", c, c.TokenID)
		}
	}
}

func TestEntropyBoundedLimitsWhenFlat(t *testing.T) {
	// One sharp position + three near-uniform ones (entropy ~ln(3)=1.1
	// each, far over a 0.1 budget). The sharp one ranks first and is
	// admitted; the first flat one is the exempted max; the next flat one
	// pushes sum-max past gamma and is rejected.
	rows := [][]float32{
		peakedRow(30),
		{0.01, 0, 0},
		{0.02, 0, 0},
		{0.03, 0, 0},
	}
	state := &SequenceState{TokenIDs: make([]int, 4), Masked: []bool{true, true, true, true}}

	commits := EntropyBounded{Gamma: 0.1}.SelectAndCommit(rows, state, 0, 4, 99)
	if len(commits) != 2 {
		t.Fatalf("len(commits) = %d, want 2 (sharp + one exempted-max flat)", len(commits))
	}
	if commits[0].Pos != 0 {
		t.Errorf("commits[0].Pos = %d, want 0 (sharpest ranks first)", commits[0].Pos)
	}
}

func TestEntropyBoundedFallbackNegativeGamma(t *testing.T) {
	rows := [][]float32{{0.5, 0, 0}, {0.9, 0, 0}}
	state := &SequenceState{TokenIDs: make([]int, 2), Masked: []bool{true, true}}

	commits := EntropyBounded{Gamma: -1}.SelectAndCommit(rows, state, 0, 2, 99)
	if len(commits) != 1 {
		t.Fatalf("len(commits) = %d, want 1 (fallback single most-certain)", len(commits))
	}
	if commits[0].Pos != 1 {
		t.Errorf("fallback pos = %d, want 1 (higher confidence)", commits[0].Pos)
	}
}

func TestEntropyBoundedSkipsUnmasked(t *testing.T) {
	rows := [][]float32{peakedRow(30), peakedRow(30)}
	state := &SequenceState{TokenIDs: make([]int, 2), Masked: []bool{false, true}}
	commits := EntropyBounded{Gamma: 0.1}.SelectAndCommit(rows, state, 0, 2, 99)
	if len(commits) != 1 || commits[0].Pos != 1 {
		t.Fatalf("commits = %+v, want exactly pos 1", commits)
	}
}

func approx(a, b, tol float64) bool {
	d := a - b
	if d < 0 {
		d = -d
	}
	return d <= tol
}

func TestEntropyBoundedLastStepCommitsAll(t *testing.T) {
	// Flat (high-entropy) rows that EB's budget would reject: on the final
	// budget step they must all commit anyway, or [MASK] leaks into output.
	rows := [][]float32{{0.1, 0, 0}, {0.05, 0, 0}, {0.02, 0, 0}}
	state := &SequenceState{TokenIDs: make([]int, 3), Masked: []bool{true, true, true}}

	if got := (EntropyBounded{Gamma: 0.1}).SelectAndCommit(rows, state, 0, 3, 2); len(got) >= 3 {
		t.Fatalf("stepsRemaining=2 committed %d, want budget-limited (<3)", len(got))
	}
	if got := (EntropyBounded{Gamma: 0.1}).SelectAndCommit(rows, state, 0, 3, 1); len(got) != 3 {
		t.Fatalf("stepsRemaining=1 committed %d, want all 3", len(got))
	}
}

func TestEntropyBoundedFlushThreshold(t *testing.T) {
	// Three moderately sharp rows: entropies well under 1.5 nats but far
	// over a strict gamma=0.1 budget for 3 positions collectively.
	rows := [][]float32{{4, 0, 0}, {3.5, 0, 0}, {3.8, 0, 0}}
	state := &SequenceState{TokenIDs: make([]int, 3), Masked: []bool{true, true, true}}

	// Without flush: budget limits commits.
	got := (EntropyBounded{Gamma: 0.1}).SelectAndCommit(rows, state, 0, 3, 8)
	if len(got) >= 3 {
		t.Fatalf("no-flush committed %d, want budget-limited", len(got))
	}
	// With flush: all rows confident -> all commit in one step.
	got = (EntropyBounded{Gamma: 0.1, FlushThreshold: 1.5}).SelectAndCommit(rows, state, 0, 3, 8)
	if len(got) != 3 {
		t.Fatalf("flush committed %d, want all 3", len(got))
	}

	// One uncertain row blocks the flush. NOTE: vocab=3 caps entropy at
	// ln(3)~=1.10, so the blocking threshold must sit below that — the
	// sharp rows are ~0.18 nats, the near-uniform one ~1.09.
	rows[1] = []float32{0.1, 0, 0}
	got = (EntropyBounded{Gamma: 0.1, FlushThreshold: 0.5}).SelectAndCommit(rows, state, 0, 3, 8)
	if len(got) >= 3 {
		t.Fatalf("flush with uncertain row committed %d, want budget-limited", len(got))
	}
}
