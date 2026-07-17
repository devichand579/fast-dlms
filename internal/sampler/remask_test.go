package sampler

import "testing"

func TestConfidenceSelectAndCommitPicksHighestConfidenceFirst(t *testing.T) {
	// 4 positions, vocab=3. Positions 0,2 already unmasked (skipped). Position
	// 1 has a sharp peak (high confidence); position 3 is flatter (lower
	// confidence).
	rows := [][]float32{
		{0, 0, 0},
		{0, 0, 10}, // sharp -> high confidence, argmax=2
		{0, 0, 0},
		{1, 1, 1.5}, // flatter -> lower confidence, argmax=2
	}
	state := &SequenceState{
		TokenIDs: []int{0, 0, 0, 0},
		Masked:   []bool{false, true, false, true},
	}

	// 2 masked candidates, stepsRemaining=2 -> ceil(2/2)=1 commit: the
	// higher-confidence one (pos 1).
	commits := Confidence{}.SelectAndCommit(rows, state, 0, 4, 2)
	if len(commits) != 1 {
		t.Fatalf("len(commits) = %d, want 1", len(commits))
	}
	if commits[0].Pos != 1 || commits[0].TokenID != 2 {
		t.Errorf("commits[0] = %+v, want {Pos:1 TokenID:2}", commits[0])
	}
}

func TestConfidenceSelectAndCommitLastStepTakesAll(t *testing.T) {
	rows := [][]float32{{0, 5}, {0, 1}}
	state := &SequenceState{TokenIDs: []int{0, 0}, Masked: []bool{true, true}}
	commits := Confidence{}.SelectAndCommit(rows, state, 0, 2, 1) // stepsRemaining=1 -> must take all
	if len(commits) != 2 {
		t.Fatalf("len(commits) = %d, want 2 (last step must commit everything remaining)", len(commits))
	}
}

func TestConfidenceSelectAndCommitNoneMasked(t *testing.T) {
	rows := [][]float32{{0, 1}, {0, 1}}
	state := &SequenceState{TokenIDs: []int{0, 0}, Masked: []bool{false, false}}
	commits := Confidence{}.SelectAndCommit(rows, state, 0, 2, 1)
	if commits != nil {
		t.Errorf("commits = %v, want nil", commits)
	}
}
