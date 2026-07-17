package sampler

import (
	"testing"

	"github.com/devichand579/fast-dlms/internal/backend/cpuref"
)

func TestEOSStop(t *testing.T) {
	const eos = 9
	cases := []struct {
		name   string
		tokens []int
		masked []bool
		want   bool
	}{
		{"eos with all before committed", []int{1, 2, eos, 0}, []bool{false, false, false, true}, true},
		{"mask before eos", []int{1, 2, eos, 0}, []bool{false, true, false, true}, false},
		{"no eos", []int{1, 2, 3, 0}, []bool{false, false, false, true}, false},
		{"eos in prompt only ignored", []int{eos, 2, 3}, []bool{false, false, true}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			state := &SequenceState{TokenIDs: tc.tokens, Masked: tc.masked}
			if got := eosStop(state, 1, eos); got != tc.want {
				t.Errorf("eosStop = %v, want %v", got, tc.want)
			}
		})
	}
}

// eosSpammer commits EOS at the first masked position each step — drives
// the harness deterministically without model involvement.
type eosSpammer struct{ eos int }

func (s eosSpammer) SelectAndCommit(rows [][]float32, state *SequenceState, start, end, stepsRemaining int) []Commit {
	for pos := start; pos < end; pos++ {
		if state.Masked[pos] {
			return []Commit{{Pos: pos, TokenID: s.eos}}
		}
	}
	return nil
}

func TestGenerateEOSEarlyStop(t *testing.T) {
	cfg, w := buildTinyWeights()
	promptIDs := []int{0, 1}
	const genLen, blockLength, steps = 8, 4, 4
	eos := cfg.VocabSize - 2 // any id distinct from MaskTokenID

	res := GenerateWithOptions(cpuref.CPURef{}, w, cfg, promptIDs, Options{
		GenLen: genLen, BlockLength: blockLength, StepsPerBlock: steps,
		Strategy: eosSpammer{eos: eos},
		EOSID:    eos,
	})

	// First step commits EOS at the first generated position with nothing
	// masked before it -> immediate stop, remaining masks filled with EOS.
	if res.StepsTaken != 1 {
		t.Errorf("StepsTaken = %d, want 1 (EOS harness should stop after first commit)", res.StepsTaken)
	}
	if len(res.TokenIDs) != len(promptIDs)+genLen {
		t.Fatalf("len = %d, want %d", len(res.TokenIDs), len(promptIDs)+genLen)
	}
	for i := len(promptIDs); i < len(res.TokenIDs); i++ {
		if res.TokenIDs[i] != eos {
			t.Errorf("TokenIDs[%d] = %d, want EOS %d (committed or filled)", i, res.TokenIDs[i], eos)
		}
	}
}

func TestGenerateHarnessDisabled(t *testing.T) {
	cfg, w := buildTinyWeights()
	promptIDs := []int{0, 1}
	eos := cfg.VocabSize - 2

	res := GenerateWithOptions(cpuref.CPURef{}, w, cfg, promptIDs, Options{
		GenLen: 4, BlockLength: 2, StepsPerBlock: 2,
		Strategy: eosSpammer{eos: eos},
		EOSID:    -1, // disabled: must run the full budget despite EOS commits
	})
	// eosSpammer commits 1 token/step; 4 positions => 4 steps.
	if res.StepsTaken != 4 {
		t.Errorf("StepsTaken = %d, want 4 with harness disabled", res.StepsTaken)
	}
}
