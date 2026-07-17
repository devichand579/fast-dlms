package sampler

import (
	"reflect"
	"testing"

	"github.com/devichand579/fast-dlms/internal/backend/cpuref"
	"github.com/devichand579/fast-dlms/internal/model"
)

func TestShiftedGatherRowsNoShiftIsIdentity(t *testing.T) {
	maskedRows := []int{3, 5, 7, 8}
	gatherRows, rawIndex := shiftedGatherRows(maskedRows, false)

	if !reflect.DeepEqual(gatherRows, maskedRows) {
		t.Fatalf("gatherRows = %v, want identity %v", gatherRows, maskedRows)
	}
	for i, pos := range maskedRows {
		if rawIndex[predictionRow(pos, false)] != i {
			t.Errorf("rawIndex[%d] = %d, want %d", pos, rawIndex[pos], i)
		}
	}
}

func TestShiftedGatherRowsShiftDedupsAdjacentPositions(t *testing.T) {
	// Masked positions 0 and 1 both need raw row 0 (predictionRow(0)=0,
	// predictionRow(1)=0) -- must dedup to a single gathered row.
	maskedRows := []int{0, 1, 4, 5}
	gatherRows, rawIndex := shiftedGatherRows(maskedRows, true)

	wantGather := []int{0, 3, 4} // predictionRow: 0->0, 1->0(dup), 4->3, 5->4
	if !reflect.DeepEqual(gatherRows, wantGather) {
		t.Fatalf("gatherRows = %v, want %v", gatherRows, wantGather)
	}

	// Positions 0 and 1 must resolve to the SAME raw row (0).
	if rawIndex[predictionRow(0, true)] != rawIndex[predictionRow(1, true)] {
		t.Errorf("masked positions 0 and 1 did not collapse onto the same raw row: %d vs %d",
			rawIndex[predictionRow(0, true)], rawIndex[predictionRow(1, true)])
	}
	// 4 -> raw row 3, 5 -> raw row 4, must be distinct.
	if rawIndex[predictionRow(4, true)] == rawIndex[predictionRow(5, true)] {
		t.Error("masked positions 4 and 5 incorrectly collapsed onto the same raw row")
	}
}

func TestPredictionRowShift(t *testing.T) {
	cases := []struct{ pos, want int }{
		{0, 0}, // self-referential, no row -1
		{1, 0},
		{2, 1},
		{10, 9},
	}
	for _, c := range cases {
		if got := predictionRow(c.pos, true); got != c.want {
			t.Errorf("predictionRow(%d, true) = %d, want %d", c.pos, got, c.want)
		}
	}
	for _, pos := range []int{0, 1, 5, 10} {
		if got := predictionRow(pos, false); got != pos {
			t.Errorf("predictionRow(%d, false) = %d, want %d (identity)", pos, got, pos)
		}
	}
}

// TestGenerateWithOptionsDreamArchRunsShiftedPath is a synthetic-fixture
// smoke test proving GenerateWithOptions runs end to end with
// cfg.Arch == ArchDream (the shifted path) without a real Dream checkpoint:
// it must produce a fully-committed, in-vocab sequence exactly like the
// LLaDA path does, even though positions 0 and 1 collapse onto the same
// raw transformer row internally.
func TestGenerateWithOptionsDreamArchRunsShiftedPath(t *testing.T) {
	cfg, w := buildTinyWeights()
	cfg.Arch = model.ArchDream
	promptIDs := []int{0, 1}
	const genLen, stepsPerBlock = 4, 3

	res := GenerateWithOptions(cpuref.CPURef{}, w, cfg, promptIDs, Options{
		GenLen: genLen, BlockLength: 0, StepsPerBlock: stepsPerBlock,
		Strategy: Confidence{}, EOSID: -1,
	})

	if len(res.TokenIDs) != len(promptIDs)+genLen {
		t.Fatalf("len(TokenIDs) = %d, want %d", len(res.TokenIDs), len(promptIDs)+genLen)
	}
	for i, id := range res.TokenIDs {
		if id == cfg.MaskTokenID {
			t.Errorf("out[%d] still MASK after Dream-arch generation", i)
		}
		if id < 0 || id >= cfg.VocabSize {
			t.Errorf("out[%d] = %d out of vocab range [0,%d)", i, id, cfg.VocabSize)
		}
	}
}
