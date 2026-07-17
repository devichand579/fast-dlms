//go:build darwin && arm64

package model

import (
	"testing"

	"github.com/devichand579/fast-dlms/internal/backend/cpuref"
	"github.com/devichand579/fast-dlms/internal/backend/metal"
)

// TestForwardMetalMatchesCPURef runs the full transformer forward pass
// (embeddings -> N blocks -> output projection) on the GPU via the Metal
// backend and compares it against cpuref on the same tiny synthetic model
// used by TestForwardEndToEndSmoke/TestForwardMatchesToyPythonReference.
// This is the end-to-end counterpart to internal/backend/metal's
// per-kernel tests: it proves the full op sequence composes correctly on
// GPU, not just each kernel in isolation.
func TestForwardMetalMatchesCPURef(t *testing.T) {
	_, cfg, w := buildTinyModel(t)

	m, err := metal.New()
	if err != nil {
		t.Fatalf("metal.New: %v", err)
	}
	defer m.Close()

	tokenIDs := []int{0, 2, 4}
	positions := []int{0, 1, 2}
	mask := FullBidirectional(len(tokenIDs))

	wantLogits := Forward(cpuref.CPURef{}, w, cfg, tokenIDs, positions, mask).F32()
	gotLogits := Forward(m, w, cfg, tokenIDs, positions, mask).F32()

	if len(gotLogits) != len(wantLogits) {
		t.Fatalf("len(logits) = %d, want %d", len(gotLogits), len(wantLogits))
	}
	const tol = 1e-3
	for i := range wantLogits {
		d := gotLogits[i] - wantLogits[i]
		if d < 0 {
			d = -d
		}
		if d > tol {
			t.Errorf("logits[%d] = %.6f, cpuref = %.6f (diff %.6f > tol %.6f)", i, gotLogits[i], wantLogits[i], d, tol)
		}
	}
}

// TestForwardRowsMetalMatchesForward is TestForwardRowsSubsetMatchesForwardSlice's
// Metal counterpart — exercises the extra mid-pass Sync (needed to read
// the transformer stack's output for the CPU-side gather) under the real
// deferred-batching backend, not just cpuref.
func TestForwardRowsMetalMatchesForward(t *testing.T) {
	cfg, w := buildTinyCacheModel()

	m, err := metal.New()
	if err != nil {
		t.Fatalf("metal.New: %v", err)
	}
	defer m.Close()

	tokenIDs := []int{0, 3, 5, 1, 6, 2}
	seq := len(tokenIDs)
	positions := make([]int, seq)
	for i := range positions {
		positions[i] = i
	}
	mask := FullBidirectional(seq)
	vocab := cfg.VocabSize

	full := Forward(cpuref.CPURef{}, w, cfg, tokenIDs, positions, mask).F32()

	subset := []int{1, 4}
	got := ForwardRows(m, w, cfg, tokenIDs, positions, mask, subset).F32()
	if len(got) != len(subset)*vocab {
		t.Fatalf("len(got) = %d, want %d", len(got), len(subset)*vocab)
	}
	const tol = 1e-3
	for i, pos := range subset {
		want := full[pos*vocab : (pos+1)*vocab]
		gotRow := got[i*vocab : (i+1)*vocab]
		for j := range want {
			d := gotRow[j] - want[j]
			if d < 0 {
				d = -d
			}
			if d > tol {
				t.Errorf("row %d (pos %d) elem %d = %v, want %v (diff %v)", i, pos, j, gotRow[j], want[j], d)
			}
		}
	}
}
