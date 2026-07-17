//go:build darwin && arm64

package model

import (
	"os"
	"sort"
	"testing"
	"time"

	"github.com/devichand579/fast-dlms/internal/backend/metal"
	"github.com/devichand579/fast-dlms/internal/gguf"
)

// TestOpStatsRealPass prints where wall time goes inside ONE warm real-model
// forward pass, per op type at real shapes with zero-copy weights — the
// in-situ decomposition the standalone profile test can't provide (its
// weightCache-copy environment proved too noisy to trust).
func TestOpStatsRealPass(t *testing.T) {
	const ggufPath = "../../testdata/models/llada-8b-q8_0t.gguf"
	if _, err := os.Stat(ggufPath); err != nil {
		t.Skipf("Q8_0 GGUF not present: %v", err)
	}

	f, err := gguf.Open(ggufPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer f.Close()

	cfg, err := LoadConfig(f, ArchLLaDA, "llama")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	cfg.MaskTokenID = 126336
	w, err := LoadWeights(f, cfg)
	if err != nil {
		t.Fatalf("LoadWeights: %v", err)
	}

	m, err := metal.New()
	if err != nil {
		t.Fatalf("metal.New: %v", err)
	}
	defer m.Close()
	if err := m.RegisterWeightRegion(f.Raw()); err != nil {
		t.Fatalf("RegisterWeightRegion: %v", err)
	}

	meta, _ := loadGolden(t, "greeting")
	positions := make([]int, len(meta.InputIDs))
	for i := range positions {
		positions[i] = i
	}
	mask := FullBidirectional(len(meta.InputIDs))

	// Two shapes: the golden prompt as-is (seq=28) and padded with mask
	// tokens to seq=36 — the exact shape generation passes run at
	// (prompt 20 + gen 16), which crosses the BM=32 row-tile boundary.
	ids36 := append(append([]int{}, meta.InputIDs...), 126336, 126336, 126336, 126336, 126336, 126336, 126336, 126336)
	pos36 := make([]int, len(ids36))
	for i := range pos36 {
		pos36[i] = i
	}
	mask36 := FullBidirectional(len(ids36))

	for _, sh := range []struct {
		name string
		ids  []int
		pos  []int
		msk  [][]bool
	}{
		{"seq28", meta.InputIDs, positions, mask},
		{"seq36", ids36, pos36, mask36},
	} {
		Forward(m, w, cfg, sh.ids, sh.pos, sh.msk) // warm-up
		m.ResetStats()

		t0 := time.Now()
		Forward(m, w, cfg, sh.ids, sh.pos, sh.msk)
		total := time.Since(t0)
		t.Logf("== shape %s (seq=%d) ==", sh.name, len(sh.ids))
		logStats(t, m, total)
	}
}

func logStats(t *testing.T, m *metal.Metal, total time.Duration) {
	stats := m.Stats()
	type row struct {
		name  string
		count int
		tot   time.Duration
	}
	var rows []row
	var accounted time.Duration
	for name, st := range stats {
		rows = append(rows, row{name, st.Count, st.Total})
		accounted += st.Total
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].tot > rows[j].tot })

	t.Logf("one warm pass: %s total, %s inside ops (%.0f%%), rest is Go glue",
		total, accounted, 100*float64(accounted)/float64(total))
	for _, r := range rows {
		t.Logf("  %-28s x%-4d %10s  (%5.1f%% of pass, %s/call)",
			r.name, r.count, r.tot.Round(time.Microsecond),
			100*float64(r.tot)/float64(total), (r.tot / time.Duration(r.count)).Round(time.Microsecond))
	}
}
