//go:build darwin && arm64

package metal

import (
	"fmt"
	"math"
	"testing"

	"github.com/devichand579/fast-dlms/internal/backend"
	"github.com/devichand579/fast-dlms/internal/backend/cpuref"
	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

func approxEqual(a, b, tol float32) bool {
	d := a - b
	if d < 0 {
		d = -d
	}
	return d <= tol
}

func assertClose(t *testing.T, name string, got, want []float32, tol float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len mismatch: metal=%d cpuref=%d", name, len(got), len(want))
	}
	for i := range got {
		if !approxEqual(got[i], want[i], tol) {
			t.Errorf("%s[%d] = %v, cpuref = %v (diff %v > tol %v)", name, i, got[i], want[i], got[i]-want[i], tol)
		}
	}
}

func newTestMetal(t *testing.T) *Metal {
	t.Helper()
	m, err := New()
	if err != nil {
		t.Fatalf("metal.New: %v", err)
	}
	t.Cleanup(m.Close)
	return m
}

// f32 syncs pending encoded work, then reads t's values — ops only ENCODE
// under the deferred-batching design, so tests that call ops directly
// (rather than through model.Forward, which syncs itself) must sync before
// inspecting results.
func f32(m *Metal, t tensor.Tensor) []float32 {
	m.Sync()
	return t.F32()
}

func TestAddMatchesCPURef(t *testing.T) {
	m := newTestMetal(t)
	a := tensor.NewF32("a", []int{5}, []float32{1, 2, 3, 4, 5})
	b := tensor.NewF32("b", []int{5}, []float32{10, 20, 30, 40, 50})
	assertClose(t, "Add", f32(m, m.Add(a, b)), cpuref.CPURef{}.Add(a, b).F32(), 0)
}

func TestAddLargerRandomish(t *testing.T) {
	m := newTestMetal(t)
	const n = 10000
	av := make([]float32, n)
	bv := make([]float32, n)
	for i := range av {
		av[i] = float32(i%97) * 0.5
		bv[i] = float32(i%53) * -0.25
	}
	a := tensor.NewF32("a", []int{n}, av)
	b := tensor.NewF32("b", []int{n}, bv)
	assertClose(t, "Add", f32(m, m.Add(a, b)), cpuref.CPURef{}.Add(a, b).F32(), 0)
}

func TestMulMatchesCPURef(t *testing.T) {
	m := newTestMetal(t)
	a := tensor.NewF32("a", []int{4}, []float32{1, -2, 3, 4})
	b := tensor.NewF32("b", []int{4}, []float32{5, 6, -7, 8})
	assertClose(t, "Mul", f32(m, m.Mul(a, b)), cpuref.CPURef{}.Mul(a, b).F32(), 0)
}

func TestSiLUMatchesCPURef(t *testing.T) {
	m := newTestMetal(t)
	x := tensor.NewF32("x", []int{6}, []float32{-3, -1, 0, 0.5, 2, 5})
	assertClose(t, "SiLU", f32(m, m.SiLU(x)), cpuref.CPURef{}.SiLU(x).F32(), 1e-5)
}

func TestAddBiasMatchesCPURef(t *testing.T) {
	m := newTestMetal(t)
	x := tensor.NewF32("x", []int{3, 4}, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
	bias := tensor.NewF32("bias", []int{4}, []float32{100, 200, 300, 400})
	assertClose(t, "AddBias", f32(m, m.AddBias(x, bias)), cpuref.CPURef{}.AddBias(x, bias).F32(), 0)
}

func TestRMSNormMatchesCPURef(t *testing.T) {
	m := newTestMetal(t)
	x := tensor.NewF32("x", []int{2, 4}, []float32{1, 2, 3, 4, -1, 0.5, 2, -3})
	w := tensor.NewF32("w", []int{4}, []float32{1, 1.5, 0.5, 2})
	assertClose(t, "RMSNorm", f32(m, m.RMSNorm(x, w, 1e-5)), cpuref.CPURef{}.RMSNorm(x, w, 1e-5).F32(), 1e-4)
}

func TestRoPEMatchesCPURef(t *testing.T) {
	m := newTestMetal(t)
	// seq=3, heads=2, headDim=4
	x := tensor.NewF32("x", []int{3, 2, 4}, []float32{
		1, 2, 3, 4, 5, 6, 7, 8,
		0.5, -1, 2, 3, -2, 1, 0, 4,
		3, 3, 3, 3, -1, -1, -1, -1,
	})
	positions := []int{0, 1, 2}
	assertClose(t, "RoPE", f32(m, m.RoPE(x, positions, 10000)), cpuref.CPURef{}.RoPE(x, positions, 10000).F32(), 1e-4)
}

func TestMatMulMatchesCPURef(t *testing.T) {
	m := newTestMetal(t)
	// x: [2,3], w: [4,3] (out=4, in=3)
	x := tensor.NewF32("x", []int{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	w := tensor.NewF32("w", []int{4, 3}, []float32{
		1, 0, 0,
		0, 1, 0,
		0, 0, 1,
		1, 1, 1,
	})
	assertClose(t, "MatMul", f32(m, m.MatMul(x, w)), cpuref.CPURef{}.MatMul(x, w).F32(), 1e-4)
}

func TestMatMulLargerRandomish(t *testing.T) {
	m := newTestMetal(t)
	const seq, in, out = 8, 32, 16
	xv := make([]float32, seq*in)
	wv := make([]float32, out*in)
	for i := range xv {
		xv[i] = float32((i%13)-6) * 0.1
	}
	for i := range wv {
		wv[i] = float32((i%17)-8) * 0.05
	}
	x := tensor.NewF32("x", []int{seq, in}, xv)
	w := tensor.NewF32("w", []int{out, in}, wv)
	assertClose(t, "MatMul", f32(m, m.MatMul(x, w)), cpuref.CPURef{}.MatMul(x, w).F32(), 1e-3)
}

// TestMatMulTileBoundary uses dimensions deliberately far from any multiple
// of the tiled kernel's TILE=16 (seq=17, in=33, out=31 — each one more than
// a tile boundary) to stress the tile-load/write bounds checks that the
// uninitialized-threadgroup-memory bug (dispatchThreads' non-uniform
// threadgroup skipping vs dispatchThreadgroups' uniform dispatch) hid.
func TestMatMulTileBoundary(t *testing.T) {
	m := newTestMetal(t)
	const seq, in, out = 17, 33, 31
	xv := make([]float32, seq*in)
	wv := make([]float32, out*in)
	for i := range xv {
		xv[i] = float32((i%23)-11) * 0.07
	}
	for i := range wv {
		wv[i] = float32((i%19)-9) * 0.03
	}
	x := tensor.NewF32("x", []int{seq, in}, xv)
	w := tensor.NewF32("w", []int{out, in}, wv)
	assertClose(t, "MatMul", f32(m, m.MatMul(x, w)), cpuref.CPURef{}.MatMul(x, w).F32(), 1e-3)
}

// TestMatMulQ8_0MatchesCPURef validates the in-kernel dequantized matmul
// (kernels/matmul_q8_0.metal) against cpuref's own Q8_0 dequant-on-the-fly
// path — both start from the exact same packed bytes (gguf.EncodeQ8_0), so
// this isolates the kernel's dequant math from any quantization-error
// question (that's a separate, expected source of divergence from the
// unquantized F32 ground truth, not something this test needs to reason
// about).
func TestMatMulQ8_0MatchesCPURef(t *testing.T) {
	m := newTestMetal(t)
	const seq, in, out = 3, 64, 5 // in must be a multiple of 32 (Q8_0 block size)

	xv := make([]float32, seq*in)
	for i := range xv {
		xv[i] = float32((i%11)-5) * 0.4
	}
	wv := make([]float32, out*in)
	for i := range wv {
		wv[i] = float32((i%13)-6) * 0.25
	}

	x := tensor.NewF32("x", []int{seq, in}, xv)
	packed := gguf.EncodeQ8_0(wv)
	w := tensor.New("w", []int{out, in}, gguf.TypeQ8_0, packed)

	got := f32(m, m.MatMul(x, w))
	want := cpuref.CPURef{}.MatMul(x, w).F32()
	assertClose(t, "MatMul(Q8_0)", got, want, 1e-3)
}

// TestMatMulQ8_0TileBoundary uses larger dimensions deliberately far from
// TILE=16 multiples (seq=19, out=37) and multiple Q8_0 blocks per row
// (in=96 = 3*32) to stress the tiled Q8_0 kernel's boundary handling the
// same way TestMatMulTileBoundary does for the F32 path — this is exactly
// the kind of change (dispatchThreads vs dispatchThreadgroups,
// uninitialized shared-memory tiles) that produced silent Inf/NaN garbage
// before, so it gets its own dedicated non-aligned-shape test rather than
// relying on the smaller correctness test above to catch it.
func TestMatMulQ8_0TileBoundary(t *testing.T) {
	m := newTestMetal(t)
	const seq, in, out = 19, 96, 37

	xv := make([]float32, seq*in)
	for i := range xv {
		xv[i] = float32((i%29)-14) * 0.05
	}
	wv := make([]float32, out*in)
	for i := range wv {
		wv[i] = float32((i%23)-11) * 0.04
	}

	x := tensor.NewF32("x", []int{seq, in}, xv)
	packed := gguf.EncodeQ8_0(wv)
	w := tensor.New("w", []int{out, in}, gguf.TypeQ8_0, packed)

	got := f32(m, m.MatMul(x, w))
	want := cpuref.CPURef{}.MatMul(x, w).F32()
	assertClose(t, "MatMul(Q8_0)", got, want, 1e-2)
}

func TestAttentionMatchesCPURefSinglePosition(t *testing.T) {
	m := newTestMetal(t)
	q := tensor.NewF32("q", []int{1, 1, 2}, []float32{1, 2})
	k := tensor.NewF32("k", []int{1, 1, 2}, []float32{3, 4})
	v := tensor.NewF32("v", []int{1, 1, 2}, []float32{5, 6})
	assertClose(t, "Attention", f32(m, m.Attention(q, k, v, nil)), cpuref.CPURef{}.Attention(q, k, v, nil).F32(), 1e-5)
}

func TestAttentionMatchesCPURefGQA(t *testing.T) {
	m := newTestMetal(t)
	// 2 query heads, 1 kv head, seq=2.
	q := tensor.NewF32("q", []int{2, 2, 2}, []float32{
		1, 2, 9, 9,
		0.5, -1, 2, 3,
	})
	k := tensor.NewF32("k", []int{2, 1, 2}, []float32{3, 4, -1, 2})
	v := tensor.NewF32("v", []int{2, 1, 2}, []float32{5, 6, 1, -1})
	assertClose(t, "Attention", f32(m, m.Attention(q, k, v, nil)), cpuref.CPURef{}.Attention(q, k, v, nil).F32(), 1e-4)
}

func TestAttentionMatchesCPURefMasked(t *testing.T) {
	m := newTestMetal(t)
	q := tensor.NewF32("q", []int{2, 1, 1}, []float32{1, 1})
	k := tensor.NewF32("k", []int{2, 1, 1}, []float32{1, 1})
	v := tensor.NewF32("v", []int{2, 1, 1}, []float32{2, 6})
	mask := backend.AttentionMask{
		{true, false},
		{true, true},
	}
	assertClose(t, "Attention", f32(m, m.Attention(q, k, v, mask)), cpuref.CPURef{}.Attention(q, k, v, mask).F32(), 1e-5)
}

func TestSiLUMulMatchesComposed(t *testing.T) {
	m := newTestMetal(t)
	const n = 1000
	gv := make([]float32, n)
	uv := make([]float32, n)
	for i := range gv {
		gv[i] = float32((i%19)-9) * 0.4
		uv[i] = float32((i%7)-3) * 0.6
	}
	g := tensor.NewF32("g", []int{n}, gv)
	u := tensor.NewF32("u", []int{n}, uv)
	want := cpuref.CPURef{}.Mul(cpuref.CPURef{}.SiLU(g), u).F32()
	assertClose(t, "SiLUMul", f32(m, m.SiLUMul(g, u)), want, 1e-5)
}

func TestMatMulQ8_0TMatchesCPURef(t *testing.T) {
	m := newTestMetal(t)
	const seq, in, out = 19, 96, 37 // non-tile-aligned seq/out, 3 blocks per row

	xv := make([]float32, seq*in)
	for i := range xv {
		xv[i] = float32((i%29)-14) * 0.05
	}
	wv := make([]float32, out*in)
	for i := range wv {
		wv[i] = float32((i%23)-11) * 0.04
	}

	x := tensor.NewF32("x", []int{seq, in}, xv)
	packed := gguf.EncodeQ8_0T(wv, out, in)
	w := tensor.New("w", []int{out, in}, gguf.TypeQ8_0T, packed)

	got := f32(m, m.MatMul(x, w))
	want := cpuref.CPURef{}.MatMul(x, w).F32()
	assertClose(t, "MatMul(Q8_0T)", got, want, 1e-2)
}

// TestMatMulQ8_0TRows64 exercises the 64-row-capacity kernel (seq > 32),
// including a seq crossing into a second 64-row tile (seq=70).
func TestMatMulQ8_0TRows64(t *testing.T) {
	m := newTestMetal(t)
	for _, seq := range []int{36, 47, 64, 70} {
		const in, out = 64, 37
		xv := make([]float32, seq*in)
		for i := range xv {
			xv[i] = float32((i%29)-14) * 0.05
		}
		wv := make([]float32, out*in)
		for i := range wv {
			wv[i] = float32((i%23)-11) * 0.04
		}
		x := tensor.NewF32("x", []int{seq, in}, xv)
		w := tensor.New("w", []int{out, in}, gguf.TypeQ8_0T, gguf.EncodeQ8_0T(wv, out, in))

		got := f32(m, m.MatMul(x, w))
		want := cpuref.CPURef{}.MatMul(x, w).F32()
		assertClose(t, fmt.Sprintf("MatMul(Q8_0T seq=%d)", seq), got, want, 1e-2)
	}
}

// TestAttentionSimdMatchesCPURef exercises the simdgroup attention kernel
// (headDim=128, seq<=64 path) against cpuref, including GQA grouping and a
// masked row, at generation-realistic shapes.
func TestAttentionSimdMatchesCPURef(t *testing.T) {
	m := newTestMetal(t)
	for _, tc := range []struct{ seq, qHeads, kvHeads int }{
		{36, 32, 32},  // LLaDA shape (MHA)
		{47, 28, 4},   // Dream-like GQA shape
		{64, 8, 8},    // former capacity edge
		{100, 32, 32}, // benchmark shape (prompt+64 gen)
		{509, 8, 8},   // near the 512 slot limit, non-multiple of 32
		{3, 4, 4},     // tiny
	} {
		const headDim = 128
		qv := make([]float32, tc.seq*tc.qHeads*headDim)
		for i := range qv {
			qv[i] = float32((i%37)-18) * 0.02
		}
		kv := make([]float32, tc.seq*tc.kvHeads*headDim)
		vv := make([]float32, tc.seq*tc.kvHeads*headDim)
		for i := range kv {
			kv[i] = float32((i%29)-14) * 0.02
			vv[i] = float32((i%23)-11) * 0.03
		}
		q := tensor.NewF32("q", []int{tc.seq, tc.qHeads, headDim}, qv)
		k := tensor.NewF32("k", []int{tc.seq, tc.kvHeads, headDim}, kv)
		v := tensor.NewF32("v", []int{tc.seq, tc.kvHeads, headDim}, vv)

		// Mask off one column for one row to exercise the mask path.
		mask := make(backend.AttentionMask, tc.seq)
		for i := range mask {
			row := make([]bool, tc.seq)
			for j := range row {
				row[j] = true
			}
			mask[i] = row
		}
		if tc.seq > 2 {
			mask[1][2] = false
		}

		got := f32(m, m.Attention(q, k, v, mask))
		want := cpuref.CPURef{}.Attention(q, k, v, mask).F32()
		assertClose(t, fmt.Sprintf("Attention(simd seq=%d q=%d kv=%d)", tc.seq, tc.qHeads, tc.kvHeads), got, want, 1e-3)
	}
}

// TestLogitStatsMatchesGo validates the GPU logit-stats kernel against a
// direct Go computation at real vocab width, including a sharp row, a
// near-uniform row, and a row with a distinct runner-up.
func TestLogitStatsMatchesGo(t *testing.T) {
	m := newTestMetal(t)
	const vocab = 126464
	const seq = 4

	data := make([]float32, seq*vocab)
	for i := range data {
		data[i] = float32((i%97)-48) * 0.01 // mild variation everywhere
	}
	data[0*vocab+777] = 25   // row 0: sharp peak
	data[2*vocab+123] = 6    // row 2: peak...
	data[2*vocab+9000] = 5.5 // ...with close runner-up
	logits := tensor.NewF32("logits", []int{seq, vocab}, data)

	rows := []int{0, 2, 3}
	stats := m.LogitStats(logits, rows)
	if len(stats) != len(rows) {
		t.Fatalf("len(stats) = %d, want %d", len(stats), len(rows))
	}

	for i, r := range rows {
		row := data[r*vocab : (r+1)*vocab]
		// Direct Go reference (float64, mirrors sampler's logitStats).
		m1, m2, arg := -1e30, -1e30, 0
		for j, v := range row {
			f := float64(v)
			if f > m1 {
				m2, m1, arg = m1, f, j
			} else if f > m2 {
				m2 = f
			}
		}
		var S, T float64
		for _, v := range row {
			d := float64(v) - m1
			e := math.Exp(d)
			S += e
			T += e * d
		}
		wantP1 := 1 / S
		wantP2 := math.Exp(m2-m1) / S
		wantH := math.Log(S) - T/S

		got := stats[i]
		if got.Argmax != arg {
			t.Errorf("row %d: argmax = %d, want %d", r, got.Argmax, arg)
		}
		relTol := 2e-3
		for name, pair := range map[string][2]float64{
			"p1":      {float64(got.P1), wantP1},
			"p2":      {float64(got.P2), wantP2},
			"entropy": {float64(got.Entropy), wantH},
		} {
			g, w := pair[0], pair[1]
			denom := math.Max(math.Abs(w), 1e-9)
			if math.Abs(g-w)/denom > relTol {
				t.Errorf("row %d %s = %v, want %v", r, name, g, w)
			}
		}
	}
}

// TestGatherRowsMatchesGo validates the GPU gather kernel against a plain
// Go row-gather (arbitrary, non-contiguous, non-monotonic indices).
func TestGatherRowsMatchesGo(t *testing.T) {
	m := newTestMetal(t)
	const rows, rowFloats = 20, 37
	data := make([]float32, rows*rowFloats)
	for i := range data {
		data[i] = float32(i%53-26) * 0.1
	}
	src := tensor.NewF32("src", []int{rows, rowFloats}, data)

	indices := []int{5, 0, 19, 3, 3, 12}
	want := make([]float32, len(indices)*rowFloats)
	for i, idx := range indices {
		copy(want[i*rowFloats:(i+1)*rowFloats], data[idx*rowFloats:(idx+1)*rowFloats])
	}

	got := f32(m, m.GatherRows(src, indices, rowFloats))
	assertClose(t, "GatherRows", got, want, 0)
}
