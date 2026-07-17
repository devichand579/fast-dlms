package cpuref

import (
	"math"
	"testing"

	"github.com/devichand579/fast-dlms/internal/backend"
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

func TestRMSNorm(t *testing.T) {
	x := tensor.NewF32("x", []int{1, 2}, []float32{3, 4})
	w := tensor.NewF32("w", []int{2}, []float32{1, 1})
	out := CPURef{}.RMSNorm(x, w, 0)

	// meanSq = (9+16)/2 = 12.5; inv = 1/sqrt(12.5)
	inv := float32(1.0 / math.Sqrt(12.5))
	want := []float32{3 * inv, 4 * inv}
	got := out.F32()
	for i := range want {
		if !approxEqual(got[i], want[i], 1e-5) {
			t.Errorf("RMSNorm()[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestMatMul(t *testing.T) {
	x := tensor.NewF32("x", []int{1, 3}, []float32{1, 2, 3})
	w := tensor.NewF32("w", []int{2, 3}, []float32{1, 0, 0, 0, 1, 0}) // selects [x0, x1]
	out := CPURef{}.MatMul(x, w)

	want := []float32{1, 2}
	got := out.F32()
	if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
		t.Errorf("MatMul() = %v, want %v", got, want)
	}
	if out.Shape[0] != 1 || out.Shape[1] != 2 {
		t.Errorf("MatMul() shape = %v, want [1 2]", out.Shape)
	}
}

func TestMatMulQ8_0(t *testing.T) {
	x := tensor.NewF32("x", []int{1, 32}, oneToN(32))
	wf32 := make([]float32, 32)
	for i := range wf32 {
		wf32[i] = float32(i%5-2) * 0.3
	}
	packed := gguf.EncodeQ8_0(wf32)
	wQ8 := tensor.New("w", []int{1, 32}, gguf.TypeQ8_0, packed)

	got := CPURef{}.MatMul(x, wQ8).F32()

	// Reference: same matmul against the F32 (undequantized) weights,
	// tolerating Q8_0's quantization error.
	wF32 := tensor.NewF32("w", []int{1, 32}, wf32)
	want := CPURef{}.MatMul(x, wF32).F32()

	if len(got) != 1 {
		t.Fatalf("len(got) = %d, want 1", len(got))
	}
	// Sum of 32 terms, each with up to ~1/127 relative quantization error
	// on the weight side; a generous absolute tolerance given the input
	// magnitudes here (x up to 32, w up to ~0.6).
	if !approxEqual(got[0], want[0], 1.0) {
		t.Errorf("MatMul(Q8_0) = %v, want ~%v", got[0], want[0])
	}
}

func oneToN(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(i + 1)
	}
	return out
}

func TestRoPEIdentityAtPositionZero(t *testing.T) {
	x := tensor.NewF32("x", []int{1, 1, 4}, []float32{1, 2, 3, 4})
	out := CPURef{}.RoPE(x, []int{0}, 10000)

	got, want := out.F32(), x.F32()
	for i := range want {
		if !approxEqual(got[i], want[i], 1e-6) {
			t.Errorf("RoPE(pos=0)[%d] = %v, want %v (identity)", i, got[i], want[i])
		}
	}
}

func TestRoPEPreservesNorm(t *testing.T) {
	// Rotation is norm-preserving regardless of theta/position — an
	// independent correctness check that doesn't require hardcoding trig
	// values matching the implementation under test.
	x := tensor.NewF32("x", []int{1, 1, 4}, []float32{1, 2, 3, 4})
	for _, pos := range []int{0, 1, 5, 100} {
		out := CPURef{}.RoPE(x, []int{pos}, 500)
		var beforeNorm, afterNorm float32
		for _, v := range x.F32() {
			beforeNorm += v * v
		}
		for _, v := range out.F32() {
			afterNorm += v * v
		}
		if !approxEqual(beforeNorm, afterNorm, 1e-3) {
			t.Errorf("pos=%d: norm not preserved: before=%v after=%v", pos, beforeNorm, afterNorm)
		}
	}
}

func TestAttentionSinglePositionEqualsV(t *testing.T) {
	q := tensor.NewF32("q", []int{1, 1, 2}, []float32{1, 2})
	k := tensor.NewF32("k", []int{1, 1, 2}, []float32{3, 4})
	v := tensor.NewF32("v", []int{1, 1, 2}, []float32{5, 6})

	out := CPURef{}.Attention(q, k, v, nil)
	got, want := out.F32(), []float32{5, 6}
	for i := range want {
		if !approxEqual(got[i], want[i], 1e-5) {
			t.Errorf("Attention()[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestAttentionGQASharesKVHead(t *testing.T) {
	// 2 query heads, 1 kv head, single position: both query heads must
	// produce the same output since they share the only kv head and there's
	// nothing else to differentiate them at seq_len=1.
	q := tensor.NewF32("q", []int{1, 2, 2}, []float32{1, 2, 9, 9})
	k := tensor.NewF32("k", []int{1, 1, 2}, []float32{3, 4})
	v := tensor.NewF32("v", []int{1, 1, 2}, []float32{5, 6})

	out := CPURef{}.Attention(q, k, v, nil)
	got := out.F32() // [head0: 2 floats][head1: 2 floats]
	want := []float32{5, 6, 5, 6}
	for i := range want {
		if !approxEqual(got[i], want[i], 1e-5) {
			t.Errorf("Attention(GQA)[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestAttentionMaskRestrictsVisibility(t *testing.T) {
	// seq=2, 1 head, headDim=1. Position 0 can only see itself; position 1
	// sees both, with equal scores so softmax is uniform.
	q := tensor.NewF32("q", []int{2, 1, 1}, []float32{1, 1})
	k := tensor.NewF32("k", []int{2, 1, 1}, []float32{1, 1})
	v := tensor.NewF32("v", []int{2, 1, 1}, []float32{2, 6})
	mask := backend.AttentionMask{
		{true, false},
		{true, true},
	}

	out := CPURef{}.Attention(q, k, v, mask)
	got := out.F32()
	want := []float32{2, 4} // pos0 -> v[0]; pos1 -> avg(v[0],v[1])
	for i := range want {
		if !approxEqual(got[i], want[i], 1e-5) {
			t.Errorf("Attention(masked)[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestSiLU(t *testing.T) {
	x := tensor.NewF32("x", []int{2}, []float32{0, 2})
	out := CPURef{}.SiLU(x)
	got := out.F32()

	if !approxEqual(got[0], 0, 1e-6) {
		t.Errorf("SiLU(0) = %v, want 0", got[0])
	}
	want1 := float32(2 / (1 + math.Exp(-2)))
	if !approxEqual(got[1], want1, 1e-5) {
		t.Errorf("SiLU(2) = %v, want %v", got[1], want1)
	}
}

func TestAdd(t *testing.T) {
	a := tensor.NewF32("a", []int{3}, []float32{1, 2, 3})
	b := tensor.NewF32("b", []int{3}, []float32{10, 20, 30})
	out := CPURef{}.Add(a, b)
	want := []float32{11, 22, 33}
	got := out.F32()
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("Add()[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestMul(t *testing.T) {
	a := tensor.NewF32("a", []int{3}, []float32{1, 2, 3})
	b := tensor.NewF32("b", []int{3}, []float32{10, 20, 30})
	out := CPURef{}.Mul(a, b)
	want := []float32{10, 40, 90}
	got := out.F32()
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("Mul()[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestAddBias(t *testing.T) {
	x := tensor.NewF32("x", []int{3, 2}, []float32{1, 2, 3, 4, 5, 6})
	bias := tensor.NewF32("bias", []int{2}, []float32{100, 1000})
	out := CPURef{}.AddBias(x, bias)
	want := []float32{101, 1002, 103, 1004, 105, 1006}
	got := out.F32()
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("AddBias()[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}
