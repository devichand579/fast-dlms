package tensor

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/devichand579/fast-dlms/internal/gguf"
)

func TestNumElementsAndRank(t *testing.T) {
	tt := New("x", []int{2, 3, 4}, gguf.TypeF32, nil)
	if got := tt.NumElements(); got != 24 {
		t.Errorf("NumElements() = %d, want 24", got)
	}
	if got := tt.Rank(); got != 3 {
		t.Errorf("Rank() = %d, want 3", got)
	}
}

func TestF32View(t *testing.T) {
	want := []float32{1.5, -2.25, 3}
	data := make([]byte, len(want)*4)
	for i, v := range want {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
	}
	tt := New("x", []int{len(want)}, gguf.TypeF32, data)
	got := tt.F32()
	if len(got) != len(want) {
		t.Fatalf("len(F32()) = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("F32()[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestF32PanicsOnWrongDType(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Error("F32() on non-F32 tensor did not panic")
		}
	}()
	tt := New("x", []int{1}, gguf.TypeQ8_0, make([]byte, 34))
	_ = tt.F32()
}
