//go:build darwin && arm64

package metal

import (
	"syscall"
	"testing"
	"unsafe"

	"github.com/devichand579/fast-dlms/internal/backend/cpuref"
	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// mmapAnon allocates page-aligned memory the same way a real GGUF file
// mapping is aligned — a plain Go slice can't be used to test the
// zero-copy path because Go heap allocations aren't page-aligned and
// NewBufferNoCopy correctly rejects them.
func mmapAnon(t *testing.T, size int) []byte {
	t.Helper()
	data, err := syscall.Mmap(-1, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatalf("mmap: %v", err)
	}
	t.Cleanup(func() { _ = syscall.Munmap(data) })
	return data
}

// TestZeroCopyRegionMatMulMatchesCopyPath registers a page-aligned region
// (as RegisterWeightRegion does for a whole mmap'd GGUF), places an F32
// weight tensor at a nonzero 32-byte-aligned offset inside it (as GGUF
// tensor data is laid out), and checks MatMul through the zero-copy
// (buffer+offset) binding against cpuref. A second non-region weight in
// the same test confirms the copy-cache fallback still works alongside.
func TestZeroCopyRegionMatMulMatchesCopyPath(t *testing.T) {
	m := newTestMetal(t)

	const seq, in, out = 5, 32, 7
	const tensorOff = 4096 // nonzero, 32-byte aligned, mid-region

	region := mmapAnon(t, 1<<20)
	if err := m.RegisterWeightRegion(region); err != nil {
		t.Fatalf("RegisterWeightRegion: %v", err)
	}

	wBytes := region[tensorOff : tensorOff+out*in*4]
	wf := unsafe.Slice((*float32)(unsafe.Pointer(&wBytes[0])), out*in)
	for i := range wf {
		wf[i] = float32((i%13)-6) * 0.11
	}
	w := tensor.New("w", []int{out, in}, gguf.TypeF32, wBytes)

	xv := make([]float32, seq*in)
	for i := range xv {
		xv[i] = float32((i%9)-4) * 0.3
	}
	x := tensor.NewF32("x", []int{seq, in}, xv)

	got := f32(m, m.MatMul(x, w))
	want := cpuref.CPURef{}.MatMul(x, w).F32()
	assertClose(t, "MatMul(zero-copy region)", got, want, 1e-3)

	// Sanity: the binding really did take the region path (offset != 0).
	if ref := m.bufferForWeight(w); ref.Off != tensorOff {
		t.Errorf("bufferForWeight offset = %d, want %d (region path not taken)", ref.Off, tensorOff)
	}

	// Non-region weight still works via the copy-cache fallback.
	w2 := tensor.NewF32("w2", []int{out, in}, append([]float32(nil), wf...))
	got2 := f32(m, m.MatMul(x, w2))
	assertClose(t, "MatMul(copy fallback)", got2, want, 1e-3)
	if ref := m.bufferForWeight(w2); ref.Off != 0 {
		t.Errorf("copy-fallback offset = %d, want 0", ref.Off)
	}
}

// TestZeroCopyRegionQ8_0 does the same through the quantized kernel path,
// since a real Q8_0 GGUF's packed weight bytes will live in the mmap
// region exactly like F32 ones.
func TestZeroCopyRegionQ8_0(t *testing.T) {
	m := newTestMetal(t)

	const seq, in, out = 3, 64, 5
	const tensorOff = 8192

	wf := make([]float32, out*in)
	for i := range wf {
		wf[i] = float32((i%17)-8) * 0.07
	}
	packed := gguf.EncodeQ8_0(wf)

	region := mmapAnon(t, 1<<20)
	copy(region[tensorOff:], packed)
	if err := m.RegisterWeightRegion(region); err != nil {
		t.Fatalf("RegisterWeightRegion: %v", err)
	}
	w := tensor.New("w", []int{out, in}, gguf.TypeQ8_0, region[tensorOff:tensorOff+len(packed)])

	xv := make([]float32, seq*in)
	for i := range xv {
		xv[i] = float32((i%11)-5) * 0.2
	}
	x := tensor.NewF32("x", []int{seq, in}, xv)

	got := f32(m, m.MatMul(x, w))
	want := cpuref.CPURef{}.MatMul(x, w).F32()
	assertClose(t, "MatMul(Q8_0 zero-copy region)", got, want, 1e-3)
}
