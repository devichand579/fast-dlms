//go:build darwin && arm64

package metal

import (
	"testing"

	"github.com/devichand579/fast-dlms/internal/tensor"
)

// These tests bisect the phys_footprint leak that killed real generation
// runs (kernel SIGKILL at ~35GB footprint, ~830MB growth per forward
// pass — matching the per-op buffer bytes exactly). RSS stayed flat, so
// the leak is on the GPU-memory ledger only phys_footprint sees.

const churnIters = 300
const churnMB = 1 // per buffer

// TestBufferAllocCloseFootprint: pure alloc+Close churn, no dispatch —
// distinguishes "Buffer.Close doesn't free" from "dispatch retains".
func TestBufferAllocCloseFootprint(t *testing.T) {
	m := newTestMetal(t)
	base := PhysFootprint()
	for i := 0; i < churnIters; i++ {
		buf := m.mustBuffer(churnMB << 20)
		buf.Contents()[0] = 1 // touch so the page is really charged
		buf.Close()
	}
	growth := PhysFootprint() - base
	t.Logf("footprint growth after %d alloc+touch+Close of %dMB: %d MB", churnIters, churnMB, growth>>20)
	if growth > int64(churnIters*churnMB)<<20/4 {
		t.Errorf("alloc+Close leaks: %d MB growth (churned %d MB)", growth>>20, churnIters*churnMB)
	}
}

// TestDispatchChurnFootprint: full op churn (alloc, write, dispatch, read,
// Close) via Add — the real per-op lifecycle.
func TestDispatchChurnFootprint(t *testing.T) {
	m := newTestMetal(t)
	n := (churnMB << 20) / 4
	a := tensor.NewF32("a", []int{n}, make([]float32, n))
	b := tensor.NewF32("b", []int{n}, make([]float32, n))

	m.Add(a, b) // warm pipeline before baseline
	m.ReleaseActivations()
	base := PhysFootprint()
	for i := 0; i < churnIters; i++ {
		m.Add(a, b)
		// Deferred-batching semantics: buffers recycle per pass, so a
		// steady-state loop must mark pass boundaries like Forward does.
		m.ReleaseActivations()
	}
	growth := PhysFootprint() - base
	t.Logf("footprint growth after %d Add ops (3x%dMB buffers each): %d MB", churnIters, churnMB, growth>>20)
	if growth > int64(3*churnIters*churnMB)<<20/4 {
		t.Errorf("dispatch churn leaks: %d MB growth (churned %d MB)", growth>>20, 3*churnIters*churnMB)
	}
}

// TestDispatchReuseFootprint: same dispatch count, but ONE reused buffer
// set — if footprint stays flat, pooling/reusing buffers fixes the leak by
// construction (never churn dispatch-bound allocations).
func TestDispatchReuseFootprint(t *testing.T) {
	m := newTestMetal(t)
	n := (churnMB << 20) / 4

	bufA, bufB, bufOut := m.mustBuffer(n*4), m.mustBuffer(n*4), m.mustBuffer(n*4)
	defer bufA.Close()
	defer bufB.Close()
	defer bufOut.Close()
	pipeline := m.mustPipeline("add_f32")

	m.queue.Dispatch1D(pipeline, []BufRef{ref(bufA), ref(bufB), ref(bufOut)}, n, 256)
	base := PhysFootprint()
	for i := 0; i < churnIters; i++ {
		m.queue.Dispatch1D(pipeline, []BufRef{ref(bufA), ref(bufB), ref(bufOut)}, n, 256)
	}
	growth := PhysFootprint() - base
	t.Logf("footprint growth after %d dispatches reusing one buffer set: %d MB", churnIters, growth>>20)
	if growth > 100<<20 {
		t.Errorf("reused-buffer dispatch still leaks: %d MB", growth>>20)
	}
}
