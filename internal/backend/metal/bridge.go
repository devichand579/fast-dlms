//go:build darwin && arm64

// Package metal implements backend.Backend via hand-written Metal (MSL)
// compute shaders, reached through this file's thin cgo/Objective-C
// bridge (bridge.h/.m). See docs/architecture.md Phase 3.
package metal

/*
#cgo CFLAGS: -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#include <stdlib.h>
#include "bridge.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// Device wraps an MTLDevice.
type Device struct{ h C.mtl_device_t }

// NewDevice opens the system's default Metal device.
func NewDevice() (*Device, error) {
	h := C.mtl_create_device()
	if h == nil {
		return nil, fmt.Errorf("metal: no Metal device available")
	}
	return &Device{h: h}, nil
}

// Close releases the device. The Device must not be used afterward.
func (d *Device) Close() { C.mtl_release(unsafe.Pointer(d.h)) }

// Queue wraps an MTLCommandQueue.
type Queue struct{ h C.mtl_queue_t }

// NewQueue creates a command queue on this device.
func (d *Device) NewQueue() (*Queue, error) {
	h := C.mtl_create_queue(d.h)
	if h == nil {
		return nil, fmt.Errorf("metal: failed to create command queue")
	}
	return &Queue{h: h}, nil
}

// Close releases the queue. The Queue must not be used afterward.
func (q *Queue) Close() { C.mtl_release(unsafe.Pointer(q.h)) }

// Buffer wraps an MTLBuffer allocated with MTLResourceStorageModeShared —
// CPU and GPU see the same unified-memory bytes, no copy either direction.
type Buffer struct {
	h      C.mtl_buffer_t
	length int
}

// NewBuffer allocates a zeroed, GPU-visible buffer of length bytes.
func (d *Device) NewBuffer(length int) (*Buffer, error) {
	h := C.mtl_new_buffer(d.h, C.size_t(length))
	if h == nil {
		return nil, fmt.Errorf("metal: failed to allocate %d-byte buffer", length)
	}
	return &Buffer{h: h, length: length}, nil
}

// NewBufferNoCopy wraps an existing page-aligned memory region (e.g. an
// mmap'd GGUF file) as a GPU-visible buffer with zero copy — the GPU reads
// the mmap'd pages directly through unified memory. The caller owns the
// memory and must keep it mapped (gguf.File open) for the buffer's whole
// lifetime. Fails if data's base isn't page-aligned (mmap bases always
// are) or len(data) exceeds MaxBufferLength — callers spanning a larger
// region must chunk (see Metal.RegisterWeightRegion).
func (d *Device) NewBufferNoCopy(data []byte) (*Buffer, error) {
	if len(data) == 0 {
		return nil, fmt.Errorf("metal: NewBufferNoCopy: empty region")
	}
	h := C.mtl_new_buffer_nocopy(d.h, unsafe.Pointer(&data[0]), C.size_t(len(data)))
	if h == nil {
		return nil, fmt.Errorf("metal: NewBufferNoCopy: failed (base %p not page-aligned, or %d bytes > device max %d)",
			&data[0], len(data), d.MaxBufferLength())
	}
	return &Buffer{h: h, length: len(data)}, nil
}

// MaxBufferLength is the largest single MTLBuffer this device allows —
// ~9.6GB on a 16GB M2 Pro, notably smaller than a 10GB quantized 8B model.
func (d *Device) MaxBufferLength() int {
	return int(C.mtl_max_buffer_length(d.h))
}

// Close releases the buffer. The Buffer must not be used afterward.
func (b *Buffer) Close() { C.mtl_release(unsafe.Pointer(b.h)) }

// Contents views the buffer's memory as a byte slice with no copy. Valid
// only until Close.
func (b *Buffer) Contents() []byte {
	ptr := C.mtl_buffer_contents(b.h)
	return unsafe.Slice((*byte)(ptr), b.length)
}

// WriteF32 copies data into the buffer (as raw little-endian float32 bytes
// — this machine and Metal's GPU are both little-endian, so this is a
// straight byte copy, not a re-encode).
func (b *Buffer) WriteF32(data []float32) {
	dst := b.Contents()
	if len(data) == 0 {
		return
	}
	src := unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)
	copy(dst, src)
}

// ReadF32 views the buffer's contents as []float32 with no copy.
func (b *Buffer) ReadF32() []float32 {
	c := b.Contents()
	if len(c) == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&c[0])), len(c)/4)
}

// Library wraps an MTLLibrary compiled from a .metallib blob.
type Library struct{ h C.mtl_library_t }

// LoadLibrary loads a compiled .metallib (see kernels/*.metal + embed.go).
func (d *Device) LoadLibrary(data []byte) (*Library, error) {
	if len(data) == 0 {
		return nil, fmt.Errorf("metal: empty library data")
	}
	var cErr *C.char
	h := C.mtl_load_library(d.h, unsafe.Pointer(&data[0]), C.size_t(len(data)), &cErr)
	if h == nil {
		return nil, fmt.Errorf("metal: load library: %s", takeCErr(cErr))
	}
	return &Library{h: h}, nil
}

// Close releases the library. The Library must not be used afterward.
func (l *Library) Close() { C.mtl_release(unsafe.Pointer(l.h)) }

// Pipeline wraps an MTLComputePipelineState for one named kernel function.
type Pipeline struct{ h C.mtl_pipeline_t }

// MakePipeline builds a dispatchable pipeline for functionName in lib.
func (d *Device) MakePipeline(lib *Library, functionName string) (*Pipeline, error) {
	cName := C.CString(functionName)
	defer C.free(unsafe.Pointer(cName))

	var cErr *C.char
	h := C.mtl_make_pipeline(d.h, lib.h, cName, &cErr)
	if h == nil {
		return nil, fmt.Errorf("metal: make pipeline %q: %s", functionName, takeCErr(cErr))
	}
	return &Pipeline{h: h}, nil
}

// Close releases the pipeline. The Pipeline must not be used afterward.
func (p *Pipeline) Close() { C.mtl_release(unsafe.Pointer(p.h)) }

// BufRef binds a Buffer at a byte offset — offsets let many tensors share
// one big zero-copy buffer (NewBufferNoCopy over a whole mmap'd GGUF)
// instead of allocating one MTLBuffer per tensor. GGUF's 32-byte tensor
// alignment satisfies Metal's setBuffer offset-alignment requirement.
type BufRef struct {
	Buf *Buffer
	Off int
}

func splitRefs(refs []BufRef) (*C.mtl_buffer_t, *C.size_t, int) {
	if len(refs) == 0 {
		return nil, nil, 0
	}
	cBufs := make([]C.mtl_buffer_t, len(refs))
	cOffs := make([]C.size_t, len(refs))
	for i, r := range refs {
		cBufs[i] = r.Buf.h
		cOffs[i] = C.size_t(r.Off)
	}
	return &cBufs[0], &cOffs[0], len(refs)
}

// Dispatch1D runs pipeline over a 1D grid of gridSize threads (e.g. one per
// output element), blocking until the GPU finishes.
func (q *Queue) Dispatch1D(pipeline *Pipeline, refs []BufRef, gridSize, threadgroupSize int) {
	bufPtr, offPtr, n := splitRefs(refs)
	C.mtl_dispatch_1d(q.h, pipeline.h, bufPtr, offPtr, C.int(n), C.long(gridSize), C.long(threadgroupSize))
}

// DispatchThreadgroups2D runs pipeline over threadgroupsX*threadgroupsY
// complete threadgroups (every thread executes, unlike dispatchThreads'
// boundary-skipping) — required for threadgroup-memory-cooperative kernels
// like the tiled GEMM. Callers must round threadgroup counts up themselves
// and the kernel must bounds-check its own tile loads/writes.
func (q *Queue) DispatchThreadgroups2D(pipeline *Pipeline, refs []BufRef, threadgroupsX, threadgroupsY, threadgroupX, threadgroupY int) {
	bufPtr, offPtr, n := splitRefs(refs)
	C.mtl_dispatch_threadgroups_2d(q.h, pipeline.h, bufPtr, offPtr, C.int(n), C.long(threadgroupsX), C.long(threadgroupsY), C.long(threadgroupX), C.long(threadgroupY))
}

// Batch wraps one command buffer + open compute encoder. Encode methods
// record without executing; Commit submits without waiting; Wait blocks
// until completion. See bridge.h's contract comment: CPU may read outputs
// only after Wait, and may not write any buffer an in-flight batch uses.
type Batch struct{ h C.mtl_batch_t }

// BeginBatch opens a new batch on this queue.
func (q *Queue) BeginBatch() *Batch {
	return &Batch{h: C.mtl_batch_begin(q.h)}
}

// Encode1D records a 1D dispatch onto this batch.
func (b *Batch) Encode1D(pipeline *Pipeline, refs []BufRef, gridSize, threadgroupSize int) {
	bufPtr, offPtr, n := splitRefs(refs)
	C.mtl_batch_encode_1d(b.h, pipeline.h, bufPtr, offPtr, C.int(n), C.long(gridSize), C.long(threadgroupSize))
}

// EncodeThreadgroups2D records a uniform-threadgroup 2D dispatch onto this
// batch (see Queue.DispatchThreadgroups2D for the uniform-dispatch rule).
func (b *Batch) EncodeThreadgroups2D(pipeline *Pipeline, refs []BufRef, threadgroupsX, threadgroupsY, threadgroupX, threadgroupY int) {
	bufPtr, offPtr, n := splitRefs(refs)
	C.mtl_batch_encode_threadgroups_2d(b.h, pipeline.h, bufPtr, offPtr, C.int(n), C.long(threadgroupsX), C.long(threadgroupsY), C.long(threadgroupX), C.long(threadgroupY))
}

// Commit ends encoding and submits without waiting.
func (b *Batch) Commit() { C.mtl_batch_commit(b.h) }

// Wait blocks until the committed batch completes.
func (b *Batch) Wait() { C.mtl_batch_wait(b.h) }

// Close releases the batch handle (after Wait).
func (b *Batch) Close() { C.mtl_release(unsafe.Pointer(b.h)) }

func takeCErr(cErr *C.char) string {
	if cErr == nil {
		return "unknown error"
	}
	msg := C.GoString(cErr)
	C.mtl_free_error(cErr)
	return msg
}

// PhysFootprint returns the process's current phys_footprint in bytes —
// the memory metric the kernel's OOM killer actually acts on, which
// includes GPU buffer memory that ordinary RSS misses. Diagnostic only.
func PhysFootprint() int64 { return int64(C.mtl_phys_footprint()) }
