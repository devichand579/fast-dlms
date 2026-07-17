// Package tensor defines a lightweight, non-owning view type used to pass
// weight and activation data between the GGUF loader, model, and backend
// layers without copying.
package tensor

import (
	"unsafe"

	"github.com/devichand579/fast-dlms/internal/gguf"
)

// Tensor is a view into raw bytes — a slice of a larger backing buffer (an
// mmap'd GGUF tensor-data region for weights, or a scratch activation arena
// for runtime values). It never copies or owns memory.
type Tensor struct {
	Name  string
	Shape []int
	DType gguf.GGMLType
	Data  []byte
}

// New constructs a Tensor view over data. It does not validate that len(data)
// matches Shape/DType — callers that read data (e.g. via F32) are expected
// to have obtained it from a source (gguf.File.TensorData, a scratch arena)
// that already guarantees the size is correct.
func New(name string, shape []int, dtype gguf.GGMLType, data []byte) Tensor {
	return Tensor{Name: name, Shape: shape, DType: dtype, Data: data}
}

// NewF32 constructs an F32 Tensor view over data without copying. Because
// data is backed by a []float32 allocation (guaranteed correctly aligned by
// the Go runtime), the resulting Tensor's F32() is always safe to call,
// unlike Data built from an arbitrary []byte slice.
func NewF32(name string, shape []int, data []float32) Tensor {
	var raw []byte
	if len(data) > 0 {
		raw = unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)
	}
	return Tensor{Name: name, Shape: shape, DType: gguf.TypeF32, Data: raw}
}

// NumElements returns the product of Shape.
func (t Tensor) NumElements() int {
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// Rank returns len(Shape).
func (t Tensor) Rank() int { return len(t.Shape) }

// F32 views Data as a []float32 slice with no copy. It panics if DType is
// not TypeF32 or if Data's length isn't a multiple of 4 bytes — callers are
// expected to check DType before calling.
func (t Tensor) F32() []float32 {
	if t.DType != gguf.TypeF32 {
		panic("tensor: F32() called on non-F32 tensor " + t.Name)
	}
	if len(t.Data) == 0 {
		return nil
	}
	if len(t.Data)%4 != 0 {
		panic("tensor: F32() data length not a multiple of 4 for tensor " + t.Name)
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&t.Data[0])), len(t.Data)/4)
}
