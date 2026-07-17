package gguf

import (
	"bufio"
	"encoding/binary"
)

// Writer is a minimal, streaming GGUF binary writer: it tracks byte
// position as it writes so callers can compute alignment padding without
// seeking (bufio.Writer exposes no "current position" query). Shared by
// internal/convert (building a fresh F32 GGUF from safetensors) and
// internal/quantize (rewriting an existing GGUF's tensor data in a new
// packed format) — both need the same header/tensor-info-table/alignment
// mechanics, differing only in how they source KV metadata and tensor data.
type Writer struct {
	W       *bufio.Writer
	Written int
}

// NewWriter wraps w (already buffered — callers control buffer size).
func NewWriter(w *bufio.Writer) *Writer {
	return &Writer{W: w}
}

func (g *Writer) U32(v uint32) {
	binary.Write(g.W, binary.LittleEndian, v)
	g.Written += 4
}

func (g *Writer) U64(v uint64) {
	binary.Write(g.W, binary.LittleEndian, v)
	g.Written += 8
}

func (g *Writer) F32(v float32) {
	binary.Write(g.W, binary.LittleEndian, v)
	g.Written += 4
}

// Bytes writes b verbatim, e.g. an already-encoded KV section copied from
// a source file (internal/quantize's use case).
func (g *Writer) Bytes(b []byte) {
	g.W.Write(b)
	g.Written += len(b)
}

func (g *Writer) Str(s string) {
	g.U64(uint64(len(s)))
	g.W.WriteString(s)
	g.Written += len(s)
}

// Header writes the GGUF magic, version, and tensor count — the first 16
// bytes of every GGUF file, identical for both writers' use cases.
func (g *Writer) Header(version uint32, tensorCount uint64) {
	g.U32(Magic)
	g.U32(version)
	g.U64(tensorCount)
}

// KVU32 writes one uint32-valued metadata KV pair.
func (g *Writer) KVU32(key string, v uint32) {
	g.Str(key)
	g.U32(uint32(ValueUint32))
	g.U32(v)
}

// KVF32 writes one float32-valued metadata KV pair.
func (g *Writer) KVF32(key string, v float32) {
	g.Str(key)
	g.U32(uint32(ValueFloat32))
	g.F32(v)
}

// KVStrArray writes a tokenizer.ggml.tokens/merges-style array KV:
// [key][ValueArray tag][element type=ValueString][count][elements...].
func (g *Writer) KVStrArray(key string, vals []string) {
	g.Str(key)
	g.U32(uint32(ValueArray))
	g.U32(uint32(ValueString))
	g.U64(uint64(len(vals)))
	for _, v := range vals {
		g.Str(v)
	}
}

// TensorInfo writes one tensor-info-table entry: name, shape, dtype, and
// the tensor's byte offset within the data section — the same layout every
// GGUF tensor-info entry uses, regardless of dtype.
func (g *Writer) TensorInfo(name string, shape []uint64, dtype GGMLType, offset uint64) {
	g.Str(name)
	g.U32(uint32(len(shape)))
	for _, d := range shape {
		g.U64(d)
	}
	g.U32(uint32(dtype))
	g.U64(offset)
}

// PadTo writes zero bytes until Written is a multiple of alignment.
func (g *Writer) PadTo(alignment int) {
	if rem := g.Written % alignment; rem != 0 {
		pad := alignment - rem
		g.W.Write(make([]byte, pad))
		g.Written += pad
	}
}
