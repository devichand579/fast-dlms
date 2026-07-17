// Package gguf parses GGUF model files: a magic + version header, a
// metadata key/value section, a tensor-info table, and a tensor-data
// section. Tensor bytes are never copied — File.TensorData returns a slice
// directly into an mmap'd region.
package gguf

// ValueType identifies the wire type of a GGUF metadata value.
type ValueType uint32

const (
	ValueUint8   ValueType = 0
	ValueInt8    ValueType = 1
	ValueUint16  ValueType = 2
	ValueInt16   ValueType = 3
	ValueUint32  ValueType = 4
	ValueInt32   ValueType = 5
	ValueFloat32 ValueType = 6
	ValueBool    ValueType = 7
	ValueString  ValueType = 8
	ValueArray   ValueType = 9
	ValueUint64  ValueType = 10
	ValueInt64   ValueType = 11
	ValueFloat64 ValueType = 12
)

// Magic is the little-endian uint32 encoding of the ASCII bytes "GGUF".
const Magic uint32 = 0x46554747

// GGMLType identifies a tensor's on-disk storage format, matching ggml's
// ggml_type enum values.
type GGMLType uint32

const (
	TypeF32  GGMLType = 0
	TypeF16  GGMLType = 1
	TypeQ4_0 GGMLType = 2
	TypeQ4_1 GGMLType = 3
	TypeQ5_0 GGMLType = 6
	TypeQ5_1 GGMLType = 7
	TypeQ8_0 GGMLType = 8
	TypeQ8_1 GGMLType = 9
	TypeQ2_K GGMLType = 10
	TypeQ3_K GGMLType = 11
	TypeQ4_K GGMLType = 12
	TypeQ5_K GGMLType = 13
	TypeQ6_K GGMLType = 14
	TypeQ8_K GGMLType = 15
	TypeI8   GGMLType = 24
	TypeI16  GGMLType = 25
	TypeI32  GGMLType = 26
	TypeI64  GGMLType = 27
	TypeF64  GGMLType = 28
	TypeBF16 GGMLType = 30

	// TypeQ8_0T is PRIVATE to fast-dlms (id far outside ggml's enum):
	// byte-identical Q8_0 blocks stored block-TRANSPOSED — [kblock][col]
	// order instead of [col][kblock] — so a GPU matmul tile's 32 columns
	// read one contiguous 1088-byte run per K-chunk instead of 32 reads
	// scattered ~17KB apart. Same 34-byte blocks, same values, same
	// quantization error; only the block ORDER differs. Written by
	// cmd/quantize-gguf; not readable by ggml/llama.cpp tooling.
	TypeQ8_0T GGMLType = 1000
)
