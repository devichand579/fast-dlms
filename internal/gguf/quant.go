package gguf

import "fmt"

// BlockLayout describes how many elements are packed into how many bytes for
// a given GGML tensor storage type. Quantized types pack BlockSize elements
// into TypeSize bytes (a shared scale/min plus packed sub-byte weights);
// unquantized types have BlockSize 1.
type BlockLayout struct {
	Name      string
	BlockSize int
	TypeSize  int
}

// Byte layouts below match ggml's block_q*_t structs. Q4_K's 256-weight
// superblock (2-byte d + 2-byte dmin + 12 bytes packed 6-bit scales/mins +
// 128 bytes packed 4-bit weights = 144 bytes) and the other K-quant layouts
// are intricate enough that consumers dequantizing them must validate
// against a Python/gguf-package reference before trusting the bit-packing
// (see docs/architecture.md Phase 4) — these sizes are correct, but decoding
// the packed bits correctly is a separate, harder problem this table alone
// doesn't solve.
var blockLayouts = map[GGMLType]BlockLayout{
	TypeF32:   {"F32", 1, 4},
	TypeF16:   {"F16", 1, 2},
	TypeQ4_0:  {"Q4_0", 32, 18},
	TypeQ4_1:  {"Q4_1", 32, 20},
	TypeQ5_0:  {"Q5_0", 32, 22},
	TypeQ5_1:  {"Q5_1", 32, 24},
	TypeQ8_0:  {"Q8_0", 32, 34},
	TypeQ8_1:  {"Q8_1", 32, 40},
	TypeQ2_K:  {"Q2_K", 256, 84},
	TypeQ3_K:  {"Q3_K", 256, 110},
	TypeQ4_K:  {"Q4_K", 256, 144},
	TypeQ5_K:  {"Q5_K", 256, 176},
	TypeQ6_K:  {"Q6_K", 256, 210},
	TypeQ8_K:  {"Q8_K", 256, 292},
	TypeI8:    {"I8", 1, 1},
	TypeI16:   {"I16", 1, 2},
	TypeI32:   {"I32", 1, 4},
	TypeI64:   {"I64", 1, 8},
	TypeF64:   {"F64", 1, 8},
	TypeBF16:  {"BF16", 1, 2},
	TypeQ8_0T: {"Q8_0T", 32, 34},
}

// Layout returns the block layout for a GGML tensor type, or ok=false if the
// type isn't recognized.
func Layout(t GGMLType) (BlockLayout, bool) {
	l, ok := blockLayouts[t]
	return l, ok
}

// TypeName returns a human-readable name for a GGML tensor type, falling
// back to "type<N>" for unrecognized values.
func TypeName(t GGMLType) string {
	if l, ok := blockLayouts[t]; ok {
		return l.Name
	}
	return fmt.Sprintf("type<%d>", uint32(t))
}
