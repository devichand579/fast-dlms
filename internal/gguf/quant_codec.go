package gguf

import (
	"encoding/binary"
	"math"
)

// EncodeQ8_0 packs values (length must be a multiple of 32) into ggml's
// Q8_0 block format: each 32-value block becomes a 2-byte fp16 scale
// (maxAbs/127) followed by 32 signed int8 values, matching
// Layout(TypeQ8_0). This exists so quantized-kernel tests and tooling can
// build fixtures without a downloaded pre-quantized GGUF file.
func EncodeQ8_0(values []float32) []byte {
	if len(values)%32 != 0 {
		panic("gguf: EncodeQ8_0: len(values) must be a multiple of 32")
	}
	numBlocks := len(values) / 32
	out := make([]byte, numBlocks*34)
	for b := 0; b < numBlocks; b++ {
		block := values[b*32 : (b+1)*32]
		var maxAbs float32
		for _, v := range block {
			a := v
			if a < 0 {
				a = -a
			}
			if a > maxAbs {
				maxAbs = a
			}
		}
		scale := maxAbs / 127.0
		if scale == 0 {
			scale = 1 // all-zero block; any nonzero scale still quantizes to all-zero
		}

		off := b * 34
		binary.LittleEndian.PutUint16(out[off:], float32ToFloat16Bits(scale))
		for i, v := range block {
			q := int32(math.Round(float64(v / scale)))
			if q > 127 {
				q = 127
			}
			if q < -127 {
				q = -127
			}
			out[off+2+i] = byte(int8(q))
		}
	}
	return out
}

// DecodeQ8_0 unpacks Q8_0-encoded bytes (see EncodeQ8_0) back to float32.
func DecodeQ8_0(packed []byte) []float32 {
	if len(packed)%34 != 0 {
		panic("gguf: DecodeQ8_0: len(packed) must be a multiple of 34")
	}
	numBlocks := len(packed) / 34
	out := make([]float32, numBlocks*32)
	for b := 0; b < numBlocks; b++ {
		off := b * 34
		scale := float16BitsToFloat32(binary.LittleEndian.Uint16(packed[off:]))
		for i := 0; i < 32; i++ {
			q := int8(packed[off+2+i])
			out[b*32+i] = float32(q) * scale
		}
	}
	return out
}

// float32ToFloat16Bits and float16BitsToFloat32 are a deliberately
// simplified fp16 codec: round-toward-zero, no subnormal/Inf/NaN handling.
// That's sufficient for EncodeQ8_0/DecodeQ8_0's one use of fp16 (a
// per-block quantization scale, always a small positive normal float) —
// this is NOT a general-purpose fp16 codec.
func float32ToFloat16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int32((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF

	if exp <= 0 {
		return sign // underflow -> zero
	}
	if exp >= 0x1F {
		return sign | 0x7C00 // overflow -> infinity
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func float16BitsToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)

	if exp == 0 && mant == 0 {
		return math.Float32frombits(sign)
	}
	f32exp := exp - 15 + 127
	bits := sign | (f32exp << 23) | (mant << 13)
	return math.Float32frombits(bits)
}

// EncodeQ8_0T packs a row-major [rows, cols] matrix (cols%32==0) into
// block-transposed Q8_0: quantization blocks are byte-identical to
// EncodeQ8_0's (32 consecutive elements along a row), but stored in
// [kblock][row] order instead of [row][kblock] — see TypeQ8_0T.
func EncodeQ8_0T(values []float32, rows, cols int) []byte {
	if cols%32 != 0 || len(values) != rows*cols {
		panic("gguf: EncodeQ8_0T: need len(values)==rows*cols and cols%32==0")
	}
	blocksPerRow := cols / 32
	out := make([]byte, rows*blocksPerRow*34)
	var block [34]byte
	for r := 0; r < rows; r++ {
		rowPacked := EncodeQ8_0(values[r*cols : (r+1)*cols])
		for b := 0; b < blocksPerRow; b++ {
			copy(block[:], rowPacked[b*34:(b+1)*34])
			copy(out[(b*rows+r)*34:], block[:])
		}
	}
	return out
}

// DecodeQ8_0T reverses EncodeQ8_0T back to a row-major [rows, cols] matrix.
func DecodeQ8_0T(packed []byte, rows, cols int) []float32 {
	blocksPerRow := cols / 32
	if len(packed) != rows*blocksPerRow*34 {
		panic("gguf: DecodeQ8_0T: length mismatch")
	}
	out := make([]float32, rows*cols)
	for b := 0; b < blocksPerRow; b++ {
		for r := 0; r < rows; r++ {
			vals := DecodeQ8_0(packed[(b*rows+r)*34 : (b*rows+r+1)*34])
			copy(out[r*cols+b*32:], vals)
		}
	}
	return out
}
