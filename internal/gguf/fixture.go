package gguf

import (
	"bytes"
	"encoding/binary"
)

// BuildFixtureGGUF encodes a small, valid GGUF file in memory, entirely
// independently of decoder.go/reader.go, so parsing it exercises a genuine
// round trip rather than testing the encoder against itself. It contains a
// string KV, a uint32 KV, an array KV, one F32 tensor, and one Q8_0 tensor —
// enough surface to cover header parsing, metadata (including arrays),
// tensor-info parsing, alignment, and packed tensor-data extraction without
// needing a real downloaded model.
func BuildFixtureGGUF() []byte {
	var buf bytes.Buffer

	writeU16 := func(v uint16) { binary.Write(&buf, binary.LittleEndian, v) }
	writeU32 := func(v uint32) { binary.Write(&buf, binary.LittleEndian, v) }
	writeU64 := func(v uint64) { binary.Write(&buf, binary.LittleEndian, v) }
	writeF32 := func(v float32) { binary.Write(&buf, binary.LittleEndian, v) }
	writeStr := func(s string) {
		writeU64(uint64(len(s)))
		buf.WriteString(s)
	}

	writeU32(Magic)
	writeU32(3) // version
	writeU64(2) // tensor_count
	writeU64(3) // metadata_kv_count

	writeStr("general.name")
	writeU32(uint32(ValueString))
	writeStr("fixture")

	writeStr("general.alignment")
	writeU32(uint32(ValueUint32))
	writeU32(32)

	writeStr("test.array")
	writeU32(uint32(ValueArray))
	writeU32(uint32(ValueUint32))
	writeU64(3)
	writeU32(1)
	writeU32(2)
	writeU32(3)

	// Tensor 1: weight.f32, shape [2,3], offset 0 (24 bytes: 6 x float32).
	writeStr("weight.f32")
	writeU32(2)
	writeU64(2)
	writeU64(3)
	writeU32(uint32(TypeF32))
	writeU64(0)

	// Tensor 2: weight.q8_0, shape [32], offset 24 (1 block: 2+32 = 34 bytes).
	writeStr("weight.q8_0")
	writeU32(1)
	writeU64(32)
	writeU32(uint32(TypeQ8_0))
	writeU64(24)

	// Pad the header up to the 32-byte alignment boundary before tensor data.
	if rem := buf.Len() % 32; rem != 0 {
		buf.Write(make([]byte, 32-rem))
	}

	// weight.f32 data: [1,2,3,4,5,6].
	for i := 1; i <= 6; i++ {
		writeF32(float32(i))
	}
	// weight.q8_0 data at offset 24: scale d=1.0 (float16 bits 0x3C00) + 32
	// int8 values -16..15.
	writeU16(0x3C00)
	for i := 0; i < 32; i++ {
		buf.WriteByte(byte(int8(i - 16)))
	}

	return buf.Bytes()
}
