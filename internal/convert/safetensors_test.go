package convert

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// buildFixtureSafetensors hand-encodes a minimal valid safetensors file
// (8-byte LE header length + JSON header + raw data) for testing
// OpenSafetensors without needing a real HF download.
func buildFixtureSafetensors(t *testing.T) string {
	t.Helper()

	// Two tiny bf16 tensors (bit patterns 0x3F80=1.0, 0x4000=2.0,
	// 0xBF80=-1.0, each little-endian on disk).
	aData := []byte{0x80, 0x3F, 0x00, 0x40} // 1.0, 2.0
	bData := []byte{0x80, 0xBF}             // -1.0

	header := map[string]TensorMeta{
		"a": {DType: "BF16", Shape: []int{2}, DataOffsets: [2]int{0, len(aData)}},
		"b": {DType: "BF16", Shape: []int{1}, DataOffsets: [2]int{len(aData), len(aData) + len(bData)}},
	}
	headerJSON, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}

	var buf []byte
	lenBuf := make([]byte, 8)
	binary.LittleEndian.PutUint64(lenBuf, uint64(len(headerJSON)))
	buf = append(buf, lenBuf...)
	buf = append(buf, headerJSON...)
	buf = append(buf, aData...)
	buf = append(buf, bData...)

	path := filepath.Join(t.TempDir(), "fixture.safetensors")
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	return path
}

func TestOpenSafetensorsAndReadTensors(t *testing.T) {
	path := buildFixtureSafetensors(t)
	f, err := OpenSafetensors(path)
	if err != nil {
		t.Fatalf("OpenSafetensors: %v", err)
	}

	if len(f.Tensors) != 2 {
		t.Fatalf("len(f.Tensors) = %d, want 2", len(f.Tensors))
	}

	araw, ameta, err := f.Tensor("a")
	if err != nil {
		t.Fatalf("Tensor(a): %v", err)
	}
	if ameta.DType != "BF16" || len(ameta.Shape) != 1 || ameta.Shape[0] != 2 {
		t.Fatalf("a meta = %+v", ameta)
	}
	got := DecodeBF16(araw)
	want := []float32{1.0, 2.0}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("tensor a[%d] = %v, want %v", i, got[i], want[i])
		}
	}

	braw, bmeta, err := f.Tensor("b")
	if err != nil {
		t.Fatalf("Tensor(b): %v", err)
	}
	if bmeta.Shape[0] != 1 {
		t.Fatalf("b meta = %+v", bmeta)
	}
	gotB := DecodeBF16(braw)
	if gotB[0] != -1.0 {
		t.Errorf("tensor b[0] = %v, want -1.0", gotB[0])
	}
}

func TestOpenSafetensorsMissingTensor(t *testing.T) {
	path := buildFixtureSafetensors(t)
	f, err := OpenSafetensors(path)
	if err != nil {
		t.Fatalf("OpenSafetensors: %v", err)
	}
	if _, _, err := f.Tensor("nonexistent"); err == nil {
		t.Error("expected error for nonexistent tensor")
	}
}

func TestOpenSafetensorsRejectsTruncatedFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "truncated.safetensors")
	if err := os.WriteFile(path, []byte{1, 2, 3}, 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	if _, err := OpenSafetensors(path); err == nil {
		t.Error("expected error for truncated file")
	}
}

func TestBF16ToF32KnownValues(t *testing.T) {
	// bf16 bit patterns and their exact f32 equivalents (top 16 bits of a
	// well-known f32 constant, low 16 bits zeroed).
	cases := []struct {
		bits uint16
		want float32
	}{
		{0x0000, 0.0},
		{0x3F80, 1.0},  // f32 1.0 = 0x3F800000, top 16 bits = 0x3F80
		{0xBF80, -1.0}, // f32 -1.0 = 0xBF800000
		{0x4000, 2.0},  // f32 2.0 = 0x40000000
		{0x3F00, 0.5},  // f32 0.5 = 0x3F000000
	}
	for _, c := range cases {
		got := BF16ToF32(c.bits)
		if got != c.want {
			t.Errorf("BF16ToF32(0x%04X) = %v, want %v", c.bits, got, c.want)
		}
	}
}

func TestBF16ToF32MatchesTruncatedF32(t *testing.T) {
	// General property: truncating any f32's top 16 bits to bf16 and
	// converting back must equal Float32frombits(bits &^ 0xFFFF) — i.e.
	// the conversion is exactly "zero out the low mantissa bits", for a
	// spread of values including negatives and fractions.
	for _, f := range []float32{3.14159, -2.71828, 100.0, -0.001, 65504.0, 1e-4} {
		bits := math.Float32bits(f)
		bf16 := uint16(bits >> 16)
		want := math.Float32frombits(uint32(bf16) << 16)
		got := BF16ToF32(bf16)
		if got != want {
			t.Errorf("BF16ToF32(truncate(%v)) = %v, want %v", f, got, want)
		}
	}
}

func TestDecodeBF16(t *testing.T) {
	raw := make([]byte, 6)                         // 3 elements
	binary.LittleEndian.PutUint16(raw[0:], 0x3F80) // 1.0
	binary.LittleEndian.PutUint16(raw[2:], 0x4000) // 2.0
	binary.LittleEndian.PutUint16(raw[4:], 0xBF80) // -1.0

	got := DecodeBF16(raw)
	want := []float32{1.0, 2.0, -1.0}
	if len(got) != len(want) {
		t.Fatalf("len(got) = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("DecodeBF16()[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestShardFilenamesDedups(t *testing.T) {
	index := []byte(`{"weight_map":{"a":"shard1.safetensors","b":"shard2.safetensors","c":"shard1.safetensors"}}`)
	shards, err := ShardFilenames(index)
	if err != nil {
		t.Fatalf("ShardFilenames: %v", err)
	}
	if len(shards) != 2 {
		t.Fatalf("len(shards) = %d, want 2 (deduped): %v", len(shards), shards)
	}
	seen := map[string]bool{}
	for _, s := range shards {
		seen[s] = true
	}
	if !seen["shard1.safetensors"] || !seen["shard2.safetensors"] {
		t.Errorf("shards = %v, want both shard1.safetensors and shard2.safetensors", shards)
	}
}

func TestShardFilenamesRejectsInvalidJSON(t *testing.T) {
	if _, err := ShardFilenames([]byte("not json")); err == nil {
		t.Error("expected error for invalid JSON")
	}
}
