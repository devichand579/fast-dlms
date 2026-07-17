package gguf

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestParseFixture(t *testing.T) {
	f, err := parse(BuildFixtureGGUF())
	if err != nil {
		t.Fatalf("parse: %v", err)
	}

	if f.Version != 3 {
		t.Errorf("version = %d, want 3", f.Version)
	}
	if len(f.Tensors) != 2 {
		t.Fatalf("len(Tensors) = %d, want 2", len(f.Tensors))
	}
	if f.Alignment != 32 {
		t.Errorf("alignment = %d, want 32", f.Alignment)
	}

	name, ok := f.String("general.name")
	if !ok || name != "fixture" {
		t.Errorf("general.name = %q, %v; want %q, true", name, ok, "fixture")
	}

	arr, ok := f.Array("test.array")
	if !ok || len(arr) != 3 {
		t.Fatalf("test.array = %v, %v; want len 3", arr, ok)
	}
	for i, want := range []uint32{1, 2, 3} {
		got, ok := arr[i].(uint32)
		if !ok || got != want {
			t.Errorf("test.array[%d] = %v, want %d", i, arr[i], want)
		}
	}

	ti, ok := f.TensorByName("weight.f32")
	if !ok {
		t.Fatal("weight.f32 not found")
	}
	if ti.Type != TypeF32 || len(ti.Shape) != 2 || ti.Shape[0] != 2 || ti.Shape[1] != 3 {
		t.Errorf("weight.f32 info = %+v", ti)
	}

	data1, err := f.TensorData("weight.f32")
	if err != nil {
		t.Fatalf("TensorData(weight.f32): %v", err)
	}
	if len(data1) != 24 {
		t.Fatalf("len(weight.f32 data) = %d, want 24", len(data1))
	}
	got := decodeF32(data1)
	want := []float32{1, 2, 3, 4, 5, 6}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("weight.f32[%d] = %v, want %v", i, got[i], want[i])
		}
	}

	data2, err := f.TensorData("weight.q8_0")
	if err != nil {
		t.Fatalf("TensorData(weight.q8_0): %v", err)
	}
	if len(data2) != 34 {
		t.Fatalf("len(weight.q8_0 data) = %d, want 34 (1 block: 2-byte scale + 32 int8)", len(data2))
	}

	if _, err := f.TensorData("does.not.exist"); err == nil {
		t.Error("TensorData(missing tensor) = nil error, want error")
	}
}

func TestParseBadMagic(t *testing.T) {
	data := BuildFixtureGGUF()
	data[0] ^= 0xFF
	if _, err := parse(data); err == nil {
		t.Error("parse(bad magic) = nil error, want error")
	}
}

func TestParseTruncated(t *testing.T) {
	data := BuildFixtureGGUF()
	if _, err := parse(data[:8]); err == nil {
		t.Error("parse(truncated) = nil error, want error")
	}
}

func TestOpenFromDisk(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "basic.gguf")
	if err := os.WriteFile(path, BuildFixtureGGUF(), 0o644); err != nil {
		t.Fatal(err)
	}

	f, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer f.Close()

	if len(f.Tensors) != 2 {
		t.Errorf("len(Tensors) = %d, want 2", len(f.Tensors))
	}
}

func decodeF32(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}
