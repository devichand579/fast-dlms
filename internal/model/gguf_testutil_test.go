package model

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/devichand579/fast-dlms/internal/gguf"
)

// tensorSpec describes one F32 tensor for buildMiniGGUF — sufficient for
// these tests, which never need a quantized fixture.
type tensorSpec struct {
	name  string
	shape []uint64
	data  []float32
}

// buildMiniGGUF encodes a small, valid GGUF file (arbitrary KV + F32
// tensors) to a temp file and returns its path. It exists so config.go and
// loader.go can be tested end-to-end without a real downloaded model —
// it's a general-purpose sibling of gguf.BuildFixtureGGUF, which only
// builds one fixed fixture.
func buildMiniGGUF(t *testing.T, kv map[string]any, tensors []tensorSpec) string {
	t.Helper()
	var buf bytes.Buffer

	w32 := func(v uint32) { binary.Write(&buf, binary.LittleEndian, v) }
	w64 := func(v uint64) { binary.Write(&buf, binary.LittleEndian, v) }
	wf32 := func(v float32) { binary.Write(&buf, binary.LittleEndian, v) }
	wstr := func(s string) {
		w64(uint64(len(s)))
		buf.WriteString(s)
	}

	w32(gguf.Magic)
	w32(3)
	w64(uint64(len(tensors)))
	w64(uint64(len(kv)))

	keys := make([]string, 0, len(kv))
	for k := range kv {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		wstr(k)
		switch v := kv[k].(type) {
		case uint32:
			w32(uint32(gguf.ValueUint32))
			w32(v)
		case float32:
			w32(uint32(gguf.ValueFloat32))
			wf32(v)
		case string:
			w32(uint32(gguf.ValueString))
			wstr(v)
		case []string:
			w32(uint32(gguf.ValueArray))
			w32(uint32(gguf.ValueString))
			w64(uint64(len(v)))
			for _, s := range v {
				wstr(s)
			}
		default:
			t.Fatalf("buildMiniGGUF: unsupported kv value type %T for key %q", v, k)
		}
	}

	offsets := make([]uint64, len(tensors))
	var off uint64
	for i, ts := range tensors {
		offsets[i] = off
		off += uint64(len(ts.data) * 4)
	}
	for i, ts := range tensors {
		wstr(ts.name)
		w32(uint32(len(ts.shape)))
		for _, d := range ts.shape {
			w64(d)
		}
		w32(uint32(gguf.TypeF32))
		w64(offsets[i])
	}

	if rem := buf.Len() % 32; rem != 0 {
		buf.Write(make([]byte, 32-rem))
	}
	for _, ts := range tensors {
		for _, v := range ts.data {
			wf32(v)
		}
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "mini.gguf")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}
