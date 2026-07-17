// Package convert reads HF safetensors checkpoints and writes F32 GGUF
// files internal/gguf can load — the pure-Go counterpart to
// tools/goldenref/convert_to_gguf.py (which stays Python-only golden-
// reference tooling), used by cmd/fastdlms's `pull` so checkpoint
// acquisition needs no Python/torch dependency.
package convert

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

// TensorMeta is one tensor's entry in a safetensors file's JSON header.
type TensorMeta struct {
	DType       string `json:"dtype"`
	Shape       []int  `json:"shape"`
	DataOffsets [2]int `json:"data_offsets"` // byte range within the file's data section, [begin, end)
}

// Safetensors is a single safetensors file: an 8-byte little-endian header
// length, that many bytes of JSON (tensor name -> TensorMeta, plus an
// optional "__metadata__" key this package ignores), then the raw tensor
// data. Format reference: https://huggingface.co/docs/safetensors — no
// library needed, the format is a small, fully self-contained spec.
type Safetensors struct {
	Tensors   map[string]TensorMeta
	data      []byte // raw file bytes
	dataStart int    // byte offset where the data section begins
}

// OpenSafetensors reads and parses path's header. Tensor bytes are read
// lazily via Tensor(), not eagerly — matches safetensors' own mmap-backed,
// lazy-get_tensor() design (see convert_to_gguf.py's doc comment), important
// since a single shard can be several GB.
func OpenSafetensors(path string) (*Safetensors, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("convert: read %s: %w", path, err)
	}
	if len(raw) < 8 {
		return nil, fmt.Errorf("convert: %s: too short to be safetensors (%d bytes)", path, len(raw))
	}
	headerLen := binary.LittleEndian.Uint64(raw[:8])
	if uint64(len(raw)) < 8+headerLen {
		return nil, fmt.Errorf("convert: %s: truncated header (want %d bytes, have %d)", path, headerLen, len(raw)-8)
	}
	var header map[string]json.RawMessage
	if err := json.Unmarshal(raw[8:8+headerLen], &header); err != nil {
		return nil, fmt.Errorf("convert: %s: parse header JSON: %w", path, err)
	}

	tensors := make(map[string]TensorMeta, len(header))
	for name, raw := range header {
		if name == "__metadata__" {
			continue
		}
		var m TensorMeta
		if err := json.Unmarshal(raw, &m); err != nil {
			return nil, fmt.Errorf("convert: %s: parse tensor %q metadata: %w", path, name, err)
		}
		tensors[name] = m
	}

	return &Safetensors{Tensors: tensors, data: raw, dataStart: int(8 + headerLen)}, nil
}

// Tensor returns name's raw bytes (still in its on-disk dtype — e.g. bf16,
// 2 bytes/element) and metadata. The returned slice aliases the file's data
// (no copy); callers that need it to outlive repeated OpenSafetensors calls
// should copy it.
func (s *Safetensors) Tensor(name string) ([]byte, TensorMeta, error) {
	m, ok := s.Tensors[name]
	if !ok {
		return nil, TensorMeta{}, fmt.Errorf("convert: tensor %q not found", name)
	}
	begin, end := s.dataStart+m.DataOffsets[0], s.dataStart+m.DataOffsets[1]
	if begin < s.dataStart || end > len(s.data) || begin > end {
		return nil, TensorMeta{}, fmt.Errorf("convert: tensor %q has out-of-range data_offsets %v", name, m.DataOffsets)
	}
	return s.data[begin:end], m, nil
}

// bytesToF32 reinterprets raw little-endian F32 tensor bytes as []float32.
func bytesToF32(raw []byte) []float32 {
	n := len(raw) / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

// BF16ToF32 converts one bfloat16 value (as its raw uint16 bit pattern) to
// float32. bfloat16 is literally the top 16 bits of a float32 (same 8-bit
// exponent, truncated 7-bit mantissa instead of 23) — no lookup table or
// floating-point math needed, just a left-shift into the low 16 bits.
func BF16ToF32(bits uint16) float32 {
	return math.Float32frombits(uint32(bits) << 16)
}

// DecodeBF16 converts a raw bf16 tensor buffer (2 bytes/element, little-
// endian, safetensors' on-disk convention) to float32.
func DecodeBF16(raw []byte) []float32 {
	n := len(raw) / 2
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = BF16ToF32(binary.LittleEndian.Uint16(raw[i*2:]))
	}
	return out
}

// safetensorsIndex is model.safetensors.index.json's shape: a metadata
// block (ignored here) plus weight_map: tensor name -> shard filename.
type safetensorsIndex struct {
	WeightMap map[string]string `json:"weight_map"`
}

// ShardFilenames parses a model.safetensors.index.json's raw bytes and
// returns the distinct shard filenames it references — the one piece of
// this format cmd/fastdlms's downloader needs before any shard exists
// locally (OpenShardedModel, by contrast, requires the shards already be
// on disk to actually read tensors).
func ShardFilenames(indexJSON []byte) ([]string, error) {
	var idx safetensorsIndex
	if err := json.Unmarshal(indexJSON, &idx); err != nil {
		return nil, fmt.Errorf("convert: parse safetensors index: %w", err)
	}
	seen := make(map[string]bool, len(idx.WeightMap))
	var shards []string
	for _, shard := range idx.WeightMap {
		if !seen[shard] {
			seen[shard] = true
			shards = append(shards, shard)
		}
	}
	return shards, nil
}

// ShardedModel is a checkpoint possibly split across multiple .safetensors
// files, opened lazily (a shard is only read from disk the first time one
// of its tensors is requested) — matches Python's convert_to_gguf.py
// shard_handles caching.
type ShardedModel struct {
	dir       string
	weightMap map[string]string // tensor name -> shard filename
	shards    map[string]*Safetensors
}

// OpenShardedModel reads dir/model.safetensors.index.json and prepares
// lazy shard access. If no index file exists, falls back to a single
// dir/model.safetensors file (non-sharded checkpoints).
func OpenShardedModel(dir string) (*ShardedModel, error) {
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	raw, err := os.ReadFile(indexPath)
	if err != nil {
		if !os.IsNotExist(err) {
			return nil, fmt.Errorf("convert: read %s: %w", indexPath, err)
		}
		// Non-sharded fallback: open the single file and derive a
		// weight_map from its own header.
		single := filepath.Join(dir, "model.safetensors")
		f, err := OpenSafetensors(single)
		if err != nil {
			return nil, fmt.Errorf("convert: no index.json and %s: %w", single, err)
		}
		wm := make(map[string]string, len(f.Tensors))
		for name := range f.Tensors {
			wm[name] = "model.safetensors"
		}
		return &ShardedModel{dir: dir, weightMap: wm, shards: map[string]*Safetensors{"model.safetensors": f}}, nil
	}

	var idx safetensorsIndex
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, fmt.Errorf("convert: parse %s: %w", indexPath, err)
	}
	return &ShardedModel{dir: dir, weightMap: idx.WeightMap, shards: make(map[string]*Safetensors)}, nil
}

// TensorNames returns every tensor name in the checkpoint, unordered.
func (s *ShardedModel) TensorNames() []string {
	names := make([]string, 0, len(s.weightMap))
	for name := range s.weightMap {
		names = append(names, name)
	}
	return names
}

// Tensor returns name's raw on-disk bytes and metadata, opening its shard
// on first access.
func (s *ShardedModel) Tensor(name string) ([]byte, TensorMeta, error) {
	shard, ok := s.weightMap[name]
	if !ok {
		return nil, TensorMeta{}, fmt.Errorf("convert: tensor %q not in weight map", name)
	}
	f, ok := s.shards[shard]
	if !ok {
		var err error
		f, err = OpenSafetensors(filepath.Join(s.dir, shard))
		if err != nil {
			return nil, TensorMeta{}, err
		}
		s.shards[shard] = f
	}
	return f.Tensor(name)
}
