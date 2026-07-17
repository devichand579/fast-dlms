package gguf

import (
	"fmt"
	"os"
	"syscall"
)

// TensorInfo describes one tensor's shape, storage type, and byte offset
// within the file's tensor-data section (relative to that section's start,
// not the start of the file).
type TensorInfo struct {
	Name   string
	Shape  []uint64
	Type   GGMLType
	Offset uint64
}

// File is a parsed, mmap'd GGUF file. Tensor data is never copied —
// TensorData returns a slice directly into the mapped file.
type File struct {
	Version   uint32
	KV        map[string]any
	Tensors   []TensorInfo
	Alignment uint64

	data            []byte
	tensorDataStart uint64
	kvEnd           int
	byName          map[string]int
}

// Open mmaps and parses the GGUF file at path. The returned File must be
// Close()'d to release the mapping.
func Open(path string) (*File, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()

	st, err := fh.Stat()
	if err != nil {
		return nil, err
	}
	if st.Size() == 0 {
		return nil, fmt.Errorf("gguf: %s is empty", path)
	}

	data, err := syscall.Mmap(int(fh.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("gguf: mmap %s: %w", path, err)
	}

	f, err := parse(data)
	if err != nil {
		_ = syscall.Munmap(data)
		return nil, fmt.Errorf("gguf: parse %s: %w", path, err)
	}
	return f, nil
}

// Close unmaps the underlying file. The File and any tensor byte slices
// obtained from it must not be used afterward.
func (f *File) Close() error {
	if f.data == nil {
		return nil
	}
	err := syscall.Munmap(f.data)
	f.data = nil
	return err
}

func parse(data []byte) (*File, error) {
	d := &decoder{data: data}

	magic, err := d.u32()
	if err != nil {
		return nil, err
	}
	if magic != Magic {
		return nil, fmt.Errorf("bad magic 0x%08x (want 0x%08x)", magic, Magic)
	}

	version, err := d.u32()
	if err != nil {
		return nil, err
	}

	tensorCount, err := d.u64()
	if err != nil {
		return nil, err
	}
	kvCount, err := d.u64()
	if err != nil {
		return nil, err
	}

	kv := make(map[string]any, kvCount)
	for i := uint64(0); i < kvCount; i++ {
		key, err := d.str()
		if err != nil {
			return nil, fmt.Errorf("kv %d key: %w", i, err)
		}
		vt, err := d.u32()
		if err != nil {
			return nil, fmt.Errorf("kv %q type: %w", key, err)
		}
		val, err := d.readValue(ValueType(vt))
		if err != nil {
			return nil, fmt.Errorf("kv %q value: %w", key, err)
		}
		kv[key] = val
	}
	kvEnd := d.off

	tensors := make([]TensorInfo, tensorCount)
	byName := make(map[string]int, tensorCount)
	for i := uint64(0); i < tensorCount; i++ {
		name, err := d.str()
		if err != nil {
			return nil, fmt.Errorf("tensor %d name: %w", i, err)
		}
		nDims, err := d.u32()
		if err != nil {
			return nil, fmt.Errorf("tensor %q dims: %w", name, err)
		}
		shape := make([]uint64, nDims)
		for j := range shape {
			shape[j], err = d.u64()
			if err != nil {
				return nil, fmt.Errorf("tensor %q shape[%d]: %w", name, j, err)
			}
		}
		typ, err := d.u32()
		if err != nil {
			return nil, fmt.Errorf("tensor %q type: %w", name, err)
		}
		offset, err := d.u64()
		if err != nil {
			return nil, fmt.Errorf("tensor %q offset: %w", name, err)
		}
		tensors[i] = TensorInfo{Name: name, Shape: shape, Type: GGMLType(typ), Offset: offset}
		byName[name] = int(i)
	}

	alignment := uint64(32)
	if v, ok := kv["general.alignment"]; ok {
		if a := toUint64(v); a != 0 {
			alignment = a
		}
	}

	tensorDataStart := uint64(d.off)
	if rem := tensorDataStart % alignment; rem != 0 {
		tensorDataStart += alignment - rem
	}
	if tensorDataStart > uint64(len(data)) {
		return nil, fmt.Errorf("tensor data start %d exceeds file size %d", tensorDataStart, len(data))
	}

	return &File{
		Version:         version,
		KV:              kv,
		Tensors:         tensors,
		Alignment:       alignment,
		data:            data,
		tensorDataStart: tensorDataStart,
		kvEnd:           kvEnd,
		byName:          byName,
	}, nil
}

// RawKV returns the raw encoded bytes of the metadata key/value section
// (everything between the fixed 24-byte header and the tensor-info table),
// so tools rewriting a GGUF with different tensor encodings (e.g.
// cmd/quantize-gguf) can copy all metadata verbatim without re-encoding
// every value type. Valid only until Close.
func (f *File) RawKV() []byte { return f.data[24:f.kvEnd] }

// Raw returns the entire mmap'd file as a byte slice — page-aligned at its
// base (mmap guarantees this), never copied. Used to register the whole
// file as one zero-copy GPU buffer (metal.Metal.RegisterWeightRegion);
// every TensorData slice points inside this region. Valid only until
// Close.
func (f *File) Raw() []byte { return f.data }

// TensorByName returns the tensor info for name, or ok=false if not present.
func (f *File) TensorByName(name string) (TensorInfo, bool) {
	idx, ok := f.byName[name]
	if !ok {
		return TensorInfo{}, false
	}
	return f.Tensors[idx], true
}

// TensorData returns the raw, still-packed bytes for the named tensor: a
// direct slice into the mmap'd file, never copied.
func (f *File) TensorData(name string) ([]byte, error) {
	idx, ok := f.byName[name]
	if !ok {
		return nil, fmt.Errorf("gguf: tensor %q not found", name)
	}
	t := f.Tensors[idx]

	layout, ok := Layout(t.Type)
	if !ok {
		return nil, fmt.Errorf("gguf: tensor %q has unsupported storage type %s", name, TypeName(t.Type))
	}

	n := uint64(1)
	for _, dim := range t.Shape {
		n *= dim
	}
	if n%uint64(layout.BlockSize) != 0 {
		return nil, fmt.Errorf("gguf: tensor %q element count %d not divisible by block size %d", name, n, layout.BlockSize)
	}
	byteLen := (n / uint64(layout.BlockSize)) * uint64(layout.TypeSize)

	start := f.tensorDataStart + t.Offset
	end := start + byteLen
	if end > uint64(len(f.data)) {
		return nil, fmt.Errorf("gguf: tensor %q data [%d:%d] exceeds file size %d", name, start, end, len(f.data))
	}
	return f.data[start:end], nil
}

// String returns a string-valued KV entry.
func (f *File) String(key string) (string, bool) {
	v, ok := f.KV[key]
	if !ok {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

// Uint64 returns an integer-valued KV entry, coerced to uint64 regardless of
// which specific integer width the writer used.
func (f *File) Uint64(key string) (uint64, bool) {
	v, ok := f.KV[key]
	if !ok {
		return 0, false
	}
	switch v.(type) {
	case uint8, int8, uint16, int16, uint32, int32, uint64, int64, float32, float64:
		return toUint64(v), true
	default:
		return 0, false
	}
}

// Float32 returns a float-valued KV entry.
func (f *File) Float32(key string) (float32, bool) {
	v, ok := f.KV[key]
	if !ok {
		return 0, false
	}
	switch x := v.(type) {
	case float32:
		return x, true
	case float64:
		return float32(x), true
	default:
		return 0, false
	}
}

// Array returns an array-valued KV entry as []any.
func (f *File) Array(key string) ([]any, bool) {
	v, ok := f.KV[key]
	if !ok {
		return nil, false
	}
	a, ok := v.([]any)
	return a, ok
}
