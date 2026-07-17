// Package quantize rewrites an F32 GGUF as Q8_0T (block-transposed Q8_0,
// gguf.TypeQ8_0T): every matmul-fed 2D weight tensor (attention/FFN
// projections and the output head) is packed
// (internal/gguf/quant_codec.go), while norm vectors and the token
// embedding stay F32 — matching ggml/llama.cpp convention. Metadata is
// copied verbatim. Extracted from cmd/quantize-gguf so both that CLI and
// cmd/fastdlms's `pull` (which needs to quantize a freshly-downloaded
// checkpoint without shelling out to a separate binary) share one
// implementation.
package quantize

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"unsafe"

	"github.com/devichand579/fast-dlms/internal/gguf"
)

// Stats reports what ToQ8_0T did.
type Stats struct {
	TensorsTotal     int
	TensorsQuantized int
	OutputBytes      int64
}

// Quantizable reports whether t is a matmul-fed 2D weight tensor eligible
// for Q8_0T packing (attention/FFN projections and the output head; norms
// and the token embedding stay F32).
func Quantizable(t gguf.TensorInfo) bool {
	if t.Type != gguf.TypeF32 || len(t.Shape) != 2 {
		return false
	}
	// Row length (contiguous innermost dim) must divide into a 32-element
	// quant block for row-aligned packing.
	if t.Shape[1]%32 != 0 {
		return false
	}
	if t.Name == "output.weight" {
		return true
	}
	for _, suffix := range []string{
		".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
		".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight",
	} {
		if strings.HasSuffix(t.Name, suffix) {
			return true
		}
	}
	return false
}

// ToQ8_0T reads the F32 GGUF at inPath and writes a block-transposed Q8_0
// GGUF to outPath.
func ToQ8_0T(inPath, outPath string) (Stats, error) {
	const targetType = gguf.TypeQ8_0T
	const blockBytes = 34

	src, err := gguf.Open(inPath)
	if err != nil {
		return Stats{}, fmt.Errorf("quantize: open %s: %w", inPath, err)
	}
	defer src.Close()

	align := int(src.Alignment)

	type plan struct {
		info    gguf.TensorInfo
		outType gguf.GGMLType
		outLen  int
		outOff  int
	}
	plans := make([]plan, len(src.Tensors))
	offset := 0
	quantizedCount := 0
	for i, ti := range src.Tensors {
		n := 1
		for _, d := range ti.Shape {
			n *= int(d)
		}
		p := plan{info: ti, outType: ti.Type}
		if Quantizable(ti) {
			p.outType = targetType
			p.outLen = n / 32 * blockBytes
			quantizedCount++
		} else {
			layout, ok := gguf.Layout(ti.Type)
			if !ok {
				return Stats{}, fmt.Errorf("quantize: tensor %q: unsupported type %s", ti.Name, gguf.TypeName(ti.Type))
			}
			p.outLen = n / layout.BlockSize * layout.TypeSize
		}
		p.outOff = offset
		offset += p.outLen
		if rem := offset % align; rem != 0 {
			offset += align - rem
		}
		plans[i] = p
	}

	outF, err := os.Create(outPath)
	if err != nil {
		return Stats{}, fmt.Errorf("quantize: create %s: %w", outPath, err)
	}
	g := gguf.NewWriter(bufio.NewWriterSize(outF, 1<<20))

	// Header + verbatim metadata (copied byte-for-byte from the source
	// file, not reconstructed — quantization only rewrites tensor
	// types/offsets/data, never metadata).
	g.Header(src.Version, uint64(len(plans)))
	kvRaw := src.RawKV()
	g.U64(uint64(len(src.KV)))
	g.Bytes(kvRaw)

	// Tensor-info table with rewritten types/offsets.
	for _, p := range plans {
		g.TensorInfo(p.info.Name, p.info.Shape, p.outType, uint64(p.outOff))
	}
	g.PadTo(align)

	// Tensor data, streamed one tensor at a time.
	for _, p := range plans {
		raw, err := src.TensorData(p.info.Name)
		if err != nil {
			return Stats{}, fmt.Errorf("quantize: read tensor %q: %w", p.info.Name, err)
		}
		if p.outType == gguf.TypeQ8_0T && p.info.Type == gguf.TypeF32 {
			f32 := unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), len(raw)/4)
			g.Bytes(gguf.EncodeQ8_0T(f32, int(p.info.Shape[0]), int(p.info.Shape[1])))
		} else {
			g.Bytes(raw)
		}
		g.PadTo(align)
	}

	if err := g.W.Flush(); err != nil {
		return Stats{}, fmt.Errorf("quantize: flush: %w", err)
	}
	if err := outF.Close(); err != nil {
		return Stats{}, fmt.Errorf("quantize: close: %w", err)
	}
	st, err := os.Stat(outPath)
	if err != nil {
		return Stats{}, err
	}
	return Stats{TensorsTotal: len(plans), TensorsQuantized: quantizedCount, OutputBytes: st.Size()}, nil
}
