package convert

import (
	"bufio"
	"fmt"
	"os"
	"sort"

	"github.com/devichand579/fast-dlms/internal/gguf"
)

// Params holds the per-architecture GGUF metadata internal/model.LoadConfig
// needs to parse the resulting file correctly — the Go-side, config.json-
// sourced counterpart to tools/goldenref/convert_to_gguf.py's hardcoded kv
// list.
type Params struct {
	KeyPrefix         string // e.g. "llama", "qwen2" — see internal/model.KeyPrefix
	EmbeddingLength   uint32
	BlockCount        uint32
	HeadCount         uint32
	HeadCountKV       uint32
	FeedForwardLength uint32
	ContextLength     uint32
	RopeFreqBase      float32
	RMSNormEps        float32
	VocabSize         uint32

	// Tokens/Merges, when non-empty, are written as tokenizer.ggml.tokens/
	// tokenizer.ggml.merges GGUF arrays so internal/tokenizer.Load can read
	// them straight back out — without these, a converted model has no
	// usable Encode/Decode path. Tokens[i] must already be in byte-level
	// unicode surface form (HF's tokenizer.json vocab keys already are, for
	// GPT-2/tiktoken-style BPE); Merges entries are "tokA tokB" pairs, one
	// per line, matching llama.cpp's convention.
	Tokens []string
	Merges []string
}

// GGUFNamer maps one checkpoint's HF safetensors tensor name to fast-dlms's
// GGUF tensor-naming convention (internal/model/loader.go's "blk.<i>.*").
type GGUFNamer func(hfName string) (string, error)

// NamerFor returns the GGUFNamer for a known architecture name ("llada" or
// "dream").
func NamerFor(arch string) (GGUFNamer, error) {
	switch arch {
	case "llada":
		return lladaGGUFName, nil
	case "dream":
		return dreamGGUFName, nil
	default:
		return nil, fmt.Errorf("convert: unknown architecture %q", arch)
	}
}

// Stats reports what ToF32GGUF did.
type Stats struct {
	TensorCount int
	OutputBytes int64
}

const align = 32

type tensorPlan struct {
	hfName  string
	outName string
	shape   []int
	byteLen int
	offset  int
}

// ToF32GGUF reads every tensor out of the safetensors checkpoint at
// snapshotDir (sharded or single-file, see OpenShardedModel), converts
// bf16 data to f32 (data already in f32 passes through unchanged), maps
// each tensor's name via namer, and writes an F32 GGUF to outPath using
// params for the metadata LoadConfig reads. Streams one tensor at a time
// (like convert_to_gguf.py) — never holds the whole checkpoint in memory.
func ToF32GGUF(snapshotDir, outPath string, params Params, namer GGUFNamer) (Stats, error) {
	model, err := OpenShardedModel(snapshotDir)
	if err != nil {
		return Stats{}, err
	}

	names := model.TensorNames()
	plans := make([]tensorPlan, 0, len(names))
	for _, hfName := range names {
		outName, err := namer(hfName)
		if err != nil {
			return Stats{}, err
		}
		_, meta, err := model.Tensor(hfName)
		if err != nil {
			return Stats{}, err
		}
		n := 1
		for _, d := range meta.Shape {
			n *= d
		}
		plans = append(plans, tensorPlan{hfName: hfName, outName: outName, shape: meta.Shape, byteLen: n * 4})
	}
	// Deterministic output order (sorted by GGUF name) — makes conversions
	// reproducible and diffable, matching convert_to_gguf.py's
	// sort-by-gguf_name behavior.
	sort.Slice(plans, func(i, j int) bool { return plans[i].outName < plans[j].outName })

	dataOffset := 0
	for i := range plans {
		plans[i].offset = dataOffset
		dataOffset += plans[i].byteLen
		if rem := dataOffset % align; rem != 0 {
			dataOffset += align - rem
		}
	}

	outF, err := os.Create(outPath)
	if err != nil {
		return Stats{}, fmt.Errorf("convert: create %s: %w", outPath, err)
	}
	defer outF.Close()
	g := gguf.NewWriter(bufio.NewWriterSize(outF, 1<<20))

	g.Header(3, uint64(len(plans)))

	p := params.KeyPrefix
	kvCount := uint64(10)
	if len(params.Tokens) > 0 {
		kvCount++
	}
	if len(params.Merges) > 0 {
		kvCount++
	}
	g.U64(kvCount)
	g.KVU32(p+".embedding_length", params.EmbeddingLength)
	g.KVU32(p+".block_count", params.BlockCount)
	g.KVU32(p+".attention.head_count", params.HeadCount)
	g.KVU32(p+".attention.head_count_kv", params.HeadCountKV)
	g.KVU32(p+".feed_forward_length", params.FeedForwardLength)
	g.KVU32(p+".context_length", params.ContextLength)
	g.KVF32(p+".rope.freq_base", params.RopeFreqBase)
	g.KVF32(p+".attention.layer_norm_rms_epsilon", params.RMSNormEps)
	g.KVU32(p+".vocab_size", params.VocabSize)
	g.KVU32("general.alignment", align)
	if len(params.Tokens) > 0 {
		g.KVStrArray("tokenizer.ggml.tokens", params.Tokens)
	}
	if len(params.Merges) > 0 {
		g.KVStrArray("tokenizer.ggml.merges", params.Merges)
	}

	for _, pl := range plans {
		shape := make([]uint64, len(pl.shape))
		for i, d := range pl.shape {
			shape[i] = uint64(d)
		}
		g.TensorInfo(pl.outName, shape, gguf.TypeF32, uint64(pl.offset))
	}
	g.PadTo(align)

	dataStart := g.Written
	for _, pl := range plans {
		if g.Written-dataStart != pl.offset {
			return Stats{}, fmt.Errorf("convert: internal offset mismatch for %q: at %d, planned %d", pl.outName, g.Written-dataStart, pl.offset)
		}
		raw, meta, err := model.Tensor(pl.hfName)
		if err != nil {
			return Stats{}, err
		}
		var f32s []float32
		switch meta.DType {
		case "F32":
			f32s = bytesToF32(raw)
		case "BF16":
			f32s = DecodeBF16(raw)
		default:
			return Stats{}, fmt.Errorf("convert: tensor %q: unsupported dtype %q (only F32/BF16 handled)", pl.hfName, meta.DType)
		}
		if len(f32s)*4 != pl.byteLen {
			return Stats{}, fmt.Errorf("convert: tensor %q: decoded %d bytes, expected %d", pl.hfName, len(f32s)*4, pl.byteLen)
		}
		for _, v := range f32s {
			g.F32(v)
		}
		g.PadTo(align)
	}

	if err := g.W.Flush(); err != nil {
		return Stats{}, fmt.Errorf("convert: flush: %w", err)
	}
	st, err := outF.Stat()
	if err != nil {
		return Stats{}, err
	}
	return Stats{TensorCount: len(plans), OutputBytes: st.Size()}, nil
}
