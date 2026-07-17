// Command quantize-gguf rewrites an F32 GGUF as Q8_0T (block-transposed
// Q8_0, gguf.TypeQ8_0T): every matmul-fed 2D weight tensor (attention/FFN
// projections and the output head) is packed
// (internal/gguf/quant_codec.go), while norm vectors and the token
// embedding stay F32 — matching ggml/llama.cpp convention and
// model.QuantizeQ8_0's tensor selection. Metadata is copied verbatim.
//
// The point (docs/architecture.md Phase 4): an on-disk quantized model is
// much smaller than the F32 source (~4x for Q8_0T), which is the
// difference between fitting in this machine's 16GB unified memory and
// thrashing — and combined with metal.Metal.RegisterWeightRegion's
// zero-copy mmap binding, weights are never duplicated in memory at all.
// It also removes the ~2-minute in-memory re-quantization step every
// quantized run paid.
//
// A Q4_0T (block-transposed Q4_0) variant was implemented and evaluated
// but reverted: it failed the established 0.99 cosine quality gate on 2/3
// golden prompts (0.986-0.995 measured) and showed no clear speed win over
// Q8_0T (the kernel is bandwidth-halved on paper, but nibble-unpacking ALU
// cost and less-coalesced loads apparently offset that in practice) — not
// worth the quality cost or the added format to maintain. See
// docs/architecture.md.
//
// The actual quantization logic lives in internal/quantize, shared with
// cmd/fastdlms's `pull` command.
//
// Usage: quantize-gguf <in-f32.gguf> <out.gguf>
package main

import (
	"fmt"
	"os"

	"github.com/devichand579/fast-dlms/internal/quantize"
)

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: quantize-gguf <in-f32.gguf> <out.gguf>")
		os.Exit(2)
	}
	inPath, outPath := os.Args[1], os.Args[2]

	stats, err := quantize.ToQ8_0T(inPath, outPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "quantize-gguf: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("%d tensors (%d quantized to Q8_0T), wrote %s (%.2f GB)\n",
		stats.TensorsTotal, stats.TensorsQuantized, outPath, float64(stats.OutputBytes)/1e9)
}
