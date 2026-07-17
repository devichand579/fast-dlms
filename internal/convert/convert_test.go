package convert

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/model"
	"github.com/devichand579/fast-dlms/internal/tokenizer"
)

type fixtureTensor struct {
	shape []int
	data  []float32
}

// writeFixtureShard hand-encodes a safetensors file (bf16-encoded, so the
// round trip also exercises DecodeBF16) with the given named tensors.
func writeFixtureShard(t *testing.T, path string, tensors map[string]fixtureTensor) {
	t.Helper()
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}

	header := make(map[string]TensorMeta, len(tensors))
	var data []byte
	for _, name := range names {
		ft := tensors[name]
		begin := len(data)
		for _, v := range ft.data {
			bits := uint16(math.Float32bits(v) >> 16)
			b := make([]byte, 2)
			binary.LittleEndian.PutUint16(b, bits)
			data = append(data, b...)
		}
		header[name] = TensorMeta{DType: "BF16", Shape: ft.shape, DataOffsets: [2]int{begin, len(data)}}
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
	buf = append(buf, data...)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
}

func TestToF32GGUFRoundTripsLLaDAShapedFixture(t *testing.T) {
	dir := t.TempDir()

	const hidden, heads, headDim, kvHeads, ffn, vocab = 4, 2, 2, 2, 6, 5
	gen := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = scale * float32(i%5-2)
		}
		return out
	}

	tokenEmbd := gen(vocab*hidden, 0.01)
	tensors := map[string]fixtureTensor{
		"model.transformer.wte.weight":                {[]int{vocab, hidden}, tokenEmbd},
		"model.transformer.ln_f.weight":               {[]int{hidden}, gen(hidden, 0.1)},
		"model.transformer.ff_out.weight":             {[]int{vocab, hidden}, gen(vocab*hidden, 0.02)},
		"model.transformer.blocks.0.attn_norm.weight": {[]int{hidden}, gen(hidden, 0.1)},
		"model.transformer.blocks.0.q_proj.weight":    {[]int{heads * headDim, hidden}, gen(heads*headDim*hidden, 0.02)},
		"model.transformer.blocks.0.k_proj.weight":    {[]int{kvHeads * headDim, hidden}, gen(kvHeads*headDim*hidden, 0.02)},
		"model.transformer.blocks.0.v_proj.weight":    {[]int{kvHeads * headDim, hidden}, gen(kvHeads*headDim*hidden, 0.02)},
		"model.transformer.blocks.0.attn_out.weight":  {[]int{hidden, heads * headDim}, gen(hidden*heads*headDim, 0.02)},
		"model.transformer.blocks.0.ff_norm.weight":   {[]int{hidden}, gen(hidden, 0.1)},
		"model.transformer.blocks.0.ff_proj.weight":   {[]int{ffn, hidden}, gen(ffn*hidden, 0.02)},
		"model.transformer.blocks.0.up_proj.weight":   {[]int{ffn, hidden}, gen(ffn*hidden, 0.02)},
		"model.transformer.blocks.0.ff_out.weight":    {[]int{hidden, ffn}, gen(hidden*ffn, 0.02)},
	}

	writeFixtureShard(t, filepath.Join(dir, "model.safetensors"), tensors)

	outPath := filepath.Join(dir, "out.gguf")
	namer, err := NamerFor("llada")
	if err != nil {
		t.Fatalf("NamerFor: %v", err)
	}
	params := Params{
		KeyPrefix: "llama", EmbeddingLength: hidden, BlockCount: 1,
		HeadCount: heads, HeadCountKV: kvHeads, FeedForwardLength: ffn,
		ContextLength: 16, RopeFreqBase: 10000, RMSNormEps: 1e-5, VocabSize: vocab,
	}
	stats, err := ToF32GGUF(dir, outPath, params, namer)
	if err != nil {
		t.Fatalf("ToF32GGUF: %v", err)
	}
	if stats.TensorCount != len(tensors) {
		t.Errorf("TensorCount = %d, want %d", stats.TensorCount, len(tensors))
	}

	f, err := gguf.Open(outPath)
	if err != nil {
		t.Fatalf("gguf.Open(converted file): %v", err)
	}
	defer f.Close()

	cfg, err := model.LoadConfig(f, model.ArchLLaDA, "llama")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.HiddenSize != hidden || cfg.NumLayers != 1 || cfg.NumAttnHeads != heads || cfg.NumKVHeads != kvHeads {
		t.Fatalf("cfg = %+v", cfg)
	}

	w, err := model.LoadWeights(f, cfg)
	if err != nil {
		t.Fatalf("LoadWeights: %v", err)
	}

	// Spot-check actual values against what was written, allowing for
	// bf16's lossy round trip.
	gotEmbed := w.TokenEmbedding.F32()
	for i := range tokenEmbd {
		diff := gotEmbed[i] - tokenEmbd[i]
		if diff < 0 {
			diff = -diff
		}
		if diff > 0.01 {
			t.Errorf("token_embd[%d] = %v, want ~%v (bf16 round trip)", i, gotEmbed[i], tokenEmbd[i])
		}
	}
	if len(w.Layers) != 1 {
		t.Fatalf("len(w.Layers) = %d, want 1", len(w.Layers))
	}
	if w.Layers[0].AttnQBias.Data != nil {
		t.Error("LLaDA fixture has no bias tensors, AttnQBias should be nil")
	}
}

func TestToF32GGUFRoundTripsDreamShapedFixtureWithBias(t *testing.T) {
	dir := t.TempDir()

	const hidden, heads, headDim, kvHeads, ffn, vocab = 4, 2, 2, 2, 6, 5
	gen := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = scale * float32(i%5-2)
		}
		return out
	}
	qBias := []float32{1, -1, 2, -2}

	tensors := map[string]fixtureTensor{
		"model.embed_tokens.weight":                      {[]int{vocab, hidden}, gen(vocab*hidden, 0.01)},
		"model.norm.weight":                              {[]int{hidden}, gen(hidden, 0.1)},
		"lm_head.weight":                                 {[]int{vocab, hidden}, gen(vocab*hidden, 0.02)},
		"model.layers.0.input_layernorm.weight":          {[]int{hidden}, gen(hidden, 0.1)},
		"model.layers.0.self_attn.q_proj.weight":         {[]int{heads * headDim, hidden}, gen(heads*headDim*hidden, 0.02)},
		"model.layers.0.self_attn.q_proj.bias":           {[]int{heads * headDim}, qBias},
		"model.layers.0.self_attn.k_proj.weight":         {[]int{kvHeads * headDim, hidden}, gen(kvHeads*headDim*hidden, 0.02)},
		"model.layers.0.self_attn.v_proj.weight":         {[]int{kvHeads * headDim, hidden}, gen(kvHeads*headDim*hidden, 0.02)},
		"model.layers.0.self_attn.o_proj.weight":         {[]int{hidden, heads * headDim}, gen(hidden*heads*headDim, 0.02)},
		"model.layers.0.post_attention_layernorm.weight": {[]int{hidden}, gen(hidden, 0.1)},
		"model.layers.0.mlp.gate_proj.weight":            {[]int{ffn, hidden}, gen(ffn*hidden, 0.02)},
		"model.layers.0.mlp.up_proj.weight":              {[]int{ffn, hidden}, gen(ffn*hidden, 0.02)},
		"model.layers.0.mlp.down_proj.weight":            {[]int{hidden, ffn}, gen(hidden*ffn, 0.02)},
	}

	writeFixtureShard(t, filepath.Join(dir, "model.safetensors"), tensors)

	outPath := filepath.Join(dir, "out.gguf")
	namer, err := NamerFor("dream")
	if err != nil {
		t.Fatalf("NamerFor: %v", err)
	}
	params := Params{
		KeyPrefix: "qwen2", EmbeddingLength: hidden, BlockCount: 1,
		HeadCount: heads, HeadCountKV: kvHeads, FeedForwardLength: ffn,
		ContextLength: 16, RopeFreqBase: 1000000, RMSNormEps: 1e-6, VocabSize: vocab,
	}
	if _, err := ToF32GGUF(dir, outPath, params, namer); err != nil {
		t.Fatalf("ToF32GGUF: %v", err)
	}

	f, err := gguf.Open(outPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer f.Close()

	cfg, err := model.LoadConfig(f, model.ArchDream, "qwen2")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	w, err := model.LoadWeights(f, cfg)
	if err != nil {
		t.Fatalf("LoadWeights: %v", err)
	}

	if w.Layers[0].AttnQBias.Data == nil {
		t.Fatal("expected non-nil AttnQBias for Dream fixture")
	}
	got := w.Layers[0].AttnQBias.F32()
	for i := range qBias {
		diff := got[i] - qBias[i]
		if diff < 0 {
			diff = -diff
		}
		if diff > 0.01 {
			t.Errorf("AttnQBias[%d] = %v, want ~%v", i, got[i], qBias[i])
		}
	}
	if w.Layers[0].AttnKBias.Data != nil {
		t.Error("fixture has no k_proj.bias tensor, AttnKBias should be nil")
	}
}

func TestToF32GGUFEmbedsTokenizerData(t *testing.T) {
	dir := t.TempDir()
	const hidden, vocab = 4, 5
	tensors := map[string]fixtureTensor{
		"model.transformer.wte.weight":    {[]int{vocab, hidden}, make([]float32, vocab*hidden)},
		"model.transformer.ln_f.weight":   {[]int{hidden}, make([]float32, hidden)},
		"model.transformer.ff_out.weight": {[]int{vocab, hidden}, make([]float32, vocab*hidden)},
	}
	writeFixtureShard(t, filepath.Join(dir, "model.safetensors"), tensors)

	outPath := filepath.Join(dir, "out.gguf")
	namer, err := NamerFor("llada")
	if err != nil {
		t.Fatalf("NamerFor: %v", err)
	}
	tokens := []string{"<unk>", "a", "b", "ab", "c"}
	merges := []string{"a b"}
	params := Params{
		KeyPrefix: "llama", EmbeddingLength: hidden, BlockCount: 0,
		HeadCount: 1, HeadCountKV: 1, FeedForwardLength: 1, ContextLength: 16,
		RopeFreqBase: 10000, RMSNormEps: 1e-5, VocabSize: vocab,
		Tokens: tokens, Merges: merges,
	}
	if _, err := ToF32GGUF(dir, outPath, params, namer); err != nil {
		t.Fatalf("ToF32GGUF: %v", err)
	}

	f, err := gguf.Open(outPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer f.Close()

	tok, err := tokenizer.Load(f)
	if err != nil {
		t.Fatalf("tokenizer.Load: %v", err)
	}
	// "ab" should merge via the embedded a+b merge rule and resolve to the
	// vocab entry "ab" (id 3) rather than staying as separate "a","b" ids.
	ids := tok.Encode("ab")
	if len(ids) != 1 || ids[0] != 3 {
		t.Errorf("Encode(ab) = %v, want [3] (merged via embedded merge rule)", ids)
	}
}
