package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/devichand579/fast-dlms/internal/convert"
	"github.com/devichand579/fast-dlms/internal/quantize"
	"github.com/devichand579/fast-dlms/internal/registry"
)

// hfConfigJSON is the subset of a HF config.json fields needed to build
// convert.Params. Standard HF names come first; the second field in each
// pair is the alias used by LLaDA's custom trust_remote_code config
// (verified against GSAI-ML/LLaDA-8B-Instruct's real config.json, which
// uses OLMo-style names: d_model, n_layers, n_heads, n_kv_heads,
// mlp_hidden_size, max_sequence_length — NOT the standard names; Dream's
// config is standard Qwen2 naming and only uses the first of each pair).
type hfConfigJSON struct {
	HiddenSize           uint32  `json:"hidden_size"`
	DModel               uint32  `json:"d_model"`
	NumHiddenLayers      uint32  `json:"num_hidden_layers"`
	NLayers              uint32  `json:"n_layers"`
	NumAttentionHeads    uint32  `json:"num_attention_heads"`
	NHeads               uint32  `json:"n_heads"`
	NumKeyValueHeads     uint32  `json:"num_key_value_heads"`
	NKVHeads             uint32  `json:"n_kv_heads"`
	IntermediateSize     uint32  `json:"intermediate_size"`
	MLPHiddenSize        uint32  `json:"mlp_hidden_size"`
	MaxPositionEmbedding uint32  `json:"max_position_embeddings"`
	MaxSequenceLength    uint32  `json:"max_sequence_length"`
	RopeTheta            float64 `json:"rope_theta"`
	RMSNormEps           float64 `json:"rms_norm_eps"`
	VocabSize            uint32  `json:"vocab_size"`
}

// pick returns the first nonzero value — standard-HF-name field first,
// custom-config alias second.
func pick(std, alias uint32) uint32 {
	if std != 0 {
		return std
	}
	return alias
}

func cmdPull(args []string) {
	fs := flag.NewFlagSet("pull", flag.ExitOnError)
	force := fs.Bool("force", false, "re-pull even if already present")
	keepF32 := fs.Bool("keep-f32", false, "keep the intermediate F32 GGUF after quantizing")
	fs.Parse(args)
	if fs.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: fastdlms pull [-force] [-keep-f32] <model>")
		os.Exit(2)
	}
	name := fs.Arg(0)

	fam, ok := registry.Resolve(name)
	if !ok {
		fmt.Fprintf(os.Stderr, "fastdlms: unknown model %q (known: llada, dream)\n", name)
		os.Exit(1)
	}

	dir, err := registry.DefaultDir()
	fatalIf(err)
	manifest, err := registry.LoadManifest(dir)
	fatalIf(err)

	if _, already := manifest.Entries[fam.Name]; already && !*force {
		fmt.Printf("%s already pulled (use -force to re-pull)\n", fam.Name)
		return
	}

	modelDir := filepath.Join(dir, fam.Name)
	fatalIf(os.MkdirAll(modelDir, 0o755))

	fmt.Printf("pulling %s from %s ...\n", fam.Name, fam.HFRepo)
	fatalIf(downloadSnapshot(fam.HFRepo, modelDir))

	cfg, err := readHFConfig(filepath.Join(modelDir, "config.json"))
	fatalIf(err)

	params := convert.Params{
		KeyPrefix:         fam.KeyPrefix,
		EmbeddingLength:   pick(cfg.HiddenSize, cfg.DModel),
		BlockCount:        pick(cfg.NumHiddenLayers, cfg.NLayers),
		HeadCount:         pick(cfg.NumAttentionHeads, cfg.NHeads),
		HeadCountKV:       pick(cfg.NumKeyValueHeads, cfg.NKVHeads),
		FeedForwardLength: pick(cfg.IntermediateSize, cfg.MLPHiddenSize),
		ContextLength:     pick(cfg.MaxPositionEmbedding, cfg.MaxSequenceLength),
		RopeFreqBase:      float32(cfg.RopeTheta), RMSNormEps: float32(cfg.RMSNormEps), VocabSize: cfg.VocabSize,
	}
	if params.EmbeddingLength == 0 || params.BlockCount == 0 || params.HeadCount == 0 || params.FeedForwardLength == 0 || params.VocabSize == 0 {
		fatalIf(fmt.Errorf("config.json missing required architecture fields (parsed: %+v)", params))
	}
	if tokens, merges, err := fetchTokenizerData(fam.HFRepo, modelDir); err != nil {
		fmt.Fprintf(os.Stderr, "warning: could not obtain tokenizer data (%v) — run will require pre-tokenized input\n", err)
	} else {
		params.Tokens, params.Merges = tokens, merges
	}
	namer, err := convert.NamerFor(fam.Name)
	fatalIf(err)

	f32Path := filepath.Join(modelDir, "model-f32.gguf")
	fmt.Println("converting to F32 GGUF ...")
	convStats, err := convert.ToF32GGUF(modelDir, f32Path, params, namer)
	fatalIf(err)
	fmt.Printf("  %d tensors converted\n", convStats.TensorCount)

	ggufPath := filepath.Join(modelDir, "model-q8_0t.gguf")
	fmt.Println("quantizing to Q8_0T ...")
	quantStats, err := quantize.ToQ8_0T(f32Path, ggufPath)
	fatalIf(err)
	fmt.Printf("  %d tensors (%d quantized), %.2f GB\n", quantStats.TensorsTotal, quantStats.TensorsQuantized, float64(quantStats.OutputBytes)/1e9)

	if !*keepF32 {
		fatalIf(os.Remove(f32Path))
	}

	manifest.Entries[fam.Name] = registry.Entry{
		Family: fam.Name, GGUFPath: ggufPath, QuantType: "q8_0t",
		SizeBytes: quantStats.OutputBytes, PulledAt: time.Now(),
	}
	fatalIf(manifest.Save())
	fmt.Printf("pulled %s -> %s\n", fam.Name, ggufPath)
}

// readHFConfig reads and parses a downloaded config.json.
func readHFConfig(path string) (hfConfigJSON, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return hfConfigJSON{}, fmt.Errorf("read %s: %w", path, err)
	}
	var cfg hfConfigJSON
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return hfConfigJSON{}, fmt.Errorf("parse %s: %w", path, err)
	}
	return cfg, nil
}

// hfTokenizerJSON is the subset of a HF tokenizer.json needed to build
// internal/tokenizer-compatible GGUF arrays: a byte-level BPE model's vocab
// (token surface form -> id) and merges. HF's tokenizer.json vocab keys are
// already in the same byte-level unicode surface form
// internal/tokenizer.Load expects (GPT-2/tiktoken convention), so no
// re-encoding is needed — just reordering by id.
type hfTokenizerJSON struct {
	Model struct {
		Vocab  map[string]int `json:"vocab"`
		Merges []any          `json:"merges"` // each entry is either "A B" or ["A","B"], HF has used both
	} `json:"model"`
	AddedTokens []struct {
		ID      int    `json:"id"`
		Content string `json:"content"`
	} `json:"added_tokens"`
}

// parseTokenizerJSON reads a downloaded tokenizer.json and returns
// (tokens, merges) ready for convert.Params — tokens[i] is the surface form
// of vocabulary id i (added_tokens, e.g. special tokens like <|endoftext|>,
// are merged in by id, since they commonly sit past the base BPE vocab's
// id range), merges are normalized to "A B" strings regardless of the
// source format.
func parseTokenizerJSON(path string) (tokens []string, merges []string, err error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	var tj hfTokenizerJSON
	if err := json.Unmarshal(raw, &tj); err != nil {
		return nil, nil, fmt.Errorf("parse %s: %w", path, err)
	}
	if len(tj.Model.Vocab) == 0 {
		return nil, nil, fmt.Errorf("%s: empty or unrecognized tokenizer model.vocab", path)
	}

	maxID := 0
	for _, id := range tj.Model.Vocab {
		if id > maxID {
			maxID = id
		}
	}
	for _, at := range tj.AddedTokens {
		if at.ID > maxID {
			maxID = at.ID
		}
	}
	tokens = make([]string, maxID+1)
	for tok, id := range tj.Model.Vocab {
		tokens[id] = tok
	}
	for _, at := range tj.AddedTokens {
		tokens[at.ID] = at.Content
	}

	merges = make([]string, 0, len(tj.Model.Merges))
	for _, m := range tj.Model.Merges {
		switch v := m.(type) {
		case string:
			merges = append(merges, v)
		case []any:
			if len(v) == 2 {
				a, aok := v[0].(string)
				b, bok := v[1].(string)
				if aok && bok {
					merges = append(merges, a+" "+b)
				}
			}
		}
	}
	return tokens, merges, nil
}

// fetchTokenizerData tries the unified tokenizer.json format first, falling
// back to the legacy vocab.json + merges.txt + added_tokens.json trio
// (Dream-org/Dream-v0-Instruct-7B's repo — confirmed via its real file
// listing to use this older GPT-2-style layout, not tokenizer.json, which
// 404s there) — both are real, current HF conventions depending on when/how
// a repo's tokenizer was exported.
func fetchTokenizerData(repo, modelDir string) (tokens []string, merges []string, err error) {
	base := "https://huggingface.co/" + repo + "/resolve/main/"
	tokenizerPath := filepath.Join(modelDir, "tokenizer.json")
	if err := downloadFile(base+"tokenizer.json", tokenizerPath); err == nil {
		return parseTokenizerJSON(tokenizerPath)
	}

	vocabPath := filepath.Join(modelDir, "vocab.json")
	mergesPath := filepath.Join(modelDir, "merges.txt")
	if err := downloadFile(base+"vocab.json", vocabPath); err != nil {
		return nil, nil, fmt.Errorf("no tokenizer.json and no vocab.json: %w", err)
	}
	if err := downloadFile(base+"merges.txt", mergesPath); err != nil {
		return nil, nil, fmt.Errorf("vocab.json present but merges.txt missing: %w", err)
	}
	addedPath := filepath.Join(modelDir, "added_tokens.json")
	_ = downloadFile(base+"added_tokens.json", addedPath) // optional; not every repo has one

	return parseLegacyTokenizerFiles(vocabPath, mergesPath, addedPath)
}

// parseLegacyTokenizerFiles reads the pre-tokenizer.json GPT-2-style trio:
// vocab.json ({token: id}), merges.txt (a "#version:..." comment line then
// one "tokA tokB" pair per line — already the exact format
// convert.Params.Merges wants), and an optional added_tokens.json ({token:
// id} for special tokens, which commonly sit past vocab.json's own id
// range — e.g. Dream's <|mask|>=151666 vs its ~151643-token base vocab).
func parseLegacyTokenizerFiles(vocabPath, mergesPath, addedTokensPath string) (tokens []string, merges []string, err error) {
	vocabRaw, err := os.ReadFile(vocabPath)
	if err != nil {
		return nil, nil, err
	}
	var vocab map[string]int
	if err := json.Unmarshal(vocabRaw, &vocab); err != nil {
		return nil, nil, fmt.Errorf("parse %s: %w", vocabPath, err)
	}
	if len(vocab) == 0 {
		return nil, nil, fmt.Errorf("%s: empty vocab", vocabPath)
	}

	added := map[string]int{}
	if raw, err := os.ReadFile(addedTokensPath); err == nil {
		_ = json.Unmarshal(raw, &added) // best-effort; absence or a bad file just means no extra special tokens
	}

	maxID := 0
	for _, id := range vocab {
		if id > maxID {
			maxID = id
		}
	}
	for _, id := range added {
		if id > maxID {
			maxID = id
		}
	}
	tokens = make([]string, maxID+1)
	for tok, id := range vocab {
		tokens[id] = tok
	}
	for tok, id := range added {
		tokens[id] = tok
	}

	mergesRaw, err := os.ReadFile(mergesPath)
	if err != nil {
		return nil, nil, err
	}
	for _, line := range strings.Split(string(mergesRaw), "\n") {
		line = strings.TrimRight(line, "\r")
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		merges = append(merges, line)
	}
	return tokens, merges, nil
}

// downloadSnapshot fetches config.json, and either a single
// model.safetensors or (if sharded) model.safetensors.index.json plus every
// shard it references, from https://huggingface.co/<repo>/resolve/main/ —
// stdlib net/http only, no HF SDK. Files already present with a size
// matching the server's Content-Length are skipped (resume-friendly across
// interrupted pulls).
func downloadSnapshot(repo, destDir string) error {
	base := "https://huggingface.co/" + repo + "/resolve/main/"

	if err := downloadFile(base+"config.json", filepath.Join(destDir, "config.json")); err != nil {
		return err
	}

	indexPath := filepath.Join(destDir, "model.safetensors.index.json")
	if err := downloadFile(base+"model.safetensors.index.json", indexPath); err != nil {
		// No index -> assume a single-file (non-sharded) checkpoint.
		return downloadFile(base+"model.safetensors", filepath.Join(destDir, "model.safetensors"))
	}

	raw, err := os.ReadFile(indexPath)
	if err != nil {
		return err
	}
	shards, err := convert.ShardFilenames(raw)
	if err != nil {
		return err
	}
	for _, shard := range shards {
		if err := downloadFile(base+shard, filepath.Join(destDir, shard)); err != nil {
			return err
		}
	}
	return nil
}

// downloadFile streams url to destPath with a live progress bar, skipping
// the request entirely if a local file of the exact expected size already
// exists.
func downloadFile(url, destPath string) error {
	resp, err := http.Get(url) //nolint:gosec // url is built from a fixed https://huggingface.co/ prefix + a known repo id, not user-controlled input
	if err != nil {
		return fmt.Errorf("GET %s: %w", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: HTTP %d", url, resp.StatusCode)
	}

	if st, err := os.Stat(destPath); err == nil && resp.ContentLength > 0 && st.Size() == resp.ContentLength {
		fmt.Fprintf(os.Stderr, "  %-38s %s\n", filepath.Base(destPath), dim.Render("already present, skipped"))
		return nil
	}

	tmp := destPath + ".part"
	out, err := os.Create(tmp)
	if err != nil {
		return fmt.Errorf("create %s: %w", tmp, err)
	}
	bar := newProgressBar(filepath.Base(destPath), resp.ContentLength)
	if _, err := io.Copy(out, &progressReader{r: resp.Body, bar: bar}); err != nil {
		out.Close()
		os.Remove(tmp)
		return fmt.Errorf("download %s: %w", url, err)
	}
	bar.Finish()
	if err := out.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, destPath)
}

// progressReader feeds byte counts to a progressBar as the body streams.
type progressReader struct {
	r    io.Reader
	bar  *progressBar
	done int64
}

func (p *progressReader) Read(b []byte) (int, error) {
	n, err := p.r.Read(b)
	p.done += int64(n)
	p.bar.Update(p.done)
	return n, err
}
