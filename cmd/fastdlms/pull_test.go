package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/devichand579/fast-dlms/internal/tokenizer"
)

// TestParseTokenizerJSONRealLLaDA validates parseTokenizerJSON against
// LLaDA's actual downloaded tokenizer.json (real-world format quirks —
// added_tokens, merge encoding — don't show up in synthetic fixtures).
// Skipped if the file hasn't been fetched.
func TestParseTokenizerJSONRealLLaDA(t *testing.T) {
	const path = "../../testdata/tokenizers/llada-tokenizer.json"
	if _, err := os.Stat(path); err != nil {
		t.Skipf("real tokenizer.json not present at %s: %v", path, err)
	}

	tokens, merges, err := parseTokenizerJSON(path)
	if err != nil {
		t.Fatalf("parseTokenizerJSON: %v", err)
	}
	t.Logf("parsed %d tokens, %d merges", len(tokens), len(merges))

	if len(tokens) < 100000 {
		t.Errorf("len(tokens) = %d, want >= 100000 (LLaDA's real vocab_size is 126464)", len(tokens))
	}
	if len(merges) == 0 {
		t.Error("expected non-zero merges for a BPE tokenizer")
	}
	empty := 0
	for _, tok := range tokens {
		if tok == "" {
			empty++
		}
	}
	if empty > 0 {
		t.Errorf("%d/%d token slots are empty — vocab has gaps (unexpected ids or a parsing bug)", empty, len(tokens))
	}

	// Build a real Tokenizer directly from the parsed data (bypassing the
	// GGUF round trip, already covered by
	// internal/convert.TestToF32GGUFEmbedsTokenizerData) and sanity-check
	// Encode/Decode round-trips real English text.
	tok := tokenizer.FromTokensAndMerges(tokens, merges)
	text := "The capital of France is Paris."
	ids := tok.Encode(text)
	if len(ids) == 0 {
		t.Fatal("Encode produced zero tokens for real text")
	}
	got := tok.Decode(ids)
	if got != text {
		t.Errorf("round-trip Decode(Encode(text)) = %q, want %q", got, text)
	}
	t.Logf("%q -> %d ids -> %q", text, len(ids), got)
}

// TestParseLegacyTokenizerFiles validates the vocab.json + merges.txt +
// added_tokens.json fallback (Dream-org/Dream-v0-Instruct-7B's repo uses
// exactly this older GPT-2-style layout instead of a unified tokenizer.json
// — confirmed via its real file listing) against a hand-built fixture
// matching the real format byte-for-byte: vocab.json is {token: id},
// merges.txt starts with a "#version: ..." comment line then one "A B" pair
// per line, added_tokens.json holds special tokens whose ids commonly sit
// past the base vocab's range (e.g. Dream's real <|mask|>=151666 vs a much
// smaller base vocab) — this fixture reproduces that same id-gap shape.
func TestParseLegacyTokenizerFiles(t *testing.T) {
	dir := t.TempDir()
	vocabPath := filepath.Join(dir, "vocab.json")
	mergesPath := filepath.Join(dir, "merges.txt")
	addedPath := filepath.Join(dir, "added_tokens.json")

	mustWrite(t, vocabPath, `{"a":0,"b":1,"ab":2,"c":3}`)
	mustWrite(t, mergesPath, "#version: 0.2\na b\n")
	mustWrite(t, addedPath, `{"<|endoftext|>":10,"<|mask|>":11}`)

	tokens, merges, err := parseLegacyTokenizerFiles(vocabPath, mergesPath, addedPath)
	if err != nil {
		t.Fatalf("parseLegacyTokenizerFiles: %v", err)
	}
	if len(tokens) != 12 { // maxID (11, from added_tokens) + 1
		t.Fatalf("len(tokens) = %d, want 12", len(tokens))
	}
	wantTokens := map[int]string{0: "a", 1: "b", 2: "ab", 3: "c", 10: "<|endoftext|>", 11: "<|mask|>"}
	for id, want := range wantTokens {
		if tokens[id] != want {
			t.Errorf("tokens[%d] = %q, want %q", id, tokens[id], want)
		}
	}
	if len(merges) != 1 || merges[0] != "a b" {
		t.Errorf("merges = %v, want [\"a b\"] (comment line must be skipped)", merges)
	}

	tok := tokenizer.FromTokensAndMerges(tokens, merges)
	ids := tok.Encode("ab")
	if len(ids) != 1 || ids[0] != 2 {
		t.Errorf("Encode(ab) = %v, want [2] (merged via the parsed merge rule)", ids)
	}
}

func TestParseLegacyTokenizerFilesMissingAddedTokensIsOptional(t *testing.T) {
	dir := t.TempDir()
	vocabPath := filepath.Join(dir, "vocab.json")
	mergesPath := filepath.Join(dir, "merges.txt")
	mustWrite(t, vocabPath, `{"x":0,"y":1}`)
	mustWrite(t, mergesPath, "#version: 0.2\nx y\n")

	tokens, merges, err := parseLegacyTokenizerFiles(vocabPath, mergesPath, filepath.Join(dir, "nonexistent.json"))
	if err != nil {
		t.Fatalf("parseLegacyTokenizerFiles (no added_tokens.json): %v", err)
	}
	if len(tokens) != 2 || tokens[0] != "x" || tokens[1] != "y" {
		t.Errorf("tokens = %v, want [x y]", tokens)
	}
	if len(merges) != 1 || merges[0] != "x y" {
		t.Errorf("merges = %v, want [\"x y\"]", merges)
	}
}

// TestParseLegacyTokenizerFilesRealDream validates parseLegacyTokenizerFiles
// against Dream-org/Dream-v0-Instruct-7B's actual downloaded vocab.json/
// merges.txt/added_tokens.json — the real-world case the synthetic fixture
// tests above are modeled on. Skipped if the files haven't been fetched.
func TestParseLegacyTokenizerFilesRealDream(t *testing.T) {
	dir := "../../testdata/tokenizers/dream"
	vocabPath := filepath.Join(dir, "vocab.json")
	mergesPath := filepath.Join(dir, "merges.txt")
	addedPath := filepath.Join(dir, "added_tokens.json")
	if _, err := os.Stat(vocabPath); err != nil {
		t.Skipf("real Dream tokenizer files not present at %s: %v", dir, err)
	}

	tokens, merges, err := parseLegacyTokenizerFiles(vocabPath, mergesPath, addedPath)
	if err != nil {
		t.Fatalf("parseLegacyTokenizerFiles: %v", err)
	}
	t.Logf("parsed %d tokens, %d merges", len(tokens), len(merges))

	// Confirmed facts from earlier research: Dream's real mask_token_id is
	// 151666 and eos_token_id is 151643 (generation_config.json) — both are
	// added_tokens entries past the base BPE vocab's range, so finding them
	// at the right ids proves added_tokens.json merged in correctly.
	if len(tokens) <= 151666 {
		t.Fatalf("len(tokens) = %d, want > 151666 (Dream's real <|mask|> id)", len(tokens))
	}
	if tokens[151666] != "<|mask|>" {
		t.Errorf("tokens[151666] = %q, want \"<|mask|>\"", tokens[151666])
	}
	if tokens[151643] != "<|endoftext|>" {
		t.Errorf("tokens[151643] = %q, want \"<|endoftext|>\"", tokens[151643])
	}
	if len(merges) == 0 {
		t.Error("expected non-zero merges for a BPE tokenizer")
	}

	tok := tokenizer.FromTokensAndMerges(tokens, merges)
	text := "The capital of France is Paris."
	ids := tok.Encode(text)
	if len(ids) == 0 {
		t.Fatal("Encode produced zero tokens for real text")
	}
	got := tok.Decode(ids)
	if got != text {
		t.Errorf("round-trip Decode(Encode(text)) = %q, want %q", got, text)
	}
	t.Logf("%q -> %d ids -> %q", text, len(ids), got)
}

func mustWrite(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("WriteFile(%s): %v", path, err)
	}
}
