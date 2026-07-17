package tokenizer

import (
	"reflect"
	"testing"

	"github.com/devichand579/fast-dlms/internal/gguf"
)

// smallVocabFile builds a *gguf.File whose KV map is enough for Load: an
// ASCII 3-letter vocab plus 2 merges, chosen so byte-level encoding of
// printable ASCII is the identity (GPT-2's byte_encoder maps '!'..'~' to
// themselves), making expected outputs easy to hand-verify.
func smallVocabFile() *gguf.File {
	return &gguf.File{
		KV: map[string]any{
			"tokenizer.ggml.tokens": []any{"a", "b", "c", "ab", "abc"},
			"tokenizer.ggml.merges": []any{"a b", "ab c"},
		},
	}
}

func TestEncodeDecodeFullMerge(t *testing.T) {
	tok, err := Load(smallVocabFile())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	ids := tok.Encode("abc")
	want := []int32{4} // "abc"
	if !reflect.DeepEqual(ids, want) {
		t.Errorf("Encode(abc) = %v, want %v", ids, want)
	}

	if got := tok.Decode(ids); got != "abc" {
		t.Errorf("Decode(%v) = %q, want %q", ids, got, "abc")
	}
}

func TestEncodeNoMergeAvailable(t *testing.T) {
	tok, err := Load(smallVocabFile())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	// No (a,c) merge rule exists, so "ac" stays as two separate tokens.
	ids := tok.Encode("ac")
	want := []int32{0, 2} // "a", "c"
	if !reflect.DeepEqual(ids, want) {
		t.Errorf("Encode(ac) = %v, want %v", ids, want)
	}
}

func TestEncodeUnknownFallsBackToUNK(t *testing.T) {
	f := &gguf.File{
		KV: map[string]any{
			"tokenizer.ggml.tokens":           []any{"a", "b"},
			"tokenizer.ggml.unknown_token_id": uint32(1),
		},
	}
	tok, err := Load(f)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	ids := tok.Encode("z")
	if len(ids) != 1 || ids[0] != tok.UNK {
		t.Errorf("Encode(z) = %v, want [%d] (UNK)", ids, tok.UNK)
	}
}

func TestEncodeUnknownDroppedWithoutUNK(t *testing.T) {
	f := &gguf.File{
		KV: map[string]any{
			"tokenizer.ggml.tokens": []any{"a", "b"},
		},
	}
	tok, err := Load(f)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	ids := tok.Encode("z")
	if len(ids) != 0 {
		t.Errorf("Encode(z) with no UNK = %v, want empty", ids)
	}
}

func TestLoadMissingTokensErrors(t *testing.T) {
	f := &gguf.File{KV: map[string]any{}}
	if _, err := Load(f); err == nil {
		t.Error("Load(no tokens) = nil error, want error")
	}
}

func TestByteToUnicodeRoundTrip(t *testing.T) {
	enc, dec := byteToUnicode()
	for b := 0; b < 256; b++ {
		r := enc[b]
		got, ok := dec[r]
		if !ok || got != byte(b) {
			t.Fatalf("byte %d: round trip failed (rune %q -> %v, %v)", b, r, got, ok)
		}
	}
}

func TestPretokenizeWordsAndWhitespace(t *testing.T) {
	got := pretokenize("abc 123!")
	want := []string{"abc", " 123", "!"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("pretokenize() = %v, want %v", got, want)
	}
}
