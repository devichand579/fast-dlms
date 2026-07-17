// Package tokenizer implements a byte-level BPE tokenizer (GPT-2/tiktoken
// style, as used by Qwen2.5/Dream) loaded from a GGUF file's
// tokenizer.ggml.* metadata.
//
// The pretokenizer below approximates GPT-2's splitting regex
// (`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`)
// using a hand-rolled scanner, since Go's RE2 engine doesn't support the
// negative lookahead the original pattern relies on for trailing whitespace.
// This is a close approximation, not a verified-byte-identical port — treat
// its exact behavior on whitespace-heavy edge cases as unverified until
// checked against the real HF tokenizer during Phase 1 golden-reference
// validation (see docs/architecture.md).
package tokenizer

import (
	"fmt"
	"strings"
	"unicode"

	"github.com/devichand579/fast-dlms/internal/gguf"
)

// Tokenizer holds a loaded byte-level BPE vocabulary and merge table.
type Tokenizer struct {
	tokenToID map[string]int32
	idToToken []string
	merges    map[[2]string]int // value = rank; lower rank merges first
	byteEnc   [256]rune
	byteDec   map[rune]byte

	BOS, EOS, UNK, PAD int32 // -1 if not present in the source GGUF
}

// FromTokensAndMerges builds a Tokenizer directly from an id-ordered
// vocabulary (tokens[i] is id i's surface form, byte-level unicode encoded
// per byteToUnicode) and "tokA tokB"-formatted merge rules, ranked by
// position — the shared core Load uses after reading the same data out of
// a GGUF's tokenizer.ggml.* arrays. Special-token ids (BOS/EOS/UNK/PAD)
// default to -1 (not present); callers that need them can set the returned
// Tokenizer's fields directly.
func FromTokensAndMerges(tokens []string, mergeRules []string) *Tokenizer {
	idToToken := make([]string, len(tokens))
	tokenToID := make(map[string]int32, len(tokens))
	for i, s := range tokens {
		idToToken[i] = s
		tokenToID[s] = int32(i)
	}

	merges := make(map[[2]string]int)
	for rank, s := range mergeRules {
		parts := strings.SplitN(s, " ", 2)
		if len(parts) != 2 {
			continue
		}
		merges[[2]string{parts[0], parts[1]}] = rank
	}

	enc, dec := byteToUnicode()
	return &Tokenizer{
		tokenToID: tokenToID,
		idToToken: idToToken,
		merges:    merges,
		byteEnc:   enc,
		byteDec:   dec,
		BOS:       -1, EOS: -1, UNK: -1, PAD: -1,
	}
}

// Load reads tokenizer.ggml.tokens/merges/*_token_id from f and builds a
// Tokenizer. tokens and merges are required; special-token ids are optional.
func Load(f *gguf.File) (*Tokenizer, error) {
	arr, ok := f.Array("tokenizer.ggml.tokens")
	if !ok {
		return nil, fmt.Errorf("tokenizer: missing tokenizer.ggml.tokens")
	}
	tokens := make([]string, len(arr))
	for i, v := range arr {
		s, ok := v.(string)
		if !ok {
			return nil, fmt.Errorf("tokenizer: tokens[%d] is not a string", i)
		}
		tokens[i] = s
	}

	var mergeRules []string
	if marr, ok := f.Array("tokenizer.ggml.merges"); ok {
		mergeRules = make([]string, 0, len(marr))
		for _, v := range marr {
			if s, ok := v.(string); ok {
				mergeRules = append(mergeRules, s)
			}
		}
	}

	t := FromTokensAndMerges(tokens, mergeRules)
	if v, ok := f.Uint64("tokenizer.ggml.bos_token_id"); ok {
		t.BOS = int32(v)
	}
	if v, ok := f.Uint64("tokenizer.ggml.eos_token_id"); ok {
		t.EOS = int32(v)
	}
	if v, ok := f.Uint64("tokenizer.ggml.unknown_token_id"); ok {
		t.UNK = int32(v)
	}
	if v, ok := f.Uint64("tokenizer.ggml.padding_token_id"); ok {
		t.PAD = int32(v)
	}
	return t, nil
}

// TokenID looks up a token's id by its exact vocabulary surface-form
// string — for special/control tokens (e.g. "<|im_start|>") that must be
// emitted as a single atomic id, not run through Encode's general BPE
// splitting (which would mangle a multi-character control sequence into
// meaningless byte-level pieces instead of recognizing it as one token).
func (t *Tokenizer) TokenID(s string) (int32, bool) {
	id, ok := t.tokenToID[s]
	return id, ok
}

// Encode tokenizes text into vocabulary ids. Bytes/words that can't be
// resolved to a vocabulary entry are dropped unless UNK is set, in which
// case UNK is emitted in their place.
func (t *Tokenizer) Encode(text string) []int32 {
	var ids []int32
	for _, word := range pretokenize(text) {
		for _, sym := range t.bpeWord(word) {
			if id, ok := t.tokenToID[sym]; ok {
				ids = append(ids, id)
			} else if t.UNK >= 0 {
				ids = append(ids, t.UNK)
			}
		}
	}
	return ids
}

// Decode maps ids back to text via the byte-level surface-form vocabulary.
// Out-of-range ids are skipped.
func (t *Tokenizer) Decode(ids []int32) string {
	var sb strings.Builder
	for _, id := range ids {
		if id < 0 || int(id) >= len(t.idToToken) {
			continue
		}
		for _, r := range t.idToToken[id] {
			if by, ok := t.byteDec[r]; ok {
				sb.WriteByte(by)
			} else {
				sb.WriteRune(r)
			}
		}
	}
	return sb.String()
}

// bpeWord runs the standard BPE merge loop on a single pretokenized word:
// repeatedly merge the lowest-rank adjacent symbol pair until no known merge
// applies. word is first mapped byte-by-byte through the byte-level unicode
// table, matching how the source vocabulary's token strings were built.
func (t *Tokenizer) bpeWord(word string) []string {
	b := []byte(word)
	symbols := make([]string, len(b))
	for i, by := range b {
		symbols[i] = string(t.byteEnc[by])
	}
	if len(symbols) <= 1 {
		return symbols
	}

	for {
		bestRank := -1
		bestIdx := -1
		for i := 0; i < len(symbols)-1; i++ {
			if rank, ok := t.merges[[2]string{symbols[i], symbols[i+1]}]; ok {
				if bestRank == -1 || rank < bestRank {
					bestRank = rank
					bestIdx = i
				}
			}
		}
		if bestIdx == -1 {
			break
		}
		merged := symbols[bestIdx] + symbols[bestIdx+1]
		symbols = append(symbols[:bestIdx], append([]string{merged}, symbols[bestIdx+2:]...)...)
	}
	return symbols
}

var contractions = []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}

// pretokenize splits text into words: contractions, an optional leading
// space plus a run of letters/digits/other-symbols, or a whitespace run.
func pretokenize(s string) []string {
	runes := []rune(s)
	n := len(runes)
	var out []string

	for i := 0; i < n; {
		matched := false
		for _, c := range contractions {
			cr := []rune(c)
			if i+len(cr) <= n && string(runes[i:i+len(cr)]) == c {
				out = append(out, c)
				i += len(cr)
				matched = true
				break
			}
		}
		if matched {
			continue
		}

		start := i
		hasLeadingSpace := false
		if runes[i] == ' ' {
			hasLeadingSpace = true
			i++
			if i >= n {
				out = append(out, string(runes[start:i]))
				break
			}
		}

		switch {
		case unicode.IsLetter(runes[i]):
			for i < n && unicode.IsLetter(runes[i]) {
				i++
			}
		case unicode.IsDigit(runes[i]):
			for i < n && unicode.IsDigit(runes[i]) {
				i++
			}
		case unicode.IsSpace(runes[i]):
			if hasLeadingSpace {
				i = start
			}
			for i < n && unicode.IsSpace(runes[i]) {
				i++
			}
		default:
			for i < n && !unicode.IsLetter(runes[i]) && !unicode.IsDigit(runes[i]) && !unicode.IsSpace(runes[i]) {
				i++
			}
		}
		out = append(out, string(runes[start:i]))
	}
	return out
}

// byteToUnicode returns GPT-2's byte<->unicode rune mapping: every byte
// value 0-255 is mapped to a distinct printable rune, so byte-level BPE
// vocabularies can represent any input (including whitespace and control
// bytes) as mergeable token characters.
func byteToUnicode() (encode [256]rune, decode map[rune]byte) {
	var bs []int
	ranges := [][2]int{{'!', '~'}, {0xA1, 0xAC}, {0xAE, 0xFF}}
	for _, r := range ranges {
		for b := r[0]; b <= r[1]; b++ {
			bs = append(bs, b)
		}
	}
	inBS := make(map[int]bool, len(bs))
	for _, b := range bs {
		inBS[b] = true
	}
	cs := append([]int{}, bs...)
	n := 0
	for b := 0; b < 256; b++ {
		if !inBS[b] {
			bs = append(bs, b)
			cs = append(cs, 256+n)
			n++
		}
	}
	decode = make(map[rune]byte, 256)
	for i, b := range bs {
		r := rune(cs[i])
		encode[b] = r
		decode[r] = byte(b)
	}
	return encode, decode
}
