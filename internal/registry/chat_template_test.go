package registry

import (
	"testing"

	"github.com/devichand579/fast-dlms/internal/tokenizer"
)

func TestFormatPromptEmitsSpecialTokensAtomically(t *testing.T) {
	// A tiny vocab covering the pieces dreamChatTemplate needs, plus plain
	// text "hi" as two ASCII bytes (identity-mapped by byteToUnicode, so
	// each byte is its own vocab entry).
	tokens := []string{
		"<|im_start|>", "<|im_end|>", "s", "y", "t", "e", "m", "\n",
		"Y", "o", "u", " ", "a", "r", "h", "l", "p", "f", "u", ".",
		"h", "i",
	}
	tok := tokenizer.FromTokensAndMerges(tokens, nil)

	ids, err := FormatPrompt(tok, dreamChatTemplate, "hi")
	if err != nil {
		t.Fatalf("FormatPrompt: %v", err)
	}
	if len(ids) == 0 {
		t.Fatal("FormatPrompt produced zero ids")
	}

	imStart, _ := tok.TokenID("<|im_start|>")
	imEnd, _ := tok.TokenID("<|im_end|>")

	// The template must open with <|im_start|> (system turn) and its
	// suffix must end with <|im_start|> (assistant-role-open, priming
	// generation) — not preceded by <|im_end|> as the very last token,
	// which would mean the template forgot to prime the assistant turn.
	if ids[0] != int(imStart) {
		t.Errorf("ids[0] = %d, want <|im_start|> (%d)", ids[0], imStart)
	}
	if ids[len(ids)-1] == int(imEnd) {
		t.Error("prompt ends with <|im_end|>, want it to end with the assistant-role-open priming generation")
	}

	// <|im_start|>/<|im_end|> must each appear as exactly one id, not be
	// split into byte-level BPE pieces (proves the "special" segment path
	// is taken, not Encode's general path).
	count := func(id int) int {
		n := 0
		for _, v := range ids {
			if v == id {
				n++
			}
		}
		return n
	}
	if count(int(imStart)) != 3 { // system-open, user-open, assistant-open
		t.Errorf("<|im_start|> appears %d times, want 3", count(int(imStart)))
	}
	if count(int(imEnd)) != 2 { // system-close, user-close
		t.Errorf("<|im_end|> appears %d times, want 2", count(int(imEnd)))
	}
}

func TestFormatPromptErrorsOnMissingSpecialToken(t *testing.T) {
	tok := tokenizer.FromTokensAndMerges([]string{"a"}, nil) // no <|im_start|> etc.
	if _, err := FormatPrompt(tok, dreamChatTemplate, "a"); err == nil {
		t.Error("expected error for a tokenizer missing the template's special tokens")
	}
}

func TestFormatPromptLLaDANoDefaultSystemTurn(t *testing.T) {
	tokens := []string{"<|startoftext|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "u", "s", "e", "r", "a", "n", "t", "\n"}
	tok := tokenizer.FromTokensAndMerges(tokens, nil)

	ids, err := FormatPrompt(tok, lladaChatTemplate, "a")
	if err != nil {
		t.Fatalf("FormatPrompt: %v", err)
	}
	bos, _ := tok.TokenID("<|startoftext|>")
	if ids[0] != int(bos) {
		t.Errorf("ids[0] = %d, want BOS (%d)", ids[0], bos)
	}
	startHeader, _ := tok.TokenID("<|start_header_id|>")
	count := 0
	for _, v := range ids {
		if v == int(startHeader) {
			count++
		}
	}
	if count != 2 { // user-turn header, assistant-turn header -- no system turn
		t.Errorf("<|start_header_id|> appears %d times, want 2 (no default system turn for LLaDA)", count)
	}
}
