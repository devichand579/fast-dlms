package registry

import (
	"fmt"

	"github.com/devichand579/fast-dlms/internal/tokenizer"
)

// promptSegment is one piece of a chat-template-formatted prompt: either a
// literal special/control token (looked up as a single atomic id — BPE
// would otherwise mangle a multi-character control sequence like
// "<|im_start|>" into meaningless byte-level pieces) or plain text
// (BPE-encoded normally).
type promptSegment struct {
	special string // non-empty: look up this exact vocab string as one token id
	text    string // used when special == "": run through the model's BPE
}

// ChatTemplate holds the segments needed to wrap a single user turn into
// the exact prompt format a model's real chat template produces — Prefix
// wraps BEFORE the user's text (BOS, default system turn, user-role-open),
// Suffix wraps AFTER it (user-role-close, assistant-role-open, priming
// generation). Confirmed against each repo's actual
// tokenizer_config.json's chat_template, not guessed: feeding raw,
// un-instructed text to an instruct-tuned model measurably degrades output
// quality (see docs/architecture.md's Phase 7 completion notes) — these
// models expect their real role-turn framing.
type ChatTemplate struct {
	Prefix []promptSegment
	Suffix []promptSegment
}

// lladaChatTemplate mirrors GSAI-ML/LLaDA-8B-Instruct's real chat_template
// (Llama3-style header format): BOS, then a single user turn, then an
// assistant-role-open to prime generation. No default system turn — the
// real template only inserts one if the caller explicitly supplies a
// system message, which this CLI's single-turn `run` doesn't.
var lladaChatTemplate = ChatTemplate{
	Prefix: []promptSegment{
		{special: "<|startoftext|>"},
		{special: "<|start_header_id|>"}, {text: "user"}, {special: "<|end_header_id|>"}, {text: "\n\n"},
	},
	Suffix: []promptSegment{
		{special: "<|eot_id|>"},
		{special: "<|start_header_id|>"}, {text: "assistant"}, {special: "<|end_header_id|>"}, {text: "\n\n"},
	},
}

// dreamChatTemplate mirrors Dream-org/Dream-v0-Instruct-7B's real
// chat_template (standard ChatML): a default "You are a helpful assistant."
// system turn (the template always inserts one if the caller doesn't
// supply their own), then the user turn, then an assistant-role-open. No
// BOS — Dream's template never references bos_token.
var dreamChatTemplate = ChatTemplate{
	Prefix: []promptSegment{
		{special: "<|im_start|>"}, {text: "system\n"}, {text: "You are a helpful assistant."}, {special: "<|im_end|>"}, {text: "\n"},
		{special: "<|im_start|>"}, {text: "user\n"},
	},
	Suffix: []promptSegment{
		{special: "<|im_end|>"}, {text: "\n"},
		{special: "<|im_start|>"}, {text: "assistant\n"},
	},
}

// FormatPrompt wraps userContent in tmpl's real instruct-chat framing and
// encodes the whole thing to token ids — the single-turn equivalent of
// tokenizer.apply_chat_template(add_generation_prompt=True).
func FormatPrompt(tok *tokenizer.Tokenizer, tmpl ChatTemplate, userContent string) ([]int, error) {
	var ids []int32
	emit := func(segs []promptSegment) error {
		for _, seg := range segs {
			if seg.special != "" {
				id, ok := tok.TokenID(seg.special)
				if !ok {
					return fmt.Errorf("registry: chat template special token %q not in tokenizer vocab", seg.special)
				}
				ids = append(ids, id)
				continue
			}
			ids = append(ids, tok.Encode(seg.text)...)
		}
		return nil
	}
	if err := emit(tmpl.Prefix); err != nil {
		return nil, err
	}
	ids = append(ids, tok.Encode(userContent)...)
	if err := emit(tmpl.Suffix); err != nil {
		return nil, err
	}

	out := make([]int, len(ids))
	for i, v := range ids {
		out[i] = int(v)
	}
	return out, nil
}
