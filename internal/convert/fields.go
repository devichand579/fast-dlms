package convert

import (
	"fmt"
	"strings"
)

// lladaFieldMap ports tools/goldenref/convert_to_gguf.py's FIELD_MAP
// verbatim — verified 2026-07-14 against modeling_llada.py
// (LLaDALlamaBlock.forward computes down_proj(SiLU(ff_proj(x)) *
// up_proj(x)), confirming FFNGate=ff_proj, FFNUp=up_proj, FFNDown=ff_out).
var lladaFieldMap = map[string]string{
	"attn_norm": "attn_norm",
	"q_proj":    "attn_q",
	"k_proj":    "attn_k",
	"v_proj":    "attn_v",
	"attn_out":  "attn_output",
	"ff_norm":   "ffn_norm",
	"ff_proj":   "ffn_gate",
	"up_proj":   "ffn_up",
	"ff_out":    "ffn_down",
}

// lladaGGUFName ports gguf_name() from convert_to_gguf.py: LLaDA's HF
// tensor names are its own custom "model.transformer.blocks.<n>.<field>"
// convention (GSAI-ML/LLaDA-8B-Instruct's trust_remote_code=True modeling
// class), not a standard llama.cpp-recognized architecture's naming.
func lladaGGUFName(hfName string) (string, error) {
	switch hfName {
	case "model.transformer.wte.weight":
		return "token_embd.weight", nil
	case "model.transformer.ln_f.weight":
		return "output_norm.weight", nil
	case "model.transformer.ff_out.weight":
		return "output.weight", nil
	}
	parts := strings.Split(hfName, ".")
	// "model", "transformer", "blocks", "<n>", "<field>", "weight"
	if len(parts) != 6 || parts[0] != "model" || parts[1] != "transformer" || parts[2] != "blocks" || parts[5] != "weight" {
		return "", fmt.Errorf("convert: llada: unrecognized tensor name %q", hfName)
	}
	n, field := parts[3], parts[4]
	gguf, ok := lladaFieldMap[field]
	if !ok {
		return "", fmt.Errorf("convert: llada: unknown field %q in tensor %q", field, hfName)
	}
	return fmt.Sprintf("blk.%s.%s.weight", n, gguf), nil
}

// dreamFieldMap covers Dream-7B's real HF tensor names, confirmed against
// Dream-org/Dream-v0-Instruct-7B's actual model.safetensors.index.json
// (339 tensors: 3 top-level + 12 per-layer x 28 layers) — standard Qwen2
// naming, much simpler than LLaDA's custom convention. Q/K/V (but not O)
// carry a bias tensor, matching Qwen2-family attention.
var dreamFieldMap = map[string]string{
	"input_layernorm":          "attn_norm",
	"self_attn.q_proj":         "attn_q",
	"self_attn.k_proj":         "attn_k",
	"self_attn.v_proj":         "attn_v",
	"self_attn.o_proj":         "attn_output",
	"post_attention_layernorm": "ffn_norm",
	"mlp.gate_proj":            "ffn_gate",
	"mlp.up_proj":              "ffn_up",
	"mlp.down_proj":            "ffn_down",
}

// dreamGGUFName maps a Dream-7B HF safetensors tensor name to fast-dlms's
// GGUF convention (internal/model/loader.go's "blk.<i>.*" naming, matching
// llama.cpp's Qwen2 tensor layout).
func dreamGGUFName(hfName string) (string, error) {
	switch hfName {
	case "model.embed_tokens.weight":
		return "token_embd.weight", nil
	case "model.norm.weight":
		return "output_norm.weight", nil
	case "lm_head.weight":
		return "output.weight", nil
	}
	const prefix = "model.layers."
	if !strings.HasPrefix(hfName, prefix) {
		return "", fmt.Errorf("convert: dream: unrecognized tensor name %q", hfName)
	}
	rest := hfName[len(prefix):] // "<n>.<field...>.<weight|bias>"
	dot := strings.IndexByte(rest, '.')
	if dot < 0 {
		return "", fmt.Errorf("convert: dream: malformed tensor name %q", hfName)
	}
	n := rest[:dot]
	fieldAndSuffix := rest[dot+1:] // e.g. "self_attn.q_proj.weight" or "input_layernorm.weight"

	lastDot := strings.LastIndexByte(fieldAndSuffix, '.')
	if lastDot < 0 {
		return "", fmt.Errorf("convert: dream: malformed tensor name %q", hfName)
	}
	field, suffix := fieldAndSuffix[:lastDot], fieldAndSuffix[lastDot+1:]
	if suffix != "weight" && suffix != "bias" {
		return "", fmt.Errorf("convert: dream: unexpected tensor suffix %q in %q", suffix, hfName)
	}

	gguf, ok := dreamFieldMap[field]
	if !ok {
		return "", fmt.Errorf("convert: dream: unknown field %q in tensor %q", field, hfName)
	}
	return fmt.Sprintf("blk.%s.%s.%s", n, gguf, suffix), nil
}
