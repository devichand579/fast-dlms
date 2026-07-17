// Package registry holds the static per-model-family data cmd/fastdlms
// needs (values that aren't derivable from a GGUF's own metadata — mirrors
// what cmd/bench currently hardcodes as llaDAEOSID/llaDAMaskID) plus a
// local manifest tracking which models have actually been pulled.
package registry

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/devichand579/fast-dlms/internal/model"
)

// Family is one supported model family's fixed configuration.
type Family struct {
	Name        string
	Aliases     []string
	Arch        model.Arch
	KeyPrefix   string // GGUF metadata key prefix, see model.KeyPrefix
	HFRepo      string // source HF safetensors repo id
	EOSID       int    // -1 disables the EOS early-stop harness
	MaskTokenID int
	// BlockLength is copied into sampler.Options.BlockLength: 0 selects
	// FullSequenceScheduler (Dream's non-block diffusion), >0 selects
	// BlockScheduler with that block size (LLaDA's semi-autoregressive
	// schedule).
	BlockLength int
	// ChatTemplate wraps a raw user prompt in this family's real
	// instruct-chat framing before encoding — feeding an instruct-tuned
	// model raw, un-templated text measurably degrades output quality
	// (repetition, premature EOS collapse; see docs/architecture.md's
	// Phase 7 completion notes).
	ChatTemplate ChatTemplate

	// DefaultSteps/EBGamma/EBFlush are this family's validated EB sampler
	// defaults (docs/architecture.md's Phase 7/Item 7/Item 8 tuning
	// history) — NOT interchangeable between families. LLaDA's block-wise
	// schedule builds context incrementally block by block, so a moderate
	// gamma converges well; Dream's full-sequence schedule resolves every
	// position at once with no prior-block context, so a lower gamma just
	// wastes steps without gaining confidence — a higher gamma (more
	// tokens committed per step) measured ~22% faster convergence at equal
	// or better quality, and needs roughly double LLaDA's step budget to
	// reach comparable coherence in the first place.
	DefaultSteps int
	EBGamma      float64
	EBFlush      float64
	// StopIDs are token ids that terminate the visible answer when a chat
	// CLI displays output — the EOS id plus the family's end-of-turn
	// marker from its chat template (LLaDA: <|eot_id|>=126348, Dream:
	// <|im_end|>=151645; both confirmed from the real tokenizer files).
	// The EOS early-stop harness still keys on EOSID alone.
	StopIDs []int
	// EBDynamic enables the dynamic gamma schedule (see
	// sampler.EntropyBounded.DynamicGamma) by default for this family.
	// LLaDA: on — measured ~5% fewer NFE with equal-or-better quality on
	// every benchmark prompt. Dream: OFF — mixed result: math halved
	// (6->3 steps) and sky improved, but code_prime regressed to subtly
	// WRONG code (`int(n**0)` instead of `int(n**0.5)` — the worst kind
	// of failure, silently incorrect), so the small NFE win doesn't
	// justify the default; still available explicitly via `run -dynamic`.
	EBDynamic bool
}

// Families is every model family cmd/fastdlms knows how to pull and run.
var Families = map[string]Family{
	"llada": {
		Name: "llada", Aliases: []string{"llada-8b"},
		Arch: model.ArchLLaDA, KeyPrefix: "llama",
		HFRepo:       "GSAI-ML/LLaDA-8B-Instruct",
		EOSID:        126081,
		MaskTokenID:  126336,
		BlockLength:  32,
		ChatTemplate: lladaChatTemplate,
		DefaultSteps: 16,
		EBGamma:      0.5,
		EBFlush:      1.5,
		EBDynamic:    true,
		StopIDs:      []int{126081, 126348},
	},
	"dream": {
		Name: "dream", Aliases: []string{"dream-7b"},
		Arch: model.ArchDream, KeyPrefix: "qwen2",
		HFRepo: "Dream-org/Dream-v0-Instruct-7B",
		// Confirmed via Dream-org/Dream-v0-Instruct-7B's real
		// generation_config.json ("eos_token_id": 151643), not a guess.
		EOSID:       151643,
		MaskTokenID: 151666,
		// Block-wise generation, NOT Dream's reference full-sequence
		// default: measured 2.15x faster (8.00 vs 3.72 tok/s avg on the
		// 8-prompt suite) with equal-or-better quality on every prompt —
		// fewer masked positions per pass give sharper distributions, so
		// EB converges in far fewer NFE (capital: 3 steps vs 14). Nothing
		// about Dream requires full-sequence; that's just its reference
		// sampler's default. block=16 was tried and is worse (poem
		// regressed); gamma=0.5 rechecked in this regime and 0.7 still
		// wins. See docs/architecture.md's item 9.
		BlockLength:  32,
		ChatTemplate: dreamChatTemplate,
		DefaultSteps: 16,
		EBGamma:      0.7,
		EBFlush:      1.5,
		EBDynamic:    false,
		StopIDs:      []int{151643, 151645},
	},
}

// Resolve looks up a Family by its canonical name or any alias
// (case-insensitive).
func Resolve(name string) (Family, bool) {
	name = strings.ToLower(name)
	if f, ok := Families[name]; ok {
		return f, true
	}
	for _, f := range Families {
		for _, alias := range f.Aliases {
			if strings.ToLower(alias) == name {
				return f, true
			}
		}
	}
	return Family{}, false
}

// Entry is one pulled model's local record.
type Entry struct {
	Family    string    `json:"family"`
	GGUFPath  string    `json:"gguf_path"`
	QuantType string    `json:"quant_type"`
	SizeBytes int64     `json:"size_bytes"`
	PulledAt  time.Time `json:"pulled_at"`
}

// Manifest is the local record of every model actually pulled.
type Manifest struct {
	Entries map[string]Entry `json:"entries"`
	path    string           // where Save writes; set by LoadManifest
}

// DefaultDir returns the default local model directory, ~/.fastdlms/models
// (ollama-parallel convention) — kept separate from testdata/models/, whose
// filenames are already hardcoded into existing tests/benchmarks as dev
// fixtures.
func DefaultDir() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("registry: resolve home directory: %w", err)
	}
	return filepath.Join(home, ".fastdlms", "models"), nil
}

// LoadManifest reads dir/manifest.json, returning an empty Manifest (not an
// error) if it doesn't exist yet.
func LoadManifest(dir string) (*Manifest, error) {
	path := filepath.Join(dir, "manifest.json")
	m := &Manifest{Entries: make(map[string]Entry), path: path}

	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return m, nil
		}
		return nil, fmt.Errorf("registry: read %s: %w", path, err)
	}
	if err := json.Unmarshal(raw, m); err != nil {
		return nil, fmt.Errorf("registry: parse %s: %w", path, err)
	}
	m.path = path // json.Unmarshal doesn't touch unexported fields, but be explicit
	if m.Entries == nil {
		m.Entries = make(map[string]Entry)
	}
	return m, nil
}

// Save writes the manifest back to the path it was loaded from, creating
// the containing directory if needed.
func (m *Manifest) Save() error {
	if m.path == "" {
		return fmt.Errorf("registry: Manifest.Save: not loaded via LoadManifest, no path set")
	}
	if err := os.MkdirAll(filepath.Dir(m.path), 0o755); err != nil {
		return fmt.Errorf("registry: mkdir %s: %w", filepath.Dir(m.path), err)
	}
	raw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return fmt.Errorf("registry: marshal manifest: %w", err)
	}
	if err := os.WriteFile(m.path, raw, 0o644); err != nil {
		return fmt.Errorf("registry: write %s: %w", m.path, err)
	}
	return nil
}
