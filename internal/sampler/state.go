// Package sampler implements the diffusion denoising loop on top of
// internal/model's transformer forward pass: block scheduling
// (scheduler.go), remasking strategies (remask.go), and orchestration
// (loop.go). See docs/architecture.md Phase 2.
package sampler

// SequenceState tracks one generation's token ids and which positions are
// still [MASK].
type SequenceState struct {
	TokenIDs []int
	Masked   []bool
}

// Commit is one position being unmasked (committed to a concrete token)
// during a denoising step.
type Commit struct {
	Pos     int
	TokenID int
}
