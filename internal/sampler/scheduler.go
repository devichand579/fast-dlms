package sampler

// Scheduler decides which block of positions to actively denoise next.
type Scheduler interface {
	// NextBlock returns the half-open position range [start, end) to
	// actively denoise next, and done=true once every block has been
	// handed out. Positions outside the active range that are still masked
	// remain masked (and visible as context to bidirectional attention —
	// see docs/architecture.md's confirmed LLaDA masking behavior) until
	// their own block comes up.
	NextBlock(state *SequenceState) (start, end int, done bool)
}

// BlockScheduler implements LLaDA's semi-autoregressive block schedule:
// the generation region is divided into fixed-size blocks, processed
// strictly left to right.
type BlockScheduler struct {
	genStart    int
	genLen      int
	blockLength int
	nextBlock   int
}

// NewBlockScheduler builds a scheduler over the generation region
// [genStart, genStart+genLen), split into blockLength-sized blocks (the
// last block may be shorter).
func NewBlockScheduler(genStart, genLen, blockLength int) *BlockScheduler {
	return &BlockScheduler{genStart: genStart, genLen: genLen, blockLength: blockLength}
}

func (s *BlockScheduler) NextBlock(_ *SequenceState) (int, int, bool) {
	numBlocks := (s.genLen + s.blockLength - 1) / s.blockLength
	if s.nextBlock >= numBlocks {
		return 0, 0, true
	}
	start := s.genStart + s.nextBlock*s.blockLength
	end := start + s.blockLength
	if last := s.genStart + s.genLen; end > last {
		end = last
	}
	s.nextBlock++
	return start, end, false
}

// FullSequenceScheduler treats the entire generation region as a single
// block — Dream (docs/architecture.md Phase 7) has no block structure, so
// scheduling is purely timestep-driven over the whole region at once.
type FullSequenceScheduler struct {
	genStart int
	genLen   int
	done     bool
}

// NewFullSequenceScheduler builds a single-block scheduler over
// [genStart, genStart+genLen).
func NewFullSequenceScheduler(genStart, genLen int) *FullSequenceScheduler {
	return &FullSequenceScheduler{genStart: genStart, genLen: genLen}
}

func (s *FullSequenceScheduler) NextBlock(_ *SequenceState) (int, int, bool) {
	if s.done {
		return 0, 0, true
	}
	s.done = true
	return s.genStart, s.genStart + s.genLen, false
}
