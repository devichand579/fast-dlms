package sampler

// shiftedGatherRows returns which raw transformer-output rows must be
// fetched via model.ForwardRows to derive a prediction for every position
// in maskedRows, plus a raw-row -> compact-index map into the tensor
// ForwardRows returns (compact over gatherRows, in order).
//
// shift=false (LLaDA): identity passthrough — gatherRows is exactly
// maskedRows (already distinct, from maskedPositions), and rawIndex[pos]
// equals pos's position within maskedRows. This is byte-for-byte today's
// pre-shift behavior.
//
// shift=true (Dream-7B): Dream's reference `_sample` loop
// (generation_utils.py) does
// `logits = torch.cat([logits[:,:1], logits[:,:-1]], dim=1)` before
// sampling — position i's usable prediction (for i>=1) is the model's raw
// output at row i-1; row 0 is self-referential (there is no row -1). So the
// raw row needed for masked position i is max(0, i-1); this is deduped,
// since adjacent masked positions can share a raw row (e.g. masked
// positions 0 and 1 both need raw row 0).
func shiftedGatherRows(maskedRows []int, shift bool) (gatherRows []int, rawIndex map[int]int) {
	rawIndex = make(map[int]int, len(maskedRows))
	gatherRows = make([]int, 0, len(maskedRows))
	for _, pos := range maskedRows {
		r := pos
		if shift {
			r = pos - 1
			if r < 0 {
				r = 0
			}
		}
		if _, seen := rawIndex[r]; !seen {
			rawIndex[r] = len(gatherRows)
			gatherRows = append(gatherRows, r)
		}
	}
	return gatherRows, rawIndex
}

// predictionRow maps a masked position to the raw transformer-output row
// that carries its usable prediction, per shiftedGatherRows' doc comment.
func predictionRow(pos int, shift bool) int {
	if !shift {
		return pos
	}
	if pos == 0 {
		return 0
	}
	return pos - 1
}
