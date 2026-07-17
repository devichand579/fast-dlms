package sampler

import "testing"

func TestBlockScheduler(t *testing.T) {
	s := NewBlockScheduler(3, 10, 4) // genStart=3, genLen=10, blockLength=4 -> [3,7),[7,11),[11,13)
	want := [][2]int{{3, 7}, {7, 11}, {11, 13}}
	for i, w := range want {
		start, end, done := s.NextBlock(nil)
		if done {
			t.Fatalf("block %d: done=true early", i)
		}
		if start != w[0] || end != w[1] {
			t.Errorf("block %d = [%d,%d), want [%d,%d)", i, start, end, w[0], w[1])
		}
	}
	if _, _, done := s.NextBlock(nil); !done {
		t.Error("expected done=true after all blocks handed out")
	}
}

func TestFullSequenceScheduler(t *testing.T) {
	s := NewFullSequenceScheduler(5, 8)
	start, end, done := s.NextBlock(nil)
	if done || start != 5 || end != 13 {
		t.Fatalf("first NextBlock = (%d,%d,%v), want (5,13,false)", start, end, done)
	}
	if _, _, done := s.NextBlock(nil); !done {
		t.Error("expected done=true on second call")
	}
}
