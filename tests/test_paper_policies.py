"""CPU-only independent schedule/count checks for the paper's four policies."""
import numpy as np
from fastdlms.method.dream.schedulers import MASK, PaperOptions, PaperPolicy, phase_entropy_budget

p = PaperPolicy(PaperOptions(n=40, steps=20, strategy='topk_c'))
r = p.request([MASK] * 40)
assert len(r['targets']) == 40
np.testing.assert_array_equal(p.choose(np.arange(40), np.zeros(40), r), [39, 38])
print('Top-k-C considers the full window and chooses the two highest-confidence positions')

p = PaperPolicy(PaperOptions(n=4, strategy='eb', gamma=.09))
r = p.request([MASK] * 4)
np.testing.assert_array_equal(p.choose([.99, .98, .97, .96], [3., .04, .04, .04], r), [0, 1, 2])
np.testing.assert_array_equal(p.choose([.99, .98, .97, .96], [3., 2., 1., 1.], r), [0])
print('EB uses sum-minus-max entropy and always permits one commitment')

budgets = [phase_entropy_budget(.1, .7, i, 100) for i in range(101)]
np.testing.assert_array_equal(budgets[:16], [.1] * 16)
np.testing.assert_allclose(budgets[-1], .7, atol=1e-15)
assert all(a <= b for a, b in zip(budgets, budgets[1:]))
np.testing.assert_allclose(phase_entropy_budget(.1, .7, 57.5, 100), .4)
assert phase_entropy_budget(.1, None, 99, 100) == .1

p = PaperPolicy(PaperOptions(n=40, strategy='eb', local_window=16, gamma_end=.7))
tokens = np.full(40, MASK)
tokens[:13] = 2
r = p.request(tokens)
assert r['resolved'] == 13 and r['width'] == 16
np.testing.assert_array_equal(p.choose([.9] * 3, [.2] * 3, r), [0, 1, 2])
tokens[:16] = 2
r = p.request(tokens)
assert r['start'] == 16 and r['resolved'] == 0
np.testing.assert_array_equal(p.choose([.9] * 16, [.2] * 16, r), [0])
tokens[:36] = 2
r = p.request(tokens)
assert r['start'] == 32 and r['resolved'] == 4 and r['width'] == 8
np.testing.assert_allclose(phase_entropy_budget(.1, .7, r['resolved'], r['width']),
                           phase_entropy_budget(.1, .7, 8, 16))
for invalid in (.01, float('inf'), float('nan')):
    try:
        PaperOptions(gamma_end=invalid).validate()
        raise AssertionError('invalid adaptive budget accepted')
    except ValueError:
        pass
print('Adaptive EB budget warms up, relaxes monotonically, resets per window and handles short final windows')

for n, steps in [(64, 16), (70, 17), (32, 64)]:
    p = PaperPolicy(PaperOptions(n=n, steps=steps, strategy='bd'))
    tokens = np.full(n, MASK)
    counts = {}
    while (r := p.request(tokens)) is not None:
        chosen = p.choose(np.arange(len(r['targets'])), np.zeros(len(r['targets'])), r)
        targets = r['targets'][chosen]
        assert np.all((targets // 32) == (r['start'] // 32))
        tokens[targets] = 2
        counts.setdefault(r['start'], []).append(len(targets))
    assert not np.any(tokens == MASK)
    assert p.calls <= steps
    for block, values in counts.items():
        assert sum(values) == min(32, n - block)
        assert max(values) - min(values) <= 1
    if (n, steps) == (64, 16):
        assert counts == {0: [4] * 8, 32: [4] * 8}
print('BD distributes steps across blocks and balanced reveal counts cover complete/partial blocks')

p = PaperPolicy(PaperOptions(n=16, steps=1, strategy='dus'))
tokens = np.full(16, MASK)
requests = []
while (r := p.request(tokens)) is not None:
    requests.append(r['targets'].tolist())
    chosen = p.choose(np.zeros(len(r['targets'])), np.zeros(len(r['targets'])), r)
    tokens[r['targets'][chosen]] = 2
assert requests == [[0, 8], [4, 12], [2, 6, 10, 14], [1, 3, 5, 7, 9, 11, 13, 15]]
assert p.calls == 4  # DUS ignores the step budget.

p = PaperPolicy(PaperOptions(n=16, strategy='dus'))
tokens = np.full(16, MASK)
while (r := p.request(tokens)) is not None:
    confidence = np.where(r['targets'] == 0, .05, 1.)
    retained = p.retain(confidence)
    tokens[r['targets'][retained]] = 2
assert np.count_nonzero(tokens != MASK) == 15 and tokens[0] == MASK
assert p.calls == 4
print('DUS stride sequence, budget independence, and genuine remasking/unfinished state passed')

p = PaperPolicy(PaperOptions(n=16, strategy='dus', dus_remask=.8))
np.testing.assert_array_equal(p.retain(np.array([.1, .799, .8, .9])), [False, False, True, True])
print('Explicit higher DUS confidence floor retains its boundary and rejects ambiguous proposals')

p = PaperPolicy(PaperOptions(n=16, steps=3, strategy='topk_c'))
tokens = np.full(16, MASK)
while (r := p.request(tokens)) is not None:
    tokens[r['targets'][p.choose(np.ones(len(r['targets'])), np.zeros(len(r['targets'])), r)]] = 2
assert np.count_nonzero(tokens != MASK) == 6
p = PaperPolicy(PaperOptions(n=40, strategy='topk_c', local_window=16))
assert len(p.request([MASK] * 40)['targets']) == 16
print('Step exhaustion leaves masks explicitly; local windows are a distinct optional adaptation')
