"""Previous-data isolation, original-router immutability and hit accounting."""
import unittest
import copy
import numpy as np
from fastdlms.method.dream.schedulers import MASK, PaperOptions, PaperPolicy
from fastdlms.method.dream.router import StepRouter
from fastdlms.method.dream.stale_draft import StaleDraftObserver


class ObservationChecks(unittest.TestCase):
    def test_shallow_clone_matches_recursive_clone_and_preserves_live_router(self):
        rng=np.random.default_rng(20261217)
        for _ in range(100):
            observer,policy,request,values=self.setup_values()
            before=(policy.calls,policy.proposals,policy.policies,policy.last_choice)
            size=len(request['targets']);conf=rng.uniform(.01,.999,size);entropy=rng.uniform(0,2,size)
            shallow,recursive=copy.copy(policy),copy.deepcopy(policy)
            a=shallow.choose(conf,entropy,request,proxy_confidence=conf,proxy_entropy=entropy)
            b=recursive.choose(conf,entropy,request,proxy_confidence=conf,proxy_entropy=entropy)
            np.testing.assert_array_equal(a,b)
            next_values=values.copy();next_values[request['targets'][a]]=3
            ra,rb=shallow.request(next_values),recursive.request(next_values)
            self.assertEqual(ra is None,rb is None)
            if ra is not None:np.testing.assert_array_equal(ra['targets'],rb['targets'])
            self.assertEqual(policy.calls,before[0])
            self.assertIs(policy.proposals,before[1]);self.assertIs(policy.policies,before[2])
            self.assertIs(policy.last_choice,before[3])

    def setup_values(self):
        opts = PaperOptions(n=64, steps=128, temperature=.1, cache_mode='anchored',
                            local_window=32, refresh_span=32, lookahead=64,
                            greedy_after_selection=True, router_after_steps=17,
                            router_topk_max=8, router_proxy_cap=.5,
                            router_confidence_floor=.85, router_confidence_quota=True)
        policy = StepRouter(opts, PaperPolicy(opts), lambda c,e:(0., 0.))
        values = np.full(64, MASK); values[0] = 2
        request = policy.request(values)
        observer = StaleDraftObserver()
        token = np.full(32, 3)
        observer.remember(0, np.arange(32), token, np.full(32,.99), np.ones(32),
                          np.full(32,.99), np.ones(32))
        token[:] = 4  # Mutating the caller's arrays must not change old evidence.
        return observer, policy, request, values

    def test_draft_uses_only_frozen_previous_data_and_a_copied_router(self):
        observer, policy, request, values = self.setup_values()
        before = {name:p.calls for name,p in policy.policies.items()}
        calls = policy.calls
        plan = observer.prepare(policy, request, values, 0, 32, True)
        self.assertTrue(plan['eligible'])
        self.assertEqual(policy.calls, calls)
        self.assertEqual(before, {name:p.calls for name,p in policy.policies.items()})
        self.assertIsNone(policy.last_choice)
        self.assertTrue(np.all(plan['predicted_tokens'][1:9] == 3))
        np.testing.assert_array_equal(values[1:], np.full(63, MASK))
        actual = plan['predicted_tokens'].copy()
        observer.complete(plan, actual, 0, 1, True)
        # No new attempt on the next hypothetically precomputed body.
        observer.complete(dict(eligible=False,reason='warmup'), actual, 0, 2, True)
        actual[1] = 4
        observer.complete(plan, actual, 0, 3, True)
        r = observer.report()
        self.assertEqual((r['simulated_attempts'],r['simulated_hits']), (2,1))
        self.assertEqual(r['simulated_hit_fraction'], .5)

    def test_phase_or_coverage_change_and_eos_are_ineligible(self):
        observer, policy, request, values = self.setup_values()
        self.assertFalse(observer.prepare(policy, request, values, 1, 32, True)['eligible'])
        observer.previous['targets'] = np.arange(2, 32)
        self.assertFalse(observer.prepare(policy, request, values, 0, 32, True)['eligible'])
        observer, policy, request, values = self.setup_values()
        observer.previous['values'][0][:] = 151645
        self.assertFalse(observer.prepare(policy, request, values, 0, 32, True)['eligible'])


if __name__ == '__main__':
    unittest.main()
