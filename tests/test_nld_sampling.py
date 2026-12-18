import unittest
import numpy as np
import mlx.core as mx
from fastdlms.method.nemotron.sampling import target_tokens, uniforms
from fastdlms.method.nemotron.generation import generate


class MarkovModel:
    """Independent first-order target; diffusion always proposes a fixed token."""
    cfg={'MaxSeqLen':1000}
    def features(self,ids,rows,prefix=None,causal=True):
        offset=0 if prefix is None else prefix[0][0].shape[2]
        features=mx.array([[[ids[i],int(causal),offset+i] for i in rows]],mx.float32)
        cache=[(mx.zeros((1,1,offset+len(ids),1)),mx.zeros((1,1,offset+len(ids),1)))]
        return features,cache
    def linear(self,features,name):
        values=np.array(features);result=np.full((*values.shape[:2],128),-100.,np.float32)
        for i,(token,causal,position) in enumerate(values[0]):
            probs=np.roll([.7,.2,.1],int(token)%3) if causal else [.9,.05,.05]
            result[0,i,12:15]=np.log(probs)
        return mx.array(result)


class Sampling(unittest.TestCase):
    def test_stream_callback_sees_only_the_selected_verified_continuation(self):
        from fastdlms.method.nemotron.search import search
        seen=[]
        def observe(tokens):
            seen.append(list(tokens))
            return False
        result=search(MarkovModel(),[1]*7,n=65,prefix_tokens=17,task_stop_check=observe)
        self.assertTrue(seen)
        self.assertEqual(len(seen[0]),17)
        for prefix in seen:
            self.assertEqual(prefix,result['generated_ids'][:len(prefix)])
            self.assertNotIn(100,prefix)

    def test_inverse_cdf_agrees_with_numpy_and_has_expected_frequencies(self):
        probabilities=np.array([.17,.31,.52])
        logits=mx.array(np.repeat(np.log(probabilities)[None],8192,axis=0),mx.float32)
        got=np.array(target_tokens(logits,1.,42,0))
        expected=np.searchsorted(np.cumsum(probabilities),np.array(uniforms(42,0,len(got))),side='left')
        np.testing.assert_array_equal(got,expected)
        np.testing.assert_allclose(np.bincount(got,minlength=3)/len(got),probabilities,atol=.015)
        split=np.concatenate([np.array(target_tokens(logits[:17],1.,42,0)),np.array(target_tokens(logits[17:],1.,42,17))])
        np.testing.assert_array_equal(got,split)
        self.assertNotEqual(got.tolist(),np.array(target_tokens(logits,1.,43,0)).tolist())

    def test_stochastic_speculation_and_resume_match_independent_markov_reference(self):
        for seed in (42,43):
            for temperature in (.2,.7,1.2):
                expected=[];token=1
                for u in uniforms(seed,0,65):
                    p=np.roll([.7,.2,.1],token%3)**(1/temperature);p=p/p.sum()
                    token=12+int(np.searchsorted(np.cumsum(p),u));expected.append(token)
                for mode in ('ar','self_spec','policy_spec','joint'):
                    with self.subTest(seed=seed,temperature=temperature,mode=mode):
                        r=generate(MarkovModel(),[1]*7,65,mode,target_seed=seed,
                            target_temperature=temperature,refinement_budget=1,continuation_refinements=0)
                        self.assertEqual(r['generated_ids'],expected)
                prefix=generate(MarkovModel(),[1]*7,17,'policy_spec',target_seed=seed,
                    target_temperature=temperature,refinement_budget=1,return_state=True,collect_target_proxies=True)
                self.assertEqual(len(prefix['target_confidence']),17)
                resumed=generate(MarkovModel(),[1]*7,65,'self_spec',target_seed=seed,
                    target_temperature=temperature,initial_state=prefix['_state'])
                self.assertEqual(resumed['generated_ids'],expected)
                self.assertEqual(resumed['new_output_tokens'],48)

    def test_all_eight_real_prefixes_are_scored_and_discarded_work_charged(self):
        from fastdlms.method.nemotron.search import search
        for rule in ('proxy','first','random'):
            r=search(MarkovModel(),[1]*7,n=65,prefix_tokens=17,selection_rule=rule)
            self.assertEqual(len(r['candidate_pool']),8)
            self.assertGreater(r['unique_verified_prefixes'],1)
            self.assertEqual(r['discarded_visible_prefix_tokens'],7*17)
            self.assertEqual(r['output_tokens'],65)
            self.assertEqual(r['body_evaluations'],len(r['shared_prefill_trace'])+sum(x['generation']['body_evaluations'] for x in r['candidate_pool'])+r['continuation']['body_evaluations'])
            winner=r['candidate_pool'][r['winner']]
            self.assertEqual(r['generated_ids'][:17],winner['generation']['generated_ids'])
            self.assertEqual(r['continuation']['new_output_tokens'],48)
            if rule=='proxy':self.assertEqual(winner['proxy_score'],min(x['proxy_score'] for x in r['candidate_pool']))
            if rule=='first':self.assertEqual(r['winner'],0)

    def test_sampling_rejects_unverified_direct_mode_and_invalid_temperature(self):
        for mode in ('dlm','joint_dlm'):
            with self.assertRaises(ValueError):generate(MarkovModel(),[1],17,mode,target_temperature=.7)
        for t in (-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):target_tokens(mx.zeros((2,3)),t,42,0)

    def test_stochastic_eos_resume_does_not_count_or_generate_past_eos(self):
        class EOSModel(MarkovModel):
            def linear(self,features,name):
                logits=np.array(super().linear(features,name))
                for row,(_,causal,position) in enumerate(np.array(features)[0]):
                    if causal and position>=14:logits[0,row,:]=-100.;logits[0,row,11]=0.
                return mx.array(logits)
        for mode in ('ar','self_spec','policy_spec','joint'):
            r=generate(EOSModel(),[1]*7,65,mode,target_temperature=.7,return_state=True,refinement_budget=1)
            self.assertEqual(r['stop_reason'],'eos');self.assertEqual(r['output_tokens'],8)
            self.assertNotIn(11,r['generated_ids'])
            resumed=generate(EOSModel(),[1]*7,100,'self_spec',target_temperature=.7,initial_state=r['_state'])
            self.assertEqual(resumed['generated_ids'],r['generated_ids'])
            self.assertEqual(resumed['body_evaluations'],0);self.assertEqual(resumed['new_output_tokens'],0)





if __name__=='__main__':unittest.main()
