"""Stop only a selected, fully resolved prefix; preserve candidate search."""
from types import SimpleNamespace
import unittest
from fastdlms.method.stops import first_stop, resolved_ids, wrap_trajectory


class Tokenizer:
    def decode(self,tokens,**kwargs):return ''.join(chr(t) for t in tokens)


class StopTests(unittest.TestCase):
    def test_stream_observes_only_selected_resolved_prefix(self):
        p=SimpleNamespace(selected_for_completion=False,result=None)
        seen=[]
        def trajectory():
            ids=[1,ord('a'),0,ord('z')]
            def result_at_end(reason):return {}
            yield p
            ids[2]=ord('b')
            yield p
        wrapped=wrap_trajectory(trajectory(),p,1,Tokenizer(),[],0,(99,),on_prefix=seen.append)
        next(wrapped)
        self.assertEqual(seen,[])
        p.selected_for_completion=True
        next(wrapped)
        self.assertEqual(seen,['a'])
        with self.assertRaises(StopIteration):next(wrapped)
        self.assertEqual(seen,['a','abz'])

    def test_first_stop_and_unresolved_hole(self):
        self.assertEqual(first_stop('abc\ndef more\nclass',['\nclass','\ndef']),3)
        self.assertIsNone(first_stop('abc',[]))
        self.assertEqual(resolved_ids([65,0,10,66],0,(99,)),[65])
    def test_candidates_unchanged_then_selected_stops_before_extra_step(self):
        p=SimpleNamespace(selected_for_completion=False,result=None)
        count=[]
        def trajectory():
            ids=[1]+list(map(ord,'body\ndef next'))
            def result_at_end(reason):return dict(generation_valid=False,termination=reason)
            for step in range(10):
                count.append(step)
                yield p
        wrapped=wrap_trajectory(trajectory(),p,1,Tokenizer(),['\ndef'],0,(99,))
        for _ in range(4):self.assertIs(next(wrapped),p)
        self.assertEqual(len(count),4)
        p.selected_for_completion=True
        with self.assertRaises(StopIteration):next(wrapped)
        self.assertEqual(len(count),4)
        self.assertTrue(p.result['generation_valid'])
        self.assertEqual(p.result['termination'],'resolved_task_stop')
        self.assertEqual(Tokenizer().decode(p.result['generated_ids']).split('\ndef')[0],'body')
    def test_does_not_match_unresolved_suffix(self):
        p=SimpleNamespace(selected_for_completion=True,result=None)
        def trajectory():
            ids=[1,ord('a'),0,ord('\n'),ord('d'),ord('e'),ord('f')]
            def result_at_end(reason):return {}
            yield p
            ids[2]=ord('b')
            yield p
        wrapped=wrap_trajectory(trajectory(),p,1,Tokenizer(),['\ndef'],0,(99,))
        next(wrapped);next(wrapped)
        with self.assertRaises(StopIteration):next(wrapped)
        self.assertIsNotNone(p.result)


if __name__=='__main__':unittest.main()
