import unittest
from types import SimpleNamespace as NS
import numpy as np
from src.reranker import rank_scored, CrossEncoder
from src.retrieval import SearchHit
from scripts.evaluate_reranker import evaluate_pool, summarize


def hit(i, score):
    return SearchHit(NS(chunk_id=str(i),source_path='x.md',char_start=i*10,char_end=i*10+10,headings=(),text=f'passage {i}'),score)


class FakeSession:
    def __init__(self): self.feeds=[]
    def run(self, names, feed):
        self.feeds.append(feed)
        return [np.arange(len(feed['input_ids']),dtype=np.float32).reshape(-1,1)]


class FakeTokenizer:
    def encode_batch(self, pairs, add_special_tokens=True):
        return [NS(ids=[101,11,102,12,102]+([12] if i%2 else []),attention_mask=[1]*(5+(i%2)),type_ids=[0,0,0,1,1]+([1] if i%2 else [])) for i,_ in enumerate(pairs)]


class FakeReranker:
    def __init__(self): self.calls=0; self.last_stats={}
    def rerank(self,query,hits):
        self.calls+=1
        self.last_stats={'pair_token_lengths':[8]*len(hits)}
        return rank_scored(hits,range(len(hits)))


class FakeIndex:
    def __init__(self,score=.5): self.score=score; self.calls=0
    def search_components(self,query,top_k):
        self.calls+=1
        pool=tuple(hit(i,1/(60+i+1)) for i in range(top_k))
        return (), (hit(0,self.score),), pool, {'total_ms':2.0}


class RerankerTests(unittest.TestCase):
    def test_rank_and_ties(self):
        hits=[hit(0,1),hit(1,.5),hit(2,.2)]
        self.assertEqual([h.chunk.chunk_id for h in rank_scored(hits,[1,2,2])],['1','2','0'])
    def test_bad_scores(self):
        for scores in ([],[float('nan')],[float('inf')],[[1]]):
            with self.assertRaises(ValueError):rank_scored([hit(0,1)],scores)
    def test_duplicate(self):
        with self.assertRaises(ValueError):rank_scored([hit(0,1),hit(0,.5)],[1,2])
    def make_encoder(self):
        e=CrossEncoder.__new__(CrossEncoder);e.tokenizer=FakeTokenizer();e.session=FakeSession();e.pad_id=0;e.batch_size=2;e.inputs={'input_ids','attention_mask','token_type_ids'};e.last_stats={};return e
    def test_pair_batch_and_padding(self):
        e=self.make_encoder();self.assertEqual(e.score('q',['a','b','c']),[0,1,0]);self.assertEqual(len(e.session.feeds),2)
        f=e.session.feeds[0];self.assertEqual(f['input_ids'].shape,(2,6));self.assertEqual(f['attention_mask'][0,-1],0);self.assertEqual(f['token_type_ids'][1,-1],1)
        self.assertEqual(e.last_stats['pair_token_lengths'],[5,6,5]);self.assertEqual(f['input_ids'].dtype,np.int64)
    def test_overflow(self):
        e=self.make_encoder();e.tokenizer=NS(encode_batch=lambda *a,**k:[NS(ids=[1]*513)])
        with self.assertRaisesRegex(ValueError,'no silent truncation'): e.score('q',['a'])
        self.assertEqual(e.session.feeds,[])
    def test_empty(self):
        e=self.make_encoder();self.assertEqual(e.rerank('q',[]),());self.assertEqual(e.last_stats['pair_count'],0)
    def test_shared_candidate_pool(self):
        idx=FakeIndex();ce=FakeReranker();r={'answerable':True,'evidence_groups':[{'alternatives':[{'document':'data/atlas_kb/x.md','char_start':90,'char_end':100}]}]}
        base,learned=evaluate_pool(idx,ce,'q',10,r)
        self.assertEqual(idx.calls,1);self.assertEqual(ce.calls,1);self.assertEqual(base['candidate_pool'],learned['candidate_pool']);self.assertEqual(base['metrics']['5']['recall'],0);self.assertEqual(learned['metrics']['5']['recall'],1)
    def test_gate_skips_scoring(self):
        ce=FakeReranker();a,b=evaluate_pool(FakeIndex(.1),ce,'q',10,{'answerable':False})
        self.assertEqual(ce.calls,0);self.assertFalse(a['accepted']);self.assertEqual(b['top5'],[]);self.assertIsNone(b['metrics'])
    def test_summary(self):
        r={'answerable':True,'evidence_groups':[{'alternatives':[{'document':'data/atlas_kb/x.md','char_start':90,'char_end':100}]}]}
        rows=[x for depth in (10,20) for x in evaluate_pool(FakeIndex(),FakeReranker(),'q',depth,r)]
        s=summarize(rows);self.assertEqual(s['ce10']['metrics']['5']['complete_count'],1);self.assertEqual(s['rrf10']['complete_pool'],1);self.assertEqual(s['ce20']['metrics']['5']['recall'],0)

if __name__=='__main__':unittest.main()
