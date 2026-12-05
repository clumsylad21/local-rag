import unittest
from dataclasses import dataclass
from src.retrieval import SearchHit
from src.hybrid import reciprocal_rank_fusion as rrf, HybridIndex

@dataclass(frozen=True)
class C:
    chunk_id: str
    source_path: str = 'a.md'
    char_start: int = 0

def hit(key, score=1):
    return SearchHit(C(key), score)

class TestHybrid(unittest.TestCase):
    def test_agreement(self):
        a,b,c = map(hit,'abc')
        results = rrf([a,b],[c,b])
        self.assertEqual(results[0].chunk,b.chunk)
        self.assertAlmostEqual(results[0].score,2/62)
        self.assertEqual(len(results),3)

    def test_scores_irrelevant(self):
        self.assertEqual(rrf([hit('a',-100)],[hit('b',999)])[0].chunk.chunk_id,'a')

    def test_empty_and_single(self):
        self.assertEqual(rrf([],[]),())
        self.assertEqual(rrf([], [hit('b'),hit('a')],top_k=1)[0].chunk.chunk_id,'b')

    def test_duplicate(self):
        with self.assertRaises(ValueError): rrf([hit('a'),hit('a')],[])

    def test_conflict(self):
        with self.assertRaises(ValueError): rrf([hit('a')],[SearchHit(C('a','b.md'),1)])

    def test_bad_params(self):
        for args in ({'rank_constant':0},{'rank_constant':True},{'top_k':0},{'top_k':1.5}):
            with self.assertRaises(ValueError): rrf([],[],**args)

    def test_index(self):
        class Fake:
            chunks=(C('a'),C('b'))
            def __init__(self): self.calls=[]
            def search(self,q,top_k):
                self.calls.append((q,top_k)); return (hit('a'),hit('b'))
        a,b=Fake(),Fake()
        idx=HybridIndex(a,b,candidate_depth=20)
        self.assertEqual(len(idx.search('query',1)),1)
        self.assertEqual(a.calls,b.calls)
        self.assertEqual(a.calls,[('query',20)])
        with self.assertRaises(ValueError): idx.search('query',21)
        b.chunks=()
        with self.assertRaises(ValueError): HybridIndex(a,b)
