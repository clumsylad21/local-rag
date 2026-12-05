import unittest
from types import SimpleNamespace
from src.relevance import RelevanceGateIndex, passes_gate, validate_threshold
from scripts.evaluate_relevance import propose, metrics

class Index:
    def __init__(self, score): self.score=score; self.calls=0
    def search_components(self,query,top_k):
        self.calls+=1
        return (SimpleNamespace(score=9.0),), (SimpleNamespace(score=self.score),), ('fused',), {'total_ms':1.0}

class RelevanceTests(unittest.TestCase):
    def test_disabled_preserves_results(self):
        index=Index(.1); wrapper=RelevanceGateIndex(index)
        self.assertEqual(wrapper.search('query'),('fused',)); self.assertEqual(index.calls,1)
    def test_reject(self):
        wrapper=RelevanceGateIndex(Index(.19),.2)
        self.assertEqual(wrapper.search('query'),()); self.assertFalse(wrapper.diagnostics['accepted'])
    def test_boundary(self): self.assertTrue(passes_gate(.2,.2))
    def test_invalid(self):
        for bad in [float('nan'),float('inf'),1.1,True,'0.2']:
            with self.assertRaises(ValueError): validate_threshold(bad)
    def test_empty(self):
        self.assertFalse(passes_gate(None,.2)); self.assertTrue(passes_gate(None,None))
    def test_proposal_ignores_challenge(self):
        rows=[{'group':'answerable','max_cosine':.4},{'group':'answerable','max_cosine':.5},
              {'group':'ood_calibration','max_cosine':.1},{'group':'ood_challenge','max_cosine':.99}]
        t=propose(rows); self.assertAlmostEqual(t,.38)
        self.assertEqual(metrics(rows,t)['answerable_rejected']['count'],0)
        self.assertEqual(metrics(rows,t)['ood_challenge_rejected']['count'],0)
    def test_no_useful_cutoff(self):
        self.assertIsNone(propose([{'group':'answerable','max_cosine':.3},{'group':'ood_calibration','max_cosine':.6}]))
    def test_nonfinite_score(self):
        with self.assertRaises(ValueError): passes_gate(float('nan'),.2)

if __name__=='__main__': unittest.main()
