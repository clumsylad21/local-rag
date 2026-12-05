import unittest
from types import SimpleNamespace
import numpy as np
from src.embeddings import DIM, DenseIndex, mean_pool_normalize, MiniLMEncoder

class FakeEncoder:
    last_stats = {}
    def encode(self, texts, **kwargs):
        rows=[]
        for text in texts:
            a=np.zeros(DIM,dtype=np.float32)
            a[0 if 'alpha' in text else 1]=1
            rows.append(a)
        return np.array(rows)

def chunk(path,text):
    return SimpleNamespace(source_path=path,char_start=0,chunk_id=path,headings=(),text=text)

class TestEmbeddings(unittest.TestCase):
    def test_masked_pooling(self):
        h=np.zeros((1,3,DIM),dtype=np.float32)
        h[0,0,0]=3; h[0,1,1]=4; h[0,2,2]=1000
        v=mean_pool_normalize(h,[[1,1,0]])
        np.testing.assert_allclose(v[0,:3],[.6,.8,0],atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(v)),1,places=6)
    def test_empty_mask(self):
        with self.assertRaises(ValueError): mean_pool_normalize(np.ones((1,2,DIM)),[[0,0]])
    def test_bad_norm(self):
        with self.assertRaises(ValueError): mean_pool_normalize(np.zeros((1,2,DIM)),[[1,1]])
    def test_shape(self):
        with self.assertRaises(ValueError): mean_pool_normalize(np.ones((1,2,4)),[[1,1]])
    def test_ranking(self):
        i=DenseIndex([chunk('z','alpha'),chunk('a','beta'),chunk('b','alpha')],FakeEncoder())
        self.assertEqual([h.chunk.source_path for h in i.search('alpha',3)],['b','z','a'])
    def test_duplicate(self):
        with self.assertRaises(ValueError): DenseIndex([chunk('a','alpha'),chunk('a','beta')],FakeEncoder())
    def test_long_input_rejected_before_onnx(self):
        e=MiniLMEncoder.__new__(MiniLMEncoder)
        e.tokenizer=SimpleNamespace(encode_batch=lambda *a,**k:[SimpleNamespace(ids=list(range(257)))])
        with self.assertRaisesRegex(ValueError,'no truncation'): e.encode(['long'])
    def test_invalid_top_k(self):
        i=DenseIndex([chunk('a','alpha')],FakeEncoder())
        with self.assertRaises(ValueError): i.search('alpha',0)
        self.assertEqual(i.search(' '),())
