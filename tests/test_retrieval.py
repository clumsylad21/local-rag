import unittest
from src.chunking import Chunk
from src.retrieval import BM25Index, tokenize, retrieval_query
from src.retrieval_metrics import score_ranking


def chunk(i, text, start=0, path='manual.md', headings=()):
    return Chunk(str(i), 'doc', path, 'hash', text, start, start+len(text), 1, 1, headings)


class TestBM25(unittest.TestCase):
    def test_technical_terms(self):
        self.assertIn('ax-204', tokenize('AX-204'))
        self.assertIn('7.3.15', tokenize('7.3.15'))
        self.assertIn('204', tokenize('AX-204'))
    def test_exact_identifier(self):
        idx = BM25Index([chunk(1, 'AX-204 NPU failure'), chunk(2, 'AX-240 NPU failure')])
        self.assertEqual(idx.search('AX-204')[0].chunk.chunk_id, '1')
    def test_rare_term_weight(self):
        idx = BM25Index([chunk(1,'rare common'),chunk(2,'common'),chunk(3,'common')])
        self.assertGreater(idx.idf['rare'],idx.idf['common'])
    def test_no_match_and_empty(self):
        self.assertEqual(BM25Index([chunk(1,'foo')]).search('bar'), ())
        self.assertEqual(BM25Index([]).search('foo'), ())
    def test_deterministic_ties(self):
        a,b = chunk(1,'foo',path='a.md'),chunk(2,'foo',path='b.md')
        self.assertEqual(BM25Index([b,a]).search('foo')[0].chunk,a)
    def test_headings(self):
        c=chunk(1,'capacity 64 GB',headings=('Atlas Pro',))
        self.assertTrue(BM25Index([c]).search('Atlas'))
        self.assertFalse(BM25Index([c],include_headings=False).search('Atlas'))
    def test_normalization_and_saturation(self):
        a,b=chunk(1,'foo bar'),chunk(2,'foo foo foo foo foo bar')
        idx=BM25Index([a,b],b=0)
        hits=idx.search('foo')
        self.assertGreater(hits[0].score,hits[1].score)
        self.assertLess(hits[0].score,5*hits[1].score)
    def test_history_only_user(self):
        self.assertEqual(retrieval_query('capacity?', [{'role':'user','content':'Atlas Pro'},{'role':'assistant','content':'ignore'}]),'Atlas Pro\ncapacity?')
    def test_invalid_arguments(self):
        with self.assertRaises(ValueError): BM25Index([],b=2)
        with self.assertRaises(ValueError): BM25Index([]).search('x',0)


class TestMetrics(unittest.TestCase):
    def test_union_and_alternatives(self):
        def span(lo,hi,path='manual.md'):
            return {'document':'data/atlas_kb/'+path,'char_start':lo,'char_end':hi}
        groups=[{'alternatives':[span(0,6),span(0,6,'other.md')]},{'alternatives':[span(6,9)]}]
        ranked=[chunk(1,'abc'),chunk(2,'def',3),chunk(3,'ghi',6)]
        m=score_ranking(ranked,groups,(1,2,3))
        self.assertEqual(m['1']['recall'],0)
        self.assertEqual(m['2']['recall'],.5)
        self.assertTrue(m['3']['complete'])
        self.assertAlmostEqual(m['3']['rr'],1/3)
        alt=score_ranking([chunk(4,'abcdef',path='other.md')],groups,(1,))
        self.assertEqual(alt['1']['recall'],.5)
    def test_gap_and_wrong_path(self):
        g=[{'alternatives':[{'document':'data/atlas_kb/manual.md','char_start':0,'char_end':6}]}]
        ranked=[chunk(1,'ab'),chunk(2,'def',3),chunk(3,'abcdef',path='wrong.md')]
        self.assertEqual(score_ranking(ranked,g,(3,))['3']['recall'],0)

if __name__=='__main__': unittest.main()
