import unittest
from types import SimpleNamespace as NS
from src.evidence_selection import discover_scopes,matches,focused_query,FocusedIndex
from src.quality import citation_diagnostics
from src.retrieval import SearchHit
from scripts.review_g3 import template,aggregate


def doc(path,text): return NS(source_path=path,text=text)
def hit(path,i,score=1.): return SearchHit(NS(source_path=path,char_start=i,chunk_id=str(i)),score)
def count(s): return len(s.split())+2

def history(s): return [{'role':'user','content':s},{'role':'assistant','content':'OK'}]

class TestG3(unittest.TestCase):
    def setUp(self):
        self.scopes=discover_scopes([doc('nova_air_14.md','Nova Air 14, platform NA14, notebook.'),doc('nova_pro_16.md','Nova Pro 16, platform NP16, notebook.'),doc('manual.md','General guide')])
    def test_discovery(self):
        self.assertEqual(len(self.scopes),2);self.assertEqual(matches('NP16',self.scopes)[0].path,'nova_pro_16.md')
        self.assertEqual(matches('Air 14?',self.scopes)[0].path,'nova_air_14.md')
        self.assertFalse(matches('NP160',self.scopes))
    def test_explicit_rewrite(self):
        q='What is NP16 capacity?'; h=history('Nova Air 14')
        actual,target,reason=focused_query(q,h,h[0]['content']+'\n'+q,self.scopes,count)
        self.assertEqual(target.path,'nova_pro_16.md');self.assertNotIn('Nova Air',actual);self.assertIn('nova pro 16',actual)
    def test_followup(self):
        q='Can I expand it?';h=history('Nova Pro 16 memory upgrade')
        actual,target,reason=focused_query(q,h,h[0]['content']+'\n'+q,self.scopes,count)
        self.assertEqual(reason,'recent_user_scope');self.assertTrue(actual.endswith(q));self.assertEqual(target.path,'nova_pro_16.md')
    def test_ambiguous(self):
        q='Compare NP16 vs NA14';self.assertIsNone(focused_query(q,[],q,self.scopes,count)[1])
    def test_no_unretained_history(self):
        q='Can I expand it?';self.assertIsNone(focused_query(q,history('Nova Pro 16'),q,self.scopes,count)[1])
    def test_no_expansion_overflow(self):
        q='NP16 capacity'; actual,target,_=focused_query(q,[],q,self.scopes,count,limit=count(q));self.assertEqual(actual,q)
    def test_soft_rank(self):
        a,b,c=hit('nova_air_14.md',1),hit('nova_pro_16.md',2),hit('manual.md',3)
        h=NS(rank_constant=60,search_components=lambda q,top_k:((a,b,c),(a,b,c),(),{}))
        idx=FocusedIndex(h,self.scopes,'NP16 capacity',[],count)
        out=idx.search('NP16 capacity',3)
        self.assertEqual([x.chunk.source_path for x in out],['nova_pro_16.md','manual.md','nova_air_14.md']); self.assertEqual(len(out),3)
    def test_unscoped_ranks_unchanged(self):
        a,b=hit('nova_air_14.md',1),hit('nova_pro_16.md',2)
        h=NS(rank_constant=60,search_components=lambda q,top_k:((a,b),(a,b),(),{}))
        self.assertEqual(FocusedIndex(h,self.scopes,'general',[],count).search('general',2)[0].chunk,a.chunk)
    def test_citations(self):
        c=citation_diagnostics('A [S1], B **S2**, C [S9].',[{'id':'S1'},{'id':'S2'}]);self.assertEqual(c['valid_ids'],['S1']);self.assertEqual(c['unknown_ids'],['S9']);self.assertEqual(c['noncanonical_mentions'],['S2'])
        self.assertTrue(citation_diagnostics('No citation',[])['no_canonical_citation'])
    def test_manual_review(self):
        report={'results':[{'id':'D001','policy':'p','answerable':True}]};r=template(report,'hash')
        with self.assertRaises(ValueError):aggregate(report,r,'hash')
        r['ratings'][0].update(answer_correctness='correct',material_claims=2,supported_claims=2,correctly_cited_claims=1)
        self.assertEqual(aggregate(report,r,'hash')['p']['correctly_cited_claim_rate'],.5)
