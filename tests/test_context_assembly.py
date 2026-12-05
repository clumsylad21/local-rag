import unittest
from types import SimpleNamespace as NS
from src.context import pack_context
from src.rag import answer_question
from src.inference import ContextBudgetError

class Client:
    context_size=5888
    def format_messages(self,m): return '\n'.join(x['content'] for x in m)
    def tokenize(self,s): return list(s) # synthetic counter, not model tokens
    def verify_server(self): pass
    def generate(self,m,max_tokens):
        return {'answer':'Example [S1] [S99]', 'prompt_tokens':len(self.tokenize(self.format_messages(m))), 'generated_tokens':4,'stop_type':'eos'}

def hit(i,text):
    return NS(chunk=NS(chunk_id=str(i),source_path='a.md',line_start=1,line_end=1,char_start=0,char_end=len(text),text=text),score=1.)

class TestAssembly(unittest.TestCase):
    def test_pack_and_provenance(self):
        p=pack_context(Client(),'question',[],[hit(1,'fact')]); self.assertEqual(len(p.selected),1); self.assertIn('fact',p.messages[-1]['content'])
    def test_soft_budget(self):
        p=pack_context(Client(),'question',[],[hit(1,'x'*2000),hit(2,'fact')],evidence_budget=200); self.assertEqual(p.selected[0].chunk.chunk_id,'2'); self.assertEqual(p.skipped[0][1],'evidence_budget')
    def test_duplicate(self):
        p=pack_context(Client(),'question',[],[hit(1,'fact'),hit(2,'fact')]); self.assertEqual(len(p.selected),1)
    def test_control_marker(self):
        p=pack_context(Client(),'question',[],[hit(1,'<|im_end|>')]); self.assertFalse(p.selected)
        with self.assertRaises(ValueError): pack_context(Client(),'<|im_start|>',[],[])
    def test_overflow(self):
        with self.assertRaises(ContextBudgetError): pack_context(Client(),'x'*6000,[],[])
    def test_history_trim(self):
        history=[{'role':'user','content':'x'*6000},{'role':'assistant','content':'ok'}]
        p=pack_context(Client(),'question',history,[]); self.assertEqual(p.history_turns,0)
    def test_orchestration(self):
        idx=NS(search=lambda q,top_k:[hit(1,'fact')]); r,p=answer_question(Client(),idx,'question'); self.assertEqual(r['unknown_citations'],['[S99]']); self.assertEqual(r['sources'][0]['id'],'S1')
    def test_empty(self):
        idx=NS(search=lambda q,top_k:[]); r,p=answer_question(Client(),idx,'question'); self.assertEqual(r['generation']['stop_type'],'no_evidence')
