import unittest
from types import SimpleNamespace as NS
from src.context import select_history, pack_context, SYSTEM
from src.rag import bounded_retrieval_query, answer_question
from src.engine import CONCISE_SYSTEM, POLICIES
from test_context_assembly import Client, hit


def turns(n, text='short'):
    return [m for i in range(n) for m in (
        {'role':'user','content':f'{i} {text}'},
        {'role':'assistant','content':'okay'})]

class TestPolicies(unittest.TestCase):
    def test_more_than_two(self):
        h=turns(6)
        self.assertEqual(select_history(Client(),'question',h),h)
    def test_oldest_complete_pair_dropped(self):
        h=turns(6,'x'*25)
        kept=select_history(Client(),'question',h,history_budget=90)
        self.assertEqual(kept,h[-4:])
    def test_preserve_evidence_room(self):
        h=turns(6,'x'*100)
        kept=select_history(Client(),'question',h,evidence_budget=5000)
        self.assertFalse(kept)
    def test_mini_limit_keeps_question(self):
        h=turns(4,'x'*25)
        q,n=bounded_retrieval_query('question',h,len,70)
        self.assertEqual(n,2)
        self.assertTrue(q.endswith('question'))
        self.assertLessEqual(len(q),70)
        self.assertNotIn('okay',q)
    def test_current_question_overflow(self):
        with self.assertRaisesRegex(ValueError,'Current question'):
            bounded_retrieval_query('x'*257,[],len)
    def test_prompt_choice(self):
        a=pack_context(Client(),'question',[],[hit(1,'fact')])
        b=pack_context(Client(),'question',[],[hit(1,'fact')],system_prompt=CONCISE_SYSTEM)
        self.assertEqual(a.messages[0]['content'],SYSTEM)
        self.assertEqual(b.messages[0]['content'],CONCISE_SYSTEM)
        self.assertEqual(a.selected,b.selected)
    def test_adaptive_orchestration(self):
        idx=NS(search=lambda q,top_k:[hit(1,'fact')])
        r,p=answer_question(Client(),idx,'question',turns(6,'x'*25),history_budget=1200,
                            query_token_count=len,query_token_limit=70)
        self.assertEqual(p.history_turns,6)
        self.assertEqual(r['retrieval_history_turns'],2)
        self.assertLessEqual(r['retrieval_query_tokens'],70)
    def test_policy_controls(self):
        self.assertEqual(POLICIES['baseline'].system_prompt,SYSTEM)
        self.assertEqual(POLICIES['prompt5'].top_k,5)
        self.assertEqual(POLICIES['deep10'].depth,20)
        self.assertEqual({p.max_tokens for p in POLICIES.values()},{256})
        self.assertEqual({p.evidence_budget for p in POLICIES.values()},{1600})
