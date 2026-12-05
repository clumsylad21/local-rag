"""G3 additive experiments. The G2 baseline is left intact."""
from dataclasses import dataclass
from src.engine import RAGEngine, CONCISE_SYSTEM
from src.rag import answer_question
from src.context import checked_history
from src.embeddings import MAX_TOKENS
from src.evidence_selection import discover_scopes, FocusedIndex
from src.quality import citation_diagnostics

CITE_SYSTEM = CONCISE_SYSTEM + (
    ' For each supported factual sentence, put the exact bracketed source label at the end, '
    'for example [S1]. Never write bare S1, bold S1, or invented source IDs. '
    'Before finishing, check that every factual claim has its supporting current label. '
    'A statement that the sources do not establish an answer needs no citation.'
)

@dataclass(frozen=True)
class G3Policy:
    name: str
    depth: int = 10
    focused: bool = False
    system_prompt: str = CONCISE_SYSTEM
    top_k: int = 5
    evidence_budget: int = 1600
    max_tokens: int = 256
    history_budget: int | None = None

G3_POLICIES = {p.name:p for p in (
    G3Policy('prompt5'),
    G3Policy('focus5',focused=True),
    G3Policy('focuscite5',focused=True,system_prompt=CITE_SYSTEM),
    G3Policy('focusdeep5',depth=20,focused=True,system_prompt=CITE_SYSTEM),
)}

class G3Engine(RAGEngine):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.scopes = discover_scopes(self.documents)

    def answer_g3(self,question,history=(),*,policy=G3_POLICIES['prompt5']):
        history = checked_history(history)
        index = self.indexes[policy.depth]
        focused = FocusedIndex(index,self.scopes,question,history,self.count_query,MAX_TOKENS) if policy.focused else None
        report,packed = answer_question(self.client,focused or index,question,history,
            top_k=policy.top_k,max_tokens=policy.max_tokens,evidence_budget=policy.evidence_budget,
            system_prompt=policy.system_prompt,history_budget=policy.history_budget,
            query_token_count=self.count_query,query_token_limit=MAX_TOKENS)
        report['selection'] = focused.diagnostics if focused else None
        if focused:
            report['baseline_query_tokens'] = report['retrieval_query_tokens']
            report['pre_focus_retrieval_history_turns'] = report.pop('retrieval_history_turns')
            report['retrieval_query_tokens'] = focused.diagnostics['query_tokens']
        report['citation_diagnostics'] = citation_diagnostics(report['generation']['answer'],report['sources'])
        return report,packed
