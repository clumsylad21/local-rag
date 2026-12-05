"""Optional query-level cosine gate. Disabled unless explicitly calibrated/enabled."""
from dataclasses import dataclass
import math


def validate_threshold(threshold):
    if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not -1 <= threshold <= 1):
        raise ValueError('Expected None (disabled) or a finite cosine threshold in [-1, 1]')
    return threshold


def passes_gate(score, threshold):
    validate_threshold(threshold)
    if score is not None and not math.isfinite(score):
        raise ValueError('Non-finite dense score')
    return threshold is None or (score is not None and score >= threshold)


class RelevanceGateIndex:
    """Wrap the existing hybrid index. No extra embedding or retrieval pass.

    An empty result uses the existing RAG no-evidence path (no completion).
    Per-request wrapper; do not share diagnostics across concurrent requests.
    """
    def __init__(self, index, threshold=None):
        self.index = index
        self.threshold = validate_threshold(threshold)
        self.diagnostics = None

    def search(self, query, top_k=5):
        lexical, dense, fused, timings = self.index.search_components(query, top_k=top_k)
        score = max((h.score for h in dense), default=None)
        accepted = passes_gate(score, self.threshold)
        self.diagnostics = {'threshold': self.threshold, 'max_cosine': score,
                            'max_bm25': max((h.score for h in lexical), default=None),
                            'accepted': accepted, 'enabled': self.threshold is not None,
                            'retrieval_ms': timings['total_ms']}
        return fused if accepted else ()


def answer_gated(engine, question, history=(), *, threshold=None, policy=None,
                 short_circuit_empty=False):
    """Opt-in adapter for Prompt5, retaining its query construction and packing.

    Legacy behavior is preserved unless short_circuit_empty is enabled.
    Rejected queries never call model completion.
    """
    from src.engine import POLICIES
    from src.embeddings import MAX_TOKENS
    from src.rag import answer_question
    from src.quality import citation_diagnostics
    policy = POLICIES['prompt5'] if policy is None else policy
    index = RelevanceGateIndex(engine.indexes[policy.depth], threshold)
    report, packed = answer_question(engine.client, index, question, history,
        top_k=policy.top_k, max_tokens=policy.max_tokens,
        evidence_budget=policy.evidence_budget, system_prompt=policy.system_prompt,
        history_budget=policy.history_budget, query_token_count=engine.count_query,
        query_token_limit=MAX_TOKENS, short_circuit_empty=short_circuit_empty)
    report['relevance_gate'] = index.diagnostics
    report['citation_diagnostics'] = citation_diagnostics(report['generation']['answer'], report['sources'])
    return report, packed
