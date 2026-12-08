"""Optional query-level cosine gate. Disabled unless explicitly calibrated/enabled."""
from dataclasses import dataclass
import math


# None disables the gate. Otherwise require a finite cosine cutoff in [-1, 1].
# Reject bool explicitly because Python treats it as a subclass of int.
def validate_threshold(threshold):
    if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not -1 <= threshold <= 1):
        raise ValueError('Expected None (disabled) or a finite cosine threshold in [-1, 1]')
    return threshold


# Accept at the boundary (score >= threshold); an enabled gate rejects missing scores.
# Reject non-finite scores even if gating is disabled rather than hide invalid data.
def passes_gate(score, threshold):
    validate_threshold(threshold)
    if score is not None and not math.isfinite(score):
        raise ValueError('Non-finite dense score')
    return threshold is None or (score is not None and score >= threshold)


# Query-level gate around the existing hybrid index, not a per-passage filter.
# RRF uses relative ranks and discards similarity magnitudes, so the best RRF
# score cannot distinguish strongly relevant from unrelated dense neighbors.
# Raw maximum cosine is available from the same retrieval pass; no extra model call.
# Cosine is a relevance heuristic, not a calibrated answerability probability.
class RelevanceGateIndex:
    """Wrap the existing hybrid index. No extra embedding or retrieval pass.

    An empty result uses the existing RAG no-evidence path (no completion).
    Per-request wrapper; do not share diagnostics across concurrent requests.
    """
    # Keep a reference to the reusable index; diagnostics belong to this request only.
    def __init__(self, index, threshold=None):
        self.index = index
        self.threshold = validate_threshold(threshold)
        self.diagnostics = None

    # Obtain component rankings, fused top-k and timing in one existing search call.
    def search(self, query, top_k=5):
        lexical, dense, fused, timings = self.index.search_components(query, top_k=top_k)
        # Use maximum raw dense cosine, not fused score or a combined BM25/cosine score.
        # The normalized dense index makes dot products equivalent to cosine similarity.
        # The maximum comes from dense candidates, not necessarily a final packed passage.
        score = max((h.score for h in dense), default=None)
        accepted = passes_gate(score, self.threshold)
        # Record BM25 maximum for analysis, but it does not participate in the gate decision.
        # The recorded retrieval timing is the underlying hybrid search time.
        self.diagnostics = {'threshold': self.threshold, 'max_cosine': score,
                            'max_bm25': max((h.score for h in lexical), default=None),
                            'accepted': accepted, 'enabled': self.threshold is not None,
                            'retrieval_ms': timings['total_ms']}
        # Pass the original fused ranking unchanged or reject the whole query.
        # A high score can still accompany an absent fact or irrelevant packed evidence.
        # A low score may reject a valid exact-code query despite strong lexical evidence.
        return fused if accepted else ()


# Adapter reuses existing engine resources and the common RAG orchestrator.
# The final application explicitly enables the calibrated cutoff ~0.3311 and
# short_circuit_empty=True; this function's default remains disabled.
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
    # Wrap only the chosen index; no rebuilding or duplicated corpus embeddings.
    index = RelevanceGateIndex(engine.indexes[policy.depth], threshold)
    # Empty results invoke the existing deterministic abstention path (no completion).
    # With short-circuit enabled and no history, rejection can avoid all Qwen calls;
    # adaptive history with prior turns may already have required Qwen tokenization.
    report, packed = answer_question(engine.client, index, question, history,
        top_k=policy.top_k, max_tokens=policy.max_tokens,
        evidence_budget=policy.evidence_budget, system_prompt=policy.system_prompt,
        history_budget=policy.history_budget, query_token_count=engine.count_query,
        query_token_limit=MAX_TOKENS, short_circuit_empty=short_circuit_empty)
    # Attach query acceptance and citation syntax diagnostics; neither establishes
    # semantic support or factual correctness.
    report['relevance_gate'] = index.diagnostics
    report['citation_diagnostics'] = citation_diagnostics(report['generation']['answer'], report['sources'])
    return report, packed
