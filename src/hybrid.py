"""Rank-only fusion of two independently ranked lists of SearchHit objects."""
# Hybrid retrieval reuses BM25 and DenseIndex; it neither builds a third
# corpus index nor invokes an additional model. Fuse by rank, not raw score.
from time import perf_counter
from src.retrieval import SearchHit


# Equal-weight RRF: for each chunk, sum 1/(c + rank) over both lists.
# Ranks are one-based; a missing candidate contributes zero. BM25 and cosine
# scores have incompatible scales, so hit.score is deliberately ignored.
# Larger c flattens relative rank weights, favoring cross-retriever agreement;
# smaller c rewards early positions more. Neither RRF nor raw scores are
# calibrated probabilities. The caller must supply already ranked lists.
def reciprocal_rank_fusion(lexical, dense, *, top_k=5, rank_constant=60):
    # Require positive integer parameters; exact type checks also reject bool.
    if type(top_k) is not int or top_k < 1:
        raise ValueError('top_k must be a positive integer')
    if type(rank_constant) is not int or rank_constant < 1:
        raise ValueError('rank_constant must be a positive integer')
    # Two dictionaries keyed by chunk_id: accumulated scores and original chunks.
    # Store object references rather than copying document text; preserve provenance.
    scores, chunks = {}, {}
    # Process each ranked list independently. A shared ID may earn one contribution
    # from each retriever, but must not earn two from the same retriever.
    for ranking in (lexical, dense):
        # Reset per list, not globally, so valid cross-list overlap is allowed.
        seen = set()
        # enumerate(..., 1) implements one-based ranks. Never use raw hit.score.
        for rank, hit in enumerate(ranking, 1):
            c = hit.chunk
            # Use source-preserving identity, not filename or text; different passages in
            # one document must remain separate candidates.
            key = c.chunk_id
            # Fail fast on duplicated IDs within a list to avoid inflating fusion scores.
            if key in seen:
                raise ValueError('Duplicate chunk ID within ranking')
            seen.add(key)
            # Dataclass equality checks chunk fields, not object identity. Equal IDs
            # with inconsistent source/text/offsets must not silently merge.
            if key in chunks and chunks[key] != c:
                raise ValueError('Conflicting chunks with same ID')
            chunks[key] = c
            # Accumulate one contribution per list. Example: rank 2 in both lists at
            # c=60 yields 2/62, greater than a single rank-1 hit (1/61). Consensus can
            # also demote a correct passage found strongly by only one retriever.
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank_constant + rank)
    # Rank unique IDs by descending RRF score, then canonical source path/start/ID.
    # Full sort is cheap: for C candidates per method, U<=2C unique candidates,
    # expected O(C + U log U) fusion work and O(U) extra storage (treating
    # key operations/chunk comparisons as constant-sized). Return at most top_k.
    order = sorted(scores, key=lambda key: (-scores[key], chunks[key].source_path,
                                           chunks[key].char_start, key))[:top_k]
    # Shared SearchHit contract: original chunk with its new fused score.
    return tuple(SearchHit(chunks[key], scores[key]) for key in order)


# Composition: coordinate already constructed retrievers via their search API.
# Both indexes can be reused for other policies without duplicating vectors.
class HybridIndex:
    def __init__(self, bm25, dense, *, candidate_depth=20, rank_constant=60):
        if type(candidate_depth) is not int or candidate_depth < 1:
            raise ValueError('candidate_depth must be a positive integer')
        if type(rank_constant) is not int or rank_constant < 1:
            raise ValueError('rank_constant must be a positive integer')
        # Both indexes must represent the same canonical chunk tuple. This catches
        # inconsistent corpus contents at construction, not later filesystem edits.
        if bm25.chunks != dense.chunks:
            raise ValueError('Indexes must represent identical chunks')
        # Keep references to both indexes. The class default is candidate depth 20;
        # src/engine.py explicitly builds depth-10 and depth-20 wrappers and defaults
        # to policy depth 10, final top_k 5, rank constant 60.
        # Recorded dev group recall@5: BM25 87.88%, dense 85.61%, RRF(60,20) 92.42%,
        # RRF(10,20) 92.42%, RRF(60,10) 96.97% (21/22 complete = 95.45%).
        # In D007, correct dense rank 2 evidence moved from fused rank 6 to 4 when
        # depth fell from 20 to 10: weak consensus contributions were removed.
        # Depth 20 still achieved 100% recall@10 vs 96.97% at depth 10. This is
        # a small dev-set tradeoff, not proof that depth 10 is universally optimal.
        self.bm25, self.dense = bm25, dense
        self.candidate_depth, self.rank_constant = candidate_depth, rank_constant

    # Expose intermediate rankings and timings for diagnostics and evaluation.
    # Candidate depth limits each input list; final top_k limits fused output.
    # A deeper pool may recover useful overlap or promote weak consensus.
    def search_components(self, query, top_k=5):
        # Require 1 <= top_k <= candidate_depth. This policy also prevents requesting
        # a final result depth larger than either component's configured pool.
        if type(top_k) is not int or not 1 <= top_k <= self.candidate_depth:
            raise ValueError('Require 1 <= top_k <= candidate_depth')
        t = perf_counter()
        # Forward the same query to both methods, at candidate_depth rather than
        # top_k. BM25 may return fewer candidates when lexical matches are exhausted.
        lexical = self.bm25.search(query, top_k=self.candidate_depth)
        t1 = perf_counter()
        # Run sequentially for simple measurement; no parallel speedup was tested.
        # Dense search normally fills its candidate pool even for unrelated queries.
        dense = self.dense.search(query, top_k=self.candidate_depth)
        t2 = perf_counter()
        # Fuse candidate lists and only then apply the final top-K cutoff.
        fused = reciprocal_rank_fusion(lexical, dense, top_k=top_k, rank_constant=self.rank_constant)
        t3 = perf_counter()
        # perf_counter differences are seconds; convert to ms. For one query the
        # three timed intervals sum to total_ms, but separate medians need not add.
        # Dev baseline: ~0.072 ms fusion vs ~5.108 ms total median (depth 20);
        # selected depth 10: ~0.046 ms fusion vs ~5.044 ms total median.
        # These are saved observations, not controlled repeated latency guarantees.
        return lexical, dense, fused, {'bm25_ms': (t1-t)*1000, 'dense_ms': (t2-t1)*1000,
                                      'fusion_ms': (t3-t2)*1000, 'total_ms': (t3-t)*1000}

    # Public retriever interface returns only fused hits (tuple element 2).
    # Evaluation can call search_components to inspect both inputs and timings.
    def search(self, query, top_k=5):
        return self.search_components(query, top_k)[2]
