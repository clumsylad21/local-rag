"""Rank-only fusion of two independently ranked lists of SearchHit objects."""
from time import perf_counter
from src.retrieval import SearchHit


def reciprocal_rank_fusion(lexical, dense, *, top_k=5, rank_constant=60):
    if type(top_k) is not int or top_k < 1:
        raise ValueError('top_k must be a positive integer')
    if type(rank_constant) is not int or rank_constant < 1:
        raise ValueError('rank_constant must be a positive integer')
    scores, chunks = {}, {}
    for ranking in (lexical, dense):
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            c = hit.chunk
            key = c.chunk_id
            if key in seen:
                raise ValueError('Duplicate chunk ID within ranking')
            seen.add(key)
            if key in chunks and chunks[key] != c:
                raise ValueError('Conflicting chunks with same ID')
            chunks[key] = c
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank_constant + rank)
    order = sorted(scores, key=lambda key: (-scores[key], chunks[key].source_path,
                                           chunks[key].char_start, key))[:top_k]
    return tuple(SearchHit(chunks[key], scores[key]) for key in order)


class HybridIndex:
    def __init__(self, bm25, dense, *, candidate_depth=20, rank_constant=60):
        if type(candidate_depth) is not int or candidate_depth < 1:
            raise ValueError('candidate_depth must be a positive integer')
        if type(rank_constant) is not int or rank_constant < 1:
            raise ValueError('rank_constant must be a positive integer')
        if bm25.chunks != dense.chunks:
            raise ValueError('Indexes must represent identical chunks')
        self.bm25, self.dense = bm25, dense
        self.candidate_depth, self.rank_constant = candidate_depth, rank_constant

    def search_components(self, query, top_k=5):
        if type(top_k) is not int or not 1 <= top_k <= self.candidate_depth:
            raise ValueError('Require 1 <= top_k <= candidate_depth')
        t = perf_counter()
        lexical = self.bm25.search(query, top_k=self.candidate_depth)
        t1 = perf_counter()
        dense = self.dense.search(query, top_k=self.candidate_depth)
        t2 = perf_counter()
        fused = reciprocal_rank_fusion(lexical, dense, top_k=top_k, rank_constant=self.rank_constant)
        t3 = perf_counter()
        return lexical, dense, fused, {'bm25_ms': (t1-t)*1000, 'dense_ms': (t2-t1)*1000,
                                      'fusion_ms': (t3-t2)*1000, 'total_ms': (t3-t)*1000}

    def search(self, query, top_k=5):
        return self.search_components(query, top_k)[2]
