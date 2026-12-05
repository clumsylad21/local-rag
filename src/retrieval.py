"""Small, deterministic BM25 baseline for source-preserving chunks."""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
from typing import Iterable
from src.chunking import Chunk

# Preserve technical compounds (AX-204, 7.3.15, AP16-3.2), plus hyphen aliases.
_TERM = re.compile(r'[^\W_]+(?:[.\-_/][^\W_]+)*', re.UNICODE)


def tokenize(text: str) -> list[str]:
    terms = []
    for match in _TERM.finditer(text.casefold()):
        term = match.group()
        terms.append(term)
        if '-' in term or '_' in term or '/' in term:
            terms.extend(p for p in re.split(r'[-_/]', term) if p)
    return terms


def ranking_text(chunk: Chunk, include_headings: bool = True) -> str:
    # Heading metadata is for search only, never extra source-span coverage.
    return '\n'.join((*chunk.headings, chunk.text)) if include_headings else chunk.text


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    score: float


class BM25Index:
    def __init__(self, chunks: Iterable[Chunk], *, k1: float = 1.2,
                 b: float = 0.75, include_headings: bool = True):
        if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError('Require finite k1 > 0 and 0 <= b <= 1')
        self.k1, self.b = k1, b
        self.chunks = tuple(sorted(chunks, key=lambda c: (c.source_path, c.char_start, c.chunk_id)))
        if len({c.chunk_id for c in self.chunks}) != len(self.chunks):
            raise ValueError('Duplicate chunk IDs')
        self.postings = defaultdict(list)
        self.lengths = []
        for i, chunk in enumerate(self.chunks):
            counts = Counter(tokenize(ranking_text(chunk, include_headings)))
            self.lengths.append(sum(counts.values()))
            for term, freq in counts.items():
                self.postings[term].append((i, freq))
        n = len(self.chunks)
        self.avg_length = sum(self.lengths) / n if n else 0.0
        self.idf = {term: math.log1p((n - len(rows) + .5) / (len(rows) + .5))
                    for term, rows in self.postings.items()}

    def search(self, query: str, top_k: int = 5) -> tuple[SearchHit, ...]:
        if type(top_k) is not int or top_k <= 0:
            raise ValueError('top_k must be a positive integer')
        if not self.avg_length:
            return ()
        scores = defaultdict(float)
        # One contribution per unique query term; sort for stable floating-point addition.
        for term in sorted(set(tokenize(query))):
            for i, freq in self.postings.get(term, ()):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                scores[i] += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
        return tuple(SearchHit(self.chunks[i], scores[i]) for i in ranked)


def retrieval_query(question: str, history: list[dict]) -> str:
    """Fixed baseline: previous user messages plus current question; no answer keys."""
    return '\n'.join([*(m['content'] for m in history if m['role'] == 'user'), question])
