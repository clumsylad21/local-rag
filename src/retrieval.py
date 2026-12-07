"""Small, deterministic BM25 baseline for source-preserving chunks."""
# Lexical retrieval pipeline: ranking text -> tokenizer -> inverted postings and IDF.
# At query time, score only matching postings, rank them, and return original
# chunks. No model inference or answer generation is performed here.
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
from typing import Iterable
from src.chunking import Chunk

# Preserve technical compounds (AX-204, 7.3.15, AP16-3.2), plus hyphen aliases.
# Regex breakdown: [^\W_]+ matches Unicode word characters except underscores.
# The repeated optional group joins additional word segments separated by one
# dot, hyphen, underscore or slash. This keeps identifiers such as AX-204 and
# dotted versions such as 7.3.15 intact rather than splitting on punctuation.
_TERM = re.compile(r'[^\W_]+(?:[.\-_/][^\W_]+)*', re.UNICODE)


# Return lexical terms (strings), NOT MiniLM or Qwen vocabulary IDs.
# Use the same tokenizer for documents and queries so their terms agree.
def tokenize(text: str) -> list[str]:
    terms = []
    # casefold() normalizes case more broadly than lower(); finditer yields match
    # objects one by one. group() gives the complete matched compound or word.
    for match in _TERM.finditer(text.casefold()):
        term = match.group()
        terms.append(term)
        # Keep the complete compound AND emit its pieces for partial matching.
        # Example: AP16-3.2 -> ['ap16-3.2', 'ap16', '3.2']. Dots alone are not split.
        # Keep repetitions here: document-side term counts matter to BM25.
        if '-' in term or '_' in term or '/' in term:
            terms.extend(p for p in re.split(r'[-_/]', term) if p)
    return terms


# Make heading metadata searchable alongside the chunk body, e.g. a product
# name inherited from a Markdown section. Do not modify the original Chunk
# or pretend the added headings extend its source character interval.
def ranking_text(chunk: Chunk, include_headings: bool = True) -> str:
    # Heading metadata is for search only, never extra source-span coverage.
    return '\n'.join((*chunk.headings, chunk.text)) if include_headings else chunk.text


# Shared retrieval result for lexical, dense and hybrid ranking. The original
# Chunk retains identity, path, text and source offsets for downstream citations.
# frozen prevents ordinary field reassignment; slots avoids a per-instance dict.
# A relevance score is a ranking signal, not a calibrated probability.
@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    score: float


# Build an in-memory sparse inverted index once and reuse it across searches.
# For every term, store a list of (integer chunk position, term frequency).
# k1 controls term-frequency saturation; b controls length normalization.
# The defaults are a classical baseline, not experimentally optimal settings.
class BM25Index:
    def __init__(self, chunks: Iterable[Chunk], *, k1: float = 1.2,
                 b: float = 0.75, include_headings: bool = True):
        # Fail fast on nonfinite or out-of-range scoring parameters before indexing.
        if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError('Require finite k1 > 0 and 0 <= b <= 1')
        self.k1, self.b = k1, b
        # Canonical ordering by path, character start, then ID makes row positions and
        # tie-breaking independent of the caller's input order. A tuple prevents in-place
        # insertion/removal that would invalidate the positions stored in postings.
        self.chunks = tuple(sorted(chunks, key=lambda c: (c.source_path, c.char_start, c.chunk_id)))
        # Reject duplicate identities instead of silently changing corpus statistics.
        # Different chunks may still have identical or overlapping text.
        if len({c.chunk_id for c in self.chunks}) != len(self.chunks):
            raise ValueError('Duplicate chunk IDs')
        # defaultdict(list) creates an empty postings list for each new term.
        # lengths[i] records the number of emitted lexical tokens for chunk i, including
        # heading tokens, repeated terms and compound aliases.
        self.postings = defaultdict(list)
        self.lengths = []
        for i, chunk in enumerate(self.chunks):
            # Counter maps each unique term in this chunk to its occurrence count (TF).
            counts = Counter(tokenize(ranking_text(chunk, include_headings)))
            # Use sum of frequencies, not len(counts), which counts unique terms only.
            self.lengths.append(sum(counts.values()))
            # Exactly one posting per unique term/chunk pair; therefore the number of
            # postings for a term is its document frequency (DF), measured over chunks.
            for term, freq in counts.items():
                self.postings[term].append((i, freq))
        # Compute average lexical chunk length once. An empty corpus is allowed;
        # search will return no results instead of dividing by zero.
        n = len(self.chunks)
        self.avg_length = sum(self.lengths) / n if n else 0.0
        # Positive smoothed IDF = ln(1 + (N - df + 0.5)/(df + 0.5)).
        # Rare terms receive more weight; common terms retain small positive weights.
        # log1p is numerically accurate for small arguments. Precompute because IDF
        # depends on the indexed corpus, not the query.
        self.idf = {term: math.log1p((n - len(rows) + .5) / (len(rows) + .5))
                    for term, rows in self.postings.items()}

    # Rank candidates by BM25, without rescanning or retokenizing the corpus.
    # For unique query term t and chunk d, contribution is:
    # IDF(t) * f(t,d)*(k1+1) / (f(t,d)+k1*(1-b+b*len(d)/avgdl)).
    # Sum contributions over query terms. No relevance threshold is applied.
    def search(self, query: str, top_k: int = 5) -> tuple[SearchHit, ...]:
        # Exact type check rejects bool (a subclass of int); require positive K.
        if type(top_k) is not int or top_k <= 0:
            raise ValueError('top_k must be a positive integer')
        # No searchable tokens means no hits and no safe length-normalization divisor.
        if not self.avg_length:
            return ()
        # Sparse accumulator: unseen chunk positions start at 0.0. Only chunks with
        # matching postings acquire scores; no zero-score filler results.
        scores = defaultdict(float)
        # One contribution per unique query term; sort for stable floating-point addition.
        # Deduplicate query terms (no query-frequency weighting); stable iteration
        # order avoids run-to-run changes in floating-point addition order.
        for term in sorted(set(tokenize(query))):
            # get() avoids inserting a missing term into the defaultdict during search.
            # Only visit chunks containing the current term.
            for i, freq in self.postings.get(term, ()):
                # Relative length = len(d)/avgdl. At b=0 ignore length; at b=1 use full
                # relative-length normalization. For equal TF, shorter chunks score higher
                # when b>0. An average-length chunk has norm=k1.
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                # TF factor has diminishing returns and approaches k1+1 at fixed length.
                # Multiply by IDF and add to the chunk's existing contributions.
                scores[i] += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
        # Descending score via negative key; ascending canonical position breaks ties.
        # Full candidate sort is sufficient for 117 chunks; slice to at most K hits.
        # Query cost is roughly tokenization + sum of query-term posting lengths
        # plus sorting M matching chunks (O(M log M)); no dense N-by-V matrix.
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
        # Return original chunks, not heading-enriched ranking text; preserve provenance.
        return tuple(SearchHit(self.chunks[i], scores[i]) for i in ranked)


# Lightweight conversational baseline: include only preceding user messages,
# then the current question. This supplies context for pronouns without an
# extra LLM rewriting call and avoids directly recycling generated answers.
# It does not resolve references or prevent topic drift; token budgeting and
# history selection belong to the higher-level RAG orchestration.
def retrieval_query(question: str, history: list[dict]) -> str:
    """Fixed baseline: previous user messages plus current question; no answer keys."""
    # Generator filters messages by role; * unpacks their contents into the list.
    # Newlines separate messages; the current question remains last.
    return '\n'.join([*(m['content'] for m in history if m['role'] == 'user'), question])
