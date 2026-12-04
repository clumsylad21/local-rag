"""Deterministic, source-preserving character-budget chunking."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import re
from typing import Iterable, Iterator

from src.ingestion import Document


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    max_chars: int = 700
    overlap_chars: int = 120

    def __post_init__(self):
        if type(self.max_chars) is not int or self.max_chars < 32:
            raise ValueError('max_chars must be an integer >= 32')
        if type(self.overlap_chars) is not int or not 0 <= self.overlap_chars < self.max_chars // 2:
            raise ValueError('overlap_chars must be an integer in [0, max_chars // 2)')


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    source_path: str
    content_hash: str
    text: str
    char_start: int
    char_end: int
    line_start: int
    line_end: int
    headings: tuple[str, ...]


_HEADING = re.compile(r'^[ ]{0,3}(#{1,6})[ \t]+(.+?)\s*$')
_FENCE = re.compile(r'^[ ]{0,3}(`{3,}|~{3,})(.*)$')
_BLANK = re.compile(r'(?:\r\n|\n|\r)[ \t]*(?:(?:\r\n|\n|\r)[ \t]*)+')


def _sections(doc: Document) -> Iterator[tuple[int, int, tuple[str, ...]]]:
    """ATX Markdown headings only; keep source slices intact, ignore fenced code."""
    text = doc.text
    if not doc.source_path.lower().endswith('.md'):
        yield 0, len(text), ()
        return
    start = offset = 0
    stack: list[tuple[int, str]] = []
    has_body = False
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        clean = line.rstrip('\r\n')
        if offset == 0:
            clean = clean.lstrip('\ufeff')
        match_fence = _FENCE.match(clean)
        if fence is not None:
            if match_fence and match_fence[1][0] == fence[0] and len(match_fence[1]) >= len(fence) and not match_fence[2].strip():
                fence = None
            has_body = True
        elif match_fence:
            fence = match_fence[1]
            has_body = True
        elif (heading := _HEADING.match(clean)):
            if has_body:
                yield start, offset, tuple(name for _, name in stack)
                start = offset
                has_body = False
            level = len(heading[1])
            name = re.sub(r'[ \t]+#+[ \t]*$', '', heading[2]).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, name))
        elif clean.strip():
            has_body = True
        offset += len(line)
    if start < len(text):
        yield start, len(text), tuple(name for _, name in stack)


def _windows(text: str, start: int, end: int, config: ChunkConfig) -> Iterator[tuple[int, int]]:
    """Prefer paragraph breaks; split long paragraphs at whitespace with overlap."""
    # Blank-line breaks include their whitespace. Keep original indices, not normalized text.
    breaks = [m.end() for m in _BLANK.finditer(text, start, end)]
    while start < end:
        limit = min(start + config.max_chars, end)
        paragraph_cut = False
        if limit == end:
            stop = end
        else:
            i = bisect_right(breaks, limit) - 1
            # Avoid tiny heading-only chunks when the next paragraph is long.
            if i >= 0 and breaks[i] >= start + config.max_chars // 2:
                stop = breaks[i]
                paragraph_cut = True
            else:
                stop = limit
                for j in range(limit, start + config.max_chars // 2, -1):
                    if text[j - 1].isspace():
                        stop = j
                        break
        if text[start:stop].strip():
            yield start, stop
        if stop == end:
            break
        if paragraph_cut or config.overlap_chars == 0:
            start = stop
        else:
            # Move forward to a word start near the requested overlap when possible.
            next_start = max(start + 1, stop - config.overlap_chars)
            while next_start < stop and not text[next_start - 1].isspace():
                next_start += 1
            start = next_start if next_start < stop else max(start + 1, stop - config.overlap_chars)


def chunk_document(doc: Document, config: ChunkConfig = ChunkConfig()) -> tuple[Chunk, ...]:
    newlines = [m.start() for m in re.finditer(r'\n', doc.text)]
    out = []
    for start, end, headings in _sections(doc):
        for lo, hi in _windows(doc.text, start, end, config):
            identity = f'{doc.document_id}:{doc.content_hash}:{lo}:{hi}'
            out.append(Chunk(
                hashlib.sha256(identity.encode('ascii')).hexdigest(),
                doc.document_id, doc.source_path, doc.content_hash, doc.text[lo:hi],
                lo, hi, bisect_right(newlines, lo - 1) + 1,
                bisect_right(newlines, hi - 2) + 1, headings,
            ))
    return tuple(out)


def chunk_documents(documents: Iterable[Document], config: ChunkConfig = ChunkConfig()) -> tuple[Chunk, ...]:
    """Retain all document provenance, including exact duplicate documents."""
    return tuple(chunk for doc in sorted(documents, key=lambda d: d.source_path)
                 for chunk in chunk_document(doc, config))
