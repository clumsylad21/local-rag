"""Deterministic, source-preserving character-budget chunking."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import re
from typing import Iterable, Iterator

from src.ingestion import Document


# Baseline configuration, not a tuned optimum. Immutable defaults are safe to reuse.
@dataclass(frozen=True, slots=True)
class ChunkConfig:
    # Character budgets are not tokenizer limits; embedding inputs are checked separately.
    max_chars: int = 700
    overlap_chars: int = 120

    # Called by the generated dataclass initializer; validate before chunking starts.
    def __post_init__(self):
        if type(self.max_chars) is not int or self.max_chars < 32:
            raise ValueError('max_chars must be an integer >= 32')
        # Keep overlap below half a window to limit redundancy and ensure progress.
        if type(self.overlap_chars) is not int or not 0 <= self.overlap_chars < self.max_chars // 2:
            raise ValueError('overlap_chars must be an integer in [0, max_chars // 2)')


# Searchable source interval. text must equal the original document slice
# [char_start:char_end]; headings are separate metadata used to enrich ranking.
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


# Recognize ATX heading levels (1-6) and capture their names.
_HEADING = re.compile(r'^[ ]{0,3}(#{1,6})[ \t]+(.+?)\s*$')
# Recognize backtick/tilde fences so code contents do not introduce sections.
_FENCE = re.compile(r'^[ ]{0,3}(`{3,}|~{3,})(.*)$')
# Match blank-line separators, including whitespace and LF/CRLF/CR sequences.
_BLANK = re.compile(r'(?:\r\n|\n|\r)[ \t]*(?:(?:\r\n|\n|\r)[ \t]*)+')


# Stage 1: yield (start, end, heading path) for each logical document section.
# All positions refer to the complete original document, not a normalized copy.
def _sections(doc: Document) -> Iterator[tuple[int, int, tuple[str, ...]]]:
    """ATX Markdown headings only; keep source slices intact, ignore fenced code."""
    text = doc.text
    # Plain text has no inferred heading hierarchy; windowing still splits it later.
    if not doc.source_path.lower().endswith('.md'):
        yield 0, len(text), ()
        return
    # start tracks the section beginning; offset tracks the current line beginning.
    # stack stores (heading level, name); fence stores the active code delimiter.
    start = offset = 0
    stack: list[tuple[int, str]] = []
    has_body = False
    fence: str | None = None
    # Parse a cleaned view of each line while advancing by its original length.
    for line in text.splitlines(keepends=True):
        clean = line.rstrip('\r\n')
        # Ignore a leading BOM only for matching, not for offset calculation.
        if offset == 0:
            clean = clean.lstrip('\ufeff')
        match_fence = _FENCE.match(clean)
        # Code comments inside a fence must not be mistaken for Markdown headings.
        if fence is not None:
            # Close only on the same delimiter, sufficient length and no trailing text.
            if match_fence and match_fence[1][0] == fence[0] and len(match_fence[1]) >= len(fence) and not match_fence[2].strip():
                fence = None
            has_body = True
        elif match_fence:
            fence = match_fence[1]
            has_body = True
        elif (heading := _HEADING.match(clean)):
            # Keep adjacent headings together until body text has been encountered.
            if has_body:
                # Emit the old heading hierarchy before processing the new heading.
                yield start, offset, tuple(name for _, name in stack)
                start = offset
                has_body = False
            # Count hashes for heading depth; strip optional closing hashes from metadata.
            level = len(heading[1])
            name = re.sub(r'[ \t]+#+[ \t]*$', '', heading[2]).strip()
            # Pop sibling and deeper headings; retain ancestors of the new heading.
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, name))
        # Nonblank ordinary lines establish body content; blank lines do not.
        elif clean.strip():
            has_body = True
        offset += len(line)
    # Flush the last section, which has no subsequent heading to trigger a yield.
    if start < len(text):
        yield start, len(text), tuple(name for _, name in stack)


# Stage 2: yield bounded (lo, hi) slices inside one section. Prefer section end,
# then a paragraph break in the latter half, then whitespace, then a hard cut.
# Overlap only on fallback cuts; all offsets stay in original document coordinates.
def _windows(text: str, start: int, end: int, config: ChunkConfig) -> Iterator[tuple[int, int]]:
    """Prefer paragraph breaks; split long paragraphs at whitespace with overlap."""
    # Blank-line breaks include their whitespace. Keep original indices, not normalized text.
    breaks = [m.end() for m in _BLANK.finditer(text, start, end)]
    # Compute the hard endpoint for this window, then choose its actual cut.
    while start < end:
        limit = min(start + config.max_chars, end)
        paragraph_cut = False
        # No split is needed if the rest of the section already fits.
        if limit == end:
            stop = end
        else:
            # bisect_right returns the insertion index after equal values; subtract 1
            # to get the last eligible break in O(log B) for B sorted break positions.
            # Select the rightmost paragraph endpoint at or before the hard limit.
            i = bisect_right(breaks, limit) - 1
            # Avoid tiny heading-only chunks when the next paragraph is long.
            if i >= 0 and breaks[i] >= start + config.max_chars // 2:
                stop = breaks[i]
                paragraph_cut = True
            else:
                # Prefer whitespace near the limit; hard split if no boundary exists.
                stop = limit
                # Search backwards; j is exclusive, so j-1 is the final included char.
                for j in range(limit, start + config.max_chars // 2, -1):
                    if text[j - 1].isspace():
                        stop = j
                        break
        # Skip whitespace-only windows without modifying any retained source slice.
        if text[start:stop].strip():
            yield start, stop
        if stop == end:
            break
        # Overlap only after fallback cuts; natural paragraph boundaries need no overlap.
        if paragraph_cut or config.overlap_chars == 0:
            start = stop
        else:
            # Move forward to a word start near the requested overlap when possible.
            # Guarantee forward progress even with long unbroken strings.
            next_start = max(start + 1, stop - config.overlap_chars)
            # Move forward to a whitespace-delimited start, reducing overlap if needed.
            while next_start < stop and not text[next_start - 1].isspace():
                next_start += 1
            # If no word boundary exists in the overlap, keep the original fallback start.
            start = next_start if next_start < stop else max(start + 1, stop - config.overlap_chars)


# Stage 3: compose section/window generators and materialize one document's
# chunks with stable IDs, source slices and human-readable line intervals.
def chunk_document(doc: Document, config: ChunkConfig = ChunkConfig()) -> tuple[Chunk, ...]:
    # Precompute LF positions once to convert character offsets via binary search.
    newlines = [m.start() for m in re.finditer(r'\n', doc.text)]
    out = []
    # Consume each section and its windows lazily; never cross section boundaries.
    for start, end, headings in _sections(doc):
        for lo, hi in _windows(doc.text, start, end, config):
            # Version-sensitive identity: path-based document ID, content hash, interval.
            identity = f'{doc.document_id}:{doc.content_hash}:{lo}:{hi}'
            # Keep original text and inherited metadata; never prepend headings to this slice.
            out.append(Chunk(
                hashlib.sha256(identity.encode('ascii')).hexdigest(),
                doc.document_id, doc.source_path, doc.content_hash, doc.text[lo:hi],
                # Example: [202,711) includes character 710, not 711.
                # bisect_right(newlines, p-1) + 1 gives the line of character p.
                # Half-open character offsets; inclusive 1-based LF line numbers.
                # Count newlines strictly before lo and the last included character hi-1.
                lo, hi, bisect_right(newlines, lo - 1) + 1,
                bisect_right(newlines, hi - 2) + 1, headings,
            ))
    return tuple(out)


# Corpus entry point: sort by source path, chunk each document and flatten
# the results into the single tuple consumed by both retrieval indexes.
def chunk_documents(documents: Iterable[Document], config: ChunkConfig = ChunkConfig()) -> tuple[Chunk, ...]:
    """Retain all document provenance, including exact duplicate documents."""
    return tuple(chunk for doc in sorted(documents, key=lambda d: d.source_path)
                 for chunk in chunk_document(doc, config))
