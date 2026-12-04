# Chunking — Phase C

The baseline uses contiguous original Unicode character slices, with a 700-character
hard limit and a 120-character requested overlap when splitting inside a paragraph.
These are configurable starting points, not tuned optima. Markdown ATX headings
form sections; the heading hierarchy is stored separately, and ordinary fenced code
blocks do not introduce sections. Plain text uses blank-line paragraph boundaries,
not guessed heading semantics. Adjacent Markdown headings without body text are
kept with the following section. A preferred paragraph break in the latter half
of the window avoids splitting a paragraph when possible. Otherwise the cut is
near whitespace, with overlap to preserve some context. Unbroken strings are
hard split to guarantee progress. Overlap is approximate, not applied at preferred
paragraph or section boundaries. A short paragraph can be split when its following
paragraph cannot fit; this is a simple heuristic, not a full Markdown parser.

Each chunk contains its original text, root-relative source path, parent document ID,
content hash, zero-based half-open character offsets, one-based inclusive LF-based
line numbers, and heading path. CRLF is preserved; LF defines line numbering, consistent
with the frozen Atlas benchmark. IDs hash document ID, content hash and interval.
Exact duplicate documents remain separately traceable; evidence deduplication is deferred.
Non-whitespace source characters are covered; standalone whitespace-only windows may
be omitted. No model calls or network access are required.

Character count is NOT token count. Dense retrieval must tokenize the full embedding
input (including any heading prefix and special tokens) with the selected embedding
model, and reject or re-split inputs exceeding its real sequence limit; never silently
truncate. Generation separately uses the existing LlamaClient exact prompt budget.
Heading metadata is not part of the original source slice; if used for ranking it
must not be treated as additional span coverage.

For Atlas evaluation prepend `data/atlas_kb/` to the root-relative path before matching
gold annotations. Compare unions of source intervals, not raw chunk IDs. This phase
only checks source coverage, not retrieval quality. No held-out questions are used.

Run `python -m scripts.inspect_chunking --sample 2` and
`python -m unittest discover -s tests -v` from the repository root.
