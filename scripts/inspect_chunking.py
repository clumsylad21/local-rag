"""Inspect chunk sizes and source provenance without running retrieval or inference."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

from src.ingestion import load_documents
from src.chunking import ChunkConfig, chunk_documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/atlas_kb'))
    parser.add_argument('--max-chars', type=int, default=700)
    parser.add_argument('--overlap-chars', type=int, default=120)
    parser.add_argument('--sample', type=int, default=0)
    args = parser.parse_args()
    config = ChunkConfig(args.max_chars, args.overlap_chars)
    result = load_documents(args.root)
    if not result.documents or result.issues:
        raise SystemExit(f'Cannot inspect: {result.issues or "no documents"}')
    start = perf_counter()
    chunks = chunk_documents(result.documents, config)
    ms = (perf_counter() - start) * 1000
    groups = defaultdict(list)
    for c in chunks:
        groups[c.document_id].append(c)
    for doc in result.documents:
        intervals = groups[doc.document_id]
        cursor = 0
        for c in intervals:
            if c.text != doc.text[c.char_start:c.char_end] or len(c.text) > config.max_chars:
                raise RuntimeError('Invalid chunk provenance or size')
            if c.char_start > cursor and doc.text[cursor:c.char_start].strip():
                raise RuntimeError('Non-whitespace coverage gap')
            cursor = max(cursor, c.char_end)
        if doc.text[cursor:].strip():
            raise RuntimeError('Non-whitespace coverage gap at end')
        print(f'{doc.source_path:36} {len(intervals):3} chunks')
    if len({c.chunk_id for c in chunks}) != len(chunks):
        raise RuntimeError('Duplicate chunk IDs')
    sizes = [len(c.text) for c in chunks]
    words = [len(c.text.split()) for c in chunks]
    print(f'Documents: {len(result.documents)}')
    print(f'Chunks: {len(chunks)}')
    print(f'Config: max_chars={config.max_chars}, overlap_chars={config.overlap_chars}')
    print(f'Characters per chunk: min={min(sizes)}, median={median(sizes):g}, max={max(sizes)}')
    print(f'Words per chunk: min={min(words)}, median={median(words):g}, max={max(words)}')
    print(f'Chunk characters / source characters: {sum(sizes)/sum(len(d.text) for d in result.documents):.3f}x')
    print(f'Chunking wall time (one run): {ms:.3f} ms')
    for c in chunks[:max(0,args.sample)]:
        print(f'\n--- {c.source_path} lines {c.line_start}-{c.line_end} [{c.char_start},{c.char_end}) ---')
        print('Headings:', ' > '.join(c.headings) or '(none)')
        print(c.text)
    print('PASS: exact source slices, size bounds, unique IDs, non-whitespace coverage.')


if __name__ == '__main__':
    main()
