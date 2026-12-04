"""Inspect local documents without invoking inference or retrieval."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from src.ingestion import load_documents


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/atlas_kb'))
    parser.add_argument('--verify-atlas', action='store_true', help='Verify frozen Atlas inventory and hashes')
    args = parser.parse_args()
    start = perf_counter()
    try:
        result = load_documents(args.root)
        elapsed_ms = (perf_counter() - start) * 1000
        for doc in result.documents:
            print(f'{doc.source_path:36} {doc.size_bytes:6} bytes {len(doc.text):6} chars '
                  f'{len(doc.text.split()):4} words {doc.content_hash[:12]}'
                  + (' duplicate' if doc.duplicate_of else ''))
        print(f'Documents: {len(result.documents)}')
        print(f'Unique content hashes: {len({d.content_hash for d in result.documents})}')
        print(f'Words: {sum(len(d.text.split()) for d in result.documents)}')
        print(f'Bytes: {sum(d.size_bytes for d in result.documents)}')
        print(f'Unicode characters: {sum(len(d.text) for d in result.documents)}')
        print(f'Ignored unsupported entries: {result.ignored_unsupported}')
        print(f'Issues: {len(result.issues)}')
        for issue in result.issues:
            print(f'  {issue.source_path}: {issue.reason}')
        print(f'Ingestion wall time (one run): {elapsed_ms:.3f} ms')
        if args.verify_atlas:
            manifest = json.loads(Path('docs/atlas_corpus_manifest.json').read_text(encoding='utf-8'))
            expected = {x['path']: (x['sha256'], x['bytes'], x['words_whitespace']) for x in manifest['documents']}
            actual = {'data/atlas_kb/' + d.source_path: (d.content_hash, d.size_bytes, len(d.text.split())) for d in result.documents}
            if actual != expected or result.issues or result.ignored_unsupported:
                raise ValueError('Atlas inventory or content differs from manifest')
            if any(d.text.encode('utf-8') != (args.root / d.source_path).read_bytes() for d in result.documents):
                raise ValueError('Text round-trip failed')
            print('PASS: exact Atlas inventory, SHA-256 hashes, sizes, word counts and UTF-8 round-trip.')
        return 0 if result.documents and not result.issues else 1
    except (OSError, ValueError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
