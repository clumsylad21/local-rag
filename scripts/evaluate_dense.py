"""Evaluate dense retrieval on the frozen Atlas DEVELOPMENT set only; no inference."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from src.ingestion import load_documents
from src.chunking import ChunkConfig, chunk_documents
from src.retrieval import retrieval_query
from src.embeddings import MiniLMEncoder, DenseIndex, MODEL_DIR
import importlib.metadata as metadata
from src.retrieval_metrics import score_ranking

KS = (1, 3, 5, 10)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--max-chars', type=int, default=700)
    p.add_argument('--overlap-chars', type=int, default=120)
    p.add_argument('--no-headings', action='store_true')
    p.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--output', type=Path, help='Optional new JSON report; refuses overwrite')
    args = p.parse_args()
    manifest = json.loads(Path('evaluation/manifest.json').read_bytes())
    corpus_raw = Path('docs/atlas_corpus_manifest.json').read_bytes()
    dev_raw = Path('evaluation/dev.jsonl').read_bytes()
    if sha(corpus_raw) != manifest['corpus_manifest_sha256'] or sha(dev_raw) != manifest['files']['dev.jsonl']:
        raise SystemExit('Corpus or development manifest hash mismatch')
    records = [json.loads(line) for line in dev_raw.splitlines()]
    if len(records) != manifest['split_counts']['dev'] or any(r['split'] != 'dev' for r in records):
        raise SystemExit('Unexpected development split')
    t = perf_counter()
    ingested = load_documents('data/atlas_kb')
    ingestion_ms = (perf_counter() - t) * 1000
    expected = {x['path']: x['sha256'] for x in json.loads(corpus_raw)['documents']}
    actual = {'data/atlas_kb/' + d.source_path: d.content_hash for d in ingested.documents}
    if expected != actual or ingested.issues or ingested.ignored_unsupported:
        raise SystemExit('Unexpected knowledge corpus')
    t = perf_counter()
    chunks = chunk_documents(ingested.documents, ChunkConfig(args.max_chars, args.overlap_chars))
    chunking_ms = (perf_counter() - t) * 1000
    t = perf_counter()
    encoder = MiniLMEncoder(args.model_dir, threads=args.threads)
    load_ms = (perf_counter() - t) * 1000
    t = perf_counter()
    index = DenseIndex(chunks, encoder, include_headings=not args.no_headings, batch_size=args.batch_size)
    build_ms = (perf_counter() - t) * 1000
    # Warm up one query; excluded from measured searches.
    index.search("Local hardware documentation", top_k=1)
    rows = []
    for r in records:
        t = perf_counter()
        hits = index.search(retrieval_query(r['question'], r['history']), top_k=max(KS))
        search_ms = (perf_counter() - t) * 1000
        metrics = score_ranking([h.chunk for h in hits], r['evidence_groups'], KS) if r['answerable'] else None
        rows.append({'id': r['id'], 'category': r['category'], 'answerable': r['answerable'],
                     'question': r['question'], 'metrics': metrics, 'search_ms': search_ms, 'dense_timings': dict(index.last_stats),
                     'hits': [{'chunk_id': h.chunk.chunk_id, 'source_path': h.chunk.source_path,
                               'char_start': h.chunk.char_start, 'char_end': h.chunk.char_end,
                               'score': h.score} for h in hits]})
    answerable = [r for r in rows if r['answerable']]
    def summarize(rs):
        return {str(k): {key: mean(r['metrics'][str(k)][key] for r in rs)
                         for key in ('recall', 'complete', 'rr')} for k in KS}
    summary = summarize(answerable)
    categories = defaultdict(list)
    for row in answerable:
        categories[row['category']].append(row)
    by_category = {c: summarize(rs) for c, rs in sorted(categories.items())}
    print(f'Dev: {len(rows)} questions; {len(answerable)} answerable; {len(rows)-len(answerable)} unanswerable excluded from relevance metrics')
    print(f'Chunks: {len(chunks)} | Matrix: {index.matrix.shape} | Vector bytes: {index.matrix.nbytes}')
    lengths = index.build_stats['token_lengths']
    print(f'Embedding input tokens: min={min(lengths)}, median={median(lengths)}, max={max(lengths)} (limit 256; no truncation)')
    print(f'Ingestion: {ingestion_ms:.3f} ms | Chunking: {chunking_ms:.3f} ms | Model load/verification: {load_ms:.3f} ms | Dense build: {build_ms:.3f} ms')
    print(f'Median search: {median(r["search_ms"] for r in rows):.3f} ms (one search per question)')
    print(f'Median query embedding: {median(r["dense_timings"]["query_embedding_ms"] for r in rows):.3f} ms | vector search: {median(r["dense_timings"]["vector_search_ms"] for r in rows):.3f} ms')
    print(' k     Group recall    Complete     MRR@k')
    for k, m in summary.items():
        print(f'{k:>2s}     {m["recall"]:>11.2%}    {m["complete"]:>8.2%}    {m["rr"]:7.4f}')
    print('\nCategory (answerable)               n    Recall@5    Complete@5')
    for c, m in by_category.items():
        print(f'{c:32s} {len(categories[c]):3d}    {m["5"]["recall"]:8.2%}    {m["5"]["complete"]:10.2%}')
    print('\nIncomplete evidence at k=5:')
    for row in answerable:
        if not row['metrics']['5']['complete']:
            print(f'{row["id"]}: {row["metrics"]["5"]["recall"]:.2%} | {row["question"]}')
    print('No held-out questions read; no LLM generation or answer scoring.')
    if args.output:
        report = {'method': 'dense', 'split': 'dev', 'dev_sha256': sha(dev_raw), 'corpus_manifest_sha256': sha(corpus_raw),
                  'config': {'max_chars': args.max_chars, 'overlap_chars': args.overlap_chars, 'include_headings': not args.no_headings, 'threads': args.threads, 'batch_size': args.batch_size, 'history': 'prior_user_messages'},
                  'chunks': len(chunks), 'model': encoder.manifest, 'packages': {n:metadata.version(n) for n in ('numpy','onnxruntime','tokenizers')}, 'matrix_bytes': index.matrix.nbytes, 'load_ms': load_ms, 'embedding_build_stats': index.build_stats, 'ingestion_ms': ingestion_ms, 'chunking_ms': chunking_ms, 'build_ms': build_ms,
                  'summary': summary, 'categories': by_category, 'questions': rows}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write('\n')
        print('Saved:', args.output)


if __name__ == '__main__':
    main()
