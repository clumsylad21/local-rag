"""Compare BM25, dense and hybrid RRF retrieval on the frozen Atlas DEVELOPMENT set only; no inference."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from src.ingestion import load_documents
from src.chunking import ChunkConfig, chunk_documents
from src.retrieval import retrieval_query, BM25Index
from src.hybrid import HybridIndex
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
    p.add_argument('--candidate-depth', type=int, default=20)
    p.add_argument('--rank-constant', type=int, default=60)
    args = p.parse_args()
    if args.candidate_depth < max(KS):
        p.error('candidate-depth must be at least 10')
    if args.rank_constant < 1:
        p.error('rank-constant must be positive')
    if args.output and args.output.exists():
        p.error('Output already exists')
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
    bm25 = BM25Index(chunks, include_headings=not args.no_headings)
    bm25_build_ms = (perf_counter() - t) * 1000
    t = perf_counter()
    encoder = MiniLMEncoder(args.model_dir, threads=args.threads)
    load_ms = (perf_counter() - t) * 1000
    t = perf_counter()
    index = DenseIndex(chunks, encoder, include_headings=not args.no_headings, batch_size=args.batch_size)
    build_ms = (perf_counter() - t) * 1000
    hybrid = HybridIndex(bm25, index, candidate_depth=args.candidate_depth, rank_constant=args.rank_constant)
    hybrid.search('Local hardware documentation', top_k=1)  # warmup
    rows = []
    methods = ('bm25', 'dense', 'hybrid')
    for r in records:
        query = retrieval_query(r['question'], r['history'])
        lexical, dense, fused, timings = hybrid.search_components(query, top_k=max(KS))
        ranks = dict(zip(methods, (lexical, dense, fused)))
        def pack(hits):
            return [{'chunk_id': h.chunk.chunk_id, 'source_path': h.chunk.source_path,
                     'char_start': h.chunk.char_start, 'char_end': h.chunk.char_end,
                     'score': h.score} for h in hits]
        # Union diagnostic has variable depth <=10; not a fair top-5 competitor.
        union = list({h.chunk.chunk_id: h.chunk for h in (*lexical[:5], *dense[:5])}.values())
        metrics = {m: score_ranking([h.chunk for h in hits], r['evidence_groups'], KS)
                   for m, hits in ranks.items()} if r['answerable'] else None
        union_metrics = score_ranking(union, r['evidence_groups'], (len(union),))[str(len(union))] if r['answerable'] and union else None
        rows.append({'id': r['id'], 'question': r['question'], 'category': r['category'],
                     'answerable': r['answerable'], 'metrics': metrics, 'timings': timings,
                     'dense_timings': dict(index.last_stats), 'union_top5_size':len(union),
                     'union_top5_metrics':union_metrics,
                     'hits': {m:pack(hits) for m,hits in ranks.items()}})
    answerable = [r for r in rows if r['answerable']]
    def summarize(rs):
        return {m: {str(k): {key:mean(r['metrics'][m][str(k)][key] for r in rs)
                            for key in ('recall','complete','rr')} for k in KS} for m in methods}
    summary = summarize(answerable)
    categories = defaultdict(list)
    for r in answerable:
        categories[r['category']].append(r)
    by_category = {c:summarize(rs) for c,rs in sorted(categories.items())}
    print(f'Dev: {len(rows)} questions; {len(answerable)} answerable; {len(rows)-len(answerable)} unanswerable excluded')
    print(f'Chunks: {len(chunks)} | RRF constant: {args.rank_constant} | candidate depth per method: {args.candidate_depth}')
    print(f'Ingestion: {ingestion_ms:.3f} ms | Chunking: {chunking_ms:.3f} ms | BM25 build: {bm25_build_ms:.3f} ms | Model load: {load_ms:.3f} ms | Dense build: {build_ms:.3f} ms')
    med = {key:median(r['timings'][key] for r in rows) for key in rows[0]['timings']}
    print('Median timings (one search per question): ' + ' | '.join(f'{key}: {v:.3f} ms' for key,v in med.items()))
    for m in methods:
        print(f'\n{m.upper()}\n k     Group recall    Complete     MRR@k')
        for k, val in summary[m].items():
            print(f'{k:>2s}     {val["recall"]:>11.2%}    {val["complete"]:>8.2%}    {val["rr"]:7.4f}')
    print('\nCategory (answerable)               n       BM25@5      Dense@5     Hybrid@5')
    for c,vals in by_category.items():
        print(f'{c:32s} {len(categories[c]):3d}    ' + '    '.join(f'{vals[m]["5"]["recall"]:8.2%}' for m in methods))
    print('\nIncomplete hybrid evidence at k=5:')
    for r in answerable:
        if not r['metrics']['hybrid']['5']['complete']:
            print(f'{r["id"]}: {r["metrics"]["hybrid"]["5"]["recall"]:.2%} | {r["question"]}')
    print('\nTop-5 union diagnostic (up to 10 unique chunks, not a ranking):')
    union_summary = {key:mean(r['union_top5_metrics'][key] if r['union_top5_metrics'] else 0 for r in answerable) for key in ('recall','complete')}
    print(f'Group recall: {union_summary["recall"]:.2%} | Complete: {union_summary["complete"]:.2%}')
    print('No held-out questions read; no LLM generation or answer scoring.')
    if args.output:
        report = {'method':'hybrid_comparison','split':'dev','dev_sha256':sha(dev_raw),
                  'corpus_manifest_sha256':sha(corpus_raw),
                  'config':{'max_chars':args.max_chars,'overlap_chars':args.overlap_chars,
                            'include_headings':not args.no_headings,'threads':args.threads,
                            'batch_size':args.batch_size,'k1':1.2,'b':.75,'history':'prior_user_messages',
                            'candidate_depth':args.candidate_depth,'rank_constant':args.rank_constant},
                  'model':encoder.manifest,'packages':{n:metadata.version(n) for n in ('numpy','onnxruntime','tokenizers')},
                  'chunks':len(chunks),'ingestion_ms':ingestion_ms,'chunking_ms':chunking_ms,
                  'bm25_build_ms':bm25_build_ms,'load_ms':load_ms,'dense_build_ms':build_ms,
                  'embedding_build_stats':index.build_stats,'median_timings':med,
                  'summary':summary,'categories':by_category,'union_top5_summary':union_summary,'questions':rows}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x',encoding='utf-8',newline='\n') as f:
            json.dump(report,f,ensure_ascii=False,indent=2)
            f.write('\n')
        print('Saved:',args.output)


if __name__ == '__main__':
    main()
