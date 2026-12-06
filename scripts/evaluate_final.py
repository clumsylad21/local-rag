"""Evaluate the frozen application, without changing its retrieval/generation path.
Run from repository root: python -m scripts.evaluate_final --split dev --output ...
Dev is a three-case runner smoke test; heldout runs all 36 records exactly once.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import math
from pathlib import Path
import platform
from statistics import mean, median
import subprocess
import sys
from types import SimpleNamespace

CHECKPOINT = '94307f32086581cc530b2c138c0419f27593c8f4'
MANIFEST_HASHES = {
    'dev': 'a4752c6ae008e70f2c9cf9aae079fba6f0b70bbbe5765f82e8fdb47dbbe1ec93',
    'heldout': '75507c093030298c5d3fa8c88810fd884502635d4c34d26e487164f39d132c8e',
    'corpus': 'e677d1d3e1677cf607e9635f3f5a061d3aa3cee33718b8583312be688e185756',
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check_checkpoint():
    def git(*args):
        return subprocess.check_output(['git', *args], text=True).strip()
    if git('rev-parse', 'HEAD') != CHECKPOINT:
        raise RuntimeError('Expected frozen application commit ' + CHECKPOINT)
    if git('status', '--porcelain', '--untracked-files=no'):
        raise RuntimeError('Tracked files changed; evaluate the frozen application only')


def load_records(split):
    manifest = json.loads(Path('evaluation/manifest.json').read_bytes())
    raw = Path(f'evaluation/{split}.jsonl').read_bytes()
    corpus = Path('docs/atlas_corpus_manifest.json').read_bytes()
    if (sha(raw) != MANIFEST_HASHES[split] or sha(raw) != manifest['files'][split+'.jsonl']
            or sha(corpus) != MANIFEST_HASHES['corpus'] or sha(corpus) != manifest['corpus_manifest_sha256']):
        raise ValueError('Frozen evaluation/corpus hash mismatch')
    expected = {d['path']: d['sha256'] for d in json.loads(corpus)['documents']}
    for path, digest in expected.items():
        if sha(Path(path).read_bytes()) != digest:
            raise ValueError(f'Source changed: {path}')
    records = [json.loads(line) for line in raw.splitlines()]
    n = 24 if split == 'dev' else 36
    if (len(records) != n or manifest['split_counts'][split] != n
            or len({r['id'] for r in records}) != n
            or any(r['split'] != split for r in records)):
        raise ValueError('Unexpected evaluation split')
    from collections import Counter
    if dict(Counter(r['category'] for r in records)) != manifest['category_counts'][split]:
        raise ValueError('Unexpected category counts')
    if split == 'dev':
        records = [next(r for r in records if r['id'] == 'D001'),
                   next(r for r in records if r['category'] == 'multi_turn'),
                   next(r for r in records if not r['answerable'])]
    elif sum(r['answerable'] for r in records) != 32:
        raise ValueError('Unexpected heldout answerable count')
    return records, expected


class RecordingIndex:
    """Observe the pre-gate fused ranking; delegate the same single search unchanged."""
    def __init__(self, index):
        self.index = index
        self.hits = None
        self.query = None
    def search_components(self, query, top_k=5):
        result = self.index.search_components(query, top_k=top_k)
        self.query = query
        self.hits = tuple(result[2])
        return result


def evaluate_one(app, observer, record):
    from src.retrieval_metrics import score_ranking, coverage
    observer.hits = None
    observer.query = None
    # Only question and the dataset's fixed non-answer-bearing history enter the engine.
    report = app.ask(record['question'], record['history'])
    if observer.hits is None:
        raise RuntimeError('Expected application retrieval to be observed')
    raw_chunks = [h.chunk for h in observer.hits]
    packed = [SimpleNamespace(**s) for s in report['sources']]
    groups = record['evidence_groups']
    ranking = score_ranking(raw_chunks, groups, (1,3,5)) if record['answerable'] else None
    packed_recall = coverage(packed, groups)/len(groups) if record['answerable'] else None
    report.update(id=record['id'], policy='application', category=record['category'],
                  question=record['question'], history=record['history'], answerable=record['answerable'],
                  expected_answer=record['expected_answer'], required_facts=record['required_facts'],
                  evidence_groups=groups, retrieval_query=observer.query,
                  raw_top5=[{'chunk_id':h.chunk.chunk_id, 'source_path':h.chunk.source_path,
                             'char_start':h.chunk.char_start, 'char_end':h.chunk.char_end,
                             'score':h.score} for h in observer.hits],
                  ranking_metrics=ranking, evidence_recall=packed_recall,
                  source_texts=[{'id':s['id'],'text':s['text']} for s in report['sources']])
    return report


def distribution(values):
    if not values:
        return None
    values = sorted(values)
    return {'n':len(values), 'mean':mean(values), 'median':median(values),
            'p95_nearest_rank':values[math.ceil(.95*len(values))-1], 'max':values[-1]}


def summarize(rows):
    a = [r for r in rows if r['answerable']]
    g = [r for r in rows if r['telemetry']['generation_attempted']]
    def metric(group, key):
        return distribution([r['telemetry'][key] for r in group if r['telemetry'][key] is not None])
    def evidence(group):
        return {'n':len(group), 'raw_recall_at_5':mean(r['ranking_metrics']['5']['recall'] for r in group) if group else None,
                'raw_complete_at_5':sum(r['ranking_metrics']['5']['complete'] for r in group),
                'mrr_at_5':mean(r['ranking_metrics']['5']['rr'] for r in group) if group else None,
                'packed_recall':mean(r['evidence_recall'] for r in group) if group else None,
                'packed_complete':sum(r['evidence_recall']==1 for r in group)}
    return {'n':len(rows), 'answerable':len(a), 'unanswerable':len(rows)-len(a),
            'evidence':evidence(a), 'evidence_by_category':{c:evidence([r for r in a if r['category']==c]) for c in sorted({r['category'] for r in a})},
            'answerable_gate_rejected':sum(not r['relevance_gate']['accepted'] for r in a),
            'unanswerable_gate_rejected':sum(not r['relevance_gate']['accepted'] for r in rows if not r['answerable']),
            'answerable_with_valid_citation_id':sum(r['citation_diagnostics']['has_valid_citation'] for r in a),
            'unknown_citation_responses':sum(bool(r['citation_diagnostics']['unknown_ids']) for r in rows),
            'limit_stops':sum(r['generation']['stop_type']=='limit' for r in rows),
            'all_request_timings':{k:metric(rows,k) for k in ('total_ms','retrieval_ms','context_preparation_ms','inference_ms')},
            'generated_request_metrics':{k:metric(g,k) for k in ('total_ms','inference_ms','prompt_tokens','generated_tokens','context_utilization','prefill_tokens_per_second','decode_tokens_per_second')}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=('dev','heldout'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--backend-label', required=True, help='Operator-observed backend (e.g. Vulkan); not auto-detected')
    args = p.parse_args()
    out = args.output
    journal = out.with_suffix(out.suffix+'.partial.jsonl')
    if out.exists() or journal.exists():
        p.error('Output or partial journal exists; preserve it and use a new path')
    check_checkpoint()
    records, expected = load_records(args.split)
    from src.application import LocalRAGApplication, APPLICATION_POLICY, RELEVANCE_THRESHOLD
    app = LocalRAGApplication()
    actual = {'data/atlas_kb/'+d.source_path:d.content_hash for d in app.engine.documents}
    if actual != expected or len(app.engine.chunks)!=117:
        raise ValueError('Loaded corpus/chunk count differs from frozen snapshot')
    runtime = app.engine.client.verify_server()
    observer = RecordingIndex(app.engine.indexes[APPLICATION_POLICY.depth])
    app.engine.indexes[APPLICATION_POLICY.depth] = observer
    header = {'application_commit':CHECKPOINT, 'runner_sha256':sha(Path(__file__).read_bytes()),
              'split':args.split, 'evaluation_sha256':MANIFEST_HASHES[args.split],
              'corpus_manifest_sha256':MANIFEST_HASHES['corpus'], 'timestamp_utc':datetime.now(timezone.utc).isoformat(),
              'policy':asdict(APPLICATION_POLICY), 'relevance_threshold':RELEVANCE_THRESHOLD,
              'rank_constant':observer.index.rank_constant, 'candidate_depth':observer.index.candidate_depth,
              'runtime':runtime, 'backend_label_operator_supplied':args.backend_label,
              'platform':platform.platform(), 'python':sys.version,
              'packages':{k:metadata.version(k) for k in ('numpy','onnxruntime','tokenizers')},
              'embedding_model':app.engine.encoder.manifest,
              'startup_ms':app.engine.startup_ms, 'documents':len(app.engine.documents), 'chunks':len(app.engine.chunks),
              'method':'One call per question, frozen provided history per record, no live cross-question history, no warm-up, no retries. Pre-gate ranking observed without a second search. Metrics exclude unanswerable from evidence averages. Human answer and citation scoring pending.'}
    print(f"{args.split}: {len(records)} questions | index startup {app.engine.startup_ms:.1f} ms | {runtime}",flush=True)
    rows=[]
    out.parent.mkdir(parents=True,exist_ok=True)
    with journal.open('x',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps({'header':header},ensure_ascii=False,allow_nan=False)+'\n'); f.flush()
        for i,record in enumerate(records,1):
            try:
                row=evaluate_one(app,observer,record)
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'); f.flush()
            except Exception as exc:
                f.write(json.dumps({'failed_id':record['id'],'error':repr(exc)})+'\n'); f.flush()
                raise
            rows.append(row)
            print(f"[{i}/{len(records)}] {row['id']} {row['category']} gate={row['relevance_gate']['accepted']} packed_recall={row['evidence_recall']} latency={row['telemetry']['total_ms']/1000:.2f}s",flush=True)
    summary=summarize(rows)
    with out.open('x',encoding='utf-8',newline='\n') as f:
        json.dump({**header,'summary':summary,'results':rows},f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    print(json.dumps(summary,indent=2),flush=True)
    print('Saved:',out,'| Journal:',journal,flush=True)


if __name__=='__main__':
    main()
