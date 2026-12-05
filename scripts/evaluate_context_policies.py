"""Paired development-only context-policy diagnostic; no automatic answer scoring."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median, mean
from src.engine import RAGEngine, POLICIES, CONCISE_SYSTEM
from src.context import select_history, _messages
from src.rag import bounded_retrieval_query
from src.inference import LlamaClient
from src.retrieval_metrics import coverage

DEFAULT_IDS = ('D001','D007','D012','D013','D021','D023')

def sha(data): return hashlib.sha256(data).hexdigest()

def load_dev():
    manifest = json.loads(Path('evaluation/manifest.json').read_bytes())
    raw = Path('evaluation/dev.jsonl').read_bytes()
    corpus = Path('docs/atlas_corpus_manifest.json').read_bytes()
    if sha(raw) != manifest['files']['dev.jsonl'] or sha(corpus) != manifest['corpus_manifest_sha256']:
        raise ValueError('Frozen dev/corpus manifest mismatch')
    docs = json.loads(corpus)['documents']
    for d in docs:
        if sha(Path(d['path']).read_bytes()) != d['sha256']:
            raise ValueError(f"Source changed: {d['path']}")
    records = [json.loads(line) for line in raw.splitlines()]
    if len(records) != 24 or any(r['split'] != 'dev' for r in records):
        raise ValueError('Expected frozen development split')
    return {r['id']:r for r in records}, {d['path']:d['sha256'] for d in docs}, sha(raw), sha(corpus)

def history_demo(engine):
    # A structural stress test, not an answer-quality evaluation.
    question = 'Which memory capacity is supported?'
    history = []
    for i in range(6):
        history.extend([{'role':'user','content':f'Atlas Pro 16 discussion {i}: ' + 'memory upgrade details '*20},
                        {'role':'assistant','content':'I can check the supplied product documentation.'}])
    engine.client.verify_server()
    kept = select_history(engine.client, question, history, system_prompt=CONCISE_SYSTEM,
                          history_budget=1200, evidence_budget=1600, max_tokens=256)
    query, turns = bounded_retrieval_query(question, kept, engine.count_query)
    def count(h):
        return len(engine.client.tokenize(engine.client.format_messages(_messages(question,h,(),CONCISE_SYSTEM))))
    return {'original_turns':len(history)//2, 'fixed_turns':2,'generation_turns':len(kept)//2,
            'generation_history_delta_tokens':count(kept)-count([]), 'retrieval_turns':turns,
            'retrieval_query_tokens':engine.count_query(query), 'history_budget':1200,
            'retrieval_token_limit':256, 'note':'Synthetic structural test, no generation.'}

def run(engine, records, ids, names):
    rows = []
    for i, qid in enumerate(ids):
        record = records[qid]
        # Rotate variant order to reduce systematic order bias; still one run per pair.
        order = names[i%len(names):] + names[:i%len(names)]
        for name in order:
            policy = POLICIES[name]
            report, packed = engine.answer(record['question'], record['history'], policy=policy)
            g = report['generation']
            recall = (coverage([h.chunk for h in packed.selected], record['evidence_groups']) /
                      len(record['evidence_groups'])) if record['answerable'] else None
            # Gold data attached only AFTER inference, for human scoring.
            report.update(id=qid, policy=name, question=record['question'], answerable=record['answerable'],
                          expected_answer=record['expected_answer'], required_facts=record['required_facts'],
                          evidence_recall=recall, source_texts=[{'id':f'S{j}', 'text':h.chunk.text}
                          for j,h in enumerate(packed.selected,1)])
            rows.append(report)
            print(f"{qid:4} {name:12} prompt={g['prompt_tokens']:4} output={g['generated_tokens']:3} "
                  f"sources={len(packed.selected)} recall={recall if recall is not None else 'NA'} "
                  f"latency={report['total_ms']/1000:.2f}s stop={g['stop_type']}", flush=True)
    return rows

def summarize(rows, names):
    out = {}
    for name in names:
        group = [r for r in rows if r['policy']==name]
        recalls = [r['evidence_recall'] for r in group if r['evidence_recall'] is not None]
        out[name] = {'n':len(group),'median_prompt':median(r['generation']['prompt_tokens'] for r in group),
                     'median_output':median(r['generation']['generated_tokens'] for r in group),
                     'median_query_ms':median(r['total_ms'] for r in group),
                     'mean_evidence_recall':mean(recalls) if recalls else None,
                     'complete_evidence':sum(x==1 for x in recalls), 'answerable':len(recalls),
                     'limit_stops':sum(r['generation']['stop_type']=='limit' for r in group),
                     'unknown_citation_responses':sum(bool(r['unknown_citations']) for r in group)}
    return out

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids', nargs='+', default=DEFAULT_IDS)
    p.add_argument('--policies', nargs='+', choices=POLICIES, default=list(POLICIES))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): p.error('Output already exists')
    ids, names = list(a.ids), list(a.policies)
    if len(set(ids))!=len(ids) or len(set(names))!=len(names): p.error('Duplicate ID or policy')
    records, expected, dev_sha, corpus_sha = load_dev()
    if any(q not in records for q in ids): p.error('Only known development IDs are allowed')
    engine = RAGEngine(LlamaClient())
    actual = {'data/atlas_kb/'+d.source_path:d.content_hash for d in engine.documents}
    if actual != expected: raise ValueError('Loaded corpus differs from manifest')
    print(f'One index build: {engine.startup_ms:.3f} ms; {len(engine.chunks)} chunks',flush=True)
    demo = history_demo(engine)
    print('History demo:',json.dumps(demo),flush=True)
    rows = run(engine, records, ids, names)
    summary = summarize(rows,names)
    print(json.dumps(summary,indent=2))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x',encoding='utf-8',newline='\n') as f:
        json.dump({'dev_sha256':dev_sha,'corpus_manifest_sha256':corpus_sha,'startup_ms':engine.startup_ms,
                   'history_demo':demo,'policies':{n:vars(POLICIES[n]) for n in names},'summary':summary,
                   'results':rows,'note':'Manual answer scoring required; targeted dev subset, not held-out.'},f,ensure_ascii=False,indent=2)
        f.write('\n')
    print('Saved:',a.output)

if __name__=='__main__': main()
