"""Paired dev-only evaluation. Gold facts never enter the RAG engine."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median,mean
from src.engine_g3 import G3Engine,G3_POLICIES
from src.inference import LlamaClient
from src.retrieval_metrics import coverage
from scripts.evaluate_context_policies import load_dev

DEFAULT_IDS = ('D001','D007','D012','D013','D021','D023')

def run(engine,records,ids,names):
    rows=[]
    for i,qid in enumerate(ids):
        r=records[qid]
        for name in names[i%len(names):]+names[:i%len(names)]:
            report,packed=engine.answer_g3(r['question'],r['history'],policy=G3_POLICIES[name])
            recall=coverage([h.chunk for h in packed.selected],r['evidence_groups'])/len(r['evidence_groups']) if r['answerable'] else None
            report.update(id=qid,policy=name,question=r['question'],answerable=r['answerable'],
                          expected_answer=r['expected_answer'],required_facts=r['required_facts'],evidence_recall=recall,
                          source_texts=[{'id':f'S{j}','text':h.chunk.text} for j,h in enumerate(packed.selected,1)])
            rows.append(report)
            g=report['generation']; c=report['citation_diagnostics']
            print(f"{qid} {name:12} recall={recall if recall is not None else 'NA'} prompt={g['prompt_tokens']} output={g['generated_tokens']} citation={c['has_valid_citation']} latency={report['total_ms']/1000:.2f}s",flush=True)
    return rows

def summarize(rows,names):
    out={}
    for name in names:
        g=[r for r in rows if r['policy']==name]; a=[r for r in g if r['answerable']]
        out[name]={'n':len(g),'answerable':len(a),'mean_evidence_recall':mean(r['evidence_recall'] for r in a) if a else None,
                   'complete_evidence':sum(r['evidence_recall']==1 for r in a),
                   'answerable_with_valid_citation':sum(r['citation_diagnostics']['has_valid_citation'] for r in a),
                   'answerable_without_valid_citation':sum(not r['citation_diagnostics']['has_valid_citation'] for r in a),
                   'unknown_citation_responses':sum(bool(r['citation_diagnostics']['unknown_ids']) for r in g),
                   'noncanonical_mention_responses':sum(bool(r['citation_diagnostics']['noncanonical_mentions']) for r in g),
                   'median_prompt':median(r['generation']['prompt_tokens'] for r in g),
                   'median_output':median(r['generation']['generated_tokens'] for r in g),
                   'median_query_ms':median(r['total_ms'] for r in g),
                   'limit_stops':sum(r['generation']['stop_type']=='limit' for r in g)}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids',nargs='+',default=DEFAULT_IDS)
    p.add_argument('--policies',nargs='+',choices=G3_POLICIES,default=list(G3_POLICIES))
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args(); ids=list(a.ids); names=list(a.policies)
    if a.output.exists(): p.error('Output already exists')
    if len(set(ids))!=len(ids) or len(set(names))!=len(names): p.error('Duplicate ID or policy')
    records,expected,dev_sha,corpus_sha=load_dev()
    if any(i not in records for i in ids): p.error('Only known dev IDs allowed')
    engine=G3Engine(LlamaClient())
    if {'data/atlas_kb/'+d.source_path:d.content_hash for d in engine.documents}!=expected: raise ValueError('Corpus mismatch')
    print(f'One index build: {engine.startup_ms:.3f} ms; {len(engine.chunks)} chunks')
    print('Scopes:',json.dumps([asdict(s) for s in engine.scopes]))
    rows=run(engine,records,ids,names); summary=summarize(rows,names)
    print(json.dumps(summary,indent=2))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8',newline='\n') as f:
        json.dump({'dev_sha256':dev_sha,'corpus_manifest_sha256':corpus_sha,'startup_ms':engine.startup_ms,
                   'policies':{n:asdict(G3_POLICIES[n]) for n in names},'summary':summary,'results':rows,
                   'note':'Diagnostic dev only. Citation syntax is not claim support. Manual factual/citation review required.'},f,ensure_ascii=False,indent=2);f.write('\n')
    print('Saved:',a.output)

if __name__=='__main__': main()
