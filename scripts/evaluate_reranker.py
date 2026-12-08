"""G5-A: paired retrieval-only benchmark on the frozen dev set."""
import argparse
import ctypes
import json
import os
from pathlib import Path
from statistics import mean,median
from time import perf_counter
from src.reranker import CrossEncoder, MODEL_DIR
from src.retrieval_metrics import score_ranking
from src.relevance import passes_gate

# Use the same development-calibrated query-level relevance gate in all policies.
# Compare RRF and cross-encoder at candidate depths 10 and 20; final top-k is 5.
THRESHOLD=0.3310963916778564
KS=(1,3,5)
MODES=('rrf10','ce10','rrf20','ce20')


# Capture process working set/private bytes where supported; snapshots are not
# isolated model allocations or total-system peak RAM.
def memory_snapshot():
    """Process snapshots, not total system RAM or peak incremental allocation."""
    if os.name=='nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]
        c=Counters(); c.cb=ctypes.sizeof(c)
        get=ctypes.windll.kernel32.GetCurrentProcess; get.restype=wintypes.HANDLE
        api=ctypes.windll.psapi.GetProcessMemoryInfo
        api.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]; api.restype=wintypes.BOOL
        if api(get(),ctypes.byref(c),c.cb):
            return {'working_set_bytes':int(c.WorkingSetSize),'private_bytes':int(c.PrivateUsage),'peak_working_set_bytes':int(c.PeakWorkingSetSize)}
    elif Path('/proc/self/status').is_file():
        vals={}
        for line in Path('/proc/self/status').read_text().splitlines():
            key,_,value=line.partition(':')
            if key in ('VmRSS','VmHWM'): vals[{'VmRSS':'working_set_bytes','VmHWM':'peak_working_set_bytes'}[key]]=int(value.split()[0])*1024
        return vals
    return {}


def serialize(hits):
    return [{'chunk_id':h.chunk.chunk_id,'path':h.chunk.source_path,'char_start':h.chunk.char_start,'char_end':h.chunk.char_end,'score':h.score} for h in hits]


# Paired comparison: retrieve one fused pool at each depth and share it between
# baseline and cross-encoder. This isolates ranking from candidate availability.
def evaluate_pool(index,reranker,query,depth,record):
    # Retrieve once at each depth; both methods receive precisely the same pool.
    lexical,dense,pool,timing=index.search_components(query,top_k=depth)
    # Reject low-relevance queries before cross-encoder inference; both modes abstain.
    # An answerable rejected query counts as zero recall, not an excluded example.
    cosine=max((h.score for h in dense),default=None)
    accepted=passes_gate(cosine,THRESHOLD)
    start=perf_counter()
    ranked=reranker.rerank(query,pool) if accepted else ()
    ce_ms=(perf_counter()-start)*1000 if accepted else 0.0
    # Use annotated evidence only for scoring after retrieval/reranking, never as
    # model input. Unanswerable questions have no evidence-recall metric.
    gold=record['evidence_groups'] if record['answerable'] else None
    result=[]
    for mode,hits,extra in [(f'rrf{depth}',pool if accepted else (),0.0),(f'ce{depth}',ranked,ce_ms)]:
        # Compare the same final context size. Pool metrics reveal the retrieval ceiling;
        # reranking cannot recover evidence absent from the candidate pool.
        final=hits[:5]
        result.append({'policy':mode,'answerable':record['answerable'],'accepted':accepted,'max_cosine':cosine,'candidate_count':len(pool),'candidate_pool':serialize(pool),'ranked':serialize(hits),'top5':serialize(final),'metrics':score_ranking([h.chunk for h in final],gold,ks=KS) if gold else None,'pool_metrics':score_ranking([h.chunk for h in pool],gold,ks=(depth,))[str(depth)] if gold else None,'retrieval_ms':timing['total_ms'],'rerank_ms':extra,'total_ms':timing['total_ms']+extra,'rerank_stats':dict(reranker.last_stats) if mode.startswith('ce') and accepted else None})
    return result


# Frozen dev only (24 questions, 22 answerable); fixed two-turn query history.
# Alternate depth order to reduce systematic ordering effects, not a repeated
# controlled timing experiment. No Qwen calls or held-out access.
def run(engine,reranker,records):
    from src.context import checked_history
    from src.rag import bounded_retrieval_query
    from src.embeddings import MAX_TOKENS
    rows=[]
    for i,(qid,r) in enumerate(sorted(records.items())):
        query,turns=bounded_retrieval_query(r['question'],checked_history(r['history'])[-4:],engine.count_query,MAX_TOKENS)
        for depth in ((10,20) if i%2==0 else (20,10)):
            for row in evaluate_pool(engine.indexes[depth],reranker,query,depth,r):
                row.update(id=qid,question=r['question'],query=query,history_turns=turns,answerable=r['answerable'])
                rows.append(row)
                recall=row['metrics']['5']['recall'] if row['metrics'] else 'NA'
                print(f"{qid} {row['policy']:6} recall@5={recall} gate={row['accepted']} retrieval={row['retrieval_ms']:.2f}ms rerank={row['rerank_ms']:.2f}ms",flush=True)
    return rows


# Aggregate group recall, complete evidence coverage and reciprocal rank over
# answerable queries; latency summaries include all development requests.
# Saved RRF10 -> CE10: recall@3 83.33% -> 90.15%, recall@5 unchanged at 96.97%,
# complete coverage unchanged at 21/22; MRR@5 0.8977 -> 0.9106.
# Median extra reranking: CE10 ~379.85 ms; CE20 ~759.41 ms.
# CE20 also reaches 96.97% recall@5, not better than selected RRF10.
def summarize(rows):
    out={}
    for mode in MODES:
        all_rows=[r for r in rows if r['policy']==mode]; a=[r for r in all_rows if r['answerable']]
        if not a: raise ValueError('Expected answerable development questions')
        out[mode]={'n':len(all_rows),'answerable':len(a),'answerable_rejected':sum(not r['accepted'] for r in a),'complete_pool':sum(r['pool_metrics']['complete'] for r in a),'metrics':{str(k):{'recall':mean(r['metrics'][str(k)]['recall'] for r in a),'complete_count':sum(r['metrics'][str(k)]['complete'] for r in a),'mrr':mean(r['metrics'][str(k)]['rr'] for r in a)} for k in KS},'median_retrieval_ms':median(r['retrieval_ms'] for r in all_rows),'median_rerank_ms':median(r['rerank_ms'] for r in all_rows),'median_total_ms':median(r['total_ms'] for r in all_rows),'max_total_ms':max(r['total_ms'] for r in all_rows),'max_pair_tokens':max((max(r['rerank_stats']['pair_token_lengths'],default=0) for r in all_rows if r['rerank_stats']),default=0)}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,default=MODEL_DIR)
    a=p.parse_args()
    if a.output.exists(): p.error('Output already exists')
    from scripts.evaluate_context_policies import load_dev
    from src.engine import RAGEngine
    import importlib.metadata as metadata
    records,expected,dev_sha,corpus_sha=load_dev()
    engine=RAGEngine(None)
    if {'data/atlas_kb/'+d.source_path:d.content_hash for d in engine.documents}!=expected: raise ValueError('Frozen corpus mismatch')
    # Measure additional model startup and process memory snapshots while the
    # existing retrieval engine is resident. Loading added ~140 MiB working set
    # and ~214.6 MiB private bytes in the saved observation.
    before=memory_snapshot(); t=perf_counter()
    reranker=CrossEncoder(a.model_dir,threads=4,batch_size=8)
    load_ms=(perf_counter()-t)*1000; loaded=memory_snapshot()
    # Fixed non-evaluation warm-up; verifies score direction and model interface.
    t=perf_counter(); smoke=reranker.score('What is the capital of France?',['Paris is the capital of France.','A bicycle has two wheels.']); warm_ms=(perf_counter()-t)*1000
    if smoke[0]<=smoke[1]: raise RuntimeError('Cross-encoder smoke ranking failed')
    warm=memory_snapshot()
    print(f'Index startup {engine.startup_ms:.2f}ms; reranker load {load_ms:.2f}ms; warmup {warm_ms:.2f}ms; {len(engine.chunks)} chunks',flush=True)
    # Retrieval-only diagnostic: no generated-answer accuracy comparison.
    # Earlier ranking improved, but final top-five evidence coverage did not improve
    # over selected RRF10. Added latency/memory motivated leaving reranker optional.
    # Do not infer that reranking can never improve generation quality.
    rows=run(engine,reranker,records); summary=summarize(rows)
    after=memory_snapshot()
    report={'dev_sha256':dev_sha,'corpus_manifest_sha256':corpus_sha,'index_startup_ms':engine.startup_ms,'reranker_load_ms':load_ms,'reranker_warmup_ms':warm_ms,'smoke_logits':smoke,'reranker_manifest':reranker.manifest,'packages':{p:metadata.version(p) for p in ('numpy','onnxruntime','tokenizers')},'threads':4,'batch_size':8,'gate_threshold':THRESHOLD,'memory':{'before_reranker':before,'after_load':loaded,'after_warmup':warm,'after_benchmark':after},'summary':summary,'results':rows,'note':'No Qwen calls, no held-out access. RRF10/CE10 and RRF20/CE20 share candidate pools. RRF baseline timing is measured with the extra model resident; snapshots are process memory, not isolated model memory. Retrieval metrics do not measure factual answer quality.'}
    print(json.dumps(summary,indent=2));print('Memory:',json.dumps(report['memory']))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8',newline='\n') as f: json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    print('Saved:',a.output)

if __name__=='__main__': main()
