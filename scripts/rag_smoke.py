"""One local RAG answer; optional development-only evidence diagnostic."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from src.ingestion import load_documents
from src.chunking import chunk_documents
from src.retrieval import BM25Index
from src.embeddings import MiniLMEncoder, DenseIndex, MODEL_DIR
from src.hybrid import HybridIndex
from src.inference import LlamaClient
from src.rag import answer_question
from src.retrieval_metrics import coverage


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--question')
    group.add_argument('--dev-id')
    p.add_argument('--method',choices=('hybrid','bm25','dense'),default='hybrid')
    p.add_argument('--top-k',type=int,default=5,choices=range(1,11))
    p.add_argument('--max-tokens',type=int,default=256)
    p.add_argument('--evidence-budget',type=int,default=1600)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.output and args.output.exists(): p.error('Output already exists')
    record=None
    if args.dev_id:
        records=[json.loads(line) for line in Path('evaluation/dev.jsonl').read_text(encoding='utf-8').splitlines()]
        record=next((r for r in records if r['id']==args.dev_id and r['split']=='dev'),None)
        if record is None: p.error('Unknown development ID')
    question=record['question'] if record else args.question
    history=record['history'] if record else []
    t=perf_counter()
    docs=load_documents('data/atlas_kb')
    if docs.issues or not docs.documents: raise RuntimeError(f'Ingestion failed: {docs.issues}')
    chunks=chunk_documents(docs.documents)
    bm=BM25Index(chunks) if args.method!='dense' else None
    dense=DenseIndex(chunks,MiniLMEncoder(MODEL_DIR,threads=4),batch_size=8) if args.method!='bm25' else None
    index=HybridIndex(bm,dense,candidate_depth=10,rank_constant=60) if args.method=='hybrid' else bm or dense
    startup_ms=(perf_counter()-t)*1000
    report,packed=answer_question(LlamaClient(),index,question,history,top_k=args.top_k,
                                  max_tokens=args.max_tokens,evidence_budget=args.evidence_budget)
    report.update(question=question,method=args.method,top_k=args.top_k,startup_ms=startup_ms,
                  max_tokens=args.max_tokens,evidence_budget=args.evidence_budget)
    if record and record['answerable']:
        groups=record['evidence_groups']
        report['included_evidence_recall']=coverage([h.chunk for h in packed.selected],groups)/len(groups)
    print('Question:',question)
    print('Answer:',report['generation']['answer'])
    for s in report['sources']:
        print(f"[{s['id']}] {s['source_path']} lines {s['line_start']}-{s['line_end']} score={s['score']:.5f}")
    print('Prompt tokens:',report['generation']['prompt_tokens'],'| Added evidence tokens:',report['evidence_delta_tokens'], '| Reserved output:',args.max_tokens)
    print(f"Startup: {startup_ms:.3f} ms | Retrieval: {report['retrieval_ms']:.3f} ms | Assembly + verification: {report['assembly_ms']:.3f} ms | Total query: {report['total_ms']:.3f} ms")
    if 'included_evidence_recall' in report: print('Included evidence recall:',report['included_evidence_recall'])
    print('Unknown citation IDs:',report['unknown_citations'],'| Stop:',report['generation']['stop_type'])
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8',newline='\n') as f: json.dump(report,f,ensure_ascii=False,indent=2); f.write('\n')
        print('Saved:',args.output)

if __name__=='__main__': main()
