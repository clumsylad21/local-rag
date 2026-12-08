"""Dev-only relevance calibration; no generation, no held-out access."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from src.relevance import RelevanceGateIndex, passes_gate

# Clearly unrelated questions, including lexical collisions with the corpus.
# These are authored diagnostic probes, NOT the frozen held-out evaluation.
# Authored unrelated probes include lexical collisions such as power or memory.
# These probes help establish usefulness, not a representative test distribution.
CALIBRATION = (
    'Who wrote Pride and Prejudice?',
    'How do I bake sourdough bread?',
    'What causes the phases of the Moon?',
    'How many players are on a volleyball team?',
    'What is the capital of Argentina?',
    'Explain the life cycle of a butterfly.',
    'What is the ideal temperature for baking pizza?',
    'How do I install a kitchen faucet?',
    'What is the power rating of a household blender?',
    'How do I improve my memory for vocabulary words?',
    'What graphics techniques are used in watercolor painting?',
    'How do I replace a bicycle brake cable?',
)
# Separate authored OOD challenge set: report its rejection count only after
# choosing the threshold. Do not use these scores to propose the threshold.
CHALLENGE = (
    'What is the difference between a violin and a viola?',
    'Why does ocean water taste salty?',
    'How do I grow tomatoes indoors?',
    'How do I calculate the area of a triangle?',
    'What is the plot of Hamlet?',
    'How do I train for a marathon?',
    'How do I update my mailing address with the postal service?',
    'What is the recommended charging fee for a restaurant service?',
    'How can I diagnose an engine problem in a gasoline car?',
    'How much storage space is needed for winter clothing?',
    'What is the default interest rate on a fictional mortgage?',
    'What is the best way to index names in a family history book?',
)


# Count rejected queries independently by group. Answerable rejection is a
# false rejection; OOD rejection is desired. In-domain unanswerable questions
# are separate because topic relevance does not establish fact availability.
def metrics(rows, threshold):
    def count(group, accepted):
        subset = [r for r in rows if r['group'] == group]
        return {'n':len(subset), 'count':sum(passes_gate(r['max_cosine'], threshold) == accepted for r in subset)}
    return {'threshold':threshold,
            'answerable_rejected':count('answerable',False),
            'in_domain_unanswerable_rejected':count('in_domain_unanswerable',False),
            'ood_calibration_rejected':count('ood_calibration',False),
            'ood_challenge_rejected':count('ood_challenge',False)}


# Protect every observed answerable development query using a prespecified buffer.
# Take minimum answerable maximum cosine minus 0.02, clipped to -1.
# The margin is a conservative heuristic, not a statistical confidence bound.
def propose(rows, margin=0.02):
    # Prespecified rule: highest safe cutoff minus a fixed buffer. Challenge
    # scores are NOT used to choose it. Require >= 1 rejected calibration probe.
    # Threshold depends on answerable scores; OOD calibration negatives only check
    # whether the proposed cutoff is useful. Challenge and held-out scores are excluded.
    positives = [r['max_cosine'] for r in rows if r['group']=='answerable']
    negatives = [r['max_cosine'] for r in rows if r['group']=='ood_calibration']
    if not positives or not negatives or any(v is None for v in positives+negatives):
        raise ValueError('Need dense scores for both calibration groups')
    # Saved dev minimum = 0.3510963916778564; subtract 0.02 -> 0.3310963916778564.
    # If not even one calibration negative is rejected, leave the gate disabled.
    threshold = max(-1.0, min(positives)-margin)
    if not any(s < threshold for s in negatives):
        return None
    return threshold


# Score frozen dev questions plus the two authored OOD probe sets, retrieval only.
# Reuse the existing index and fixed Prompt5 history policy for calibration.
def run(engine, records):
    from src.context import checked_history
    from src.rag import bounded_retrieval_query
    from src.embeddings import MAX_TOKENS
    rows=[]
    def score(qid, question, history, group):
        # Use the most recent two complete turns, user-only retrieval query and actual
        # MiniLM token accounting. Final app uses adaptive history, so longer contexts
        # can shift similarity distributions and should be checked separately.
        query, turns = bounded_retrieval_query(question, checked_history(history)[-4:], engine.count_query, MAX_TOKENS)
        # Gate disabled while collecting raw scores and original fused top-five hits.
        # One search gives cosine/BM25 maxima plus ranking diagnostics and timing.
        index = RelevanceGateIndex(engine.indexes[10])
        t=perf_counter()
        hits=index.search(query,top_k=5)
        row={'id':qid,'group':group,'question':question,'query':query,'history_turns':turns,
             **index.diagnostics,'elapsed_ms':(perf_counter()-t)*1000,
             'top5':[{'path':h.chunk.source_path,'chunk_id':h.chunk.chunk_id,'rrf':h.score} for h in hits]}
        rows.append(row)
        print(f"{qid:5} {group:24} cosine={row['max_cosine']:.4f} bm25={row['max_bm25']}  {question}",flush=True)
    for qid,r in sorted(records.items()):
        score(qid,r['question'],r['history'],'answerable' if r['answerable'] else 'in_domain_unanswerable')
    for group,prefix,questions in [('ood_calibration','OC',CALIBRATION),('ood_challenge','OT',CHALLENGE)]:
        for i,q in enumerate(questions,1): score(f'{prefix}{i:02}',q,[],group)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): p.error('Output already exists')
    from scripts.evaluate_context_policies import load_dev
    from src.engine import RAGEngine
    # Load development records and frozen corpus identity; no held-out file or LLM.
    # Passing None as client is safe because this runner never generates or packs.
    records, expected, dev_sha, corpus_sha=load_dev()
    engine=RAGEngine(None) # embeddings only; no llama.cpp calls
    if {'data/atlas_kb/'+d.source_path:d.content_hash for d in engine.documents} != expected:
        raise ValueError('Loaded corpus differs from frozen manifest')
    print(f'One index build: {engine.startup_ms:.3f} ms; {len(engine.chunks)} chunks',flush=True)
    rows=run(engine,records)
    # Proposal uses only the predeclared rule; the grid is exploratory reporting.
    # Saved results: 0/22 answerable rejected, 0/2 in-domain unanswerable rejected,
    # 11/12 OOD calibration rejected and 12/12 separate challenge rejected.
    # This is a small model/corpus/query-policy-specific diagnostic, not proof of
    # general answerability detection or a universally valid cosine threshold.
    threshold=propose(rows)
    sweep=[metrics(rows,x/100) for x in range(0,81,5)]
    # Challenge results report generalization on a small authored set only.
    # The script reports a proposed cutoff without modifying application configuration.
    # Final application explicitly selects it after reviewing development results.
    summary=metrics(rows,threshold)
    print('Proposed cutoff (NOT enabled):',threshold)
    print(json.dumps(summary,indent=2))
    print('Median retrieval ms:',median(r['elapsed_ms'] for r in rows))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8',newline='\n') as f:
        json.dump({'dev_sha256':dev_sha,'corpus_manifest_sha256':corpus_sha,
                   'startup_ms':engine.startup_ms,'margin':0.02,'proposed_threshold':threshold,
                   'summary':summary,'sweep':sweep,'results':rows,
                   'note':'No generation. Diagnostic OOD probes are not the frozen held-out set. No cutoff is enabled automatically.'},f,indent=2,ensure_ascii=False)
        f.write('\n')
    print('Saved:',a.output)

if __name__=='__main__': main()
