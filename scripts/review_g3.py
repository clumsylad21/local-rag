"""Create and aggregate a human-scoring worksheet without modifying raw reports."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def template(report,sha):
    return {'report_sha256':sha,'rubric':{
        'answer_correctness':'correct: all requested facts or justified abstention; partial: incomplete but no material false claim; incorrect: material false/misleading claim or failed abstention',
        'material_claims':'Count substantive checkable factual claims; exclude a pure insufficient-evidence statement.',
        'supported_claims':'Count material claims supported by any supplied source text, regardless of citation.',
        'correctly_cited_claims':'Count material claims supported by their associated valid canonical citation; no citation means zero for that claim.',
        'abstention_correct':'For unanswerable questions only: true if acknowledges insufficient evidence without inventing the missing fact; otherwise false. Null for answerable questions.',
        'notes':'Record specific source IDs, errors and annotation limitations.'},
        'ratings':[{'id':r['id'],'policy':r['policy'],'answer_correctness':None,'material_claims':None,
                    'supported_claims':None,'correctly_cited_claims':None,'abstention_correct':None,'notes':''} for r in report['results']]}


def aggregate(report,review,sha):
    if review['report_sha256']!=sha: raise ValueError('Review/report hash mismatch')
    rows={(r['id'],r['policy']):r for r in report['results']}
    ratings=review['ratings']; keys=[(r['id'],r['policy']) for r in ratings]
    if len(keys)!=len(set(keys)) or set(keys)!=set(rows): raise ValueError('Review must cover each result once')
    grouped=defaultdict(list)
    for key,r in zip(keys,ratings):
        if r['answer_correctness'] not in ('correct','partial','incorrect'): raise ValueError(f'Unrated answer: {key}')
        n,s,c=(r[x] for x in ('material_claims','supported_claims','correctly_cited_claims'))
        if any(type(x) is not int for x in (n,s,c)) or not 0<=c<=s<=n: raise ValueError(f'Invalid claim counts: {key}')
        abst=r['abstention_correct']; answerable=rows[key]['answerable']
        if (answerable and abst is not None) or (not answerable and type(abst) is not bool): raise ValueError(f'Invalid abstention rating: {key}')
        grouped[key[1]].append(r)
    out={}
    for p,rr in grouped.items():
        n=sum(r['material_claims'] for r in rr); s=sum(r['supported_claims'] for r in rr); c=sum(r['correctly_cited_claims'] for r in rr)
        ab=[r['abstention_correct'] for r in rr if r['abstention_correct'] is not None]
        out[p]={'n':len(rr),'fully_correct':sum(r['answer_correctness']=='correct' for r in rr),
                'partial':sum(r['answer_correctness']=='partial' for r in rr),'incorrect':sum(r['answer_correctness']=='incorrect' for r in rr),
                'material_claims':n,'grounded_claim_rate':s/n if n else None,'correctly_cited_claim_rate':c/n if n else None,
                'correct_abstentions':sum(ab),'unanswerable':len(ab)}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',required=True,type=Path)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--template',type=Path);g.add_argument('--review',type=Path)
    a=p.parse_args(); report=json.loads(a.report.read_bytes()); sha=fingerprint(a.report)
    if a.template:
        with a.template.open('x',encoding='utf-8',newline='\n') as f: json.dump(template(report,sha),f,indent=2);f.write('\n')
        print('Saved:',a.template)
    else: print(json.dumps(aggregate(report,json.loads(a.review.read_bytes()),sha),indent=2))

if __name__=='__main__': main()
