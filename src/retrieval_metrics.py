"""Evidence-group scoring, independent of ranking method and chunk boundaries."""
from collections import defaultdict


def covered_span(span, intervals):
    cursor = span['char_start']
    end = span['char_end']
    for lo, hi in sorted(intervals.get(span['document'], ())):
        if hi <= cursor:
            continue
        if lo > cursor:
            break
        cursor = max(cursor, hi)
        if cursor >= end:
            return True
    return False


def coverage(chunks, groups, prefix='data/atlas_kb/'):
    intervals = defaultdict(list)
    for chunk in chunks:
        intervals[prefix + chunk.source_path].append((chunk.char_start, chunk.char_end))
    return sum(any(covered_span(s, intervals) for s in g['alternatives']) for g in groups)


def score_ranking(chunks, groups, ks=(1, 3, 5, 10)):
    if not groups:
        raise ValueError('Relevance metrics require answerable questions')
    result = {}
    for k in ks:
        top = chunks[:k]
        count = coverage(top, groups)
        first = next((i for i, chunk in enumerate(top, 1) if coverage([chunk], groups)), None)
        result[str(k)] = {'recall': count / len(groups), 'complete': count == len(groups),
                          'rr': 1 / first if first else 0.0}
    return result
