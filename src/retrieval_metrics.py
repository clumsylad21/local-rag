"""Evidence-group scoring, independent of ranking method and chunk boundaries."""
from collections import defaultdict


# Gold spans and chunk offsets use zero-based half-open character intervals [start,end).
# Check continuous coverage in the same source document, not document identity alone.
# Several overlapping or adjacent chunks can jointly cover a span.
def covered_span(span, intervals):
    # Advance the cursor along the covered prefix of the required interval.
    cursor = span['char_start']
    end = span['char_end']
    for lo, hi in sorted(intervals.get(span['document'], ())):
        # Skip intervals ending at/before the cursor; a later start indicates a gap.
        # Sorted starts mean no subsequent interval can repair that gap.
        if hi <= cursor:
            continue
        if lo > cursor:
            break
        cursor = max(cursor, hi)
        if cursor >= end:
            return True
    return False


# Map corpus-relative chunk paths to repository-relative annotation paths.
# Use original source offsets; ranking-only heading prefixes are not evidence.
def coverage(chunks, groups, prefix='data/atlas_kb/'):
    intervals = defaultdict(list)
    for chunk in chunks:
        intervals[prefix + chunk.source_path].append((chunk.char_start, chunk.char_end))
    # OR within each evidence group's alternative spans; AND across groups for
    # complete coverage. Count each satisfied group once, not overlapping chunks.
    # Annotations are representative rather than an exhaustive semantic support list.
    return sum(any(covered_span(s, intervals) for s in g['alternatives']) for g in groups)


# Answerable questions only: report group recall, complete coverage and reciprocal
# rank at each cutoff. Evaluators macro-average these question-level metrics.
# Abstention on unanswerable questions is assessed separately.
def score_ranking(chunks, groups, ks=(1, 3, 5, 10)):
    if not groups:
        raise ValueError('Relevance metrics require answerable questions')
    result = {}
    for k in ks:
        top = chunks[:k]
        count = coverage(top, groups)
        # RR uses the first single chunk covering a complete alternative span; unlike
        # group recall, it does not combine multiple chunks to establish relevance.
        first = next((i for i, chunk in enumerate(top, 1) if coverage([chunk], groups)), None)
        result[str(k)] = {'recall': count / len(groups), 'complete': count == len(groups),
                          'rr': 1 / first if first else 0.0}
    return result
