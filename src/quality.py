"""Citation syntax diagnostics, not automatic factual or entailment scoring."""
import re

_CANON = re.compile(r'\[S[1-9]\d*\]')
_MENTION = re.compile(r'\bS\d+\b',re.I)


def citation_diagnostics(answer, sources):
    known = {s['id'] for s in sources}
    exact = list(_CANON.finditer(answer))
    ids = {m.group()[1:-1] for m in exact}
    masked = _CANON.sub(' ',answer)
    other = {m.group() for m in _MENTION.finditer(masked)}
    return {'canonical_ids':sorted(ids),'valid_ids':sorted(ids&known),
            'unknown_ids':sorted(ids-known),'noncanonical_mentions':sorted(other),
            'has_valid_citation':bool(ids&known),'no_canonical_citation':not ids}
