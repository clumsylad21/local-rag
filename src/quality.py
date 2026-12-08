"""Citation syntax diagnostics, not automatic factual or entailment scoring."""
import re

# Canonical IDs are uppercase bracketed S followed by a positive integer
# without leading zeroes. The broader case-insensitive pattern detects other
# source-like mentions, including bare or malformed IDs.
_CANON = re.compile(r'\[S[1-9]\d*\]')
_MENTION = re.compile(r'\bS\d+\b',re.I)


# Compare generated references against IDs of the passages actually packed.
# Used by G3 experiments and the final relevance-gated application.
def citation_diagnostics(answer, sources):
    known = {s['id'] for s in sources}
    # Collect unique canonical IDs without brackets (duplicate mentions collapse).
    exact = list(_CANON.finditer(answer))
    ids = {m.group()[1:-1] for m in exact}
    # Remove canonical citations before looking for noncanonical mentions to avoid
    # counting the same reference twice. This is a lexical heuristic.
    masked = _CANON.sub(' ',answer)
    other = {m.group() for m in _MENTION.finditer(masked)}
    # Intersection = available source IDs; difference = unknown IDs.
    # A valid ID does not establish whether the source supports the associated claim,
    # nor whether every factual claim is cited. A justified abstention may need no
    # citation; these fields report diagnostics rather than automatically fail answers.
    return {'canonical_ids':sorted(ids),'valid_ids':sorted(ids&known),
            'unknown_ids':sorted(ids-known),'noncanonical_mentions':sorted(other),
            'has_valid_citation':bool(ids&known),'no_canonical_citation':not ids}
