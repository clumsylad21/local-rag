"""Conservative, corpus-derived entity hints; no question IDs or gold answers."""
from dataclasses import dataclass
from pathlib import PurePosixPath
import re
from src.hybrid import reciprocal_rank_fusion
from src.retrieval import SearchHit


# Casefold and split into Unicode alphanumeric word runs; underscores and
# punctuation become separators. Used for matching names, not for embedding.
def normalize(text):
    return ' '.join(re.findall(r'[^\W_]+', text.casefold()))


# Inputs are normalized phrases. Pad with spaces to avoid partial alias matches
# (e.g. aa14 must not match aa140).
def contains(text, phrase):
    return f' {phrase} ' in f' {text} '


# A scope describes a recognized product-specific document, not a chunk filter.
# Aliases include declared platform ID, full name and optional shortened name.
@dataclass(frozen=True)
class Scope:
    path: str
    name: str
    aliases: tuple


# Derive names from file stems and corroborate them against a platform declaration.
# No product list, question IDs or expected answers are hardcoded. This relies
# on the corpus naming convention; shared manuals normally remain unscoped.
def discover_scopes(documents):
    """Recognize product-specific Markdown specs by filename + declared platform.

    Shared manuals have no scope. Ambiguous aliases are not used.
    """
    found = []
    for d in documents:
        name = normalize(PurePosixPath(d.source_path).stem)
        if not name:
            continue
        # Match a declaration such as 'Product Name, platform ID,' in the body.
        # Escape each name component and allow whitespace, underscores or hyphens between
        # components; require a matching name followed by a declared platform identifier.
        pattern = r'\b' + r'[\s_-]+'.join(re.escape(x) for x in name.split()) + r',\s*platform\s+([A-Za-z0-9_-]+)\b'
        aliases = {normalize(m.group(1)) for m in re.finditer(pattern, d.text, re.I)}
        if not aliases:
            continue
        aliases.add(name)
        # A shortened multiword product name, e.g. family + model -> model.
        # For a multiword name, add a shortened alias by dropping the first word.
        if len(name.split()) >= 3:
            aliases.add(' '.join(name.split()[1:]))
        found.append(Scope(d.source_path, name, tuple(sorted(aliases))))
    # Count aliases across scopes and discard ambiguous aliases before matching.
    # This avoids choosing a product when an alias identifies multiple documents.
    counts = {}
    for s in found:
        for a in s.aliases:
            counts[a] = counts.get(a, 0) + 1
    return tuple(Scope(s.path,s.name,tuple(a for a in s.aliases if counts[a]==1)) for s in found)


# Return all scopes matching at least one unique normalized alias; callers
# must decide whether a single match is safe to use.
def matches(text, scopes):
    text = normalize(text)
    return tuple(s for s in scopes if any(contains(text,a) for a in s.aliases))


# Lightweight linguistic hints, not an actual coreference resolver or topic classifier.
# Comparison terms guard against over-focusing multi-product questions.
_FOLLOWUP = re.compile(r'\b(it|its|they|them|their|that|this|those|these|one|ones|same)\b|^\s*(and\b|what about\b|how about\b)', re.I)
_COMPARE = re.compile(r'\b(compare|versus|vs|difference|different|both|other|instead of)\b', re.I)


# Start with the already budgeted retrieval query. Change it only if a unique
# product scope is found; preserve the current question and MiniLM's limit.
def focused_query(question, history, baseline_query, scopes, count, limit=256):
    """Only resolve a unique scope; don't guess for multi-entity comparisons.

    The baseline query has already passed the embedding token budget. Only use
    previous messages actually retained in it. Never truncate the current question.
    """
    current = matches(question, scopes)
    selected = None
    query = baseline_query
    reason = 'no_unique_scope'
    # An explicit single-product question may drop stale history. Keep baseline
    # history if follow-up-like language suggests it is still relevant.
    if len(current) == 1 and not _COMPARE.search(question):
        selected = current[0]
        reason = 'explicit_scope'
        # If a prior turn introduces another entity, retain it for follow-ups.
        if not _FOLLOWUP.search(question):
            query = question
    # For a pronoun-like follow-up, inspect the latest prior user question that is
    # actually present immediately before the current question in the baseline query.
    # Do not use assistant text or reintroduce history discarded by the token budget.
    # If that latest retained question is ambiguous, do not guess an older scope.
    elif not current and _FOLLOWUP.search(question) and not _COMPARE.search(question):
        # G2 query contains a contiguous suffix of prior user messages, then question.
        for m in reversed(history):
            if m['role'] != 'user':
                continue
            if m['content']+'\n'+question == baseline_query or baseline_query.endswith('\n'+m['content']+'\n'+question):
                prior = matches(m['content'], scopes)
                if len(prior) == 1:
                    selected = prior[0]
                    query = m['content']+'\n'+question
                    reason = 'recent_user_scope'
                break
    # Expand a platform/short alias to the full normalized product name only if
    # the complete trial query fits the embedding tokenizer budget. No truncation.
    if selected and not contains(normalize(query), selected.name):
        trial = query+'\n'+selected.name
        if count(trial) <= limit:
            query = trial
    if count(query)>limit:
        raise ValueError('Focused query exceeds embedding limit')
    return query, selected, reason


# Experimental adapter exposing the same search interface as HybridIndex.
# Uses existing lexical/dense indexes and reranks candidates before final top-k.
# Not part of the selected application path.
class FocusedIndex:
    """Wrap existing hybrid index; rerank its full union, not the final top five."""
    def __init__(self, hybrid, scopes, question, history, token_count, limit=256):
        self.hybrid, self.scopes, self.question = hybrid, scopes, question
        self.history, self.token_count, self.limit = history, token_count, limit
        self.diagnostics = {}

    # Construct actual focused query, then obtain individual retrieval candidates.
    # Re-fuse the complete union, not just the previous top five, so lower-ranked
    # candidates can enter the final context after score adjustments.
    def search(self, query, top_k=5):
        actual, target, reason = focused_query(self.question,self.history,query,self.scopes,self.token_count,self.limit)
        # No unique entity => retain original hybrid ranking (same candidate depth).
        lexical, dense, _, _ = self.hybrid.search_components(actual, top_k=top_k)
        fused = reciprocal_rank_fusion(lexical,dense,top_k=len(lexical)+len(dense) or 1,
                                       rank_constant=self.hybrid.rank_constant)
        # Soft document-level priors: boost target 1.2, penalize other recognized products
        # 0.8, preserve shared documents at 1.0. No scope means every factor is 1.
        # Heuristic weights, not probabilities or calibrated relevance estimates.
        # No hard filtering: cross-document support may still be needed.
        scoped = {s.path for s in self.scopes}
        def factor(hit):
            if target is None: return 1.0
            if hit.chunk.source_path == target.path: return 1.20
            if hit.chunk.source_path in scoped: return 0.80
            return 1.0
        # Sort by adjusted RRF score descending; deterministic path/offset/ID tie-breaks.
        # A same-product but irrelevant passage can still be overpromoted.
        ranked = sorted(fused,key=lambda h: (-h.score*factor(h),h.chunk.source_path,h.chunk.char_start,h.chunk.chunk_id))
        selected = ranked[:top_k]
        # Expose query, detected scope, reason, complete candidate ranks and both raw
        # and adjusted scores for offline inspection; return only final top-k hits.
        self.diagnostics = {'actual_query':actual,'query_tokens':self.token_count(actual),
            'scope':target.name if target else None,'reason':reason,'candidate_union':len(fused),
            'ranked_candidates':[{'chunk_id':h.chunk.chunk_id,'path':h.chunk.source_path,'rrf':h.score,
                                  'factor':factor(h),'adjusted':h.score*factor(h)} for h in ranked],
            'selected_count':len(selected)}
        return tuple(SearchHit(h.chunk,h.score*factor(h)) for h in selected)
