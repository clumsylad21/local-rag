"""Conservative, corpus-derived entity hints; no question IDs or gold answers."""
from dataclasses import dataclass
from pathlib import PurePosixPath
import re
from src.hybrid import reciprocal_rank_fusion
from src.retrieval import SearchHit


def normalize(text):
    return ' '.join(re.findall(r'[^\W_]+', text.casefold()))


def contains(text, phrase):
    return f' {phrase} ' in f' {text} '


@dataclass(frozen=True)
class Scope:
    path: str
    name: str
    aliases: tuple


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
        pattern = r'\b' + r'[\s_-]+'.join(re.escape(x) for x in name.split()) + r',\s*platform\s+([A-Za-z0-9_-]+)\b'
        aliases = {normalize(m.group(1)) for m in re.finditer(pattern, d.text, re.I)}
        if not aliases:
            continue
        aliases.add(name)
        # A shortened multiword product name, e.g. family + model -> model.
        if len(name.split()) >= 3:
            aliases.add(' '.join(name.split()[1:]))
        found.append(Scope(d.source_path, name, tuple(sorted(aliases))))
    counts = {}
    for s in found:
        for a in s.aliases:
            counts[a] = counts.get(a, 0) + 1
    return tuple(Scope(s.path,s.name,tuple(a for a in s.aliases if counts[a]==1)) for s in found)


def matches(text, scopes):
    text = normalize(text)
    return tuple(s for s in scopes if any(contains(text,a) for a in s.aliases))


_FOLLOWUP = re.compile(r'\b(it|its|they|them|their|that|this|those|these|one|ones|same)\b|^\s*(and\b|what about\b|how about\b)', re.I)
_COMPARE = re.compile(r'\b(compare|versus|vs|difference|different|both|other|instead of)\b', re.I)


def focused_query(question, history, baseline_query, scopes, count, limit=256):
    """Only resolve a unique scope; don't guess for multi-entity comparisons.

    The baseline query has already passed the embedding token budget. Only use
    previous messages actually retained in it. Never truncate the current question.
    """
    current = matches(question, scopes)
    selected = None
    query = baseline_query
    reason = 'no_unique_scope'
    if len(current) == 1 and not _COMPARE.search(question):
        selected = current[0]
        reason = 'explicit_scope'
        # If a prior turn introduces another entity, retain it for follow-ups.
        if not _FOLLOWUP.search(question):
            query = question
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
    if selected and not contains(normalize(query), selected.name):
        trial = query+'\n'+selected.name
        if count(trial) <= limit:
            query = trial
    if count(query)>limit:
        raise ValueError('Focused query exceeds embedding limit')
    return query, selected, reason


class FocusedIndex:
    """Wrap existing hybrid index; rerank its full union, not the final top five."""
    def __init__(self, hybrid, scopes, question, history, token_count, limit=256):
        self.hybrid, self.scopes, self.question = hybrid, scopes, question
        self.history, self.token_count, self.limit = history, token_count, limit
        self.diagnostics = {}

    def search(self, query, top_k=5):
        actual, target, reason = focused_query(self.question,self.history,query,self.scopes,self.token_count,self.limit)
        # No unique entity => retain original hybrid ranking (same candidate depth).
        lexical, dense, _, _ = self.hybrid.search_components(actual, top_k=top_k)
        fused = reciprocal_rank_fusion(lexical,dense,top_k=len(lexical)+len(dense) or 1,
                                       rank_constant=self.hybrid.rank_constant)
        scoped = {s.path for s in self.scopes}
        def factor(hit):
            if target is None: return 1.0
            if hit.chunk.source_path == target.path: return 1.20
            if hit.chunk.source_path in scoped: return 0.80
            return 1.0
        ranked = sorted(fused,key=lambda h: (-h.score*factor(h),h.chunk.source_path,h.chunk.char_start,h.chunk.chunk_id))
        selected = ranked[:top_k]
        self.diagnostics = {'actual_query':actual,'query_tokens':self.token_count(actual),
            'scope':target.name if target else None,'reason':reason,'candidate_union':len(fused),
            'ranked_candidates':[{'chunk_id':h.chunk.chunk_id,'path':h.chunk.source_path,'rrf':h.score,
                                  'factor':factor(h),'adjusted':h.score*factor(h)} for h in ranked],
            'selected_count':len(selected)}
        return tuple(SearchHit(h.chunk,h.score*factor(h)) for h in selected)
