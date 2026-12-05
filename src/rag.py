"""Minimal local RAG orchestration; no evaluation answer keys in this module."""
import re
from time import perf_counter
from src.context import pack_context, checked_history, check_text, select_history, SYSTEM
from src.retrieval import retrieval_query


def bounded_retrieval_query(question, history, token_count, limit=256):
    """Keep the current question intact; add a contiguous suffix of prior user messages."""
    check_text(question)
    if type(limit) is not int or limit <= 0:
        raise ValueError('Query token limit must be positive')
    if token_count(question) > limit:
        raise ValueError(f'Current question exceeds embedding query limit ({limit} tokens); shorten it.')
    kept = []
    for i in range(len(history)-2, -1, -2):
        trial = history[i:i+2] + kept
        if token_count(retrieval_query(question, trial)) > limit:
            break
        kept = trial
    return retrieval_query(question, kept), len(kept)//2


def answer_question(client, index, question, history=(), *, top_k=5,
                    max_tokens=256, evidence_budget=1600, system_prompt=SYSTEM,
                    history_budget=None, query_token_count=None, query_token_limit=256,
                    short_circuit_empty=False):
    start = perf_counter()
    check_text(question)
    history = checked_history(history)
    original_turns = len(history)//2
    history_start = perf_counter()
    deferred_verify = short_circuit_empty and not history
    if history_budget is None:
        history = history[-4:]
    elif not deferred_verify:
        client.verify_server()
        history = select_history(client, question, history, system_prompt=system_prompt,
                                 history_budget=history_budget, evidence_budget=evidence_budget,
                                 max_tokens=max_tokens)
    history_ms = (perf_counter()-history_start)*1000
    t = perf_counter()
    if query_token_count is None:
        query, query_turns = retrieval_query(question, history), len(history)//2
    else:
        query, query_turns = bounded_retrieval_query(question, history, query_token_count, query_token_limit)
    hits = index.search(query, top_k=top_k)
    retrieval_ms = (perf_counter()-t)*1000
    t = perf_counter()
    if short_circuit_empty and not hits:
        # No evidence: no template/tokenization or completion is needed.
        result = {'answer':'The available source passages are insufficient to answer this question.',
                  'prompt_tokens':0, 'generated_tokens':0, 'stop_type':'no_evidence'}
        return {'generation':result, 'sources':[], 'retrieved_count':0, 'skipped':(),
                'planned_prompt_tokens':0, 'base_tokens':0, 'evidence_delta_tokens':0,
                'history_turns':len(history)//2, 'original_history_turns':original_turns,
                'retrieval_history_turns':query_turns, 'history_selection_ms':history_ms,
                'retrieval_query_tokens':query_token_count(query) if query_token_count else None,
                'retrieval_ms':retrieval_ms, 'assembly_ms':0.0,
                'total_ms':(perf_counter()-start)*1000,
                'unknown_citations':[], 'cited_ids':[]}, None
    if history_budget is None or deferred_verify:
        client.verify_server()
    packed = pack_context(client, question, history, hits, max_tokens=max_tokens,
                          evidence_budget=evidence_budget, max_passages=top_k, system_prompt=system_prompt)
    assembly_ms = (perf_counter()-t)*1000
    sources = [{'id':f'S{i}', 'chunk_id':h.chunk.chunk_id,
                'source_path':h.chunk.source_path, 'char_start':h.chunk.char_start,
                'char_end':h.chunk.char_end, 'line_start':h.chunk.line_start,
                'line_end':h.chunk.line_end, 'score':h.score}
               for i,h in enumerate(packed.selected,1)]
    if packed.selected:
        result = client.generate(packed.messages, max_tokens=packed.max_tokens)
        if result['prompt_tokens'] != packed.prompt_tokens:
            raise RuntimeError('Prompt token count changed between packing and generation')
    else:
        result = {'answer':'The available source passages are insufficient to answer this question.',
                  'prompt_tokens':0, 'generated_tokens':0, 'stop_type':'no_evidence'}
    cited = set(re.findall(r'\[S\d+\]', result['answer']))
    known = {'['+s['id']+']' for s in sources}
    return {'generation':result, 'sources':sources, 'retrieved_count':len(hits),
            'skipped':packed.skipped, 'planned_prompt_tokens':packed.prompt_tokens,
            'base_tokens':packed.base_tokens, 'evidence_delta_tokens':packed.prompt_tokens-packed.base_tokens,
            'history_turns':packed.history_turns, 'original_history_turns':original_turns,
            'retrieval_history_turns':query_turns, 'history_selection_ms':history_ms,
            'retrieval_query_tokens':query_token_count(query) if query_token_count else None, 'retrieval_ms':retrieval_ms,
            'assembly_ms':assembly_ms, 'total_ms':(perf_counter()-start)*1000,
            'unknown_citations':sorted(cited-known), 'cited_ids':sorted(cited)}, packed
