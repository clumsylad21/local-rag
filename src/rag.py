"""Minimal local RAG orchestration; no evaluation answer keys in this module."""
import re
from time import perf_counter
from src.context import pack_context, checked_history, check_text
from src.retrieval import retrieval_query


def answer_question(client, index, question, history=(), *, top_k=5,
                    max_tokens=256, evidence_budget=1600):
    start = perf_counter()
    check_text(question)
    # Bound retrieval history to the last two complete turns. Encoder rejects overflow.
    history = checked_history(history)[-4:]
    query = retrieval_query(question, history)
    hits = index.search(query, top_k=top_k)
    retrieval_ms = (perf_counter()-start)*1000
    t = perf_counter()
    client.verify_server()
    packed = pack_context(client, question, history, hits, max_tokens=max_tokens,
                          evidence_budget=evidence_budget, max_passages=top_k)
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
            'history_turns':packed.history_turns, 'retrieval_ms':retrieval_ms,
            'assembly_ms':assembly_ms, 'total_ms':(perf_counter()-start)*1000,
            'unknown_citations':sorted(cited-known), 'cited_ids':sorted(cited)}, packed
