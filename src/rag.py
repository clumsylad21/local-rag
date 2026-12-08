"""Minimal local RAG orchestration; no evaluation answer keys in this module."""
import re
from time import perf_counter
from src.context import pack_context, checked_history, check_text, select_history, SYSTEM
from src.retrieval import retrieval_query


# Keep the entire current question; add only fitting recent prior user questions.
# token_count is an injected callable (MiniLM tokenizer including special tokens
# in the engine, synthetic len in tests), independent of Qwen's tokenizer.
# The caller supplies validated complete history pairs; retrieval_query filters
# out assistant answers to avoid directly recycling generated misinformation.
def bounded_retrieval_query(question, history, token_count, limit=256):
    """Keep the current question intact; add a contiguous suffix of prior user messages."""
    check_text(question)
    if type(limit) is not int or limit <= 0:
        raise ValueError('Query token limit must be positive')
    # Reject an oversized question explicitly; never silently truncate technical details.
    if token_count(question) > limit:
        raise ValueError(f'Current question exceeds embedding query limit ({limit} tokens); shorten it.')
    # Consider complete pairs newest-first; prepend to preserve chronological order.
    # Measure the full concatenated query each time, not independently summed lengths.
    # Break preserves a contiguous suffix, even if an older shorter turn might fit.
    kept = []
    for i in range(len(history)-2, -1, -2):
        trial = history[i:i+2] + kept
        if token_count(retrieval_query(question, trial)) > limit:
            break
        kept = trial
    return retrieval_query(question, kept), len(kept)//2


# Central request orchestrator: validate -> history -> retrieval -> pack -> generate.
# Inject client and any index exposing search(query, top_k=...); duck typing lets
# BM25, dense, hybrid or relevance-gated indexes share this same execution flow.
# No index construction, evaluation answer keys, or model loading in this function.
def answer_question(client, index, question, history=(), *, top_k=5,
                    max_tokens=256, evidence_budget=1600, system_prompt=SYSTEM,
                    history_budget=None, query_token_count=None, query_token_limit=256,
                    short_circuit_empty=False):
    # Monotonic wall-clock timer for full request; stage durations converted to ms.
    start = perf_counter()
    check_text(question)
    history = checked_history(history)
    original_turns = len(history)//2
    history_start = perf_counter()
    # Final app enables short_circuit_empty: with no history, no Qwen tokenization
    # is needed before retrieval. A rejected first-turn query can avoid all LLM
    # server calls. With prior history, adaptive selection may already contact it.
    deferred_verify = short_circuit_empty and not history
    # Legacy fixed policy keeps two complete pairs; adaptive policy counts Qwen tokens
    # and reserves evidence space. Retrieval history is selected from this retained history.
    if history_budget is None:
        history = history[-4:]
    elif not deferred_verify:
        client.verify_server()
        history = select_history(client, question, history, system_prompt=system_prompt,
                                 history_budget=history_budget, evidence_budget=evidence_budget,
                                 max_tokens=max_tokens)
    history_ms = (perf_counter()-history_start)*1000
    t = perf_counter()
    # Choose unbounded legacy query or actual MiniLM-bounded conversational query.
    # Both lexical and dense retrieval receive the same combined user-only query.
    if query_token_count is None:
        query, query_turns = retrieval_query(question, history), len(history)//2
    else:
        query, query_turns = bounded_retrieval_query(question, history, query_token_count, query_token_limit)
    # Pluggable retrieval; final app wraps hybrid index in relevance gate.
    # retrieval_ms includes query construction/token counting, search and gate work.
    hits = index.search(query, top_k=top_k)
    retrieval_ms = (perf_counter()-t)*1000
    t = perf_counter()
    # Fast deterministic abstention before packing; no completion and no PackedContext.
    # Zero generation counters mean no model generation, not necessarily no retrieval
    # or prior history preprocessing. Preserve diagnostics for the rejected request.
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
    # Verify runtime before packing if verification was not done in adaptive history.
    if history_budget is None or deferred_verify:
        client.verify_server()
    # Greedy evidence packing performs exact Qwen token accounting and both physical
    # and policy checks. Retrieved hits can differ from packed evidence. assembly_ms
    # includes deferred verification when applicable.
    packed = pack_context(client, question, history, hits, max_tokens=max_tokens,
                          evidence_budget=evidence_budget, max_passages=top_k, system_prompt=system_prompt)
    assembly_ms = (perf_counter()-t)*1000
    # Map prompt-local citation IDs to original chunk/path/character/line provenance.
    # Enumerate packed.selected, not raw hits: skipped candidates must not shift IDs.
    # Return scores and offsets for debugging; application attaches source text.
    sources = [{'id':f'S{i}', 'chunk_id':h.chunk.chunk_id,
                'source_path':h.chunk.source_path, 'char_start':h.chunk.char_start,
                'char_end':h.chunk.char_end, 'line_start':h.chunk.line_start,
                'line_end':h.chunk.line_end, 'score':h.score}
               for i,h in enumerate(packed.selected,1)]
    # Generate only when at least one evidence passage survives packing.
    # Inference client formats/tokenizes again, validates exact submitted IDs, and
    # checks runtime truncation, token counts and context/generation limits.
    if packed.selected:
        result = client.generate(packed.messages, max_tokens=packed.max_tokens)
        # Cross-component invariant: planned prompt count must match actual submitted count.
        # Equal counts do not prove identical token sequences or factual correctness.
        if result['prompt_tokens'] != packed.prompt_tokens:
            raise RuntimeError('Prompt token count changed between packing and generation')
    # Second abstention path: candidates existed or packing was attempted, but no
    # evidence survived. Still return packing diagnostics; no model completion.
    else:
        result = {'answer':'The available source passages are insufficient to answer this question.',
                  'prompt_tokens':0, 'generated_tokens':0, 'stop_type':'no_evidence'}
    # Regex extracts bracketed S-number citations; set difference finds unknown IDs.
    # This is reference/syntax validation only, not entailment or claim completeness.
    # quality.py adds finer citation diagnostics for the final application.
    cited = set(re.findall(r'\[S\d+\]', result['answer']))
    known = {'['+s['id']+']' for s in sources}
    # Return report plus PackedContext for observability/evaluation, not just answer.
    # evidence_delta_tokens is prompt_tokens - no-evidence baseline; history fields
    # distinguish original, generation-retained and retrieval-retained turns.
    # Final app combines history, assembly and inference preparation into context
    # preparation, and exposes native runtime prefill/decode rates separately.
    # Saved final D001 benchmark (2 warmups, 12 measured): median total 7.12 s,
    # retrieval 13.52 ms, context prep 217.89 ms, inference request 6.87 s.
    # Median prefill 177.57 tok/s, decode 13.09 tok/s; 787 input, 35 output.
    # Inference dominated this fixed dev workload, not a universal latency estimate.
    return {'generation':result, 'sources':sources, 'retrieved_count':len(hits),
            'skipped':packed.skipped, 'planned_prompt_tokens':packed.prompt_tokens,
            'base_tokens':packed.base_tokens, 'evidence_delta_tokens':packed.prompt_tokens-packed.base_tokens,
            'history_turns':packed.history_turns, 'original_history_turns':original_turns,
            'retrieval_history_turns':query_turns, 'history_selection_ms':history_ms,
            'retrieval_query_tokens':query_token_count(query) if query_token_count else None, 'retrieval_ms':retrieval_ms,
            'assembly_ms':assembly_ms, 'total_ms':(perf_counter()-start)*1000,
            'unknown_citations':sorted(cited-known), 'cited_ids':sorted(cited)}, packed
