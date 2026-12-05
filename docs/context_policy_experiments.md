# G2 — Context policy experiments (development only)

The physical limit remains 5888 including one operational headroom token; generation reservation remains 256. The baseline prompt and default two-turn behavior of `answer_question` and `rag_smoke` are retained. The new `RAGEngine` owns one MiniLM encoder, dense matrix and BM25 index, shared by two RRF configurations (constant 60, candidate depths 10 and 20). It is intended for sequential use; it does not yet persist indexes to disk or handle corpus updates automatically.

## Paired diagnostic

| Policy | Prompt | top-k | candidates per method | evidence cap |
|---|---|---:|---:|---:|
| baseline | original | 5 | 10 | 1600 |
| prompt5 | concise/grounded | 5 | 10 | 1600 |
| compact3 | concise/grounded | 3 | 10 | 1600 |
| expanded10 | concise/grounded | 10 | 10 | 1600 |
| deep10 | concise/grounded | 10 | 20 | 1600 |

All use identical generation settings, frozen documents and fixed development conversation histories. The baseline applies the new retrieval query length check; existing short development histories should produce identical queries. Compare baseline vs prompt5 (prompt), prompt5 vs compact3/expanded10 (passage count), expanded10 vs deep10 (candidate depth). The soft cap stays constant to isolate retrieval-depth changes; inspect skipped passages and actual token counts. If it binds, a later paired evidence-budget experiment may be useful. No model-specific entity blacklist or hard product filter: general prompt instructions and passage count changes only. No automatic relevance cutoff or claim verifier yet.

Run `python -m scripts.evaluate_context_policies --output benchmarks/raw/context_policies_dev.json` with the pinned local server running. The default six questions are a deliberately targeted development diagnostic, not a representative accuracy estimate. Each policy runs once per question; policy order rotates per question, no controlled repetition or independent warmup. Gold annotations are used only after inference to compute included evidence recall and support manual review. Report preserves supplied source text. Manually assess required facts, fully correct responses (including no material error), source support, irrelevant claims, and abstention; unknown-ID count is not citation correctness. No held-out file is read.

## History

`select_history` measures the incremental Qwen prompt token cost of a contiguous suffix of complete user/assistant pairs and preserves room for the evidence cap where feasible. `bounded_retrieval_query` uses a separate MiniLM tokenizer count of the complete query including special tokens. Keep the current question intact; add recent previous user messages until the 256-token limit would be crossed. If the current question alone is too long, raise an explicit error. No silent token truncation. Long-term memory, query rewriting, and topic-change detection remain future work. The history demo is a structural synthetic test, not answer-quality validation. To use token-budget history with the reusable engine, use `dataclasses.replace(POLICIES['prompt5'], history_budget=1200)` (or another selected policy). The comparison holds history policy fixed to isolate the prompt and retrieval changes. Final application defaults are not selected yet.
