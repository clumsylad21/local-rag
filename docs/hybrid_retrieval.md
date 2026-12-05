# Hybrid retrieval — Phase F

Equal-weight reciprocal rank fusion (RRF): sum 1/(rank_constant + rank)
for a chunk's appearances in the lexical and dense candidate lists. Ranks
are one-based, absent chunks contribute zero, duplicate IDs are merged across
lists, and ties use source path/start/ID. Default constant 60 and candidate
pool 20 per method are initial choices, not tuned results. Retrieve top 10
for reporting at k=1,3,5,10; return fewer when candidates are exhausted.
RRF combines ranks rather than incompatible raw scores; it does not estimate
answerability. Consensus can demote a strong single-retriever hit. Candidate
depth and constant affect ranking; no reranker or learned fusion is used.

Run `python -m scripts.evaluate_hybrid --output benchmarks/raw/hybrid_dev_baseline.json`.
Rebuild both indexes over the same verified corpus and use the same query history,
chunking, heading policy and relevance evaluator as prior baselines. One warmup,
then sequential BM25 and dense search plus fusion for each development query;
record component timings (medians need not add up). Candidate lists are longer
than the standalone baseline's top 10 so latency is not strictly identical.
Report per-question and per-category results, and the union of the two top-five
lists as a variable-size coverage diagnostic (not a top-five competitor). No
held-out questions are read and no generation is performed. RRF scores must not
be interpreted as confidence. Real-model evaluation occurs on the target laptop.
