# Final architecture and engineering decisions

Application freeze: `94307f32086581cc530b2c138c0419f27593c8f4`.

## Execution path

1. `scripts/local_chat.html` sends JSON to `scripts/local_chat.py`. The HTTP server
   binds only to 127.0.0.1:8765, validates Host/origin, limits body size, handles
   `/ask` and `/reset`, and renders text without interpreting it as HTML.
2. `ChatSession` owns bounded history (32 messages). It retains successful
   accepted generated turns, excludes rejected turns, and clears on reset.
3. `src/application.py` owns a reusable `RAGEngine`, serializes requests with a
   lock, applies the selected relevance and context policy, attaches exact packed
   source text, and returns telemetry. It does not own browser history.
4. `src/engine.py` builds corpus chunks, BM25 postings, normalized MiniLM embeddings
   and hybrid indexes once. `src/ingestion.py` and `src/chunking.py` preserve source
   paths and character/line offsets. The selected chunk configuration uses 700
   characters with 120-character overlap and heading-aware boundaries.
5. `src/rag.py` checks input/history, selects a bounded history suffix and forms
   a retrieval query from prior user messages and the current question. The query
   must fit the embedding tokenizer's 256-token cap. The current question is not
   silently truncated.
6. `src/retrieval.py`, `src/embeddings.py`, `src/hybrid.py`: BM25 lexical matching
   complements semantic cosine search. RRF adds reciprocal rank contributions
   `1/(60 + rank)` from each retriever; raw scores are not mixed.
7. `src/relevance.py` uses the maximum raw dense cosine from that same retrieval
   call, not RRF as confidence. A rejected standalone query bypasses completion,
   template/tokenization and runtime verification. With history, runtime calls
   may already have been needed for history selection; rejection still avoids
   completion.
8. `src/context.py` fits passages and history by the actual model-specific token
   counts. `src/inference.py` checks `/health`, `/props`, `/slots`, formats via
   `/apply-template`, tokenizes via `/tokenize`, and sends exact token IDs to
   `/completion`. Temperature 0, seed 42, no prompt reuse, non-streaming.
9. `src/quality.py` detects canonical source IDs and unknown/noncanonical mentions.
   This checks citation syntax, not whether a passage entails a claim.

## Why these decisions

| Decision | Rationale and evidence |
|---|---|
| Native llama.cpp server | Separate application from backend placement; explicit template/tokenizer, runtime and timing controls. |
| Vulkan preferred; CPU fallback | Synthetic backend benchmark showed 1.59–2.88x median request speedup across 128–1536 input tokens; decode improvements smaller. |
| Small quantized model | Fits the intended resource-constrained deployment. This project does not establish the best possible model or quantization. |
| Exact dense index | 179,712-byte FP32 matrix; an ANN index or vector database would add complexity at 117 chunks. |
| Hybrid retrieval | Exact identifiers and lexical matches complement semantic paraphrases. |
| RRF depth 10, top 5 | Dev RRF10 recall 96.97%, 21/22 complete, MRR@5 0.8977; increasing depth to 20 alone reduced recall to 92.42%. |
| No cross-encoder in final path | RRF10 and CE10 both reached 96.97% recall@5; MRR improved 0.8977 to 0.9106, median retrieval+reranking rose from 11.98 to 390.64 ms. Load raised working set by about 140 MiB in that experiment. |
| Concise prompt and exact context accounting | Avoid uncontrolled context overflow and unnecessary generated text; final run had zero truncation or output-limit stops. |
| Gate | Cheap relevance heuristic calibrated on dev; unrelated smoke request avoided generation. Does not decide whether the evidence is sufficient. |
| Standard-library HTTP UI | Minimal dependencies; observability, source inspection and demonstration rather than frontend complexity. |

The reranker figures come from `benchmarks/raw/reranker_dev.json`; backend results
from `benchmarks/raw/backend_benchmark_20261204T001506_487865Z.json`.
Do not treat dev comparisons as independently blind validation. See
`docs/inference_foundation.md` for the context boundary failure and correction.

## Reliability and security scope

133 of 134 tests passed, with one Windows symlink-creation permission skip.
Manual checks reported successful offline use, reset, source inspection, runtime
shutdown error and recovery. Both ports were observed listening at 127.0.0.1.
HTTP unit tests exercise invalid input, cross-origin/Host rejection and unknown
paths. The separate inference server is not a hardened network service.
No automatic model downloads during request processing. Local-only does not
mean universally secure: local processes and untrusted documents remain relevant
threats. No concurrency, streaming, TTFT or network deployment claim is made.

## Extension priorities (not implemented)

Improve citation adherence and numerical/version reasoning using new development
data, evaluate larger and more representative corpora, isolate performance
variance using GPU/OS counters and controlled power conditions, and only then
consider scalable indexing or more sophisticated reranking. Do not tune the
reported frozen held-out run.
