# Day 2 — Local RAG engine: revision notes

HP System Software Engineer take-home assignment | December 4, 2026

## 1. The story of Day 2

Day 1 established a local inference engine using llama.cpp and Qwen3.5-2B Q4_K_M on Windows. It validated the CPU and Vulkan backends, exact prompt tokenization, response checks, and a physical context of 5,888 tokens with one operational headroom token. But a functioning LLM is not necessarily a factual assistant. Our Day 1 VRAM example demonstrated that distinction. Day 2 added an external knowledge pipeline so the model can answer questions from local documentation rather than relying entirely on its pretrained knowledge.

Our architecture is intentionally modular. The offline preparation path reads files, creates structured documents, chunks them and builds lexical and dense indexes. The online query path (online here means at request time, not internet access) retrieves evidence, combines rankings, packs the prompt under the exact context budget and calls the local LLM. Evaluation is a separate workflow: it submits questions and compares results against ground truth. No model weights are trained or modified.

```text
Local .txt/.md files → ingestion → chunking
                                      ├── BM25 inverted index
                                      └── MiniLM vector matrix
User question + prior user turns → both indexes → RRF → ranked evidence
Current question + history + selected evidence → exact context assembly
                                               → LlamaClient → local Qwen
                                               → answer + source references
Evaluation questions → same pipeline → compare outputs with gold evidence/answers
```

## 2. Phase A — Corpus and evaluation design

We created a synthetic knowledge base for three fictional Atlas AI PCs, with related technical terminology, distinct configurations, version-dependent behavior, troubleshooting and error codes. This is not genuine HP documentation. The three products create natural ambiguity: an Atlas Air fact should not be confused with an Atlas Pro or Studio fact. Firmware exceptions, similar error codes, paraphrased symptoms and dispersed prerequisites make retrieval harder than simple keyword lookup.

The corpus has 15 documents (13 Markdown, 2 plain text), 8,080 whitespace-delimited words, 54,301 bytes and 54,263 Unicode characters. It resides in `data/atlas_kb/`. The source manifest records file hashes and counts. The corpus and evaluation generators are `scripts/build_atlas_corpus.py` and `scripts/build_atlas_evaluation.py`.

### Development and held-out sets

Both sets of questions use the *same* knowledge corpus. We do not split the knowledge documents, train the LLM on questions, or ingest answer keys. The development set (24 questions) lets us repeatedly evaluate and adjust engineering parameters. The held-out set (36) is reserved for assessing the configuration after tuning. Because we authored both sets and can access them, the holdout is procedural, not independently authored or genuinely blind. Fact-family labels are separated, but documents and related topics overlap. This is a small synthetic benchmark, not evidence of universal real-world accuracy.

| Primary category | Dev | Held-out |
|---|---:|---:|
| Direct factual | 4 | 4 |
| Semantic paraphrase | 4 | 6 |
| Exact identifier | 3 | 5 |
| Multi-document | 3 | 5 |
| Distractor-heavy | 3 | 5 |
| Numerical/configuration | 3 | 3 |
| Unanswerable | 2 | 4 |
| Multi-turn | 2 | 4 |
| Total | 24 | 36 |

There are 54 answerable questions, 6 unanswerable questions, 69 required evidence groups and 79 annotated spans. `evaluation/dev.jsonl` and `evaluation/heldout.jsonl` contain question, answerability, expected answer, required facts, evidence groups, category, split, fact family and optional fixed history. The annotations are representative rather than exhaustive. The fixed histories test the final follow-up turn, not a generated preceding conversation. At runtime only the question and applicable history go into retrieval; gold answers and evidence annotations are used for scoring, not prompting. A separately labeled oracle experiment could supply gold evidence for diagnosis.

### Ground truth independent of chunking

Each gold span is a repository-relative path, exact quote, zero-based Unicode character interval `[start,end)` and one-based inclusive line range. Alternative passages within one evidence group are OR conditions. Multiple required groups are AND conditions. To satisfy a group, the union of retrieved source intervals must cover a complete annotated alternative; duplicate overlapping text does not increase coverage. This means we can change chunk boundaries without regenerating ground truth.

For D001 the display sentence occupies `[636,709)` of `atlas_air_14.md`; the later chunk `[202,711)` covers it fully.

### Reproducibility and line endings

LF (`\n`) is one character/byte; CRLF (`\r\n`) is two. Editors may show them identically, but conversion shifts character offsets and changes raw-byte SHA-256. `.gitattributes` sets LF for the corpus, evaluation files and source manifest. `git ls-files --eol` reports `i/lf` for the staged/index version, `w/lf` for the physical working copy, and `eol=lf` for the enforced checkout rule. The corpus manifest retains its original draft label because its exact bytes are pinned by the evaluation manifest. The frozen checkpoint is `3a725bc`; both generators passed read-only verification, 28 original tests passed, and Git push succeeded. Structural integrity checks are not exhaustive semantic validation.

## 3. Phase B — Ingestion

Ingestion reads only the explicitly selected knowledge root from SSD into Python objects in system RAM. It is not training, embedding or transferring the corpus into Qwen. `src/ingestion.py` recursively discovers .txt/.md (case-insensitive), sorts relative paths and performs bounded binary reads with strict UTF-8 decoding. The original text, including Markdown, CRLF, BOM and Unicode, remains unchanged. A Document contains document_id (path-derived SHA-256), source_path (root-relative POSIX path), original text, content_hash (raw-byte SHA-256), size_bytes and duplicate_of. Content edits change the content hash but not the path-based ID; renames change the ID. Exact duplicate bytes are marked, not discarded, preserving provenance.

Unsupported extensions are ignored; empty, malformed, NUL-containing, unreadable or oversized documents are reported. The initial configurable file limit is 2 MiB. Missing or invalid roots are fatal. Symlinks and Windows reparse points are skipped. The loader is not a complete filesystem security sandbox; hard links, malicious concurrent changes, wrong-root selection and aggregate memory limits remain concerns. The evaluation directory is excluded by configuring the correct root, not by assuming the loader can infer which files contain answer keys.

Windows validation: 15 documents, 15 unique hashes, no issues, exact manifest/round-trip check passed. One measured ingestion time was 13.002 ms. Later runs varied substantially (11.405 to 347.120 ms among logged runs); these are single observations, not a controlled caching/antivirus experiment. Tests at this phase: 39 passed, 1 skipped (Windows disallowed symlink creation).

## 4. Phase C — Chunking

Whole-document retrieval wastes prompt space and can dilute a semantic representation with unrelated topics. Small chunks increase precision but can fragment facts; large chunks preserve context at the cost of additional noise and prefill. We selected a simple structure-aware baseline, not an optimized universal policy: 700 Unicode characters maximum and 120 characters of requested selective overlap.

`src/chunking.py` recognizes Markdown ATX headings (not headings inside ordinary fenced code), prefers paragraph boundaries, and falls back to splitting near whitespace with overlap when necessary. Very long unbroken strings are hard-split to guarantee progress. It does not overlap across preferred paragraph/section boundaries. The heading hierarchy is metadata, not part of the original evidence interval. Every chunk preserves source path, parent document ID, content hash, exact text, offsets and inclusive line numbers. Chunk IDs depend on document identity, content hash and interval. The invariant is `chunk.text == document.text[chunk.char_start:chunk.char_end]`. Whitespace-only windows may be omitted; all non-whitespace source text must be covered. This is a heuristic, not a full Markdown parser.

Measured Windows results: 117 chunks from 15 documents, 193/476/696 min/median/max characters, 25/70/123 min/median/max words, chunk/source character ratio 1.004x, 2.192 ms single-run chunking time. Exact slices, unique IDs, bounds and non-whitespace coverage passed. Some short disclaimer chunks remain; no corpus-specific filtering was added.

Three different limits: chunk size in characters, MiniLM input limit of 256 WordPiece tokens, and Qwen total physical context of 5,888 generation-model tokens. Character length does not guarantee either tokenizer limit. Heading prefixes also consume embedding tokens.

## 5. Phase D — BM25 lexical retrieval

BM25 ranks passages using term matches, inverse document frequency (rarer terms are more informative), saturating within-chunk term frequency and length normalization. With N indexed chunks, df(t) chunks containing term t, and f(t,d) occurrences in a chunk, our implementation uses:

```text
IDF(t) = ln(1 + (N - df(t) + 0.5)/(df(t) + 0.5))
score(q,d) = sum over unique query terms t of
    IDF(t) * f(t,d)*(k1+1) / [f(t,d)+k1*(1-b+b*len(d)/avg_len)]
k1 = 1.2, b = 0.75
```

We tokenize case-insensitively, keep full technical compounds and emit component aliases for hyphen/underscore/slash terms, keep dotted versions whole, and do not stem or remove stopwords. Example: AX-204 → ax-204, ax, 204. Heading metadata is included in ranking text. An inverted index stores postings (term → chunk and frequency), lengths and IDF; no need to tokenize all chunks on every query. A query returns positive lexical matches ranked by score with deterministic ties. BM25 scores are not confidence probabilities.

The Windows index has 117 chunks, 1,489 vocabulary terms and 77.97 mean indexed terms. Initial build 10.195 ms; median search 0.256 ms (one measured search per question). The lexical baseline is strong for exact identifiers but can miss semantic paraphrases and conversational references.

## 6. Phase E — Dense retrieval

MiniLM (`sentence-transformers/all-MiniLM-L6-v2`) is a small six-layer encoder with 384-dimensional embeddings, not an autoregressive generator. We use the FP32 ONNX export, pinned model revision, local tokenizer and manifest verification. `scripts/setup_embeddings.py` performs initial explicit download; later runtime loads local files only. Dependencies are NumPy, ONNX Runtime and Tokenizers, not PyTorch/Transformers. CPUExecutionProvider, four intra-op threads, sequential execution and batch size eight are initial choices. The direct dependencies are pinned; record transitive versions before final submission.

The tokenizer supplies input IDs and attention masks, adds special tokens, and rejects inputs above 256 tokens without silent truncation. MiniLM produces a contextual vector per token. Attention-mask-aware mean pooling averages only real token representations (not batch padding), then L2 normalization makes the result a unit vector. The dot product of two normalized vectors equals their cosine similarity. This enables `scores = embedding_matrix @ query_vector`, then exact ranking with deterministic ties. No vector database is needed for this corpus: 117 × 384 × 4 bytes = 179,712 bytes = 175.5 KiB, with 44,928 multiply-accumulate pairs per exhaustive query score calculation (excluding sorting and encoding). Model and index metadata consume additional memory.

Measured Windows results: embedding input lengths min/median/max = 38/102/174, all under 256. Model loading and verification 1,065.392 ms, dense build 2,093.384 ms, median query embedding 4.008 ms, median vector search 0.062 ms, median total search 4.094 ms. Encoder execution, not vector search, dominates. Component medians need not sum to total median. Dense retrieval solved D007 and D023 but missed D003 and D011 and had incomplete D012/D013 evidence.

## 7. Phase F — Hybrid ranking and targeted tuning

BM25 and cosine scores have incompatible scales, so we combine ranks with equal-weight Reciprocal Rank Fusion (RRF): for each chunk sum `1/(c + rank)` across candidate lists. Ranks are one-based, absent chunks contribute zero, and duplicate chunk IDs across methods are merged. A large c flattens rank contributions and rewards agreement; a smaller c emphasizes high positions. Candidate depth controls which ranks contribute, independently of the number of final passages returned. Neither parameter represents calibrated confidence.

### Evaluation metrics

Only 22 answerable development questions enter relevance averages; two unanswerable questions are reserved for abstention checks. Evidence-group recall@k is the fraction of required groups covered by the top k, averaged per question (macro average). Complete coverage requires all groups. MRR@k averages reciprocal rank of the first individual chunk fully containing any annotated span, or zero if none within k. Partial spans may collectively increase group coverage without increasing MRR. Annotations can undercount alternative valid evidence. No held-out evaluation was run.

| Configuration | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Complete@5 | MRR@5 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 72.73% | 87.88% | 87.88% | 95.45% | 86.36% | .8409 |
| Dense | 62.88% | 81.06% | 85.61% | 92.42% | 81.82% | .7742 |
| RRF c60 d20 | 81.06% | 83.33% | 92.42% | 100% | 90.91% | .8864 |
| RRF c10 d20 | 81.06% | 87.88% | 92.42% | 100% | 90.91% | .8902 |
| RRF c60 d10 | 81.06% | 83.33% | 96.97% | 96.97% | 95.45% | .8977 |

The selected c60/d10 configuration prioritizes top-five coverage: 21/22 complete questions vs 19/22 BM25, 18/22 dense and 20/22 original hybrid. It improves macro recall@5 by 9.09 percentage points over BM25. It sacrifices top-ten coverage relative to the depth-20 configurations; BM25 and c10/d20 remain better at top three. This is a development-selected starting configuration, not universally optimal. We stopped tuning after two targeted experiments.

| Category | BM25@5 | Dense@5 | Selected hybrid@5 |
|---|---:|---:|---:|
| Direct factual | 100% | 75% | 100% |
| Distractor-heavy | 100% | 100% | 100% |
| Exact identifier | 100% | 66.67% | 100% |
| Multi-document | 77.78% | 61.11% | 77.78% |
| Multi-turn | 50% | 100% | 100% |
| Numerical/configuration | 100% | 100% | 100% |
| Semantic paraphrase | 75% | 100% | 100% |

D007 (stale index): lexical missed it, dense found it, baseline fusion demoted it, smaller candidate depth restored it. Actual contributing ranks were not inspected, so the specific mechanism is a hypothesis. D012 (AS01 no NPU) retains only 1 of 3 required groups at top five; depth-20 hybrid reaches complete coverage at top ten. D023 (follow-up memory expansion) is recovered by dense and hybrid. These categories contain very few questions and are not broad statistical evidence. Union of BM25/dense top five yields 96.97% recall and 95.45% complete coverage with up to ten unique chunks, not a fair five-result competitor.

Initial hybrid median total search = 5.108 ms (BM25 .300, dense 4.646, fusion .072 ms separately). Selected config total = 5.044 ms (BM25 .247, dense 4.778, fusion .046). c10/d20 = 4.294 ms. One observation per question; timing differences across runs are not evidence of speedups caused by tuning.

## 8. Phase G — Context assembly and first end-to-end RAG answers

The selected application starts with c=60, depth=10 per method, top five final evidence candidates, 700/120 chunking. Prior user messages help resolve references for retrieval; up to two complete past turns are used for generation history. The assembler builds system instructions, JSON source records with citation IDs/paths/line ranges, history and current question. Treat sources as untrusted text. No gold answers enter the prompt.

Greedy packing tentatively appends each ranked full passage and uses the real Qwen chat template and tokenizer to count the complete prompt. Skip repeated text or known control markers, and skip passages exceeding budgets instead of truncating them silently. The initial soft evidence budget is 1,600 incremental formatted prompt tokens, output reservation 256, and hard rule `prompt_tokens + reserved_output_tokens + 1 <= 5888`. If the base history prompt is too long, drop oldest complete pairs. Source IDs are assigned consistently. LlamaClient.generate formats and tokenizes again, validates the hard limit independently, and sends the exact validated token IDs; a changed prompt token count is a failure. Repeated formatting/tokenization is a correctness-first choice; optimize only after profiling. Empty selected evidence bypasses generation. Citation validation only checks unknown bracketed IDs, not whether claims are supported or citations are missing.

### Live smoke results (target laptop)

| Case | Prompt tokens | Incremental evidence tokens | Startup ms | Retrieval ms | Assembly + verification ms | Query ms | Stop |
|---|---:|---:|---:|---:|---:|---:|---|
| D001 | 712 | 567 | 2814.448 | 5.899 | 206.569 | 16956.398 | eos |
| D007 | 709 | 558 | 3479.762 | 12.929 | 229.810 | 16146.534 | eos |
| D021 | 702 | 558 | 3316.532 | 12.360 | 257.785 | 14084.992 | eos |
| D023 | 774 | 602 | 4096.369 | 15.427 | 261.804 | 21506.887 | eos |
| AX-204 vs AX-205 | 843 | 697 | 2811.889 | 5.396 | 218.817 | 23293.954 | limit |

All used the 256-token output reservation, reported no unknown citation IDs, and stayed under the physical context limit by a wide margin. Maximum allocated = 843 + 256 + 1 = 1,100 tokens; 4,788 unused. The evidence cap did not bind these observed prompts. The answerable annotated smoke cases D001/D007/D023 had included evidence recall 1.0. D021 is unanswerable and does not have evidence recall. Arbitrary error-code query is not a scored benchmark question. Startup is separate from query time: the smoke CLI rebuilds indexes per invocation; the application should reuse them. Median of these five query times is 16.956 s, not a controlled benchmark. No streaming or TTFT measurement yet; actual generated counts must be taken from telemetry, not inferred from reservation.

### What the answers teach us

- D001: resolution 1920 x 1200 and refresh 60 Hz correct; repeated explanation and irrelevant processor thermal threshold. Correct evidence doesn't guarantee concise answers.
- D007: successfully states that manual changes require rebuilding a stale index. The retrieved evidence translates into a useful answer. The Atlas docs describe a fictional product, not necessarily the behavior of our own current CLI, which rebuilds indexes on invocation.
- D021: correctly declines to invent a Wi-Fi chipset. One successful abstention does not establish a calibrated rejection mechanism.
- D023: correct maximum 64 GB, but conflates factory two 16 GB modules (32 GB) with maximum supported capacity. The source states the two slots support combined 64 GB with validated modules. Additional GPU claim about reverting to 8 GB is unsupported and cites Studio, a different product with a factory 16 GB GPU. Correct retrieval plus syntactically valid citations can still produce unsupported statements.
- AX-204/205: core distinction is initialization failure versus execution timeout, but older AA14 firmware is only a conditional scenario for AX-204, not an exclusive cause. The answer hit output limit, not physical context overflow.

The first three scored development smoke answers meet their core expected answers, D023 has material extra errors. This is a qualitative assessment of selected cases, not formal end-to-end accuracy. In future scoring, separate required-fact accuracy, fully correct answer rate, citation support, groundedness, abstention and unsupported claims. No unknown citation IDs is not evidence of citation correctness. A concise prompt and controlled evidence selection are sensible next experiments; do not use held-out data for these changes. An oracle evidence diagnostic may help distinguish retrieval failure from generation failure.

## 9. What is complete and what remains

A through G have live functional validation on the target laptop, including successful end-to-end generation. The latest full Windows unit-test count has not been supplied; 86 tests are expected after all installers, with one potential symlink skip. Run the entire suite before committing. The Phase A Git checkpoint is verified; the final Day 2 commit still needs the user to create/push it. The source and evaluation snapshot should remain unchanged. Earlier unit counts and Linux/mock tests are not a substitute for current target-device checks.

Day 3 priority: build a persistent in-process RAG engine reused across requests and a minimal local chat interface, improve the prompt toward short direct answers and supported citations, measure warm latency, handle errors and history, then add streaming and true TTFT. Index rebuilding per request is unnecessary. Consider persistence only if startup cost justifies it. Preserve the 5,888 context and exact token safety logic. Harden localhost URL enforcement, CORS/authentication, model control-token handling, untrusted document handling and runtime lifecycle. The current safeguards are limited, not a complete prompt-injection defense. Test full application with network disabled after initial setup. Formal dev accuracy/latency evaluation, focused tuning, then final held-out evaluation after freeze remain. Record configuration, software versions, raw measurements, limitations and reproducible instructions. Keep the December 8 internal finish goal and December 9 submission deadline in mind.

## 10. Interview narration (short version)

I started by separating inference correctness from answer correctness. We already had a local runtime with exact model-token context accounting. To evaluate retrieval fairly, I created a version-controlled synthetic technical corpus and evidence-annotated development/held-out questions. I preserved original source offsets through ingestion and chunking, so the benchmark is independent of chunk boundaries. BM25 was strong on technical identifiers; a lightweight CPU ONNX MiniLM encoder was better on semantic paraphrases and conversational context. On our small development dataset, equal-weight rank fusion with a smaller candidate pool raised top-five evidence recall from 87.88% for BM25 to 96.97%, with complete evidence for 21/22 answerable questions. The embedding matrix was only 175.5 KiB and hybrid retrieval about 5 ms. I then integrated evidence packing with our exact Qwen token budget and generated grounded answers locally. Some answers still mixed product details or made unsupported claims despite correct evidence, so I treat retrieval, context assembly, and generation quality as separate metrics. The next focus is usable local application integration and rigorous final evaluation, not chasing perfect development recall.

## 11. Reproduction commands

Run from `D:\local-rag` with activated `.venv`. Commands below assume the Day 2 implementation is installed; use new report filenames for repeated runs.

```powershell
python -m scripts.build_atlas_corpus --check
python -m scripts.build_atlas_evaluation --check
python -m unittest discover -s tests -v
python -m scripts.inspect_ingestion --verify-atlas
python -m scripts.inspect_chunking --sample 3
python -m scripts.setup_embeddings --check
python -m scripts.evaluate_bm25 --output benchmarks/raw/bm25_dev_baseline.json
python -m scripts.evaluate_dense --output benchmarks/raw/dense_dev_baseline.json
python -m scripts.evaluate_hybrid --output benchmarks/raw/hybrid_dev_baseline.json
python -m scripts.evaluate_hybrid --rank-constant 10 --candidate-depth 20 --output benchmarks/raw/hybrid_dev_c10_d20.json
python -m scripts.evaluate_hybrid --rank-constant 60 --candidate-depth 10 --output benchmarks/raw/hybrid_dev_c60_d10.json
# Start llama.cpp once in a separate terminal:
python -m scripts.launch_server
# In the first terminal:
python -m scripts.rag_smoke --dev-id D001 --output benchmarks/raw/rag_smoke_d001.json
python -m scripts.rag_smoke --dev-id D007 --output benchmarks/raw/rag_smoke_d007.json
python -m scripts.rag_smoke --dev-id D021 --output benchmarks/raw/rag_smoke_d021.json
python -m scripts.rag_smoke --dev-id D023 --output benchmarks/raw/rag_smoke_d023.json
python -m scripts.rag_smoke --question 'What is the difference between AX-204 and AX-205?'
```

Source basis: the user's Day 2 PowerShell logs, the installed phase B–G generator source and documentation, and frozen GitHub corpus at `3a725bc`. The numbers are reported observations, not rerun in the note-writing environment. No held-out questions were read for these notes.
