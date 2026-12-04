# Atlas evaluation v1

Synthetic benchmark for a fictional Atlas Runtime 1.8 knowledge base, not HP documentation.

- `dev.jsonl`: 24 scored turns for development and tuning.
- `heldout.jsonl`: 36 scored turns for final reporting only.
- `manifest.json`: hashes of the evaluation files and the verified source snapshot.

Do not index this directory, the scripts directory, or the corpus manifest. Index only
`data/atlas_kb/`. Keep held-out records out of tuning scripts, prompts and retrieval rules.
The authors created both splits; this is a procedural holdout, not independently blind.
Fact-family labels do not overlap across splits, but documents and related topics do.

## Schema and scoring contract

Each record contains a scored question, primary category, split, fact family, answerability,
expected answer, required facts, evidence groups and optional prior conversation turns.
Multi-turn examples use fixed, non-answer-bearing prior turns. They evaluate the final
user turn, not the accuracy of a generated first answer. A future live multi-turn check
can supplement these controlled cases. Never supply expected answers or annotations to
the model, except gold evidence text in a separately labeled oracle diagnostic.

Evidence groups are conjunctive; alternatives within each group are disjunctive. Each
span uses a source path relative to repository root, exact quote, zero-based Python
Unicode character offsets [start,end), and one-based inclusive line numbers. Offsets refer
to the UTF-8/LF source as written. Keep provenance through chunking. Use union of retrieved
source intervals to determine whether a gold span is covered; do not count overlapping
chunks twice. Span annotations are representative, not an exhaustive list of every
valid paraphrase in the corpus. Equivalent supporting passages may be adjudicated with a
fixed rubric and disclosed separately; do not tune against held-out adjudication.
Relevant source documents are the union of the annotated alternatives. A multi-document
question has evidence across at least two documents; some facts are repeated elsewhere.

For answerable questions, report group recall@k, complete group coverage@k and MRR of
first relevant passage (define partial-span matching separately, if used). Repeat group
coverage on passages actually included in the prompt. Exclude unanswerable cases from
retrieval relevance averages; evaluate abstention separately. Score required facts
individually by meaning, allowing equivalent units/wording, and score fully correct only
if all required facts are present with no material errors. Assess citation support and
unsupported claims separately. For unanswerable questions, success requires acknowledging
insufficient corpus evidence without inventing the missing fact. Do not treat a missing
citation as an unsupported claim automatically; inspect the supplied evidence.

Use identical question sets, generation settings and history for comparisons; record
prompt/token counts, latency and configuration. For multi-turn retrieval, use a fixed
history handling policy across methods. No-RAG is a separate diagnostic baseline.

Corpus/evaluation provenance is frozen by the manifest hashes after review and Git commit.
The A1 manifest retains its original draft label; the A2 manifest pins its exact bytes.
Do not silently edit labels or tune against the held-out set. If a genuine annotation error
is discovered, document the correction, version it, and report whether results were seen.
