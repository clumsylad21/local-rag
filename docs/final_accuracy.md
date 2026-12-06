# Final held-out accuracy and failure analysis

## Protocol

36 scored turns from the frozen `atlas-eval-v1` held-out split, 32 answerable and
4 unanswerable. One request per question, fixed supplied history for multi-turn
records, no cross-question history, no warm-up, no retries. The same frozen
application as the browser runs each request. Gold annotations are used only
for evaluation, not passed into the model. The pre-gate ranking is observed
without a second search. Evidence recall measures coverage of annotated source
intervals, averaging across answerable questions, not answer correctness.

Both splits were authored as part of the project, so the holdout is procedural
rather than independently blind. Fixed-history multi-turn records test the final
turn, not full generated conversations. Source annotations are representative,
not exhaustive. No tuning after viewing held-out results.

## Results

| Metric | Value |
|---|---:|
| Raw Recall@5 / packed recall | 96.3542% / 96.3542% |
| Complete annotated evidence | 30/32 (93.75%) |
| MRR@5 | 0.822917 |
| Answerable rejected by gate | 0/32 |
| In-domain unanswerable rejected by gate | 0/4 |
| Correct / partial / incorrect (all) | 30 / 3 / 3 |
| Fully correct answerable | 26/32 (81.25%) |
| Fully correct all | 30/36 (83.33%) |
| Correct abstentions | 4/4 |
| Answerable responses with valid canonical citation ID | 17/32 (53.13%) |
| Unknown canonical citation IDs | 0 |
| Grounded material claims | 64/71 (90.14%) |
| Correctly cited material claims | 30/71 (42.25%) |

Semantic results are AI-assisted reviewer judgments, not independent human
scores. The rubric counts distinct material claims, requires all requested facts
and qualifications for full correctness, and distinguishes support by any packed
passage from support by an associated canonical citation. Pure abstention
statements are not material factual claims. Claim segmentation and citation scope
are subjective; the project author should verify the ratings, especially borderline
cases. The raw report and review are hash-linked and aggregate successfully.

## Category breakdown

| Category | n | Correct | Partial | Incorrect | Annotated recall |
|---|---:|---:|---:|---:|---:|
| direct_factual | 4 | 4 | 0 | 0 | 100.00% |
| semantic_paraphrase | 6 | 5 | 1 | 0 | 100.00% |
| exact_identifier | 5 | 5 | 0 | 0 | 100.00% |
| multi_document | 5 | 3 | 1 | 1 | 76.67% |
| distractor_heavy | 5 | 4 | 1 | 0 | 100.00% |
| numerical_configuration | 3 | 1 | 0 | 2 | 100.00% |
| unanswerable | 4 | 4 | 0 | 0 | N/A |
| multi_turn | 4 | 4 | 0 | 0 | 100.00% |


## Failure attribution

- H016: version reasoning. The model incorrectly concludes that firmware 2.1
  satisfies a minimum of 2.2. The necessary evidence is supplied.
- H026: cross-product confusion. It uses the Air's 12 W Quiet setting rather than
  the Pro's 18 W; correct active limit is min(18, 22) = 18 W.
- H027: numerical and source confusion. Correct difference is 80 - 55 = 25 W.
  The answer gives inconsistent differences and invents a source contradiction.
- H006, H019, H025: incomplete requested facts or qualifications.
- H017 and H019 have incomplete annotated recall (0.5 and 1/3), but semantically
  equivalent evidence appears in other supplied passages. Preserve the original
  annotation-based metric; do not relabel or silently inflate recall.
- H004: factual answer is correct but cites S2 instead of the supporting S3.
  Valid identifier syntax does not establish evidence entailment.

## Per-question audit trail

| ID | Assessment | Annotated packed recall | Material / supported / correctly cited claims | Reviewer notes |
|---|---|---:|---:|---|
| H001 | correct | 100.00% | 1 / 1 / 0 | 2 TB NVMe SSD supported by S1; no citation. |
| H002 | correct | 100.00% | 1 / 1 / 1 | 86 Wh supported by cited S2. |
| H003 | correct | 100.00% | 1 / 1 / 0 | 64-bit Windows 11 24H2 supported by S1/S2/S5; no citation. |
| H004 | correct | 100.00% | 1 / 1 / 0 | Airflow supported by S3, not cited S2 (which describes power/temperature). |
| H005 | correct | 100.00% | 2 / 2 / 2 | Peak low-precision operation throughput; not token speed or context length; S1 supports both. |
| H006 | partial | 100.00% | 3 / 3 / 3 | Correct NPU rejection, compiled graph scope and format mismatch (S2/S3). Does not explicitly give CPU/GPU as the supported GGUF route, a required fact. |
| H007 | correct | 100.00% | 3 / 3 / 3 | Correct distinction and first-token observation requirement, S1/S2. Wording about total latency not including TTFT is imprecise: it does not separately measure observed TTFT. |
| H008 | correct | 100.00% | 2 / 2 / 2 | File size insufficient, quantization and sequence-state explanation supported by S1. Required fact permits any of sequence state, activations or workspace. |
| H009 | correct | 100.00% | 2 / 2 / 1 | Untrusted input/policy and no authorization supported by S1; explicit citation attached to first claim, second repeats/elaborates without canonical citation. |
| H010 | correct | 100.00% | 1 / 1 / 1 | No measured energy efficiency from configured limit, S1. |
| H011 | correct | 100.00% | 2 / 2 / 0 | Initialization succeeded, graph timed out (S1). Opening phrase execution succeeded is misleading, but immediately narrowed to initialization and followed by timeout. |
| H012 | correct | 100.00% | 3 / 3 / 0 | Discovery then initialization failure, checks, AP16 discrete report all S1; no citation. |
| H013 | correct | 100.00% | 2 / 2 / 0 | Context overflow and remedy S1; no citation. |
| H014 | correct | 100.00% | 2 / 2 / 0 | No readable supported documents and unsupported PDF/word processing S1; no citation. |
| H015 | correct | 100.00% | 2 / 2 / 0 | Nonlocal blocked and loopback remedy S1; no citation. |
| H016 | incorrect | 100.00% | 3 / 2 / 2 | False firmware sufficiency despite S2 minimum 2.2 and S5 explaining 2.1 lacks interface. Driver recommendation and reset fix are supported by S3; firmware conclusion repeated, counted once. |
| H017 | correct | 50.00% | 2 / 2 / 2 | S1 supports sensor label update; S2 supports 92 C. Annotated threshold span in atlas_studio.md missed, but release notes provide equivalent evidence. |
| H018 | correct | 100.00% | 2 / 2 / 0 | Driver family/minimum S3; default discrete GPU S2; no citation. |
| H019 | partial | 33.33% | 2 / 2 / 2 | Blocked/reset reason and replacement S1; omits required explicit minimum 7.3.12, present in S3/S4. S1 supports the two missed annotated groups semantically. |
| H020 | correct | 100.00% | 3 / 3 / 3 | Local-only profile S1; disconnect and exercise pipeline, check missing-package fetches S2. Citation block explicitly associates audit with S2. |
| H021 | correct | 100.00% | 2 / 2 / 0 | AA14-2.3 fix and Windows restart supported by S1/S2; no citation. |
| H022 | correct | 100.00% | 1 / 1 / 0 | No threshold change, 90 C; S2 is correct but noncanonical. |
| H023 | correct | 100.00% | 2 / 2 / 0 | 8 GB unaffected by system RAM, S2/S5; broader memory expansion claim S4. Source mentions noncanonical. |
| H024 | correct | 100.00% | 2 / 2 / 2 | Rollback rejection and authorized recovery exception S1. |
| H025 | partial | 100.00% | 2 / 1 / 1 | 4096 correct; 8192 maximum number correct but missing compatible-model qualification required by gold and S1. Strict qualification scoring. |
| H026 | incorrect | 100.00% | 1 / 0 / 0 | 12 W is Air Quiet value (S5); Pro requires min(18,22)=18 W, S4/S2. Cross-product mix-up. |
| H027 | incorrect | 100.00% | 5 / 1 / 0 | Only 80 W Performance supported. Claims 30 W and 50 W differences, 30 W Balanced, and contradiction are wrong; S1/S2 agree on 55/80 W. Noncanonical sources also misattributed. |
| H028 | correct | 100.00% | 1 / 1 / 0 | Below 40% S2; no citation. |
| H029 | correct | N/A | 2 / 2 / 0 | Correct abstention; hardware/memory and ports described in S1/S5, no citation. |
| H030 | correct | N/A | 3 / 3 / 0 | Correct abstention; context and reservation S1, performance terminology S2/S4, no citations. |
| H031 | correct | N/A | 1 / 1 / 0 | Correct abstention; configured deadline wording S1, noncanonical. |
| H032 | correct | N/A | 3 / 3 / 0 | Correct abstention; administrator encryption responsibility, no independent full disk encryption and reliance on OS/organization policy S1; noncanonical. AES example is hypothetical, not an asserted answer. |
| H033 | correct | 100.00% | 3 / 3 / 3 | 128 GB validated expansion, 64 GB factory and four slots S1. |
| H034 | correct | 100.00% | 1 / 1 / 1 | Display resolution/refresh pair S1. |
| H035 | correct | 100.00% | 1 / 1 / 0 | Correct file and directory semantically, S1. Doubled path separators in generated text are a formatting flaw; no citation. |
| H036 | correct | 100.00% | 1 / 1 / 1 | At most four passages S1. |


## Provenance

- Application commit: `94307f32086581cc530b2c138c0419f27593c8f4`
- Evaluation SHA-256: `75507c093030298c5d3fa8c88810fd884502635d4c34d26e487164f39d132c8e`
- Corpus manifest SHA-256: `e677d1d3e1677cf607e9635f3f5a061d3aa3cee33718b8583312be688e185756`
- Raw report SHA-256: `91a57fafc348947677857d97364c58be3c57c29ca8b210da3cc8cf7d871eaafb`
- `benchmarks/raw/final_heldout.json`
- `benchmarks/raw/final_heldout_review.json`
- `evaluation/README.md` (scoring contract)

All metrics refer to the frozen run, not a post-hoc improved version.
