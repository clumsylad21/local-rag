# G3 — Evidence selection and citation reliability

This is a development-only paired diagnostic, not a new frozen benchmark. G2 files and policies remain unchanged. All policies keep 5 passages, the same 1,600-token evidence cap, 256 output reservation, and the G2 fixed short history policy for comparison. The separately tested 1,200-token generation history policy remains available through G3Policy(history_budget=1200). Actual application defaults are not frozen until the diagnostic is reviewed.

| Policy | Query/scope | Prompt | Candidates per retriever |
|---|---|---|---:|
| prompt5 | G2 | G2 concise | 10 |
| focus5 | corpus-derived entity hints + soft rerank | G2 concise | 10 |
| focuscite5 | same | stricter citation syntax | 10 |
| focusdeep5 | same | stricter citation syntax | 20 |

The scope heuristic discovers a normalized file stem and a matching `Product Name, platform ID` declaration. It uses unique names/aliases only. Explicit single-product questions may discard stale retrieval history; pronoun-like follow-ups may resolve the latest retained prior user message. Comparisons and ambiguous scopes fall back to G2. Expansion is checked against the actual MiniLM tokenizer. No current question is truncated. Re-rank the full RRF candidate union using multipliers 1.2 for the target product-specific document, 0.8 for another recognized product-specific document, 1.0 for shared documents. These are heuristic weights, not calibrated probabilities. No hard filtering. Unscoped documents retain normal scores. The approach is deliberately limited to this document convention; it is not a general entity linker, topic detector, or a claim verifier. It can misresolve ambiguous language and overpromote an irrelevant same-product passage. The focused report stores original and actual query token counts, scope and candidate ranks.

Citation presence, validity and noncanonical ID mentions are separate diagnostics. They do not measure entailment or enforce citation use. No automatic retries, fabricated citations, or silent answer edits. A pure justified abstention needs no citation. For answerable benchmark questions the valid-citation presence metric is descriptive even if the model abstains. The review tool requires human labels to compute factual correctness, grounding and correctly cited claim rates. A missing citation is not a factual error by itself. Gold annotations are not exhaustive (D007 Compact3 in G2 is a known example); preserve original evidence scores and document alternative support separately. All scoring occurs after generation. Keep heldout untouched. One generation per pair, rotated order, six targeted dev questions; not an unbiased accuracy or latency estimate. Optionally use D003 and D011 as additional development checks.
