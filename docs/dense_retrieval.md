# Dense retrieval — Phase E

Official sentence-transformers/all-MiniLM-L6-v2 FP32 ONNX export at revision
855bcf54d21334332f75db10bdd48970ff0ef547. CPUExecutionProvider, four intra-op
threads, sequential execution, batches of eight by default. The explicit setup
command downloads pinned artifacts and checks the published model SHA-256;
other files are hashed on acquisition and checked on every startup. Runtime
loads local files only. Keep models/ out of Git. The model card is downloaded
for attribution (Apache-2.0). Requirements pin direct dependencies; transitive
versions should be recorded with pip freeze for final reproduction.

Use the existing heading-aware ranking text and previous-user-message query
policy. Tokenizer adds special tokens, no truncation, actual maximum 256 tokens
including metadata; fail on overflow rather than silently lose evidence.
Pad each batch to its longest input, run encoder, mask padding during mean
pooling, L2-normalize 384-dimensional vectors. Exact float32 dot products
implement cosine ranking; ties use stable source order. Scores are not
probabilities. No persistent index or abstention threshold yet.

Evaluate only development records using the existing frozen corpus checks and
retrieval metrics. Record model load/hash time separately from index build,
query embedding separately from vector scoring, and token lengths. One warmup
query then one observation per development question. Compare to BM25 at the
same chunk configuration, history policy and retrieval depths. No generation.
