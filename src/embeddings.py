"""Local, CPU-only MiniLM encoding and exact dense retrieval."""
# Dense retrieval pipeline: pinned model -> local tokenizer and ONNX session
# -> batched token states -> masked mean pooling -> L2-normalized vectors.
# Build a corpus matrix once; at query time encode one text and score all rows.
# This is a bi-encoder-style retrieval path, not Qwen answer generation.
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from src.retrieval import SearchHit, ranking_text

# Pin the pretrained MiniLM model snapshot rather than downloading mutable main.
# The ONNX file contains the model graph and weights; tokenizer.json supplies
# the matching vocabulary, tokenization and special-token rules.
REPO = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '855bcf54d21334332f75db10bdd48970ff0ef547'
# Independent expected digest of the official FP32 ONNX model artifact.
MODEL_SHA256 = '6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452'
MODEL_DIR = Path('models/all-MiniLM-L6-v2-onnx')
ARTIFACTS = {'model.onnx': 'onnx/model.onnx', 'tokenizer.json': 'tokenizer.json', 'README.md': 'README.md'}
# DIM is the fixed hidden/embedding width; MAX_TOKENS is the input sequence
# limit, including metadata and special tokens. These are different quantities.
DIM = 384
MAX_TOKENS = 256


# Hash a binary file through its file object instead of reading the entire
# model into a Python bytes object. Return the 64-character SHA-256 hex digest.
def sha_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


# Validate local model identity and integrity before loading the runtime.
# Installation is explicit in scripts/setup_embeddings.py; no auto-download.
def verify_artifacts(root):
    root = Path(root)
    # Manifest records the repository, revision, required filenames and hashes.
    manifest = json.loads((root / 'manifest.json').read_bytes())
    # Compare the expected model snapshot and exact set of artifact names.
    # Set comparison ignores ordering but rejects missing or extra manifest keys.
    if manifest['repo'] != REPO or manifest['revision'] != REVISION or set(manifest['files']) != set(ARTIFACTS):
        raise ValueError('Unexpected embedding model manifest')
    # Check the manifest's model hash against an independent pinned value; a
    # replaced model plus a rewritten manifest must not pass this check.
    if manifest['files']['model.onnx'] != MODEL_SHA256:
        raise ValueError('Model hash differs from official pinned artifact')
    # Hash actual bytes for every required file. Tokenizer and README hashes
    # are recorded at acquisition, not independently pinned here; this detects
    # later changes relative to an unchanged manifest, not arbitrary tampering.
    for name, expected in manifest['files'].items():
        if sha_file(root / name) != expected:
            raise ValueError(f'Embedding artifact hash mismatch: {name}')
    return manifest


# Convert token-level hidden states (B,L,D) to one unit-length vector per text.
# B=batch size, L=padded sequence width, D=384. For each text,
# p = sum(mask_i * hidden_i) / sum(mask_i); embedding = p / ||p||_2.
# Mask padding even though attention already uses it: padded output states
# need not be zero. Normalization makes subsequent dot products cosine scores.
def mean_pool_normalize(hidden, mask):
    # Use consistent float32 arithmetic; asarray can reuse an existing compatible
    # array and avoids unintended float64 promotion when multiplying an int64 mask.
    hidden = np.asarray(hidden, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    # Require rank 3, matching batch/token axes, and the expected hidden width.
    # Short-circuit the rank check before indexing shape[2].
    if hidden.ndim != 3 or hidden.shape[:2] != mask.shape or hidden.shape[2] != DIM:
        raise ValueError('Unexpected encoder output shape')
    # Insert a singleton final axis: (B,L) -> (B,L,1). NumPy broadcasting scales
    # all D features with one mask value per token, without explicitly tiling it.
    weights = mask[..., None]
    # Reduce the sequence axis to (B,1), giving valid-token count per text.
    # Reject an all-masked sequence before division. Upstream supplies a binary mask.
    count = weights.sum(axis=1)
    if np.any(count <= 0):
        raise ValueError('Empty attention mask')
    # Element-wise mask -> sum over tokens -> divide by valid-token count.
    # Shapes: (B,L,D) -> (B,D), with (B,1) denominator broadcast across D.
    # The product may allocate a full hidden-size temporary; work is O(B*L*D).
    pooled = (hidden * weights).sum(axis=1) / count
    # Compute one Euclidean norm sqrt(sum(p_j^2)) per row. keepdims=True keeps
    # shape (B,1) so each embedding row is divided by its own magnitude.
    norm = np.linalg.norm(pooled, axis=1, keepdims=True)
    # Fail on NaN/Inf or zero norm rather than hiding a degenerate embedding
    # with an epsilon. Finite hidden padding is removed by multiplication;
    # NaN * 0 is still NaN and will be rejected by these checks.
    if not np.isfinite(pooled).all() or not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError('Invalid embedding')
    # Return C-contiguous float32 unit vectors of shape (B,D). Row-major layout
    # stores each vector's features together for downstream numerical operations.
    return np.ascontiguousarray(pooled / norm, dtype=np.float32)


# Reusable CPU-only inference engine: verify and load once, encode many times.
class MiniLMEncoder:
    def __init__(self, model_dir=MODEL_DIR, *, threads=4):
        # Deferred imports: artifact helpers and pooling tests do not need to import
        # the inference libraries merely to import this module. NumPy is still required.
        import onnxruntime as ort
        from tokenizers import Tokenizer
        if type(threads) is not int or threads < 1:
            raise ValueError('threads must be a positive integer')
        # Verify model/tokenizer before creating the session or generating embeddings.
        self.manifest = verify_artifacts(model_dir)
        # Load the pretrained tokenizer locally, not the BM25 regex tokenizer and
        # not the Qwen generation tokenizer. IDs must match the model vocabulary.
        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / 'tokenizer.json'))
        # No silent truncation: encode() checks the full token length and rejects
        # overflow, so a chunk's embedding does not silently omit its tail.
        self.tokenizer.no_truncation()
        # No global padding: construct rectangular tensors separately for each batch.
        self.tokenizer.no_padding()
        # Look up PAD in the vocabulary; do not hardcode its ID or reject valid ID 0.
        self.pad_id = self.tokenizer.token_to_id('[PAD]')
        if self.pad_id is None:
            raise ValueError('Missing pad token')
        # Intra-op threads parallelize work inside individual operators. Sequential
        # graph scheduling avoids enabling inter-op parallel execution; it does NOT
        # make inference single-threaded. Four threads is a configurable baseline.
        # The inter-op thread setting is relevant to parallel graph execution.
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Persistent ONNX session reuses the loaded graph and execution resources.
        # Explicit CPU provider avoids relying on an accelerator or implicit backend.
        self.session = ort.InferenceSession(str(Path(model_dir) / 'model.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
        # Inspect declared model input names; require input_ids and attention_mask,
        # permit token_type_ids, reject names this application cannot supply.
        self.inputs = {x.name for x in self.session.get_inputs()}
        if not {'input_ids', 'attention_mask'} <= self.inputs or self.inputs - {'input_ids', 'attention_mask', 'token_type_ids'}:
            raise ValueError(f'Unexpected model inputs: {self.inputs}')
        # Require token-level output for our own pooling; shape is checked later.
        if 'last_hidden_state' not in {x.name for x in self.session.get_outputs()}:
            raise ValueError('Expected last_hidden_state output')
        # Store configuration and latest-call diagnostics (not a cumulative log).
        self.threads = threads
        self.last_stats = {}

    # Encode an iterable of nonempty strings in consecutive inference batches.
    # Returns one float32 normalized D-vector per text in original input order.
    # Tokenization is performed for the full collection before batching inference.
    def encode(self, texts, *, batch_size=8):
        # Materialize iterable once for validation and reuse. Call with [query], not
        # a bare string (which would otherwise be iterated character by character).
        texts = list(texts)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        # Short-circuit invalid text detection before tokenizer/model invocation.
        if not texts or any(not isinstance(s, str) or not s.strip() for s in texts):
            raise ValueError('Expected nonempty texts')
        # Time tokenization and length checks; perf_counter measures elapsed seconds.
        t = perf_counter()
        # Each Encoding provides ids, attention_mask and type_ids. Special tokens
        # are inserted by the pretrained tokenizer and count toward the 256 limit.
        encoded = self.tokenizer.encode_batch(texts, add_special_tokens=True)
        lengths = [len(e.ids) for e in encoded]
        # Reject the first oversized sequence before executing any ONNX batch.
        # next() finds the first offending input index for a useful error message.
        if max(lengths) > MAX_TOKENS:
            i = next(i for i, n in enumerate(lengths) if n > MAX_TOKENS)
            raise ValueError(f'Embedding input {i} has {lengths[i]} tokens; limit {MAX_TOKENS}; no truncation. Reduce chunk or query size.')
        tok_ms = (perf_counter()-t)*1000
        # Accumulate model and pooling times across batches. Keep compact pooled
        # outputs rather than retaining every token-level output.
        run_ms = pool_ms = 0.0
        results = []
        # Slice consecutive batches of up to batch_size; the last can be smaller.
        # With 117 chunks and batch size 8 this yields 14 full batches and 5 remaining
        # chunks in the final batch (15 ONNX calls).
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start:start+batch_size]
            # Dynamic padding: width is the longest encoded sequence in THIS batch.
            # Reduces unnecessary padding relative to one global width. No length bucketing.
            width = max(len(e.ids) for e in batch)
            # Allocate (B,L) int64 inputs: token IDs initially PAD, mask and segment IDs
            # initially zero. int64 matches the expected ONNX input representation.
            ids = np.full((len(batch), width), self.pad_id, dtype=np.int64)
            mask = np.zeros_like(ids)
            types = np.zeros_like(ids)
            # Right-pad implicitly by filling only the prefix [:n] of each row.
            # The mask marks valid positions with 1 and padding with 0. Token-type IDs
            # describe segments (normally zero for our single-text inputs), not positions.
            for i,e in enumerate(batch):
                n = len(e.ids)
                ids[i,:n] = e.ids
                mask[i,:n] = e.attention_mask
                types[i,:n] = e.type_ids
            # Map ONNX input names to arrays. Filter the mapping to declared input names
            # so token_type_ids is supplied only when the model exposes it.
            feed = {'input_ids':ids, 'attention_mask':mask, 'token_type_ids':types}
            t = perf_counter()
            # Execute the requested output; run returns a list of outputs, so [0] selects
            # last_hidden_state (B,L,384), not the first text in the batch.
            hidden = self.session.run(['last_hidden_state'], {k:feed[k] for k in self.inputs})[0]
            run_ms += (perf_counter()-t)*1000
            t = perf_counter()
            # Immediately pool and normalize each batch to (B,384). This drops the token
            # axis and preserves the input-to-output row order.
            results.append(mean_pool_normalize(hidden, mask))
            pool_ms += (perf_counter()-t)*1000
        # These stage timers do not cover all overhead (e.g. array construction and
        # final concatenation); the enclosing DenseIndex timer measures full encoding.
        self.last_stats = {'token_lengths': lengths, 'tokenization_ms': tok_ms, 'onnx_ms': run_ms, 'pooling_ms': pool_ms}
        # Concatenate along rows, not features: batch outputs -> (N,384).
        return np.concatenate(results, axis=0)


# Exact dense retrieval: one row per original chunk, in the same stable order
# as the chunk tuple. The encoder is injected, allowing reuse and fake-encoder
# unit tests without running the neural model.
class DenseIndex:
    def __init__(self, chunks, encoder, *, include_headings=True, batch_size=8):
        # Canonical order ensures stable row-to-chunk mapping and deterministic ties.
        # Reject empty corpora and duplicate IDs before building the embedding matrix.
        self.chunks = tuple(sorted(chunks, key=lambda c:(c.source_path,c.char_start,c.chunk_id)))
        if not self.chunks or len({c.chunk_id for c in self.chunks}) != len(self.chunks):
            raise ValueError('Expected nonempty, unique chunks')
        self.encoder = encoder
        # Encode heading-enriched ranking text once, not source metadata as extra
        # citation coverage. For the recorded 117 chunks, (117,384) float32 consumes
        # 179,712 bytes (175.5 KiB), excluding model/runtime and chunk storage.
        self.matrix = encoder.encode([ranking_text(c,include_headings) for c in self.chunks],batch_size=batch_size)
        # Snapshot build diagnostics before query encoding overwrites last_stats.
        # Shape check enforces one D-dimensional row per chunk; the encoder contract
        # provides finite, normalized vectors.
        self.build_stats = dict(encoder.last_stats)
        if self.matrix.shape != (len(self.chunks),DIM):
            raise ValueError('Unexpected index shape')
        self.last_stats = {}

    # Encode only the current retrieval query; compare against precomputed rows.
    # Return at most K original chunks even for low/negative similarity scores.
    # No absolute relevance threshold here; later relevance gating handles that.
    def search(self, query, top_k=5):
        if type(top_k) is not int or top_k <= 0:
            raise ValueError('top_k must be a positive integer')
        # Blank query returns no hits without running MiniLM.
        if not query.strip():
            return ()
        t = perf_counter()
        # One-element input list gives (1,D); [0] extracts a query vector (D,).
        # The surrounding timer includes all encoding steps, not only ONNX inference.
        q = self.encoder.encode([query])[0]
        embedding_ms = (perf_counter()-t)*1000
        t = perf_counter()
        # Matrix-vector multiply: (N,D) @ (D,) -> (N,), one dot product per chunk.
        # Both sides are L2-normalized, so scores equal cosine similarity (up to FP
        # rounding). Exact search is O(N*D); no ANN structure or vector DB needed
        # for the small corpus. NumPy delegates numeric work to native routines.
        scores = self.matrix @ q
        # argsort returns row indices, not values. Negate for descending order; stable
        # sorting keeps canonical chunk order for exact ties. Full sort then slice K.
        ranked = np.argsort(-scores, kind='stable')[:top_k]
        # Map row indices back to original source-preserving chunks. Convert NumPy
        # scalars to native Python types for the shared SearchHit interface.
        hits = tuple(SearchHit(self.chunks[int(i)],float(scores[i])) for i in ranked)
        # Vector-search timing includes dot products, sorting and hit construction.
        # Merge the encoder's per-stage timings using dictionary unpacking. Recorded
        # dev median: ~4.008 ms query encoding, ~0.062 ms vector search; the encoder
        # dominates for 117 chunks (see benchmarks/raw/dense_dev_baseline.json).
        self.last_stats = {'query_embedding_ms':embedding_ms,'vector_search_ms':(perf_counter()-t)*1000, **self.encoder.last_stats}
        return hits
