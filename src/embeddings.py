"""Local, CPU-only MiniLM encoding and exact dense retrieval."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from src.retrieval import SearchHit, ranking_text

REPO = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '855bcf54d21334332f75db10bdd48970ff0ef547'
MODEL_SHA256 = '6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452'
MODEL_DIR = Path('models/all-MiniLM-L6-v2-onnx')
ARTIFACTS = {'model.onnx': 'onnx/model.onnx', 'tokenizer.json': 'tokenizer.json', 'README.md': 'README.md'}
DIM = 384
MAX_TOKENS = 256


def sha_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_artifacts(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_bytes())
    if manifest['repo'] != REPO or manifest['revision'] != REVISION or set(manifest['files']) != set(ARTIFACTS):
        raise ValueError('Unexpected embedding model manifest')
    if manifest['files']['model.onnx'] != MODEL_SHA256:
        raise ValueError('Model hash differs from official pinned artifact')
    for name, expected in manifest['files'].items():
        if sha_file(root / name) != expected:
            raise ValueError(f'Embedding artifact hash mismatch: {name}')
    return manifest


def mean_pool_normalize(hidden, mask):
    hidden = np.asarray(hidden, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    if hidden.ndim != 3 or hidden.shape[:2] != mask.shape or hidden.shape[2] != DIM:
        raise ValueError('Unexpected encoder output shape')
    weights = mask[..., None]
    count = weights.sum(axis=1)
    if np.any(count <= 0):
        raise ValueError('Empty attention mask')
    pooled = (hidden * weights).sum(axis=1) / count
    norm = np.linalg.norm(pooled, axis=1, keepdims=True)
    if not np.isfinite(pooled).all() or not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError('Invalid embedding')
    return np.ascontiguousarray(pooled / norm, dtype=np.float32)


class MiniLMEncoder:
    def __init__(self, model_dir=MODEL_DIR, *, threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        if type(threads) is not int or threads < 1:
            raise ValueError('threads must be a positive integer')
        self.manifest = verify_artifacts(model_dir)
        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / 'tokenizer.json'))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.pad_id = self.tokenizer.token_to_id('[PAD]')
        if self.pad_id is None:
            raise ValueError('Missing pad token')
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(Path(model_dir) / 'model.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
        self.inputs = {x.name for x in self.session.get_inputs()}
        if not {'input_ids', 'attention_mask'} <= self.inputs or self.inputs - {'input_ids', 'attention_mask', 'token_type_ids'}:
            raise ValueError(f'Unexpected model inputs: {self.inputs}')
        if 'last_hidden_state' not in {x.name for x in self.session.get_outputs()}:
            raise ValueError('Expected last_hidden_state output')
        self.threads = threads
        self.last_stats = {}

    def encode(self, texts, *, batch_size=8):
        texts = list(texts)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        if not texts or any(not isinstance(s, str) or not s.strip() for s in texts):
            raise ValueError('Expected nonempty texts')
        t = perf_counter()
        encoded = self.tokenizer.encode_batch(texts, add_special_tokens=True)
        lengths = [len(e.ids) for e in encoded]
        if max(lengths) > MAX_TOKENS:
            i = next(i for i, n in enumerate(lengths) if n > MAX_TOKENS)
            raise ValueError(f'Embedding input {i} has {lengths[i]} tokens; limit {MAX_TOKENS}; no truncation. Reduce chunk or query size.')
        tok_ms = (perf_counter()-t)*1000
        run_ms = pool_ms = 0.0
        results = []
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start:start+batch_size]
            width = max(len(e.ids) for e in batch)
            ids = np.full((len(batch), width), self.pad_id, dtype=np.int64)
            mask = np.zeros_like(ids)
            types = np.zeros_like(ids)
            for i,e in enumerate(batch):
                n = len(e.ids)
                ids[i,:n] = e.ids
                mask[i,:n] = e.attention_mask
                types[i,:n] = e.type_ids
            feed = {'input_ids':ids, 'attention_mask':mask, 'token_type_ids':types}
            t = perf_counter()
            hidden = self.session.run(['last_hidden_state'], {k:feed[k] for k in self.inputs})[0]
            run_ms += (perf_counter()-t)*1000
            t = perf_counter()
            results.append(mean_pool_normalize(hidden, mask))
            pool_ms += (perf_counter()-t)*1000
        self.last_stats = {'token_lengths': lengths, 'tokenization_ms': tok_ms, 'onnx_ms': run_ms, 'pooling_ms': pool_ms}
        return np.concatenate(results, axis=0)


class DenseIndex:
    def __init__(self, chunks, encoder, *, include_headings=True, batch_size=8):
        self.chunks = tuple(sorted(chunks, key=lambda c:(c.source_path,c.char_start,c.chunk_id)))
        if not self.chunks or len({c.chunk_id for c in self.chunks}) != len(self.chunks):
            raise ValueError('Expected nonempty, unique chunks')
        self.encoder = encoder
        self.matrix = encoder.encode([ranking_text(c,include_headings) for c in self.chunks],batch_size=batch_size)
        self.build_stats = dict(encoder.last_stats)
        if self.matrix.shape != (len(self.chunks),DIM):
            raise ValueError('Unexpected index shape')
        self.last_stats = {}

    def search(self, query, top_k=5):
        if type(top_k) is not int or top_k <= 0:
            raise ValueError('top_k must be a positive integer')
        if not query.strip():
            return ()
        t = perf_counter()
        q = self.encoder.encode([query])[0]
        embedding_ms = (perf_counter()-t)*1000
        t = perf_counter()
        scores = self.matrix @ q
        ranked = np.argsort(-scores, kind='stable')[:top_k]
        hits = tuple(SearchHit(self.chunks[int(i)],float(scores[i])) for i in ranked)
        self.last_stats = {'query_embedding_ms':embedding_ms,'vector_search_ms':(perf_counter()-t)*1000, **self.encoder.last_stats}
        return hits
