"""Optional local cross-encoder. Runtime never downloads artifacts."""
from pathlib import Path
import json
from time import perf_counter
import numpy as np
from src.embeddings import sha_file
from src.retrieval import SearchHit, ranking_text

# Experimental FP32 ONNX cross-encoder (~91 MB graph), separate from the bi-encoder.
# Joint query/passage attention yields one relevance logit per pair, not an embedding.
# Unlike corpus embeddings, pair-specific logits cannot be precomputed before a query.
REPO = 'cross-encoder/ms-marco-MiniLM-L6-v2'
REVISION = '9cc09816f0a7a8aaceefa40a3cfbb843c1bfa579'
MODEL_SHA256 = '5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a'
MODEL_DIR = Path('models/ms-marco-MiniLM-L6-v2-onnx')
ARTIFACTS = {'model.onnx':'onnx/model.onnx','tokenizer.json':'tokenizer.json','config.json':'config.json','README.md':'README.md'}
MAX_PAIR_TOKENS = 512


# Validate pinned repo/revision/model hash and all recorded artifact checksums.
# Explicit setup downloads artifacts; runtime only reads and verifies local files.
def verify_artifacts(root):
    root = Path(root)
    m = json.loads((root/'manifest.json').read_bytes())
    if m['repo'] != REPO or m['revision'] != REVISION or set(m['files']) != set(ARTIFACTS):
        raise ValueError('Unexpected cross-encoder manifest')
    if m['files']['model.onnx'] != MODEL_SHA256:
        raise ValueError('Pinned model SHA mismatch')
    for name, expected in m['files'].items():
        if sha_file(root/name) != expected:
            raise ValueError(f'Cross-encoder artifact hash mismatch: {name}')
    return m


# Require exactly one finite score per unique candidate; preserve original chunk provenance.
# Sort by descending logit, then original rank for deterministic ties.
def rank_scored(hits, scores):
    hits = tuple(hits)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(hits),) or not np.isfinite(scores).all():
        raise ValueError('Expected one finite logit per candidate')
    if len({h.chunk.chunk_id for h in hits}) != len(hits):
        raise ValueError('Duplicate candidate')
    # Stable ties retain the original RRF order. Logits are not probabilities.
    order = sorted(range(len(hits)), key=lambda i: (-scores[i],i))
    return tuple(SearchHit(hits[i].chunk,float(scores[i])) for i in order)


# Optional CPU reranker using existing ONNX Runtime and tokenizers dependencies.
# The final application does not instantiate this model.
class CrossEncoder:
    def __init__(self, model_dir=MODEL_DIR, *, threads=4, batch_size=8):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        if type(threads) is not int or threads < 1 or type(batch_size) is not int or batch_size < 1:
            raise ValueError('Positive integer threads and batch size required')
        self.manifest = verify_artifacts(model_dir)
        # Disable implicit padding/truncation; enforce the pair budget before inference.
        # Dynamic batch padding is performed explicitly in score().
        self.tokenizer = Tokenizer.from_file(str(Path(model_dir)/'tokenizer.json'))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.pad_id = self.tokenizer.token_to_id('[PAD]')
        if self.pad_id is None:
            raise ValueError('Missing pad token')
        # Four intra-op threads and sequential execution by default; explicit CPU provider.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(Path(model_dir)/'model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
        # Validate model input/output contract, including optional segment IDs.
        self.inputs = {x.name for x in self.session.get_inputs()}
        if not {'input_ids','attention_mask'} <= self.inputs or self.inputs - {'input_ids','attention_mask','token_type_ids'}:
            raise ValueError(f'Unexpected ONNX inputs: {self.inputs}')
        if 'logits' not in {x.name for x in self.session.get_outputs()}:
            raise ValueError('Expected logits output')
        self.batch_size = batch_size
        self.last_stats = {}

    # Score nonempty query-passage pairs. Pair length includes both texts and special
    # tokens; the 512-token limit is independent of bi-encoder and Qwen budgets.
    def score(self, query, passages):
        passages = list(passages)
        if not isinstance(query,str) or not query.strip() or not passages or any(not isinstance(p,str) or not p.strip() for p in passages):
            raise ValueError('Nonempty query and passages required')
        start = perf_counter()
        # Joint tokenization inserts special tokens and supplies token-type IDs,
        # allowing cross-segment attention rather than independent embeddings.
        enc = self.tokenizer.encode_batch([(query,p) for p in passages],add_special_tokens=True)
        lengths = [len(e.ids) for e in enc]
        # Fail explicitly instead of silently truncating queries or evidence.
        if max(lengths) > MAX_PAIR_TOKENS:
            raise ValueError(f'Cross-encoder pair exceeds {MAX_PAIR_TOKENS} tokens; no silent truncation')
        tok_ms = (perf_counter()-start)*1000
        logits = []
        onnx_ms = 0.0
        # Batch candidate pairs (default 8), padding only to each batch's longest sequence.
        # Construct int64 inputs and mask padding; token-type IDs distinguish segments.
        for pos in range(0,len(enc),self.batch_size):
            batch = enc[pos:pos+self.batch_size]
            width = max(len(e.ids) for e in batch)
            ids = np.full((len(batch),width),self.pad_id,dtype=np.int64)
            mask = np.zeros_like(ids)
            types = np.zeros_like(ids)
            for i,e in enumerate(batch):
                n = len(e.ids)
                ids[i,:n],mask[i,:n],types[i,:n] = e.ids,e.attention_mask,e.type_ids
            feed={'input_ids':ids,'attention_mask':mask,'token_type_ids':types}
            t=perf_counter()
            # Execute only declared ONNX inputs; retain wall-clock inference timing.
            # The classifier must return one finite logit per pair.
            output=np.asarray(self.session.run(['logits'],{k:feed[k] for k in self.inputs})[0])
            onnx_ms+=(perf_counter()-t)*1000
            if output.shape not in ((len(batch),1),(len(batch),)) or not np.isfinite(output).all():
                raise ValueError(f'Unexpected logits: {output.shape}')
            logits.extend(float(v) for v in output.reshape(-1))
        # Expose actual pair lengths, tokenization and inference costs for profiling.
        self.last_stats={'pair_count':len(enc),'pair_token_lengths':lengths,'tokenization_ms':tok_ms,'onnx_ms':onnx_ms}
        return logits

    # Skip inference for empty candidates. Otherwise include heading-prefixed passage
    # text, score each pair once and replace retrieval ranking with learned ranking.
    def rerank(self, query, hits):
        hits=tuple(hits)
        if not hits:
            self.last_stats={'pair_count':0,'pair_token_lengths':[],'tokenization_ms':0.0,'onnx_ms':0.0}
            return ()
        return rank_scored(hits,self.score(query,[ranking_text(h.chunk) for h in hits]))
