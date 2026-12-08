"""Selected application policy and serialized, observable RAG entry point."""
from threading import Lock
from time import perf_counter
from src.engine import RAGEngine, Policy, CONCISE_SYSTEM
from src.inference import LlamaClient, CONTEXT_HEADROOM
from src.relevance import answer_gated

# Selected production-demo policy: RRF depth 10, final top 5, evidence 1600,
# output reservation 256 and adaptive history budget 1200. No G3 focus or CE.
# The cosine cutoff is the frozen development-calibrated relevance heuristic.
APPLICATION_POLICY = Policy('application', system_prompt=CONCISE_SYSTEM,
                            history_budget=1200)
RELEVANCE_THRESHOLD = 0.3310963916778564


# Stable application entry point shared by browser, smoke checks and evaluators.
# Conversation history belongs to the caller, not the engine or this class.
class LocalRAGApplication:
    """One reusable engine; history is supplied by the single-user caller."""
    # Build corpus, embedding session and indexes once; reuse them for all requests.
    # Dependency injection also permits fake engines in integration tests.
    def __init__(self, engine=None, *, kb='data/atlas_kb'):
        self.engine = engine if engine is not None else RAGEngine(LlamaClient(), kb=kb)
        self._lock = Lock()

    # Measure elapsed application time (not browser/network transport). Serialize
    # access to shared engine state and the single-slot runtime per app instance.
    # The context manager releases the lock even if request execution raises.
    def ask(self, question, history=()):
        start = perf_counter()
        with self._lock:
            # Time spent acquiring this lock; not an HTTP queue-length or server wait metric.
            queue_ms = (perf_counter() - start) * 1000
            # Reuse the normal retrieval/packing/generation path with calibrated gating.
            # Empty retrieval short-circuits completion; a standalone rejection can skip
            # all runtime calls, while adaptive history may already have used tokenization.
            report, packed = answer_gated(
                self.engine, question, history, threshold=RELEVANCE_THRESHOLD,
                policy=APPLICATION_POLICY, short_circuit_empty=True)
            # Source IDs are assigned by pack_context; preserve that exact order.
            # Return exact source passage text for inspection, not regenerated summaries.
            # Strict zip checks equal lengths; source identity relies on preserved order.
            if packed is not None:
                for source, hit in zip(report['sources'], packed.selected, strict=True):
                    source['text'] = hit.chunk.text
            # Derive logical context occupancy from actual prompt and generated token counts.
            # This is not allocated KV-cache size, GPU memory use or reserved output budget.
            gen = report['generation']
            capacity = self.engine.client.context_size
            used = gen['prompt_tokens'] + gen['generated_tokens']
            timings = gen.get('runtime_timings', {})
            # Expose consistent stage timings to both browser and evaluation runner.
            # Context preparation combines history selection, assembly and generation prep;
            # inference_ms measures the wall-clock completion request, not a GPU kernel.
            # The total includes lock acquisition and residual overhead; stage medians need
            # not sum to the median total. Native rates may be absent on abstention.
            report['telemetry'] = {
                'queue_ms': queue_ms,
                'retrieval_ms': report['retrieval_ms'],
                'context_preparation_ms': (report['history_selection_ms'] +
                    report['assembly_ms'] + gen.get('preparation_ms', 0)),
                'inference_ms': gen.get('inference_request_ms', 0),
                'total_ms': (perf_counter() - start) * 1000,
                'prompt_tokens': gen['prompt_tokens'],
                'generated_tokens': gen['generated_tokens'],
                'context_capacity': capacity,
                'context_headroom': CONTEXT_HEADROOM,
                'context_utilization': used / capacity,
                'prefill_tokens_per_second': timings.get('prompt_per_second'),
                'decode_tokens_per_second': timings.get('predicted_per_second'),
                'generation_attempted': gen['stop_type'] != 'no_evidence',
            }
            # Return the full report under the lock; no history mutation or frontend logic.
            return report
