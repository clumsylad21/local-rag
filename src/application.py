"""Selected application policy and serialized, observable RAG entry point."""
from threading import Lock
from time import perf_counter
from src.engine import RAGEngine, Policy, CONCISE_SYSTEM
from src.inference import LlamaClient, CONTEXT_HEADROOM
from src.relevance import answer_gated

APPLICATION_POLICY = Policy('application', system_prompt=CONCISE_SYSTEM,
                            history_budget=1200)
RELEVANCE_THRESHOLD = 0.3310963916778564


class LocalRAGApplication:
    """One reusable engine; history is supplied by the single-user caller."""
    def __init__(self, engine=None, *, kb='data/atlas_kb'):
        self.engine = engine if engine is not None else RAGEngine(LlamaClient(), kb=kb)
        self._lock = Lock()

    def ask(self, question, history=()):
        start = perf_counter()
        with self._lock:
            queue_ms = (perf_counter() - start) * 1000
            report, packed = answer_gated(
                self.engine, question, history, threshold=RELEVANCE_THRESHOLD,
                policy=APPLICATION_POLICY, short_circuit_empty=True)
            # Source IDs are assigned by pack_context; preserve that exact order.
            if packed is not None:
                for source, hit in zip(report['sources'], packed.selected, strict=True):
                    source['text'] = hit.chunk.text
            gen = report['generation']
            capacity = self.engine.client.context_size
            used = gen['prompt_tokens'] + gen['generated_tokens']
            timings = gen.get('runtime_timings', {})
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
            return report
