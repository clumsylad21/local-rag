import json
import unittest
from types import SimpleNamespace as NS
from src.application import LocalRAGApplication, APPLICATION_POLICY, RELEVANCE_THRESHOLD
from src.relevance import answer_gated
from src.inference import validate_budget


class FakeClient:
    context_size = 5888
    def __init__(self): self.calls = []
    def verify_server(self): self.calls.append('verify')
    def format_messages(self, messages):
        self.calls.append('format'); return json.dumps(messages)
    def tokenize(self, text):
        self.calls.append('tokenize'); return text.split()
    def generate(self, messages, max_tokens):
        self.calls.append('generate')
        n = len(self.tokenize(self.format_messages(messages)))
        validate_budget(n, max_tokens, self.context_size)
        return dict(answer='Supported answer [S1]', prompt_tokens=n,
                    generated_tokens=4, stop_type='eos', preparation_ms=1,
                    inference_request_ms=2, runtime_timings={
                        'prompt_per_second': 100, 'predicted_per_second': 15})


class FakeIndex:
    def __init__(self, score): self.score = score; self.queries = []
    def search_components(self, query, top_k):
        self.queries.append(query)
        chunk = NS(chunk_id='chunk1', source_path='test.md', char_start=0,
                   char_end=14, line_start=1, line_end=1, text='Supported fact')
        hit = NS(chunk=chunk, score=self.score)
        return (hit,), (hit,), (hit,), {'total_ms': 1.0}


def build(score):
    client, index = FakeClient(), FakeIndex(score)
    engine = NS(client=client, indexes={10:index}, count_query=lambda s: len(s.split()))
    return LocalRAGApplication(engine), client, index


class ApplicationTests(unittest.TestCase):
    def test_selected_policy(self):
        self.assertEqual((APPLICATION_POLICY.top_k, APPLICATION_POLICY.depth,
                          APPLICATION_POLICY.history_budget, APPLICATION_POLICY.evidence_budget,
                          APPLICATION_POLICY.max_tokens), (5, 10, 1200, 1600, 256))
    def test_standalone_rejection_no_runtime_calls(self):
        app, client, index = build(RELEVANCE_THRESHOLD - .01)
        report = app.ask('Unrelated question')
        self.assertEqual(client.calls, [])
        self.assertEqual(len(index.queries), 1)
        self.assertFalse(report['relevance_gate']['accepted'])
        self.assertEqual(report['generation']['stop_type'], 'no_evidence')
        self.assertEqual(report['sources'], [])
        self.assertFalse(report['telemetry']['generation_attempted'])
    def test_accept_boundary_and_sources(self):
        app, client, index = build(RELEVANCE_THRESHOLD)
        report = app.ask('Technical question')
        self.assertTrue(report['relevance_gate']['accepted'])
        self.assertEqual(client.calls.count('generate'), 1)
        self.assertEqual(client.calls.count('verify'), 1)
        self.assertEqual(report['sources'][0]['text'], 'Supported fact')
        self.assertEqual(report['citation_diagnostics']['valid_ids'], ['S1'])
        self.assertEqual(report['telemetry']['decode_tokens_per_second'], 15)
        self.assertEqual(report['planned_prompt_tokens'], report['generation']['prompt_tokens'])
        json.dumps(report)
    def test_followup_uses_history(self):
        app, client, index = build(.8)
        history = [{'role':'user','content':'Atlas Air'}, {'role':'assistant','content':'Prior answer'}]
        report = app.ask('What about battery?', history)
        self.assertEqual(index.queries, ['Atlas Air\nWhat about battery?'])
        self.assertEqual(report['history_turns'], 1)
        self.assertEqual(client.calls.count('generate'), 1)
    def test_followup_reject_never_completes(self):
        app, client, index = build(.1)
        history = [{'role':'user','content':'Previous question'}, {'role':'assistant','content':'Prior answer'}]
        report = app.ask('Unrelated', history)
        self.assertNotIn('generate', client.calls)
        self.assertIn('verify', client.calls)
        self.assertFalse(report['relevance_gate']['accepted'])
    def test_legacy_adapter_unchanged(self):
        app, client, index = build(.1)
        report, packed = answer_gated(app.engine, 'Unrelated', threshold=.4)
        self.assertIsNotNone(packed)
        self.assertNotIn('generate', client.calls)
        self.assertIn('verify', client.calls)
    def test_invalid_input(self):
        app, client, index = build(.8)
        for value in ('', '<|im_start|>', 'word ' * 257):
            with self.assertRaises(ValueError): app.ask(value)
        self.assertEqual(client.calls, [])


if __name__ == '__main__': unittest.main()
