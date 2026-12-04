"""Unit tests for inference orchestration and failure handling."""
import unittest
from unittest.mock import patch

from src.inference import LlamaClient, ContextBudgetError


class TestLlamaClient(unittest.TestCase):
    def setUp(self):
        self.client = LlamaClient()
        self.messages = [{"role": "user", "content": "Hello"}]
        self.responses = {
            "/health": {"status": "ok"},
            "/props": {
                "default_generation_settings": {"n_ctx": 5888},
                "total_slots": 1,
                "model_alias": "test-model",
                "build_info": "test-build",
            },
            "/slots": [{"id": 0, "n_ctx": 5888}],
            "/apply-template": {"prompt": "formatted prompt"},
            "/tokenize": {"tokens": [1, 2, 3]},
            "/completion": {
                "content": "Test answer",
                "tokens_evaluated": 3,
                "tokens_predicted": 5,
                "truncated": False,
                "stop_type": "eos",
                "timings": {},
            },
        }
        patcher = patch.object(self.client, "_request", side_effect=self.mock_request)
        self.request = patcher.start()
        self.addCleanup(patcher.stop)

    def mock_request(self, endpoint, payload=None):
        return self.responses[endpoint]

    def test_valid_server(self):
        result = self.client.verify_server()
        self.assertEqual(result["context_size"], 5888)
        self.assertEqual(result["slots"], 1)
        self.assertTrue(self.client._verified)

    def test_server_not_ready(self):
        self.responses["/health"]["status"] = "loading"
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            self.client.generate(self.messages)
        self.assertFalse(self.client._verified)
        self.assertNotIn("/completion", [c.args[0] for c in self.request.call_args_list])

    def test_server_context_mismatch(self):
        self.responses["/props"]["default_generation_settings"]["n_ctx"] = 8192
        with self.assertRaisesRegex(RuntimeError, "Unexpected context"):
            self.client.verify_server()

    def test_multiple_slots(self):
        self.responses["/props"]["total_slots"] = 2
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            self.client.verify_server()

    def test_slot_context_mismatch(self):
        self.responses["/slots"][0]["n_ctx"] = 4096
        with self.assertRaisesRegex(RuntimeError, "Slot context capacity mismatch"):
            self.client.verify_server()

    def test_successful_generation(self):
        result = self.client.generate(self.messages, max_tokens=10)
        self.assertEqual(result["answer"], "Test answer")
        self.assertEqual(result["prompt_tokens"], 3)
        self.assertEqual(result["generated_tokens"], 5)
        self.assertFalse(result["truncated"])
        self.assertEqual(result["remaining_budget"], 5874)
        self.assertEqual(result["context_headroom"], 1)
        self.assertEqual([c.args[0] for c in self.request.call_args_list], [
            "/health", "/props", "/slots", "/apply-template", "/tokenize", "/completion"
        ])

    def test_exact_tokens_submitted(self):
        self.client.generate(self.messages, max_tokens=10)
        endpoint, payload = self.request.call_args.args
        self.assertEqual(endpoint, "/completion")
        self.assertEqual(payload["prompt"], [1, 2, 3])
        self.assertEqual(payload["n_predict"], 10)

    def test_overflow_rejected_before_inference(self):
        self.responses["/tokenize"]["tokens"] = [1] * 5888
        with self.assertRaises(ContextBudgetError):
            self.client.generate(self.messages, max_tokens=128)
        self.assertNotIn("/completion", [c.args[0] for c in self.request.call_args_list])

    def test_physical_boundary_rejected_before_inference(self):
        self.responses["/tokenize"]["tokens"] = [1] * 5856
        with self.assertRaises(ContextBudgetError):
            self.client.generate(self.messages, max_tokens=32)
        self.assertNotIn("/completion", [c.args[0] for c in self.request.call_args_list])

    def test_truncation_detected(self):
        self.responses["/completion"]["truncated"] = True
        with self.assertRaisesRegex(RuntimeError, "truncation"):
            self.client.generate(self.messages)

    def test_prompt_token_mismatch(self):
        self.responses["/completion"]["tokens_evaluated"] = 2
        with self.assertRaisesRegex(RuntimeError, "prompt token count mismatch"):
            self.client.generate(self.messages)

    def test_generation_limit_violation(self):
        self.responses["/completion"]["tokens_predicted"] = 11
        with self.assertRaisesRegex(RuntimeError, "exceeded generation limit"):
            self.client.generate(self.messages, max_tokens=10)

    def test_invalid_generated_token_count(self):
        self.responses["/completion"]["tokens_predicted"] = -1
        with self.assertRaisesRegex(RuntimeError, "Invalid generated token count"):
            self.client.generate(self.messages)


if __name__ == "__main__":
    unittest.main()
