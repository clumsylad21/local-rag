
import unittest

from src.inference import validate_budget, ContextBudgetError


class TestContextBudget(unittest.TestCase):

    def test_normal_request(self):
        self.assertEqual(validate_budget(37, 128), 5722)

    def test_near_boundary(self):
        self.assertEqual(validate_budget(5758, 128), 1)

    def test_exact_boundary(self):
        self.assertEqual(validate_budget(5759, 128), 0)

    def test_physical_context_boundary_rejected(self):
        with self.assertRaises(ContextBudgetError):
            validate_budget(5760, 128)

    def test_single_token_overflow(self):
        with self.assertRaises(ContextBudgetError):
            validate_budget(5761, 128)

    def test_oversized_document(self):
        with self.assertRaises(ContextBudgetError):
            validate_budget(8000, 128)

    def test_assignment_limit_above_runtime_capacity(self):
        with self.assertRaises(ContextBudgetError):
            validate_budget(5872, 128)

    def test_negative_generation_limit(self):
        with self.assertRaises(ValueError):
            validate_budget(100, -1)

    def test_zero_generation_limit(self):
        with self.assertRaises(ValueError):
            validate_budget(100, 0)

    def test_empty_prompt(self):
        with self.assertRaises(ValueError):
            validate_budget(0, 128)

    def test_invalid_runtime_context(self):
        with self.assertRaises(ValueError):
            validate_budget(100, 128, context_size=6144)

    def test_non_integer_token_count(self):
        with self.assertRaises(ValueError):
            validate_budget(100.5, 128)

    def test_fractional_context_size(self):
        with self.assertRaises(ValueError):
            validate_budget(100, 128, context_size=5888.5)

    def test_boolean_context_size(self):
        with self.assertRaises(ValueError):
            validate_budget(100, 128, context_size=True)

    def test_fractional_generation_limit(self):
        with self.assertRaises(ValueError):
            validate_budget(100, 128.5)


if __name__ == "__main__":
    unittest.main()
