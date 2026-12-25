import unittest

from src.guardrails.product_guardrails import (
    validate_query,
    apply_retrieval_guardrails,
    validate_response,
)


class TestGuardrails(unittest.TestCase):

    def setUp(self):

        self.products = [
            {
                "product_id": "train_101",
                "title": "Black handbag",
                "similarity_score": 0.90,
            },

            {
                "product_id": "train_102",
                "title": "Women's shoulder bag",
                "similarity_score": 0.80,
            },

            {
                "product_id": "train_103",
                "title": "Mobile charger",
                "similarity_score": 0.30,
            },
        ]

    # ----------------------------------
    # Input Guardrail Tests
    # ----------------------------------

    def test_valid_query(self):

        result, _ = validate_query(
            "Find a black handbag"
        )

        self.assertTrue(result)

    def test_empty_query(self):

        result, _ = validate_query("")

        self.assertFalse(result)

    def test_whitespace_query(self):

        result, _ = validate_query("   ")

        self.assertFalse(result)

    def test_invalid_query_type(self):

        result, _ = validate_query(None)

        self.assertFalse(result)

    def test_long_query(self):

        query = "a" * 501

        result, _ = validate_query(query)

        self.assertFalse(result)

    # ----------------------------------
    # Retrieval Guardrail Tests
    # ----------------------------------

    def test_similarity_filter(self):

        products, decision, _ = (
            apply_retrieval_guardrails(
                "Find a handbag",
                self.products,
            )
        )

        self.assertEqual(len(products), 1)

        self.assertEqual(
            decision,
            "human_review",
        )

    def test_missing_price_metadata(self):

        products, decision, _ = (
            apply_retrieval_guardrails(
                "Find a handbag under 500 rupees",
                self.products,
            )
        )

        self.assertEqual(products, [])

        self.assertEqual(
            decision,
            "insufficient_evidence",
        )

    def test_empty_retrieval(self):

        products, decision, _ = (
            apply_retrieval_guardrails(
                "Find a handbag",
                [],
            )
        )

        self.assertEqual(products, [])

        self.assertEqual(
            decision,
            "insufficient_evidence",
        )

    def test_invalid_similarity_score(self):

        products = [
            {
                "product_id": "train_104",
                "title": "Invalid product",
                "similarity_score": float("nan"),
            }
        ]

        accepted, decision, _ = (
            apply_retrieval_guardrails(
                "Find a product",
                products,
            )
        )

        self.assertEqual(accepted, [])

        self.assertEqual(
            decision,
            "insufficient_evidence",
        )

    # ----------------------------------
    # Output Guardrail Tests
    # ----------------------------------

    def test_valid_product_id(self):

        answer = (
            "Recommended product: train_101"
        )

        result, _ = validate_response(
            answer,
            self.products,
        )

        self.assertTrue(result)

    def test_hallucinated_product_id(self):

        answer = (
            "Recommended product: train_999"
        )

        result, _ = validate_response(
            answer,
            self.products,
        )

        self.assertFalse(result)

    def test_mixed_product_ids(self):

        answer = (
            "Recommended products: "
            "train_101 and train_999"
        )

        result, _ = validate_response(
            answer,
            self.products,
        )

        self.assertFalse(result)


if __name__ == "__main__":

    unittest.main(verbosity=2)