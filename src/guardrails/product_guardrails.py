import math
import re


# Preliminary threshold for experimentation.
# This is NOT a calibrated match probability.
SIMILARITY_THRESHOLD = 0.75

MAX_QUERY_LENGTH = 500


def validate_query(query):
    """Validate the user input."""

    if not isinstance(query, str):
        return False, "Query must be text."

    if not query.strip():
        return False, "Query cannot be empty."

    if len(query) > MAX_QUERY_LENGTH:
        return False, "Query is too long."

    return True, "Query is valid."


def requires_price(query):
    """Detect queries requiring pricing information."""

    query = query.lower()

    keywords = [
        "price",
        "cost",
        "rupees",
        "inr",
        "₹",
        "budget",
        "rs.",
        "rs ",
        "cheaper",
        "expensive",
    ]

    return any(keyword in query for keyword in keywords)


def apply_retrieval_guardrails(query, products):
    """Validate retrieved catalogue evidence."""

    if not products:
        return [], "insufficient_evidence", "No products retrieved."

    valid_products = []

    for product in products:

        product_id = product.get("product_id")
        title = product.get("title")
        score = product.get("similarity_score")

        # Validate catalogue fields
        if not product_id or not title:
            continue

        if not isinstance(score, (int, float)):
            continue

        if not math.isfinite(score):
            continue

        if not -1 <= score <= 1:
            continue

        # Preliminary similarity filtering
        if score < SIMILARITY_THRESHOLD:
            continue

        valid_products.append(product)

    if not valid_products:
        return (
            [],
            "insufficient_evidence",
            "No products passed the similarity threshold.",
        )

    # Check whether pricing metadata is available
    if requires_price(query):

        priced_products = [
            product
            for product in valid_products
            if product.get("price") is not None
            and product.get("currency") == "INR"
        ]

        if not priced_products:
            return (
                [],
                "insufficient_evidence",
                "Catalogue does not contain INR pricing information.",
            )

        valid_products = priced_products

    return (
        valid_products,
        "human_review",
        "Candidate products require verification.",
    )


def validate_response(answer, products):
    """Reject product IDs absent from retrieved evidence."""

    allowed_ids = {
        str(product["product_id"])
        for product in products
    }

    generated_ids = set(
        re.findall(r"\btrain_\d+\b", answer)
    )

    invalid_ids = generated_ids - allowed_ids

    if invalid_ids:
        return False, f"Unsupported product IDs: {invalid_ids}"

    return True, "Response passed ID validation."