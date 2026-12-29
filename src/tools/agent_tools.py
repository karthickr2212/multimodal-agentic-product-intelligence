import json
import re
from typing import Annotated

import pandas as pd

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from langgraph.prebuilt import InjectedState

from src.tools.text_retrieval_tool import (
    search_products_by_text,
)

from src.guardrails.product_guardrails import (
    apply_retrieval_guardrails,
)


CSV_PATH = "data/raw/train.csv"
NUM_PRODUCTS = 2000


def parse_tool_content(content):
    """Convert serialized tool results into Python objects."""

    if isinstance(content, str):

        try:
            return json.loads(content)

        except json.JSONDecodeError:
            return None

    return content


def get_approved_product_ids(state):
    """Collect product IDs from approved search results."""

    approved_ids = set()

    for message in state["messages"]:

        if not isinstance(message, ToolMessage):
            continue

        if message.name != "search_products":
            continue

        if message.status == "error":
            continue

        products = parse_tool_content(
            message.content
        )

        if not isinstance(products, list):
            continue

        for product in products:

            if isinstance(product, dict):

                product_id = product.get(
                    "product_id"
                )

                if product_id:
                    approved_ids.add(
                        str(product_id)
                    )

    return approved_ids


def add_image_metadata(products):
    """
    Add catalogue image filenames to products
    that have already passed retrieval guardrails.
    """

    if not products:
        return products

    df = pd.read_csv(
        CSV_PATH
    ).head(NUM_PRODUCTS)

    df["posting_id"] = df["posting_id"].astype(str)

    catalogue = df.set_index(
        "posting_id"
    )

    enriched_products = []

    for product in products:

        enriched_product = product.copy()

        product_id = str(
            product["product_id"]
        )

        if product_id in catalogue.index:

            image = catalogue.loc[
                product_id,
                "image",
            ]

            if pd.notna(image):
                enriched_product["image"] = str(image)

        enriched_products.append(
            enriched_product
        )

    return enriched_products


@tool
def search_products(
    query: str,
    state: Annotated[dict, InjectedState],
) -> list:
    """
    Search the product catalogue using a natural
    language product description.

    Returns only products approved by retrieval
    guardrails, enriched with catalogue image
    filenames when available.
    """

    original_query = state["messages"][0].content

    print("\nExecuting search_products tool")

    products = search_products_by_text(
        query=query,
        top_k=5,
    )

    approved_products, decision, reason = (
        apply_retrieval_guardrails(
            query=original_query,
            products=products,
        )
    )

    # Enrich only the products that passed
    # the existing retrieval guardrails.
    approved_products = add_image_metadata(
        approved_products
    )

    print(
        f"Products retrieved: {len(products)}"
    )

    print(
        f"Products approved: "
        f"{len(approved_products)}"
    )

    print(
        f"Guardrail decision: {decision}"
    )

    print(
        f"Reason: {reason}"
    )

    print(
        "Products with image metadata: "
        f"{sum(bool(p.get('image')) for p in approved_products)}"
    )

    return approved_products


@tool
def get_product_by_id(
    product_id: str,
    state: Annotated[dict, InjectedState],
) -> dict:
    """
    Retrieve verified catalogue metadata for
    an exact product ID.

    Only use a product ID explicitly provided
    by the user or previously approved by the
    search_products tool.
    """

    print("\nExecuting get_product_by_id tool")

    if (
        not isinstance(product_id, str)
        or not product_id.strip()
    ):

        return {
            "error": "Invalid product ID."
        }

    product_id = product_id.strip()

    original_query = state["messages"][0].content

    # Extract IDs explicitly supplied by the user.
    user_product_ids = set(
        re.findall(
            r"\btrain_\d+\b",
            original_query,
        )
    )

    # IDs that passed retrieval guardrails.
    approved_product_ids = (
        get_approved_product_ids(state)
    )

    # Prevent bypassing the retrieval threshold.
    if (
        product_id not in user_product_ids
        and product_id not in approved_product_ids
    ):

        print(
            "Guardrail blocked unauthorized "
            f"product lookup: {product_id}"
        )

        return {
            "error": (
                "Product ID was not explicitly "
                "provided by the user and was "
                "not approved by retrieval "
                "guardrails."
            )
        }

    # Exact catalogue lookup.
    df = pd.read_csv(
        CSV_PATH
    ).head(NUM_PRODUCTS)

    df["posting_id"] = df["posting_id"].astype(str)

    result = df[
        df["posting_id"] == product_id
    ]

    if result.empty:

        return {
            "error": (
                "Product ID not found "
                "in the catalogue."
            )
        }

    product = result.iloc[0]

    print(
        f"Verified product: {product_id}"
    )

    return {
        "product_id": str(
            product["posting_id"]
        ),
        "title": str(
            product["title"]
        ),
        "image": (
            str(product["image"])
            if pd.notna(product["image"])
            else None
        ),
    }