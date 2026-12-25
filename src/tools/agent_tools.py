import pandas as pd

from langchain_core.tools import tool

from src.tools.text_retrieval_tool import (
    search_products_by_text
)


@tool
def search_products(query: str) -> list[dict]:
    """Search the product catalogue using a natural
    language product description and return the
    five most similar products.
    """

    print("\nExecuting text retrieval tool...")

    return search_products_by_text(
        query=query,
        top_k=5
    )


@tool
def get_product_by_id(product_id: str) -> dict:
    """Find the exact catalogue record for a given
    product posting ID. Use this when the user
    provides a specific product ID.
    """

    print("\nExecuting product ID lookup tool...")

    df = pd.read_csv(
        "data/raw/train.csv"
    ).head(2000)

    product = df[df["posting_id"] == product_id]

    if product.empty:
        return {
            "error": "Product ID not found in the catalogue."
        }

    row = product.iloc[0]

    return {
        "product_id": str(row["posting_id"]),
        "title": str(row["title"]),
        "image": str(row["image"])
    }