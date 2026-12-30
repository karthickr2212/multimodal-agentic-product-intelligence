import numpy as np
import pandas as pd
import torch

from transformers import CLIPModel, CLIPTokenizer

from src.config import (
    CSV_PATH,
    EMBEDDINGS_PATH,
    NUM_PRODUCTS,
)


MODEL_NAME = "openai/clip-vit-base-patch32"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load catalogue based on the configured data mode
df = (
    pd.read_csv(CSV_PATH)
    .head(NUM_PRODUCTS)
    .reset_index(drop=True)
)

catalogue_embeddings = np.load(EMBEDDINGS_PATH)

# Ensure catalogue and embeddings are aligned
if len(df) != len(catalogue_embeddings):
    raise ValueError(
        "Catalogue and embedding row counts do not match."
    )

model = CLIPModel.from_pretrained(MODEL_NAME).to(device)

tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME)

model.eval()


def search_products_by_text(query, top_k=5):

    inputs = tokenizer(
        query,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77
    ).to(device)

    with torch.no_grad():

        query_embedding = model.get_text_features(
            **inputs
        ).pooler_output

        query_embedding = (
            query_embedding
            / query_embedding.norm(dim=-1, keepdim=True)
        )

    query_embedding = query_embedding.cpu().numpy()[0]

    # Prevent floating-point precision from exceeding
    # the valid cosine similarity range.
    scores = np.clip(
        catalogue_embeddings @ query_embedding,
        -1.0,
        1.0
    )

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "product_id": str(df.iloc[index]["posting_id"]),
            "title": str(df.iloc[index]["title"]),
            "similarity_score": float(scores[index])
        })

    return results